# Copyright 2026 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Eunsung Kim

"""CPU checks of the MimicNow tasks: configuration, robot constants, kinematics, motion library and policy selection."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

import cyclo_lab  # noqa: F401
from cyclo_lab.manager_based.mimic.mimicnow import motion_tracker, prepare
from cyclo_lab.manager_based.mimic.mimicnow.core import gap_nets, robot as constants
from cyclo_lab.manager_based.mimic.mimicnow.core.kinematics import Kinematics
from cyclo_lab.manager_based.mimic.mimicnow.core.motion import MotionLib
from cyclo_lab.manager_based.mimic.mimicnow.core.robot import JOINT_NAMES, NUM_J, action_scale, default_joint_pos_list
from cyclo_lab.manager_based.mimic.mimicnow.core.rotations import mat_to_quat, quat_to_mat
from cyclo_lab.manager_based.mimic.mimicnow.learner_cfg import learner_cfg, training_args
from cyclo_lab.utils.k1_kinematics import UrdfKinematics
from isaaclab.utils.string import resolve_matching_names_values
from isaaclab_tasks.utils import resolve_task_config


def task_cfg(revision, overrides=()):
    return resolve_task_config(f"Cyclo-MimicNow-K1-Rev{revision}-001", "learner_cfg_entry_point", overrides=list(overrides))


def by_joint(values):
    ids, _, matched = resolve_matching_names_values(values, JOINT_NAMES)
    return dict(zip(ids, matched, strict=True))


def test_policy_constants_equal_the_simulated_actuators():
    cfg, _ = task_cfg(1)
    armature, stiffness, damping, effort = {}, {}, {}, {}
    for actuator in cfg.scene.robot.actuators.values():
        for target, value in ((armature, actuator.armature), (stiffness, actuator.stiffness),
                              (damping, actuator.damping), (effort, actuator.joint_effort_limit)):
            target.update(by_joint(value if isinstance(value, dict) else dict.fromkeys(actuator.joint_names_expr, value)))
    scale = by_joint(cfg.actions.joint_pos.scale)
    for index, name in enumerate(JOINT_NAMES):
        limit, motor_armature = constants.motor_of(name)
        assert (effort[index], armature[index]) == pytest.approx((limit, motor_armature))
        assert stiffness[index] == pytest.approx(constants._kp(motor_armature))
        assert damping[index] == pytest.approx(constants._kd(motor_armature))
        assert scale[index] == pytest.approx(action_scale(name))
    default = by_joint(cfg.scene.robot.init_state.joint_pos)
    assert [default.get(i, 0.0) for i in range(NUM_J)] == pytest.approx(default_joint_pos_list())


def test_learner_options():
    _, settings = task_cfg(3, ["agent.seed=7"])
    args = training_args(settings, motion_dir="m", log_dir="l", max_wall_seconds=60.0, num_envs=8)
    assert (args.seed, args.num_envs, args.max_wall_seconds, args.motion_dir) == (7, 8, 60.0, "m")
    with pytest.raises(ValueError, match="no_such"):
        training_args(learner_cfg() | {"no_such": 1}, motion_dir="m", log_dir="l", max_wall_seconds=60.0, num_envs=8)


def test_physx_is_rejected():
    from cyclo_lab.manager_based.mimic.mimicnow.simulator import require_newton

    require_newton(task_cfg(3)[0])
    with pytest.raises(ValueError, match="Newton"):
        require_newton(task_cfg(3, ["physics=isaacsim_physx"])[0])


@pytest.mark.parametrize("action", ["train", "play"])
def test_cli_selects_the_mimicnow_tracker(monkeypatch, action):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/reinforcement_learning"))
    selector = importlib.import_module("cli")
    calls = []
    module = "cyclo_lab.manager_based.mimic.mimicnow.motion_tracker"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(main=lambda *a, family: calls.append((*a, family))))
    monkeypatch.setattr(sys.modules["cyclo_lab.manager_based.mimic.mimicnow"], "motion_tracker", sys.modules[module])
    selector.main([action, "Cyclo-MimicNow-K1-Rev3-001", "--num-envs", "4"])
    assert calls == [(action, "Cyclo-MimicNow-K1-Rev3-001", ["--num-envs", "4"], "mimicnow")]


def test_checkpoint_selection(tmp_path):
    for name, files in (("2026-01-01", ["final.pt"]), ("2026-01-02", ["at_0300s.pt", "at_0600s.pt", "at_0600s_live.pt"]), ("2026-01-03", [])):
        (tmp_path / name).mkdir()
        for file in files:
            (tmp_path / name / file).touch()
    latest = tmp_path / "2026-01-02/at_0600s.pt"
    assert motion_tracker.find_checkpoint(None, tmp_path) == latest
    assert motion_tracker.find_checkpoint(tmp_path / "2026-01-01", tmp_path).name == "final.pt"
    assert motion_tracker.find_checkpoint(latest, tmp_path) == latest
    with pytest.raises(FileNotFoundError):
        motion_tracker.find_checkpoint(tmp_path / "2026-01-03", tmp_path)
    torch.save({"pi": {}}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="MimicNow policy checkpoint"):
        motion_tracker.load_checkpoint(tmp_path / "other.pt")


@pytest.mark.parametrize("revision", [1, 2, 3])
def test_library_and_kinematics_agree_with_the_simulated_robot(revision, tmp_path, monkeypatch):
    """The learner's MJCF kinematics and library states equal the URDF that Isaac Lab simulates."""
    monkeypatch.setattr(gap_nets, "fit", lambda *_: None)
    spec = gym.spec(f"Cyclo-MimicNow-K1-Rev{revision}-001").kwargs["env_cfg_entry_point"]
    cfg = task_cfg(revision)[0]
    assert f"k1_rev{revision}" in spec
    urdf, command = cfg.scene.robot.spawn.asset_path, cfg.commands.reference_trajectory
    files = [command.trajectory_file, *command.additional_motions]
    directory = prepare.prepare_library(files, urdf, tmp_path)
    assert prepare.prepare_library(files, urdf, tmp_path) == directory
    kin = Kinematics("cpu", prepare.mjcf_path(urdf))
    motion = MotionLib(directory, kin, "cpu")
    p, R, v, w, q, qd = motion.ref_state(torch.linspace(0, motion.num_frames - 1, 50).long())
    names = list(kin.body_names)
    expected = UrdfKinematics(urdf, JOINT_NAMES, names, "cpu")(p, mat_to_quat(R), q, v, w, qd)
    position, rotation, linear, angular = kin.forward(p, R, v, w, q, qd, all_bodies=True)
    torch.testing.assert_close(position, expected[0], atol=1e-4, rtol=0)
    torch.testing.assert_close(rotation, quat_to_mat(expected[1]), atol=1e-4, rtol=0)
    torch.testing.assert_close(linear, expected[2], atol=1e-3, rtol=0)
    torch.testing.assert_close(angular, expected[3], atol=1e-3, rtol=0)
