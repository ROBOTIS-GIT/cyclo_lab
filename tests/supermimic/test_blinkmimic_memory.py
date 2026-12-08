"""Optional memory settings preserve motion targets and backend defaults."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from cyclo_lab.manager_based.mimic import REPO_ROOT
from cyclo_lab.manager_based.mimic._shared.kinematic_reference import KinematicReference
from cyclo_lab.manager_based.mimic._shared.motion_library_command import MotionLibraryCommand
from cyclo_lab.manager_based.mimic._shared.motion_tracker import parse_cli, resolve_learner
from cyclo_lab.manager_based.mimic.beyondmimic.mdp.reference_trajectory import ReferenceTrajectory
from cyclo_lab.manager_based.mimic.blinkmimic import experiment
from cyclo_lab.utils.k1_kinematics import UrdfKinematics
from cyclo_lab.utils.mjwarp_memory import set_ccd_capacity


@pytest.mark.parametrize("rev", [1, 2])
def test_compact_reference_matches_body_cache_across_clip_boundary(rev):
    root = REPO_ROOT / f"source/cyclo_lab/data/motions/K1_rev{rev}"
    paths = [root / f"dance{i}/dance{i}.npz" for i in (1, 2)]
    urdf = REPO_ROOT / f"third_party/ai_sapiens/ai_sapiens_description/urdf/k1_rev{rev}/k1.urdf"
    with np.load(paths[0]) as data:
        joints = data["joint_names"].tolist()[::-1]
        bodies = data["body_names"].tolist()[::-1]
    tracked = [bodies.index(name) for name in ("pelvis", "left_ankle_roll_link", "torso_link")]
    compact = KinematicReference.from_files(paths, tracked, urdf=urdf, joint_names=joints, body_names=bodies, device="cpu")
    full = [ReferenceTrajectory(p, tracked, joint_names=joints, body_names=bodies) for p in paths]
    frames = torch.tensor([0, 17, full[0].num_frames - 1, full[0].num_frames, compact.num_frames - 1])
    expected_pos = torch.cat([r._body_position_w for r in full])[frames]
    expected_quat = torch.cat([r._body_orientation_w for r in full])[frames]
    state = compact.body_state(frames)
    torch.testing.assert_close(state[0], expected_pos, atol=2e-5, rtol=0)
    assert torch.minimum((state[1] - expected_quat).abs(), (state[1] + expected_quat).abs()).max() < 2e-5
    fk = UrdfKinematics(urdf, joints, bodies)
    root_pos, root_quat, root_v, root_w = compact.root_state(bodies.index("pelvis"))
    canonical = fk(root_pos[frames], root_quat[frames][:, [3, 0, 1, 2]],
                   compact.joint_position[frames], root_v[frames], root_w[frames], compact.joint_velocity[frames])
    torch.testing.assert_close(state[2:], canonical[2:])
    for field, value in zip(("position", "orientation", "linear_velocity", "angular_velocity"), state, strict=True):
        torch.testing.assert_close(getattr(compact, f"body_{field}_at")(frames), value[:, tracked])
        local_frames = torch.tensor([0, full[0].num_frames - 1])
        torch.testing.assert_close(
            getattr(full[0], f"body_{field}_at")(local_frames),
            getattr(full[0], f"body_{field}_w")[local_frames], rtol=0, atol=0,
        )
    assert not hasattr(compact, "_body_position_w")
    compact_bytes = sum(v.numel() * v.element_size() for v in vars(compact).values() if isinstance(v, torch.Tensor))
    full_bytes = sum(v.numel() * v.element_size() for r in full for v in vars(r).values() if isinstance(v, torch.Tensor))
    assert compact_bytes < full_bytes / 4


def test_shared_reference_uses_producer_tensors_without_copies():
    from cyclo_lab.manager_based.mimic._shared.kinematic_reference import (
        FIELDS, register_shared_reference, shared_reference_payload, take_shared_reference,
    )

    root = REPO_ROOT / "source/cyclo_lab/data/motions/K1_rev2"
    paths = [root / f"dance{i}/dance{i}.npz" for i in (1, 2)]
    urdf = REPO_ROOT / "third_party/ai_sapiens/ai_sapiens_description/urdf/k1_rev2/k1.urdf"
    with np.load(paths[0]) as data:
        joints, bodies = data["joint_names"].tolist(), data["body_names"].tolist()
    tracked = [bodies.index(name) for name in ("pelvis", "left_ankle_roll_link")]
    options = dict(urdf=urdf, joint_names=joints, body_names=bodies, device="cpu")
    source = KinematicReference.from_files(paths, tracked, **options)
    command = NS(reference=source, robot=NS(body_names=bodies), root_velocity=source.root_linear_velocity,
                 motion_ends=source.motion_ends, motion_contracts=source.motion_contracts)
    wxyz = source.root_orientation[:, [3, 0, 1, 2]]
    register_shared_reference("probe", shared_reference_payload(command, wxyz))
    shared = KinematicReference.from_shared(take_shared_reference("probe"), tracked, **options)
    for name in FIELDS:
        assert getattr(shared, name).data_ptr() == getattr(source, name).data_ptr()
    assert shared.root_orientation_wxyz is wxyz and source.root_orientation_wxyz is None
    assert shared.num_frames == source.num_frames and shared.motion_contracts == source.motion_contracts
    frames = torch.tensor([0, int(source.motion_ends[0]), source.num_frames - 1])
    for got, expected in zip(shared.body_state(frames), source.body_state(frames), strict=True):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    with pytest.raises(KeyError):
        take_shared_reference("probe")  # Taken once: the registry keeps no second reference.

    # Cached references share strided root views of their body arrays.
    cached = [ReferenceTrajectory(p, tracked, joint_names=joints, body_names=bodies) for p in paths[:1]][0]
    position, *_ = cached.root_state(bodies.index("pelvis"))
    assert position.data_ptr() == cached._body_position_w[:, bodies.index("pelvis")].data_ptr()


@pytest.mark.parametrize("rev", [1, 2])
@pytest.mark.parametrize("targets_next_frame", [False, True], ids=["blink", "super"])
def test_command_shares_fk_without_changing_targets_metrics_or_resets(rev, targets_next_frame, monkeypatch):
    root = REPO_ROOT / f"source/cyclo_lab/data/motions/K1_rev{rev}"
    paths = [root / f"dance{i}/dance{i}.npz" for i in (1, 2)]
    urdf = REPO_ROOT / f"third_party/ai_sapiens/ai_sapiens_description/urdf/k1_rev{rev}/k1.urdf"
    with np.load(paths[0]) as data:
        joints, bodies = data["joint_names"].tolist(), data["body_names"].tolist()
    tracked = [bodies.index(name) for name in ("pelvis", "left_ankle_roll_link", "torso_link")]
    calls = [0, 0]
    rows = [[], []]

    def command(index):
        ref = KinematicReference.from_files(paths, tracked, urdf=urdf, joint_names=joints, body_names=bodies, device="cpu")
        cmd = object.__new__(MotionLibraryCommand)
        cmd.reference = ref
        cmd.frame_ids = torch.tensor([3, 17])
        cmd.motion_ends = ref.motion_ends
        cmd.reset_step = torch.full_like(cmd.frame_ids, -1)
        cmd.resample_counts = torch.zeros_like(cmd.frame_ids)
        cmd.tracked_body_ids = tracked
        cmd.robot_anchor_body_id = bodies.index("pelvis")
        cmd.reference_anchor_body_id = 0
        cmd._root_id = bodies.index("pelvis")
        cmd._anchor_is_root = cmd._first_body_is_root = True
        cmd.cfg = NS(body_names=[bodies[i] for i in tracked], no_body_cache=True, clip_timeout=True,
                     targets_next_frame=targets_next_frame, failure_sampling_ema_alpha=0.1,
                     start_from_zero=True, reset_pose_noise={}, reset_velocity_noise={},
                     reset_joint_position_noise=(0., 0.))
        cmd._env = NS(device="cpu", num_envs=2, common_step_counter=1, cfg=NS(),
                      scene=NS(env_origins=torch.tensor([[0., 0., 0.], [2., 3., 0.]])))
        state = ref.body_state(cmd.frame_ids)
        limits = torch.tensor([-10., 10.]).expand(2, len(joints), 2)
        cmd.robot = NS(body_names=bodies, data=NS(body_pos_w=NS(torch=state[0]), body_quat_w=NS(torch=state[1]),
                              body_link_lin_vel_w=NS(torch=state[2]), body_link_ang_vel_w=NS(torch=state[3]),
                              joint_pos=NS(torch=ref.joint_position[cmd.frame_ids]),
                              joint_vel=NS(torch=ref.joint_velocity[cmd.frame_ids]),
                              default_joint_pos_limits=NS(torch=limits), soft_joint_pos_limits=NS(torch=limits)))
        cmd.writes = {}
        for method in ("write_joint_state_to_sim_index", "write_root_link_pose_to_sim_index",
                       "write_root_link_velocity_to_sim_index"):
            setattr(cmd.robot, method, lambda method=method, **kw: cmd.writes.update(
                {method: {key: value.clone() for key, value in kw.items()}}))
        cmd.failure_score_by_bin = torch.zeros(1)
        cmd._episode_failures_by_bin = torch.zeros(1)
        cmd.metrics = {}
        fk = ref.fk

        def counted_fk(*args):
            calls[index] += 1
            rows[index].append(len(args[0]))
            return fk(*args)

        ref.fk = counted_fk
        if index == 0:
            # Before this change every accessor computed FK independently, and the root
            # (anchor and reset pose) came out of the full body chain.
            monkeypatch.setattr(ref, "set_current_frames", lambda frames: None)
            cmd._anchor_is_root = cmd._first_body_is_root = False
        return cmd

    baseline, shared = command(0), command(1)

    def compare():
        fields = ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w",
                  "anchor_pos_w", "anchor_quat_w", "anchor_lin_vel_w", "anchor_ang_vel_w")
        for field in fields:
            torch.testing.assert_close(getattr(shared, field), getattr(baseline, field), rtol=0, atol=0)
        for key in baseline.metrics:
            torch.testing.assert_close(shared.metrics[key], baseline.metrics[key], rtol=0, atol=0)
        for method, values in baseline.writes.items():
            for key, value in values.items():
                torch.testing.assert_close(shared.writes[method][key], value, rtol=0, atol=0)

    for cmd in (baseline, shared):
        cmd._update_command()
        cmd._update_metrics()
    assert calls == [14, 1]
    compare()

    # A subset reset (also used for eprobe/playback selection) must invalidate FK
    # even though the mutable frame tensor and simulation step are unchanged.
    before = len(rows[1])
    for cmd in (baseline, shared):
        cmd.playback_frames = torch.tensor([0, int(cmd.motion_ends[0])])
        cmd._resample_command(torch.tensor([1]))
        cmd._update_metrics()
    compare()
    # Only the reset environment's rows are recomputed; the root reset pose needs no FK.
    assert rows[1][before:] == [1] * (1 + targets_next_frame)

    # Other reference queries must neither use nor replace the command's cache.
    before = calls[1]
    for frames in (shared.termination_frame_ids.clone(), shared.frame_ids[:1].clone()):
        for got, expected in zip(shared.reference.body_state(frames), baseline.reference.body_state(frames)):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert calls[1] == before + 2
    shared._update_metrics()
    assert calls[1] == before + 2

    # Progress to each clip's last frame, then cross the boundary and reset.
    for cmd in (baseline, shared):
        cmd.playback_frames = cmd.motion_ends - 2
        cmd._resample_command(torch.arange(2))
        cmd.playback_frames = None
    for _ in range(3):
        for cmd in (baseline, shared):
            cmd._env.common_step_counter += 1
            cmd._update_command()
            cmd._update_metrics()
        compare()
    assert all(value.shape[0] == 2 for value in shared.reference._current_body_state)


@pytest.mark.parametrize("no_body_cache", [False, True], ids=["cache", "fk"])
def test_root_reads_equal_body_arrays_and_fk(no_body_cache):
    from cyclo_lab.manager_based.mimic.beyondmimic.mdp.commands import ReferenceTrajectoryCommand

    path = REPO_ROOT / "source/cyclo_lab/data/motions/K1_rev2/dance1/dance1.npz"
    urdf = REPO_ROOT / "third_party/ai_sapiens/ai_sapiens_description/urdf/k1_rev2/k1.urdf"
    with np.load(path) as data:
        joints, bodies = data["joint_names"].tolist(), data["body_names"].tolist()
    tracked = [bodies.index(name) for name in ("pelvis", "left_ankle_roll_link", "torso_link")]
    if no_body_cache:
        reference = KinematicReference.from_files([path], tracked, urdf=urdf, joint_names=joints, body_names=bodies, device="cpu")
    else:
        reference = ReferenceTrajectory(path, tracked, joint_names=joints, body_names=bodies)
    cmd = object.__new__(MotionLibraryCommand)
    cmd.reference, cmd.robot = reference, NS(body_names=bodies)
    cmd.robot_anchor_body_id, cmd.reference_anchor_body_id = bodies.index("pelvis"), 0
    cmd._root_id = bodies.index("pelvis")
    cmd._anchor_is_root = cmd._first_body_is_root = True
    cmd.cfg = NS(body_names=[bodies[i] for i in tracked])
    cmd._env = NS(scene=NS(env_origins=torch.tensor([[0., 0., 0.], [2., 3., 0.], [0., -1., 0.]])))
    frames = torch.tensor([0, 17, reference.num_frames - 1])
    # Root arrays against the tracked bodies (cache: body arrays; no cache: FK), bit for bit.
    torch.testing.assert_close(cmd.anchor_pos_w_at(frames), ReferenceTrajectoryCommand.anchor_pos_w_at(cmd, frames),
                               rtol=0, atol=0)
    torch.testing.assert_close(cmd.anchor_quat_w_at(frames), ReferenceTrajectoryCommand.anchor_quat_w_at(cmd, frames),
                               rtol=0, atol=0)
    tracked_state = (reference.body_position_at(frames), reference.body_orientation_at(frames),
                     reference.body_linear_velocity_at(frames), reference.body_angular_velocity_at(frames))
    for root_value, body_value in zip(reference.root_state(cmd._root_id), tracked_state, strict=True):
        torch.testing.assert_close(root_value[frames], body_value[:, 0], rtol=0, atol=0)


def test_newton_capacity_keeps_other_physics_settings_and_physx_rejects_it(monkeypatch):
    from isaaclab_tasks.utils import resolve_task_config
    from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
    from cyclo_lab.utils.mjwarp_memory_manager import LimitedCCDManager

    task = "Cyclo-BlinkMimic-K1-Rev2-001"
    env, _ = resolve_task_config(task, "learner_cfg_entry_point", overrides=["physics=newton_mjwarp"])
    original = vars(env.sim.physics.solver_cfg).copy()
    assert "nccdmax" not in original
    set_ccd_capacity(env.sim.physics, 32)
    solver_cfg = env.sim.physics.solver_cfg
    assert solver_cfg.njmax == original["njmax"] and solver_cfg.nconmax == original["nconmax"]
    data = NS(nworld=4, naconmax=512, naccdmax=512)
    monkeypatch.setattr(NewtonMJWarpManager, "_create_solver", classmethod(lambda cls, model, cfg: NS(mjw_data=data)))
    result = LimitedCCDManager._create_solver(None, solver_cfg)
    assert result.mjw_data.naccdmax == 128 and result.mjw_data.naconmax == 512
    solver_cfg.nccdmax = 129
    with pytest.raises(ValueError, match="contact capacity"):
        LimitedCCDManager._create_solver(None, solver_cfg)
    with pytest.raises(ValueError, match="positive"):
        set_ccd_capacity(env.sim.physics, -1)
    env, _ = resolve_task_config(task, "learner_cfg_entry_point", overrides=["physics=isaacsim_physx"])
    with pytest.raises(ValueError, match="requires Newton"):
        set_ccd_capacity(env.sim.physics, 32)


def test_cli_current_options_reach_environment_and_learner():
    from isaaclab_tasks.utils import resolve_task_config
    from test_runner_contract import UnitEnv
    from cyclo_lab.manager_based.mimic.blinkmimic.training.runner import IsaacBlinkMimicRunner

    args, overrides = parse_cli("play", ["--nccdmax", "32", "agent.no_body_cache=true",
                                         "agent.critic_value_cap=true"], family="blinkmimic")
    env, cfg = resolve_task_config("Cyclo-BlinkMimic-K1-Rev2-001", "learner_cfg_entry_point", overrides=overrides)
    cfg = resolve_learner(cfg, args, None, experiment, overrides=overrides, training=False)
    experiment.configure_environment(env, "play", args, cfg)
    assert env.commands.reference_trajectory.no_body_cache is True and args.nccdmax == 32
    cfg.enc_hidden = cfg.dec_hidden = cfg.wm_hidden = (16, 8)
    cfg.wm_batch = cfg.pi_batch = 2
    runner = IsaacBlinkMimicRunner(UnitEnv(), cfg)
    assert runner.policy_learner.value_cap == pytest.approx(11.0)


def test_cache_clear_only_precedes_initial_collection_warmup(monkeypatch):
    from cyclo_lab.manager_based.mimic.blinkmimic.training.runner import BlinkCfg, IsaacBlinkMimicRunner

    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("clear"))
    runner = NS(device="cuda:0", buffer=NS(size=0), cfg=BlinkCfg(warmup_steps=2, wm_window=2, hist=2),
                metrics=NS(scalars=lambda **kw: {}), mean_step_reward=torch.tensor(0.), update=lambda: {})

    def step(training):
        calls.append("step")
        runner.buffer.size += 1

    runner.step = step
    IsaacBlinkMimicRunner.train_iteration(runner, 1)
    IsaacBlinkMimicRunner.train_iteration(runner, 1)
    assert calls == ["sync", "clear", "step", "step", "step", "step"]


def test_ccd_configuration_does_not_import_physics_runtime_before_kit():
    import subprocess
    import sys

    code = f"""import sys
sys.path.insert(0, {str(REPO_ROOT / 'source/cyclo_lab')!r})
from cyclo_lab.utils.mjwarp_memory import LimitedCCDSolverCfg
assert isinstance(LimitedCCDSolverCfg().class_type, str)
assert 'isaaclab_newton.physics.mjwarp_manager' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
def test_cuda_graph_fk_equals_eager_and_keeps_other_batches_eager():
    root = REPO_ROOT / "source/cyclo_lab/data/motions/K1_rev2"
    paths = [root / f"dance{i}/dance{i}.npz" for i in (1, 2)]
    urdf = REPO_ROOT / "third_party/ai_sapiens/ai_sapiens_description/urdf/k1_rev2/k1.urdf"
    with np.load(paths[0]) as data:
        joints, bodies = data["joint_names"].tolist(), data["body_names"].tolist()
    tracked = [bodies.index(name) for name in ("pelvis", "left_ankle_roll_link")]
    options = dict(urdf=urdf, joint_names=joints, body_names=bodies, device="cuda")
    eager = KinematicReference.from_files(paths, tracked, **options)
    graphed = KinematicReference.from_files(paths, tracked, **options)
    graphed.use_cuda_graph(512)
    for _ in range(3):  # Capture, then replays with new frames.
        current = torch.randint(0, eager.num_frames, (512,), device="cuda")
        graphed.set_current_frames(current)
        for got, expected in zip(graphed.body_state(current), eager.body_state(current), strict=True):
            assert torch.equal(got, expected)
    assert graphed._graph is not None
    # After a subset reset the full batch is replayed again; values equal eager FK.
    env_ids = torch.tensor([3, 100, 511], device="cuda")
    current[env_ids] = torch.tensor([0, 1, eager.num_frames - 1], device="cuda")
    graphed.refresh_current_frames(current, env_ids)
    for got, expected in zip(graphed.body_state(current), eager.body_state(current), strict=True):
        assert torch.equal(got, expected)
    other = torch.arange(7, device="cuda")
    for got, expected in zip(graphed.body_state(other), eager.body_state(other), strict=True):
        assert torch.equal(got, expected)
