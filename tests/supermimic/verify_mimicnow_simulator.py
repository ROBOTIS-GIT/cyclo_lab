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

"""Check MimicNow's simulator backend on a GPU: state writes, dynamics parameters and a reference-tracking step.

python tests/supermimic/verify_mimicnow_simulator.py [--revision 3]
"""

import argparse

import torch


def check(env, library, mjcf):
    import warp as wp

    from cyclo_lab.manager_based.mimic.mimicnow.core.kinematics import Kinematics
    from cyclo_lab.manager_based.mimic.mimicnow.core.mdp import MDP
    from cyclo_lab.manager_based.mimic.mimicnow.core.motion import MotionLib
    from cyclo_lab.manager_based.mimic.mimicnow.core.robot import COM_BODY, NUM_J, default_joint_pos_list
    from cyclo_lab.manager_based.mimic.mimicnow.simulator import simulator_class

    device = env.unwrapped.device
    kin = Kinematics(device, mjcf)
    motion = MotionLib(library, kin, device, reserve_gib=0.5)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=device))
    sim = simulator_class(env)(env.unwrapped.num_envs, motion, mdp, device, eval_mode=True)

    before, target = sim.state(), motion.ref_state(torch.tensor([200], device=device))
    sim.write_state(torch.tensor([1], device=device), *target)
    for old, new, value in zip(before, sim.state(), target, strict=True):
        torch.testing.assert_close(new[1], value[0], atol=2e-5, rtol=0)
        torch.testing.assert_close(new[[0, 2]], old[[0, 2]])
    sim.f[1] = 200
    position = kin.forward(*sim.state(), all_bodies=True)[0]
    ids = [sim.robot.body_names.index(name) for name in kin.body_names]
    actual = sim.robot.data.body_link_pos_w.torch[:, ids] - sim.scene.env_origins[:, None]
    torch.testing.assert_close(actual, position, atol=1e-4, rtol=0)

    com = sim.robot.data.body_com_pos_b.torch[:, sim.robot.body_names.index(COM_BODY)].clone()
    sim.xi[:, 0] = torch.tensor([0.4, 0.8, 1.2], device=device)
    sim.xi[2, 1 + NUM_J:] = 0.03
    sim.apply_physics()
    moved = sim.robot.data.body_com_pos_b.torch[:, sim.robot.body_names.index(COM_BODY)] - com
    torch.testing.assert_close(moved, sim.xi[:, 1 + NUM_J:], atol=1e-6, rtol=0)
    model = env.unwrapped.sim.physics_manager.get_model()
    friction = wp.to_torch(sim.robot._root_view.get_attribute("shape_material_mu", model)[:, 0])
    torch.testing.assert_close(friction, sim.xi[:, :1].expand_as(friction))

    # Holding the reference joint angles keeps the robot near the reference for 0.2 s.
    for _ in range(10):
        out = sim.step((motion.q[sim.f] - sim.default_q) / sim.alpha)
        assert torch.isfinite(out["s1"]).all() and not out["term"].any()
    print(f"PASS state writes, kinematics, friction, center of mass; reward after 0.2 s {out['r'].tolist()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", type=int, choices=(1, 2, 3), default=3)
    revision = parser.parse_args().revision

    import gymnasium as gym
    import cyclo_lab  # noqa: F401
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config
    from cyclo_lab.manager_based.mimic.mimicnow.prepare import mjcf_path, prepare_library

    task = f"Cyclo-MimicNow-K1-Rev{revision}-001"
    cfg, _ = resolve_task_config(task, "learner_cfg_entry_point", overrides=[])
    cfg.scene.num_envs = 3
    cfg.events.physics_material = cfg.events.joint_home_offset_noise = None
    urdf, command = cfg.scene.robot.spawn.asset_path, cfg.commands.reference_trajectory
    library = prepare_library([command.trajectory_file, *command.additional_motions], urdf)
    with launch_simulation(cfg, {"headless": True}):
        env = gym.make(task, cfg=cfg)
        try:
            check(env, library, mjcf_path(urdf))
        finally:
            env.close()


if __name__ == "__main__":
    main()
