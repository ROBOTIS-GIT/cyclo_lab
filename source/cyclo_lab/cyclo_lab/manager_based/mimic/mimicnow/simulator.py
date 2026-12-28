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

"""MimicNow tracking simulator on the scene of an Isaac Lab environment with Newton MJWarp physics."""

import torch

from cyclo_lab.manager_based.mimic._shared.tracking_physics import write_friction

from .core.env import TrackingSim
from .core.robot import COM_BODY, JOINT_NAMES, NUM_J
from .core.rotations import mat_to_quat, quat_to_mat


def require_newton(cfg):
    if not type(cfg.sim.physics).__module__.startswith("isaaclab_newton."):
        raise ValueError("MimicNow requires Newton MJWarp physics (physics=newton_mjwarp)")


class IsaacTrackingSim(TrackingSim):
    isaac_env = None  # set by simulator_class

    def _build(self, num_envs):
        env = self.isaac_env
        if num_envs != env.num_envs:
            raise ValueError(f"The environment has {env.num_envs} robots; {num_envs} requested")
        self.sim, self.scene, self.robot = env.sim, env.scene, env.scene["robot"]
        if list(self.robot.joint_names) != JOINT_NAMES:
            raise ValueError(f"Unexpected K1 joint order: {self.robot.joint_names}")
        self._com_body = self.robot.find_bodies(COM_BODY)[0]
        self._default_com = self.robot.data.body_com_pos_b.torch[:, self._com_body].clone()

    def apply_physics(self):
        # The terrain's friction is zero, and MuJoCo uses the larger value of a contact pair: the robot's.
        write_friction(self.isaac_env, self.robot, self.xi[:, :1].contiguous(), feet_only=False)
        self.robot.set_coms_index(coms=self._default_com + self.xi[:, None, 1 + NUM_J:], body_ids=self._com_body)

    def state(self):
        d = self.robot.data
        pose, vel = d.root_link_pose_w.torch, d.root_link_vel_w.torch
        return (pose[:, :3] - self.scene.env_origins, quat_to_mat(pose[:, [6, 3, 4, 5]]), vel[:, :3].clone(),
                vel[:, 3:6].clone(), d.joint_pos.torch.clone(), d.joint_vel.torch.clone())

    def _write_state(self, mask, p, R, v, w, q, qd):
        robot = self.robot
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)[:, [1, 2, 3, 0]]), -1)
        robot.write_root_link_pose_to_sim_mask(root_pose=pose, env_mask=mask)
        robot.write_root_link_velocity_to_sim_mask(root_velocity=torch.cat((v, w), -1), env_mask=mask)
        robot.write_joint_position_to_sim_mask(position=q, env_mask=mask)
        robot.write_joint_velocity_to_sim_mask(velocity=qd, env_mask=mask)
        robot.set_joint_position_target_mask(target=q, env_mask=mask)
        robot.reset(env_mask=mask)

    def _advance(self, target):
        # The solver holds the targets of the implicit actuators over the substeps.
        self.robot.set_joint_position_target_index(target=target)
        self.scene.write_data_to_sim()
        for _ in range(self.isaac_env.cfg.decimation):
            self.sim.step(render=False)
        self.scene.update(self.isaac_env.step_dt)


def simulator_class(env):
    return type("K1TrackingSim", (IsaacTrackingSim,), {"isaac_env": env.unwrapped})
