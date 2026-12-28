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

"""Play a MimicNow policy in its Isaac Lab environment, with the shared viewer."""

import torch

from cyclo_lab.manager_based.mimic._shared.motion_bridge import IsaacMotionBridge
from cyclo_lab.manager_based.mimic._shared.play_viewer import TrackingPlayViewer

from . import export
from .core import networks
from .core.evaluate import load_policy
from .core.kinematics import Kinematics
from .core.mdp import MDP
from .core.motion import MotionLib
from .core.robot import JOINT_NAMES, NUM_J, default_joint_pos_list
from .core.rotations import quat_to_mat


class Deployment:
    """What the shared sim2real and ONNX exporters read from a runner."""

    family = "mimicnow"
    active_encoders = ("motion",)
    actor_export = export

    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        self.bridge = IsaacMotionBridge(env)
        if list(self.bridge.robot.joint_names) != JOINT_NAMES:
            raise ValueError(f"Unexpected K1 joint order: {self.bridge.robot.joint_names}")


class Playback(Deployment):
    def __init__(self, env, checkpoint, motion_dir, mjcf_path):
        super().__init__(env, checkpoint["args"])
        networks.AMP_DTYPE = None
        device, num_envs = self.bridge.device, self.bridge.env.num_envs
        self.policy = load_policy(checkpoint).to(device)
        kin = Kinematics(device, mjcf_path)
        self.motion = MotionLib(motion_dir, kin, device, reserve_gib=1.)
        self.mdp = MDP(kin, self.motion, torch.tensor(default_joint_pos_list(), device=device))
        self.context = torch.zeros(num_envs, NUM_J + 4, device=device)
        self.context[:, 0] = 1.0
        self.previous = torch.zeros(num_envs, NUM_J, device=device)
        self.reset_playback_history()

    def start_playback(self, encoder, velocity_command, motions):
        return TrackingPlayViewer.create(self, motions)

    def reset_playback_history(self):
        self.history = None
        self.previous.zero_()

    def state(self):
        p, quat, q, v, w, qd = self.bridge.generalized_state().split((3, 4, NUM_J, 3, 3, NUM_J), -1)
        return p, quat_to_mat(quat), v, w, q, qd

    @torch.no_grad()
    def play_step(self):
        frames = self.bridge.frame_ids()
        o = self.mdp.obs(self.state(), self.previous, self.context, frames)[:, None]
        repeated = o.expand(-1, self.policy.hist, -1)
        self.history = repeated if self.history is None else torch.where(
            self.fresh[:, None, None], repeated, torch.cat((self.history[:, 1:], o), 1))
        action = self.policy(self.history, self.motion.goal(frames, self.cfg["goal_frames"]))
        _, _, terminated, truncated, _ = self.env.step(action)
        self.fresh = terminated | truncated
        self.previous = torch.where(self.fresh[:, None], 0.0, action)
