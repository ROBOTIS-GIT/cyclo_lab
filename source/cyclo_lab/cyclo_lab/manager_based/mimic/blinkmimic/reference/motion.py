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
# Author: Kiwoong Park

"""Use the same name-reordered, link-origin reference as the Isaac environment."""

import torch

from ..core.motion import MotionLib
from ..core.rotations import quat_to_mat


# Per-frame tensors derived from the reference. An eprobe worker receives them
# from the training process instead of allocating its own copies.
SHARED_FIELDS = ("root_R", "root_v_local", "root_w_local", "clip_id")


class IsaacMotionLib(MotionLib):
    def __init__(self, bridge, *, cache_bodies=True, shared=None):
        if shared is not None and cache_bodies:
            raise ValueError("Shared motion tensors are used without a body cache")
        reference = bridge.motion
        self.reference = reference
        self.root_p = reference.root_pos_w
        self.q, self.qd = reference.joint_pos, reference.joint_vel
        self.root_v, self.root_w = reference.root_lin_vel_w, reference.root_ang_vel_w
        self.device, self.num_frames, self.fk_chunk = self.q.device, len(self.q), 8192
        if shared is not None:
            for name in SHARED_FIELDS:
                setattr(self, name, shared[name])
        else:
            self.root_R = quat_to_mat(reference.root_quat_w)
            inverse = self.root_R.transpose(-1, -2)
            self.root_v_local = (inverse @ self.root_v[..., None]).squeeze(-1)
            self.root_w_local = (inverse @ self.root_w[..., None]).squeeze(-1)
            frames = torch.arange(len(self.q), device=self.q.device)
            self.clip_id = torch.bucketize(frames, reference.motion_ends, right=True)
        self.clip_end = reference.motion_ends - 1
        self.clip_start = torch.cat((reference.motion_ends.new_zeros(1), reference.motion_ends[:-1]))
        self.clip_len = reference.motion_ends - self.clip_start
        self.names = [str(i) for i in range(len(self.clip_end))]
        self.body_cached = cache_bodies
        if cache_bodies:
            frames = torch.arange(len(self.q), device=self.q.device)
            p, q, v, w = reference.body_state(frames)
            self.body_p, self.body_R, self.body_v, self.body_w = p, quat_to_mat(q), v, w

    def shared_tensors(self):
        return {name: getattr(self, name) for name in SHARED_FIELDS}

    def body_state(self, frames):
        if self.body_cached:
            return super().body_state(frames)
        p, q, v, w = self.reference.body_state(frames)
        return p, quat_to_mat(q), v, w
