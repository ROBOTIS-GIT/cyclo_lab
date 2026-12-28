# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/motion.py.
# See LICENSE.mimicnow for the upstream Apache-2.0 license.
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

"""Reference motion library written by the ``prepare`` module next to this package.

``states.npy`` holds every 50 Hz reference frame of every clip as 18 + 2 x NUM_J float32 values (pelvis position 3,
rotation matrix 9, world linear and angular velocity 3 + 3, joint positions, joint velocities);
``library.json`` lists the clips in store order. All frames are resident on the device; frames are
addressed by global index, and reference body poses are computed by forward kinematics on request.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .robot import NUM_J
from .rotations import mat_to_6d, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
STATE_WIDTH = 18 + 2 * NUM_J


def goal_dim(K):
    return K * (15 + 2 * NUM_J)


class MotionLib:
    def __init__(self, directory, kin, device, reserve_gib=14.):
        directory = Path(directory)
        meta = json.loads((directory / "library.json").read_text())
        clips = meta["motions"]
        self.device, self.kin = device, kin
        host = np.load(directory / "states.npy", mmap_mode="r")
        if host.dtype != np.float32 or host.shape != (meta["num_frames"], STATE_WIDTH):
            raise ValueError("Prepared motion state layout mismatch")
        self.num_frames = len(host)
        if torch.device(device).type == "cuda":
            estimated_bytes = self.num_frames * (STATE_WIDTH * 4 + 12)  # int32 clip IDs, int64 reset bins
            free, _ = torch.cuda.mem_get_info(device)
            if free < estimated_bytes + reserve_gib * 1024**3:
                raise RuntimeError(f"Full reference needs {estimated_bytes / 1024**3:.2f} GiB plus {reserve_gib:g} GiB "
                                   f"reserve; only {free / 1024**3:.2f} GiB free")
        self.states = torch.empty(host.shape, dtype=torch.float32, device=device)
        for start in range(0, self.num_frames, 262144):
            self.states[start:start + 262144].copy_(torch.from_numpy(np.array(host[start:start + 262144])))
        self.root_p = self.states[:, :3]
        self.root_R = self.states[:, 3:12].reshape(-1, 3, 3)
        self.root_v, self.root_w = self.states[:, 12:15], self.states[:, 15:18]
        self.q, self.qd = self.states[:, 18:18 + NUM_J], self.states[:, 18 + NUM_J:]
        self.names = [c["name"] for c in clips]
        lengths = [c["resampled_frames"] for c in clips]
        starts = np.cumsum([0] + lengths[:-1]).tolist()
        self.clip_len = torch.tensor(lengths, device=device, dtype=torch.int64)
        self.clip_start = torch.tensor(starts, device=device, dtype=torch.int64)
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.clip_id = torch.from_numpy(np.repeat(np.arange(len(clips), dtype=np.int32), lengths)).to(device)
        # 1 s reset bins; a clip's last frame belongs to its last bin.
        bins, bin_starts = [], []
        frame_bins = np.empty(self.num_frames, dtype=np.int64)
        for clip, (start, length) in enumerate(zip(starts, lengths)):
            for local in range(0, length - 1, BIN_FRAMES):
                frame_bins[start + local:start + min(local + BIN_FRAMES, length)] = len(bins)
                bins.append(clip)
                bin_starts.append(start + local)
            frame_bins[start + length - 1] = len(bins) - 1
        self.frame_bin = torch.from_numpy(frame_bins).to(device)
        self.bin_clip = torch.tensor(bins, device=device, dtype=torch.int64)
        self.bin_start = torch.tensor(bin_starts, device=device, dtype=torch.int64)
        self.num_bins = len(bins)

    @classmethod
    def from_dir(cls, path, kin, device):
        return cls(path, kin, device)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]

    def reference_bodies(self, frames):
        """Tracked-body positions, rotations, linear and angular velocities of the reference at ``frames``."""
        return self.kin.forward(*self.ref_state(frames))

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f, K):
        """Goal features from the reference only: K future frames relative to the current frame's heading,
        (position, 6D rotation, body-frame linear and angular velocity, q, 0.1 qd) per frame."""
        fut = self.future_frames(f, K)
        Ht = yaw_mat(self.root_R[f]).transpose(-1, -2).unsqueeze(1)
        dp = (Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)).squeeze(-1)
        ref_R = self.root_R[fut]
        rot = mat_to_6d(Ht @ ref_R)
        local_v = (ref_R.transpose(-1, -2) @ self.root_v[fut].unsqueeze(-1)).squeeze(-1)
        local_w = (ref_R.transpose(-1, -2) @ self.root_w[fut].unsqueeze(-1)).squeeze(-1)
        return torch.cat((dp, rot, local_v, local_w, self.q[fut], self.qd[fut] * .1), -1).reshape(f.shape[0], -1)
