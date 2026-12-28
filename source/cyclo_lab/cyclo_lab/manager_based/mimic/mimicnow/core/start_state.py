# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/start_state.py.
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

"""Feasible start states on a robot with self-collisions (P_init).

A reset writes a reference frame into the simulator. Where that frame has the two legs touching or inside each other
the robot cannot be in it, and the simulator's first step would throw the legs apart. ``LegSeparator`` moves the leg
joints of such a start state by the smallest joint change that restores the gap (a few Gauss-Newton steps on the
fitted leg-gap network). The reference, the reward, the termination and the physics are unchanged, and training and
evaluation resets use the same rule (``TrackingSim.start_separator``)."""
import torch

from .robot import JOINT_NAMES
from .self_collision import LegGapNet, load_gap_net


class LegSeparator:
    def __init__(self, directory, kin, device, gap=0.01, steps=12):
        ck = load_gap_net(directory, "leg_gap_net.pt")
        self.net = LegGapNet().to(device)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False)
        self.leg = torch.tensor([i for i, n in enumerate(JOINT_NAMES) if any(k in n for k in ("hip", "knee", "ankle"))], device=device)
        self.lo, self.hi = kin.q_lo[self.leg], kin.q_hi[self.leg]
        self.gap, self.steps = float(gap), steps

    @torch.no_grad()
    def __call__(self, q):
        """q (n, NUM_J) -> q with the legs at least `gap` apart, and the mask of rows that were moved."""
        x = q[:, self.leg].float().clone()
        g0, _ = self.net.value_and_grad(x)
        moved = g0 < self.gap
        if not bool(moved.any()):
            return q, moved
        y = x[moved]
        for _ in range(self.steps):
            g, dg = self.net.value_and_grad(y)
            need = (self.gap + 0.002 - g).clamp_min(0.)
            y = torch.minimum(torch.maximum(y + (need / dg.pow(2).sum(-1).clamp_min(1e-6)).unsqueeze(-1) * dg, self.lo), self.hi)
        out = q.clone()
        idx = moved.nonzero().flatten()
        out[idx[:, None], self.leg[None, :]] = y.to(out.dtype)
        return out, moved
