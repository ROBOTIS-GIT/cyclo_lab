# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/body_positions.py.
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

"""Position-only forward kinematics of the tracked bodies for training losses.

The same kinematics as ``Kinematics.forward`` without the velocities, batched
over the bodies of each tree depth and written as broadcast products so the compiler fuses them into a few kernels.
"""
import torch


class BodyPositions:
    def __init__(self, kin):
        depth = [0] * kin.num_bodies
        for i in range(kin.num_bodies):
            depth[i] = 0 if kin.parent[i] < 0 else depth[kin.parent[i]] + 1
        dev, self.levels, where = kin.axes.device, [], {}
        for d in range(1, max(depth) + 1):
            ids = [i for i in range(kin.num_bodies) if depth[i] == d]
            par = torch.tensor([where[kin.parent[i]] for i in ids], device=dev) if d > 1 else None
            for k, i in enumerate(ids):
                where[i] = k
            x, y, z = kin.axes[ids].unbind(-1)
            zero = torch.zeros_like(x)
            K = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
            self.levels.append((par, torch.tensor([kin.joint_idx[i] for i in ids], device=dev), kin.off_p[ids],
                                kin.off_R[ids], K, K @ K))
        order = [i for d in range(1, max(depth) + 1) for i in range(kin.num_bodies) if depth[i] == d]
        # tracked bodies as indices into [root] + bodies in level order
        self.select = torch.tensor([0 if kin.parent[i] < 0 else 1 + order.index(i) for i in kin.tracked_idx], device=dev)

    def __call__(self, p, R, q):
        """Tracked-body world positions (B, tracked, 3) from root position (B, 3), rotation (B, 3, 3), joints (B, NUM_J)."""
        mul = lambda a, b: (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)  # noqa: E731  (..., 3, 3) x (..., 3, 3)
        eye = torch.eye(3, device=q.device, dtype=q.dtype)
        Pp, Rp = p.unsqueeze(1), R.unsqueeze(1)  # (B, 1, ...): the root
        out = [Pp]
        for par, jid, off_p, off_R, K, K2 in self.levels:
            if par is not None:
                Pp, Rp = Pp[:, par], Rp[:, par]
            pos = Pp + (Rp * off_p.unsqueeze(-2)).sum(-1)
            ang = q[:, jid]
            Rq = eye + torch.sin(ang)[..., None, None] * K + (1 - torch.cos(ang))[..., None, None] * K2
            Pp, Rp = pos, mul(mul(Rp, off_R), Rq)
            out.append(pos)
        return torch.cat(out, 1)[:, self.select]
