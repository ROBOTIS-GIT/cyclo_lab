# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/self_collision.py.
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

"""Self-clearance cost of imagined states, for the actor's objective on a robot with self-collisions simulated.

The world model does not predict contacts between the robot's own bodies, so an imagined rollout can pass two
bodies through each other and the imagined return carries no gradient away from it. Two costs tell the actor
directly, from small networks fitted to the exact capsule geometry of the robot (gaps as functions of the joint
angles; ``core.gap_nets`` writes leg_gap_net.pt and body_gap_net.pt next to the motion library):
  - LegClearance: the smallest gap between a left-leg and a right-leg collision body, against a fixed margin;
  - Admissibility: every other collidable body pair, relative to the gap the reference leaves at the same frame.
Training only: the critic's targets and the evaluation keep the plain tracking reward.
"""
import os

import torch

from .robot import NUM_J


def load_gap_net(directory, name):
    """Checkpoint of a fitted gap network of the robot's collision geometry (``core.gap_nets``)."""
    return torch.load(os.path.join(directory, name), map_location="cpu", weights_only=True)


class LegClearance:
    """Cost on the gap between the two legs.

    In sideways and diagonal gaits the reference brings the left and the right leg within a few centimetres of each
    other; with the policy's tracking error the legs touch and the robot trips. The cost is
        cost = weight * MAX_STEP_REWARD * min(relu((margin - gap) / margin), 3)
    with gap the smallest distance between a left-leg and a right-leg collision body, from the fitted leg-gap
    network (a function of the twelve leg joints)."""

    def __init__(self, directory, device, margin=0.03, weight=1.0):
        from .mdp import MAX_STEP_REWARD
        from .robot import JOINT_NAMES
        self.leg_joints = torch.tensor([i for i, n in enumerate(JOINT_NAMES) if any(k in n for k in ("hip", "knee", "ankle"))],
                                       device=device)
        ck = load_gap_net(directory, "leg_gap_net.pt")
        self.net = LegGapNet().to(device)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False)
        self.margin, self.scale = float(margin), float(weight) * MAX_STEP_REWARD

    def cost(self, S, f=None):
        # half precision for the matmuls: the gap is needed to a millimetre, not to 1e-7
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=S[4].is_cuda):
            gap = self.net(S[4][..., self.leg_joints].float()).float()
        return self.scale * ((self.margin - gap) / self.margin).clamp(0., 3.)


class LegGapNet(torch.nn.Module):
    """Leg joint angles (12) -> smallest gap between the two legs [m] (fitted to the exact geometry on [-0.08, 0.10] m)."""

    def __init__(self, width=384):
        super().__init__()
        self.register_buffer("lo", torch.zeros(12))
        self.register_buffer("span", torch.ones(12))
        self.net = torch.nn.Sequential(torch.nn.Linear(36, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, 1))

    def value_and_grad(self, q):
        """Gap [m] and its gradient with respect to the 12 leg joint angles, by an explicit backward pass through the
        three SiLU layers (plain tensor operations: usable inside compiled / captured graphs and differentiable again)."""
        x = (q - self.lo) / self.span * 2 - 1
        sq, cq = torch.sin(q), torch.cos(q)
        h, pre = torch.cat((x, sq, cq), -1), []
        lin = [m for m in self.net if isinstance(m, torch.nn.Linear)]
        for layer in lin[:-1]:
            z = torch.nn.functional.linear(h, layer.weight, layer.bias)
            pre.append(z)
            h = torch.nn.functional.silu(z)
        g = torch.nn.functional.linear(h, lin[-1].weight, lin[-1].bias).squeeze(-1) * 0.05
        d = lin[-1].weight.expand(*h.shape[:-1], -1)                       # d out / d h3
        for layer, z in zip(reversed(lin[:-1]), reversed(pre)):
            sg = torch.sigmoid(z)
            d = (d * (sg * (1 + z * (1 - sg)))) @ layer.weight            # through SiLU, then the linear layer
        dx, ds, dc = d.split(12, -1)
        return g, 0.05 * (dx * 2 / self.span + ds * cq - dc * sq)

    def forward(self, q):
        x = (q - self.lo) / self.span * 2 - 1
        return self.net(torch.cat((x, torch.sin(q), torch.cos(q)), -1)).squeeze(-1) * 0.05


class BodyGapNet(torch.nn.Module):
    """Joint angles (NUM_J) -> gap [m] of each collidable body pair (fitted to the exact geometry on [-0.08, 0.10] m)."""

    def __init__(self, n_pairs, width=512):
        super().__init__()
        self.register_buffer("lo", torch.zeros(NUM_J))
        self.register_buffer("span", torch.ones(NUM_J))
        self.net = torch.nn.Sequential(torch.nn.Linear(3 * NUM_J, width), torch.nn.SiLU(), torch.nn.Linear(width, width), torch.nn.SiLU(),
                                       torch.nn.Linear(width, width), torch.nn.SiLU(), torch.nn.Linear(width, n_pairs))

    def forward(self, q):
        x = (q - self.lo) / self.span * 2 - 1
        return self.net(torch.cat((x, torch.sin(q), torch.cos(q)), -1)) * 0.05


class Admissibility:
    """Cost on imagined states that the simulator cannot be in.

    For every collidable body pair that the library ever brings within 10 cm, with gap g and the reference's gap
    g_ref at the same frame:
        target = clamp(g_ref, floor, margin)      # no closer than the reference, never closer than floor
        cost   = weight * MAX_STEP_REWARD * min(sum_pairs relu((target - g) / margin), 3)
    Where the reference itself holds two bodies together (a hand on the hip) the target is the floor gap, where it
    keeps them apart the target is its own distance up to the margin. Gaps come from the fitted network, also for the
    reference frames, so its error cancels to first order. With ``skip_leg_pairs`` the left-leg / right-leg pairs are
    left to LegClearance; pairs that no pose can separate (marked structural in the network file) are dropped."""

    def __init__(self, directory, device, motion, margin=0.03, weight=1.0, skip_leg_pairs=False, floor=0.):
        from .mdp import MAX_STEP_REWARD
        self.floor = float(floor)
        ck = load_gap_net(directory, "body_gap_net.pt")
        leg = lambda n: any(k in n for k in ("hip", "knee", "ankle"))  # noqa: E731
        side = lambda n: "left" if "left" in n else "right" if "right" in n else ""  # noqa: E731
        keep = [not (skip_leg_pairs and leg(a) and leg(b) and side(a) != side(b)) for a, b in ck["pair_names"]]
        for i in ck.get("structural", []):
            keep[i] = False
        self.keep = torch.tensor([i for i, k in enumerate(keep) if k], device=device)
        self.net = BodyGapNet(ck["n_pairs"], ck["width"]).to(device)
        self.net.load_state_dict(ck["state"])
        self.net.requires_grad_(False)
        self.motion, self.margin, self.scale, self.pairs = motion, float(margin), float(weight) * MAX_STEP_REWARD, len(self.keep)

    def cost(self, S, f):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=S[4].is_cuda):
            g = self.net(S[4].float()).float().index_select(-1, self.keep)
            with torch.no_grad():
                target = self.net(self.motion.q[f].float()).float().index_select(-1, self.keep).clamp(self.floor, self.margin)
        return self.scale * ((target - g) / self.margin).clamp_min(0.).sum(-1).clamp(max=3.)


class SumCost:
    """Sum of several costs."""

    def __init__(self, *parts):
        self.parts = [p for p in parts if p is not None]

    def cost(self, S, f=None):
        return sum(p.cost(S, f) for p in self.parts)
