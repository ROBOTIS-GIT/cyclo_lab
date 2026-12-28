# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/env.py.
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

"""Motion-tracking simulator, independent of the physics backend.

The environment is a thin batched wrapper: it applies the joint setpoint, steps the physics, labels
the transition with the analytic reward/termination of :mod:`.mdp`, and resets episodes to reference-motion
states. The robot collides with itself and with the ground. A backend subclass provides the five hooks marked
below. Training uses the subclass built by :func:`.training_reset.training_sim_class`, which replaces
:meth:`TrackingSim.step`; the step here is the evaluator's.
"""

from __future__ import annotations

import torch

from .mdp import MDP, flatten_state
from .motion import MotionLib
from .robot import JOINT_NAMES, NUM_J, action_scale, default_joint_pos_list
from .rotations import so3_exp
from .training_reset import frames_for_bins

FRICTION_RANGE = (0.3, 1.2)
COM_RANGE = (0.025, 0.05, 0.05)  # half-widths of the torso centre-of-mass offset [m]
JOINT_OFFSET = 0.01


def _uniform(n, half, device):
    return torch.stack([torch.empty(n, device=device).uniform_(-h, h) for h in half], -1)


def reset_noise(p, R, v, w, q):
    """Noise of a training reset on the reference state (root position, rotation, velocities, joint angles)."""
    n, dev = len(p), p.device
    p = p + _uniform(n, (0.05, 0.05, 0.01), dev)
    R = so3_exp(_uniform(n, (0.1, 0.1, 0.2), dev)) @ R
    v = v + _uniform(n, (0.5, 0.5, 0.2), dev)
    w = w + _uniform(n, (0.52, 0.52, 0.78), dev)
    return p, R, v, w, q + torch.empty_like(q).uniform_(-0.1, 0.1)


class TrackingSim:
    start_separator = None  # feasible start states (start_state.LegSeparator)

    # ------------------------------------------------------------------ backend hooks
    def _build(self, num_envs: int) -> None:
        """Create the scene with ``num_envs`` robots; joints in JOINT_NAMES order."""
        raise NotImplementedError

    def state(self):
        """(p, R, v, w, q, qd) of every robot: pelvis link pose and world velocities, joints. Fresh tensors."""
        raise NotImplementedError

    def _write_state(self, mask, p, R, v, w, q, qd) -> None:
        """Write the rows of ``mask`` (all arguments have one row per environment), clearing solver warm starts."""
        raise NotImplementedError

    def _advance(self, target) -> None:
        """Hold the joint position targets for one control step."""
        raise NotImplementedError

    def apply_physics(self) -> None:
        """Set contact friction ``xi[:, 0]`` and torso centre-of-mass offsets ``xi[:, 1 + NUM_J:]`` in the simulator."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    def __init__(self, num_envs: int, motion: MotionLib, mdp: MDP, device: str, eval_mode: bool = False,
                 max_episode_steps: int = 500):
        self.device = dev = device
        self.N = num_envs
        self.motion, self.mdp = motion, mdp
        self.eval_mode = eval_mode
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self._build(num_envs)
        self.default_q = torch.tensor(default_joint_pos_list(), device=dev)
        self.alpha = torch.tensor([action_scale(n) for n in JOINT_NAMES], device=dev)

        # ---- sim context xi = [friction, joint offsets, torso com offset(3)] ----
        self.xi = torch.zeros(self.N, NUM_J + 4, device=dev)
        if eval_mode:
            self.xi[:, 0] = 1.0
        else:
            self.xi[:, 0].uniform_(*FRICTION_RANGE)
            self.xi[:, 1 + NUM_J:] = _uniform(self.N, COM_RANGE, dev)
        self.apply_physics()

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, NUM_J, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    def write_state(self, env_ids, *state):
        """:meth:`_write_state` of the environments ``env_ids`` (one row per id)."""
        mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        mask[env_ids] = True
        self._write_state(mask, *(x.new_zeros((self.N, *x.shape[1:])).index_copy(0, env_ids, x) for x in state))

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        return frames_for_bins(self.motion, torch.randint(self.motion.num_bins, (n,), device=self.device), self.device)

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        if frames is None:
            frames, _ = self.sample_frames(len(env_ids))
        p, R, v, w, q, qd = self.motion.ref_state(frames)
        if not self.eval_mode:
            p, R, v, w, q = reset_noise(p, R, v, w, q)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        if self.start_separator is not None:
            q, _ = self.start_separator(q)
        self.write_state(env_ids, p, R, v, w, q, qd)
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0
        if not self.eval_mode:
            self.xi[env_ids, 1:1 + NUM_J] = torch.empty(len(env_ids), NUM_J, device=self.device).uniform_(
                -JOINT_OFFSET, JOINT_OFFSET)

    # ------------------------------------------------------------------ step
    def step(self, a: torch.Tensor) -> dict:
        """One control step of every environment (evaluation: episodes are not reset here)."""
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        self._advance(self.default_q + xi[:, 1:1 + NUM_J] + self.alpha * a)
        S1 = self.state()
        f1 = f + 1
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        term = self.mdp.termination(S1, f1)
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
        }  # fmt: skip
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        self.failed_eval |= term & ~self.done_eval
        self.done_eval |= done
        return out
