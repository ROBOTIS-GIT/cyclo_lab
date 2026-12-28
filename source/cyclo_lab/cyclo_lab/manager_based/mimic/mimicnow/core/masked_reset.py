# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/masked_reset.py.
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

"""Training resets without host synchronization, and carried states.

TrackingSim's indexed reset finds finished environments with ``done.nonzero()`` (one host synchronization per
vector step). The training simulator instead draws a candidate reset state for every environment each step and
writes it through the simulator's mask APIs where the episode ended: fixed shapes, the same reset distribution and
reset noise for every reset.

Carried states: a training episode that descends from its clip's first frame through the policy's own control
stores its simulator state each time it enters a new 1 s bin (one hashed slot per bin, the newest state wins). A
reset inside a clip then resumes from the state the policy itself reached in that bin instead of the reference
state, so a short training episode carries the drift accumulated since the clip's start, as the evaluator's
full-clip rollout does.

``force_timeout`` (N,) bool: truncation requests of the failure sampler (review and run-up episodes end a bin after
their target segment), shared with it; cleared where an episode ends.
"""
import torch

from .mdp import MAX_STEP_REWARD, NUM_J, STATE_DIM, flatten_state, unflatten_state
from .env import reset_noise

CARRY_SLOTS = 1 << 17  # hashed per-bin slots of carried simulator states


def masked_reset_class(base):
    class MaskedResetTrackingSim(base):
        def __init__(self, num_envs, motion, mdp, *args, **kwargs):
            super().__init__(num_envs, motion, mdp, *args, **kwargs)
            dev = self.device
            self._all_envs = torch.arange(self.N, device=dev)
            self.force_timeout = self.failure_sampler.force_timeout = torch.zeros(self.N, dtype=torch.bool, device=dev)
            # carried-state table: root position in float32, the rest (rotation, velocities, joints, action) in
            # float16; the last row is a spare that absorbs the writes of environments that store nothing
            K = CARRY_SLOTS
            self.carry_p = torch.zeros(K + 1, 3, device=dev)
            self.carry_bank = torch.zeros(K + 1, STATE_DIM - 3 + NUM_J, device=dev, dtype=torch.float16)
            self.carry_f = torch.full((K + 1,), -1, dtype=torch.long, device=dev)
            self.carry_win = torch.zeros(K + 1, dtype=torch.long, device=dev)
            self.carry_line = torch.zeros(self.N, dtype=torch.bool, device=dev)  # episode descends from a first frame

        def _reset_candidates(self, mask):
            """Reset frames for every environment; the failure sampler updates its targets only where ``mask`` resets."""
            frames, bins = self.sample_frames(self.N)
            frames, _ = self.failure_sampler.mix(frames, bins, self._all_envs, active=mask)
            return frames

        @torch.no_grad()
        def _carry_capture(self, S1, f, f1, a, term, clip_end):
            """Store the state of every carried episode that has just entered a new bin (one writer per slot)."""
            m, ids = self.motion, self._all_envs
            n_train = self.failure_sampler.training_envs
            b1 = m.frame_bin[f1.clamp_max(len(m.frame_bin) - 1)]
            cap = self.carry_line & (b1 != m.frame_bin[f]) & ~term & (f1 < clip_end) & (ids < n_train)
            K = CARRY_SLOTS
            slot = torch.where(cap, b1 % K, torch.full_like(b1, K))
            win = self.carry_win.fill_(-1).scatter_reduce_(0, slot, ids, reduce='amax', include_self=True)
            cap = cap & (win[slot] == ids)  # one writer per slot, so a stored row is one environment's state
            slot = torch.where(cap, slot, torch.full_like(slot, K))
            row = torch.cat((flatten_state(S1), a), -1)
            self.carry_p.index_copy_(0, slot, row[:, :3])
            self.carry_bank.index_copy_(0, slot, row[:, 3:].to(torch.float16))
            self.carry_f.index_copy_(0, slot, f1)
            self.carry_f[K] = -1

        @torch.no_grad()
        def _carry_pick(self, mask, frames, bins):
            """(use mask, stored rows, stored frames): resets inside a clip whose bin holds a carried state at or
            before the drawn frame resume from it."""
            m, ids = self.motion, self._all_envs
            n_train = self.failure_sampler.training_envs
            slot = bins % CARRY_SLOTS
            cf = self.carry_f[slot]
            inside = mask & (frames != m.clip_start[m.clip_id[frames]]) & (ids < n_train)
            use = inside & (cf >= 0) & (m.frame_bin[cf.clamp_min(0)] == bins) & (cf <= frames)
            return use, torch.cat((self.carry_p[slot], self.carry_bank[slot].float()), -1), cf

        @torch.no_grad()
        def reset_masked(self, mask):
            n, dev, m = self.N, self.device, self.motion
            frames = self._reset_candidates(mask)
            bins = m.frame_bin[frames]
            p, R, v, w, q, qd = m.ref_state(frames)
            p, R, v, w, q = reset_noise(p, R, v, w, q)
            # carried states
            at_start = frames == m.clip_start[m.clip_id[frames]]
            use, rows, cf = self._carry_pick(mask, frames, bins)
            cp, cR, cv, cw, cq, cqd = unflatten_state(rows[:, :STATE_DIM])
            u1, u2 = use[:, None], use[:, None, None]
            p, R, v, w = torch.where(u1, cp, p), torch.where(u2, cR, R), torch.where(u1, cv, v), torch.where(u1, cw, w)
            q, qd = torch.where(u1, cq, q), torch.where(u1, cqd, qd)
            frames = torch.where(use, cf, frames)
            self.carry_line = torch.where(mask, at_start | use, self.carry_line)
            q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
            if self.start_separator is not None:
                # only where the evaluator applies it: an episode that starts at its clip's first frame from the
                # reference; a reset inside a clip or from a carried state is left as it is
                first = at_start & ~use
                q_sep, _ = self.start_separator(q)
                q = torch.where(first[:, None], q_sep, q)
            self._write_state(mask, p, R, v, w, q, qd)
            column = mask[:, None]
            self.f = torch.where(mask, frames, self.f)
            self.ep_step = torch.where(mask, 0, self.ep_step)
            self.a_prev = torch.where(column, 0., self.a_prev)
            self.a_prev = torch.where(use[:, None], rows[:, STATE_DIM:], self.a_prev)  # a carried state keeps its action
            self.ep_ret = torch.where(mask, 0., self.ep_ret)
            offsets = torch.empty(n, NUM_J, device=dev).uniform_(-0.01, 0.01)
            self.xi[:, 1:1 + NUM_J] = torch.where(column, offsets, self.xi[:, 1:1 + NUM_J])

        def step(self, a):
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
            timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps) | self.force_timeout
            done = term | timeout
            self._carry_capture(S1, f, f1, a, term, clip_end)
            out = {
                "s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r,
                "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms,
            }  # fmt: skip
            self.ep_ret += r
            self.f = f1
            self.ep_step = ep_step + 1
            self.a_prev = a.clone()
            # logging reductions over finished episodes (0-d)
            T = self.ep_step.float()
            weight = done.float()
            finished = weight.sum().clamp_min(1)
            out["ep_len"] = (T * weight).sum() / finished
            out["ep_ret_norm"] = (self.ep_ret / (T * MAX_STEP_REWARD) * weight).sum() / finished
            self.reset_masked(done)
            self.force_timeout.masked_fill_(done, False)
            return out

    MaskedResetTrackingSim.__name__ = 'Masked' + base.__name__
    return MaskedResetTrackingSim
