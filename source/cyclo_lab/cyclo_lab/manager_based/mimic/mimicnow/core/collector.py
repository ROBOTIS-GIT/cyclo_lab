# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/collector.py.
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

"""Real simulator collection with the live policy.

Each vector step: observe (CUDA-graph replayed compiled heads), update policy normalizers from the training
environments, act with Gaussian exploration noise on a share of the environments, step physics, insert into replay,
and feed the training-only statistics used by the reset samplers and the world-model normalizers. The held-out
environments run the paired local search (noise-free observations, as the evaluator).

Overlapped collection (``enable_overlap``): collection then runs on the main stream while the previous update runs
on a learning stream. To keep the two streams from touching the same memory, the collector acts with
``pi_collect``, a copy of the policy loaded from a double-buffered snapshot that the learning stream writes after
each update, and every write to learner-owned state (replay insertion, policy and world-model normalizers,
``learner_observers``) is staged and applied by ``apply_staged`` on the learning stream before the next update.
Collector-owned state (``observers``: reset samplers) is updated in place.
"""
import copy

import torch

from .mdp import unflatten_state


class Collector:
    def __init__(self, env, pi, mdp, observe, replay, world_learner, args, clock):
        # action noise on a share of the environments only (every k-th one): their transitions give the world model
        # actions around the policy's own, the other environments run the policy as the evaluator does
        share = args.action_noise_share
        if not 0. < share < 1.:
            raise ValueError("action_noise_share must be in (0, 1)")
        k = max(int(round(1. / share)), 1)
        self.action_noise_env = (torch.arange(args.num_envs, device=env.device) % k == 0).float().unsqueeze(-1)
        self.env, self.pi, self.mdp, self.observe = env, pi, mdp, observe
        self.replay, self.world_learner, self.args, self.clock = replay, world_learner, args, clock
        self.training_envs = replay.training_envs
        self.obs_hist = torch.zeros(args.num_envs, args.hist, pi.obs_norm.mean.numel(), device=env.device)
        self.observers = []  # callables(out) after each replay insertion, on collector-owned state
        self.learner_observers = []  # callables(out) after each replay insertion, on learner-owned state
        self.sim_steps = 0
        self.pi_collect = None  # set by enable_overlap
        self.staged = []
        self.search = None  # local_search.LocalSearch (paired real-simulator search, held-out envs; set by the trainer)

    def enable_overlap(self):
        """Act with a snapshot copy of the policy from now on; both snapshot slots hold the current policy."""
        self.pi_collect = copy.deepcopy(self.pi).requires_grad_(False)
        self._live = list(self.pi.state_dict().values())
        self._dst = list(self.pi_collect.state_dict().values())
        self._snaps = [[t.clone() for t in self._live] for _ in range(2)]

    @torch.no_grad()
    def snapshot(self, slot):
        """Copy the live policy (weights and normalizers) into a snapshot slot (learning stream)."""
        torch._foreach_copy_(self._snaps[slot], self._live)

    @torch.no_grad()
    def load(self, slot):
        """Load a snapshot slot into the collection policy (collection stream)."""
        torch._foreach_copy_(self._dst, self._snaps[slot])

    @torch.no_grad()
    def collect(self, n_steps, stats, deferred=False):
        """``n_steps`` vector steps; the policy acts in full fp32 (``exact``), as at evaluation."""
        policy = self.pi_collect if deferred else self.pi
        exact_before = policy.exact
        policy.exact = True
        try:
            self._collect_steps(policy, n_steps, stats, deferred)
        finally:
            policy.exact = exact_before

    def _collect_steps(self, policy, n_steps, stats, deferred):
        env, args, n = self.env, self.args, self.training_envs
        for _ in range(n_steps):
            S = env.state()
            fresh = env.ep_step == 0
            a_prev = env.a_prev
            o, g = self.observe(S, a_prev, env.xi, env.f)
            o_clean = o
            o = self.mdp.add_noise(o)
            if self.search is not None:  # the search observes like the evaluator (no noise)
                o = o.clone()
                o[self.search.ids] = o_clean[self.search.ids]
            self.obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(self.obs_hist),
                                        torch.cat((self.obs_hist[:, 1:], o.unsqueeze(1)), 1))
            if not deferred:
                self.pi.obs_norm.update(o[:n])
                self.pi.goal_norm.update(g[:n])
            mean = policy(self.obs_hist, g)
            noisy = mean + args.action_noise * self.action_noise_env * torch.randn_like(mean)
            stats["clamp"].append((noisy.abs() > 20).float().mean())
            a = torch.clamp(noisy, -20, 20)
            if self.search is not None:
                self.search.act(self.obs_hist, g, mean, a)
            out = env.step(a)
            if self.search is not None:
                self.search.observe(out, self.obs_hist)
            stats["action_rate"].append(out["terms"]["action_rate"][:n].mean())
            rep = self._replay_row(out)
            if deferred:
                self.staged.append((out, rep, o[:n], g[:n]))
                for observer in self.observers:
                    observer(out)
            else:
                self.replay.add(rep)
                for observer in self.observers + self.learner_observers:
                    observer(out)
            S0 = unflatten_state(out["s"][:n])
            if not deferred:
                self.world_learner.observe(S0, unflatten_state(out["s1"][:n]), rep["a"][:n], out["xi"][:n])
            self.sim_steps += args.num_envs
            counters = self.clock.counters
            counters["collection_vector_steps"] += 1
            counters["training_transitions_collected"] = counters.get("training_transitions_collected", 0) + n
            counters["validation_transitions_collected"] = counters.get("validation_transitions_collected", 0) + args.validation_envs
            stats["r"].append(out["r"][:n].mean() / 0.1)  # training environments only
            stats["ep_len"].append(out["ep_len"])
            stats["ep_ret"].append(out["ep_ret_norm"])
            stats["term"].append(out["term"].float().sum())
            stats["done"].append(out["done"].float().sum())

    def _replay_row(self, out):
        """The replay copy of a transition: when the search environments jump to new anchors after this row, the row
        ends their replay episodes (no world-model window or value target spans the jump)."""
        if not (self.search is not None and self.search.into_replay and self.search.just_ended):
            return out
        rep = dict(out)
        done = rep["done"].clone()
        done[self.search.ids] = True
        rep["done"] = done
        return rep

    @torch.no_grad()
    def apply_staged(self, stream):
        """Apply staged learner-owned writes in collection order (call on the learning stream)."""
        n = self.training_envs
        for out, rep, o, g in self.staged:
            for t in [o, g] + [v for d in (out, rep) for v in d.values() if torch.is_tensor(v)] \
                    + list(out["terms"].values()):
                t.record_stream(stream)
            self.pi.obs_norm.update(o)
            self.pi.goal_norm.update(g)
            self.replay.add(rep)
            for observer in self.learner_observers:
                observer(out)
            S0, S1 = unflatten_state(out["s"][:n]), unflatten_state(out["s1"][:n])
            self.world_learner.observe(S0, S1, rep["a"][:n], out["xi"][:n])
        self.staged = []
