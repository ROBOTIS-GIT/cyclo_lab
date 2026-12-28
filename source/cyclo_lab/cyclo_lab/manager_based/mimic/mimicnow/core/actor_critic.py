# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/actor_critic.py.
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

"""Actor (BPTT through imagined rollouts of the frozen world model f_phi) and twin critic.

Per update: sample starts from real replay (shares re-weighted towards failing clips and the start memory), replay
the captured H-step imagination/backward graph, shrink a gradient spike, take a device-gated SOAP step (skipped on
nonfinite gradients without a host read), update the hand-in policy average, then fit the twin critic to ordered
lambda-returns over the same imagined transitions (bootstrapped from a Polyak-averaged target critic).
"""
import copy

import torch
import torch.nn as nn

from .actor_graph import ActorGraph
from .actor_optimizer import actor_param_groups
from .critic_graph import CriticGraph
from .ordered_target_kernel import ordered_lambda_targets
from .self_collision import Admissibility, LegClearance, SumCost
from .soap import SOAP
from .start_memory import StartMemory


class ActorCriticLearner:
    def __init__(self, pi, wm, critic, mdp, motion, args, clock, policy_average, device):
        self.pi, self.wm, self.critic, self.mdp, self.motion = pi, wm, critic, mdp, motion
        self.args, self.clock, self.policy_average = args, clock, policy_average
        # SOAP on the actor, encoder at a reduced learning rate; steps between basis refreshes replay a CUDA graph
        self.opt_pi = SOAP(actor_param_groups(pi, args.lr, args.encoder_lr_multiplier), lr=args.lr, betas=(.9, .95),
                           eps=args.actor_eps, precondition_every=args.soap_precondition_every)
        # Polyak-averaged copy of the critic for the bootstrap targets
        self.target_critic = copy.deepcopy(critic).requires_grad_(False)
        self.target_params = list(self.target_critic.parameters())
        # capturable Adam: the critic step runs inside the minibatch's CUDA graph (CriticGraph post)
        self.opt_v = torch.optim.Adam(critic.parameters(), lr=torch.tensor(args.lr, device=device), capturable=True)
        for p_ in critic.parameters():  # state created up front (as Adam's first step would), so capture covers it
            self.opt_v.state[p_] = {"step": torch.zeros((), dtype=torch.float32, device=device),
                                    "exp_avg": torch.zeros_like(p_, memory_format=torch.preserve_format),
                                    "exp_avg_sq": torch.zeros_like(p_, memory_format=torch.preserve_format)}
        self.critic_input_c = torch.compile(self._critic_input)
        # self-clearance cost (actor objective only): left-right leg gaps absolute, every other body pair relative to
        # the reference
        legs = LegClearance(args.motion_dir, device, args.leg_clearance_margin, args.leg_clearance)
        print(f"leg clearance cost: weight {args.leg_clearance:g}, margin {args.leg_clearance_margin:g} m", flush=True)
        adm = Admissibility(args.motion_dir, device, motion, args.admissible_margin, args.admissible_cost, skip_leg_pairs=True,
                            floor=args.admissible_floor)
        print(f"admissibility cost: weight {args.admissible_cost:g}, margin {args.admissible_margin:g} m, "
              f"{adm.pairs} body pairs (left-right leg pairs stay with the leg cost)", flush=True)
        self.actor_graph = ActorGraph(pi, critic, mdp, motion, torch.compile(self._imag_step),
                                      torch.compile(self._reward_term), self._critic_input,
                                      args.horizon, args.goal_frames, args.gamma, args.adjoint_clip, SumCost(legs, adm))

        def critic_state():
            out = list(self.critic.parameters()) + self.target_params
            for st in self.opt_v.state.values():
                out += [v for v in st.values() if torch.is_tensor(v)]
            return out
        self.critic_graph = CriticGraph(critic, post=self._critic_apply_grads, state=critic_state)
        # gradient-spike guard: ring of the last actor_spike_window pre-clip gradient norms
        self._gn_ring = torch.full((args.actor_spike_window,), float('nan'), device=device)
        self._gn_pos = 0
        self.start_hooks = []  # callables(frames) recording accepted actor starts
        self.adaptive_sampler = None
        self.start_memory = StartMemory(motion, args.actor_memory_share, device)

    # ---- compiled pieces -------------------------------------------------------------
    def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g):
        """One imagined step: act, predict the next state with the world model, observe (with noise)."""
        a = self.pi(o_hist, g)
        S1 = self.wm.step(S, a, xi_n)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
        return S1, a, torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1), f1, self.motion.goal(f1, self.args.goal_frames)

    def _reward_term(self, S, f, a, a_prev):
        return self.mdp.reward(S, f, a, a_prev), self.mdp.soft_termination(S, f)

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

    def _critic_apply_grads(self):
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.opt_v.step()
        torch._foreach_lerp_(self.target_params, list(self.critic.parameters()), self.args.critic_target_tau)

    # ---- starts --------------------------------------------------------------------
    def sample_starts(self, buffer):
        """One 2B draw, the first B starts whose imagination fits inside the clip, in draw order."""
        B, H, hist = self.args.pi_batch, self.args.imagination_steps, self.args.hist
        s, h = buffer.sample_starts(2 * B, hist)
        end = self.motion.clip_end[self.motion.clip_id[s["f"]]]
        # an imagination must fit inside the clip
        ok = s["f"] + H <= end
        order = torch.argsort((~ok).to(torch.uint8), stable=True)[:B]
        starts, history = {k: v[order] for k, v in s.items()}, {k: v[order] for k, v in h.items()}
        self.start_memory.write(starts, history, ok[order])
        starts, history = self.start_memory.replace(starts, history)
        if self.adaptive_sampler is not None:
            starts, history = self.adaptive_sampler.replace_actor_starts(starts, history, hist)
        for hook in self.start_hooks:
            hook(starts["f"])
        return starts, history

    # ---- update --------------------------------------------------------------------
    def update(self, buffer, cumulative_seconds):
        args, clock = self.args, self.clock
        clock.counters["actor_attempts"] += 1
        clock.counters["sampled_actor_starts"] += args.pi_batch
        with clock.phase("replay_starts_history"):
            s, h = self.sample_starts(buffer)
        frozen = (self.wm, self.critic)
        for module in frozen:
            module.requires_grad_(False)
        with clock.phase("actor_graph_forward_backward_clip"):
            out = self.actor_graph(s, h)
        with clock.phase("actor_optimizer_finite_gate"):
            finite = torch.isfinite(out["gn"])
            self.opt_pi.found_inf = (~finite).float()
            # An actor gradient whose (pre-clip) norm exceeds actor_spike_scale x the median of the last
            # actor_spike_window updates' is shrunk to that bound: clipping and the optimizer's normalisation
            # would otherwise give an unreliable gradient a full-size step. No change before the window fills.
            ring = self._gn_ring
            med = ring.nanmedian()
            bound = args.actor_spike_scale * med
            scale = torch.where(torch.isfinite(bound) & finite & (out["gn"] > bound) & ~torch.isnan(ring).any(),
                                bound / out["gn"].clamp_min(1e-12), torch.ones_like(bound))
            torch._foreach_mul_([p.grad for p in self.pi.parameters()], scale)
            ring[self._gn_pos] = torch.where(finite, out["gn"], med)
            self._gn_pos = (self._gn_pos + 1) % args.actor_spike_window
            self.opt_pi.step()
            self.policy_average.update_gated(self.pi, cumulative_seconds, finite)
        for module in frozen:
            module.requires_grad_(True)
        started = clock.elapsed()
        v_loss = self._fit_critic(s, out)
        clock.phases["critic_features_targets_optimizer"] = clock.phases.get("critic_features_targets_optimizer", 0.) + clock.elapsed() - started
        # Captured outputs use persistent storage; logging spans many replays.
        return (out["loss"].clone(), v_loss.detach(), (out["r_sum"] / args.imagination_steps / 0.1).mean(),
                out["gn"].clone(), out["c"].mean())

    def _fit_critic(self, s, out):
        args, H, B = self.args, self.args.imagination_steps, self.args.pi_batch
        with torch.no_grad():
            S_c = tuple(torch.cat((out["S0"][i].unsqueeze(0), torch.stack([St[i] for St in out["Ss"]])), 0).flatten(0, 1)
                        for i in range(6))
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(out["Fs"])), 0).flatten()
            g_c = torch.cat((out["g0"].unsqueeze(0), torch.stack(out["Gs"])), 0).flatten(0, 1)
            xi_c = out["xi_n"].unsqueeze(0).expand(H + 1, -1, -1).flatten(0, 1)
            X = self.critic_input_c(S_c, f_c, xi_c, g_c).view(H + 1, B, -1)
        self.critic.norm.update(X)
        with torch.no_grad():
            # Input statistics are shared with the live critic, not averaged.
            self.target_critic.norm.load_state_dict(self.critic.norm.state_dict())
            # row-independent: evaluated in batch chunks only to bound peak memory; identical values
            values = torch.cat([self.target_critic(X[:, i:i + 1024]) for i in range(0, X.shape[1], 1024)], 1)
            targets = ordered_lambda_targets(out["rews"], out["dones"], values, args.gamma, args.lam)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        # Spread of the critic's targets: explained variance = 1 - value loss / this (logged).
        self.last_target_var = Yf.var()
        n = Xf.shape[0]
        mb = n // args.critic_minibatches
        v_loss = torch.zeros((), device=Xf.device)
        for _ in range(args.critic_epochs):
            perm = torch.randperm(n, device=Xf.device)
            for i in range(args.critic_minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                v_loss = self.critic_graph(Xf[idx], Yf[idx]).clone()
                self.clock.counters["critic_minibatch_updates"] += 1
        return v_loss
