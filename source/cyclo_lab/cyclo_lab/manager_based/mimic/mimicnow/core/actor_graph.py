# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/actor_graph.py.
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

"""Captured actor update: imagined rollouts of horizon H through the world model, analytic return, BPTT, clipping.

From each start the policy acts for H steps in the frozen world model f_phi (FP8 GEMMs); the actor objective is the
discounted imagined reward minus the self-clearance cost, weighted by the soft survival, plus the twin critic's
(minimum) value at step H. Its gradient flows back through the model (per-sample adjoint clipping between steps).
Warmup/capture compute gradients but never step an optimizer or update statistics; all warmup RNG effects are
restored before the first real replay. Inputs, parameters, normalizers and gradient storage persist across replays,
so new starts are copied into fixed input buffers before every replay.
"""
import torch

from . import fp8
from .mdp import normalize_xi, unflatten_state
from .adjoint_clip import clip_adjoint
from .survival import cumulative_survival


class ActorGraph:
    def __init__(self, pi, critic, mdp, motion, imag_step, reward_term, critic_input, horizon, goal_frames, gamma,
                 adjoint_clip, clearance):
        self.pi, self.critic, self.mdp, self.motion = pi, critic, mdp, motion
        self.imag_step, self.reward_term, self.critic_input = imag_step, reward_term, critic_input
        self.H, self.K, self.gamma = horizon, goal_frames, gamma
        if adjoint_clip <= 0:
            raise ValueError("adjoint_clip must be > 0")
        self.adjoint_clip = adjoint_clip
        # self-clearance cost of the imagined states (self_collision.LegClearance + Admissibility), actor only
        self.clearance = clearance
        self.graph = None
        self.outputs = None

    def _rollout(self, s, h):
        fp8.prepare()  # world-model weights are frozen here: quantize once per replay
        fp8.prepare(self.pi)  # policy weights are fixed during the replay too
        S = unflatten_state(s["s"])
        xi, f, ap = s["xi"], s["f"], s["a_prev"]
        xn = normalize_xi(xi)
        with torch.no_grad():
            hist = self.mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        hist = self.mdp.add_noise(hist)
        B = s["s"].shape[0]
        g0 = self.motion.goal(f, self.K)
        g, S0 = g0, S
        Ss, As, Aps, Fs, Gs = [], [], [], [], []
        for t in range(self.H):
            if t:
                *S, hist, ap = clip_adjoint(self.adjoint_clip, *S, hist, ap)
                S = tuple(S)
            Aps.append(ap)
            S, ap, hist, f, g = self.imag_step(S, hist, ap, f, xi, xn, g)
            Ss.append(S), As.append(ap), Fs.append(f), Gs.append(g)
        H = self.H
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
        S_all = tuple(flat([state[i] for state in Ss]) for i in range(6))
        r, d = self.reward_term(S_all, flat(Fs), flat(As), flat(Aps))
        r, d = r.view(H, B), d.view(H, B)
        alive = cumulative_survival(1 - d)
        ct = torch.cat((torch.ones(1, B, device=r.device), alive[:-1]), 0)
        rj = r - self.clearance.cost(S_all, flat(Fs)).view(H, B)
        disc = self.gamma ** torch.arange(H, device=r.device, dtype=torch.float32).unsqueeze(-1)
        c = alive[-1]
        J = (disc * ct * rj).sum(0) + (self.gamma ** H) * c * self.critic.actor_value(self.critic_input(S, f, xn, g))
        rews, dones = r.detach(), d.detach()
        loss = -J.mean()
        self.pi.zero_grad(set_to_none=False)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.pi.parameters(), 1.)
        torch.nn.utils.clip_grad_value_(self.pi.parameters(), .1)
        ct_all = torch.cat((torch.ones(1, B, device=r.device), cumulative_survival(1 - dones)[:-1]), 0)
        return {"loss": loss.detach(), "gn": gn.detach(), "S0": S0, "Ss": Ss, "Fs": Fs, "Gs": Gs, "xi_n": xn,
                "g0": g0, "rews": rews, "dones": dones, "r_sum": (ct_all * rews).sum(0), "c": c.detach()}

    def build(self, s, h):
        self.s = {k: v.clone() for k, v in s.items()}
        self.h = {k: v.clone() for k, v in h.items()}
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with fp8.active(True), torch.cuda.stream(stream):
                for _ in range(3):
                    self._rollout(self.s, self.h)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            # Release disposable eager activations before allocating the graph's private pool.
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with fp8.active(True), torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self._rollout(self.s, self.h)
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng])

    def __call__(self, s, h):
        if self.graph is None:
            self.build(s, h)
        for k, value in s.items():
            self.s[k].copy_(value)
        for k, value in h.items():
            self.h[k].copy_(value)
        self.graph.replay()
        return self.outputs
