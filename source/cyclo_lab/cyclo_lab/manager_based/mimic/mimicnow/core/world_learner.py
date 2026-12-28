# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/world_learner.py.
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

"""World-model fitting: k-step autoregressive windows from real replay.

The forward/loss/backward of one window batch replays from a CUDA graph; norm clipping and Adam are a compiled
region outside it. The window loss is the normalized state error of every predicted step plus a body-position
error (forward kinematics of the predicted against the true states).
"""
import torch
import torch.nn as nn

from .mdp import NUM_J, normalize_xi, unflatten_state
from .world_graph import WorldGraph

# Per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments).
ERROR_FLOOR = (3e-3,) * 3 + (5e-3,) * 3 + (2e-2,) * 3 + (5e-2,) * 3 + (3e-3,) * NUM_J + (5e-2,) * NUM_J


class WorldModelLearner:
    def __init__(self, wm, args, clock, device):
        self.wm, self.args, self.clock = wm, args, clock
        self.opt = torch.optim.Adam(wm.parameters(), lr=args.lr)
        # Python-float LR guards would recompile the compiled Adam step every cosine tick.
        self.opt.param_groups[0]["lr"] = torch.tensor(args.lr, device=device)
        self.floor = torch.tensor(ERROR_FLOOR, device=device)
        # Body-position loss: forward kinematics of the predicted states against that of the true states (the bodies
        # the reward and the termination are defined on), in units of the bodies' one-step displacement.
        self.body_weight = float(args.wm_body_loss)
        self.body_positions = None  # body_positions.BodyPositions, set by the trainer
        self.body_sum = torch.zeros((), device=device)
        self.body_count = torch.zeros((), device=device)
        self.rollout = torch.compile(self._rollout)
        self.error = torch.compile(self._error)
        self.apply_grads = torch.compile(self._apply_grads)
        self.graph = WorldGraph(wm, self.rollout, self.error)
        self.valid_predictions = torch.zeros((), device=device, dtype=torch.int64)

    def _rollout(self, s, a, xi):
        S = unflatten_state(s[:, 0])
        predictions = []
        for j in range(self.args.wm_window):
            S = self.wm.step(S, a[:, j], normalize_xi(xi[:, j]))
            predictions.append(S)
        return tuple(torch.stack([P[i] for P in predictions], 1) for i in range(6))

    def _error(self, predicted, s1, mask):
        std = torch.maximum(self.wm.error_std(), self.floor)
        e = ((self.wm.state_error(predicted, unflatten_state(s1)) / std) ** 2).mean(-1)
        true = unflatten_state(s1)
        # position-only kinematics; the true states' pass keeps no autograd graph (memory)
        P = self.body_positions(*(predicted[i].flatten(0, 1) for i in (0, 1, 4)))
        with torch.no_grad():
            Q = self.body_positions(*(true[i].flatten(0, 1) for i in (0, 1, 4)))
        scale = (self.body_sum / self.body_count.clamp_min(1.)).sqrt().clamp_min(1e-3)
        body = (((P - Q) / scale) ** 2).mean((-1, -2)).view(e.shape)
        return ((e + self.body_weight * body) * mask).sum() / s1.shape[0], e[:, -1]

    def _apply_grads(self):
        nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        self.opt.step()

    def observe(self, S0, S1, actions, xi):
        """Update the input/output normalizers and the body-displacement scale from new real training transitions."""
        self.wm.in_norm.update(self.wm.inputs(S0, actions, normalize_xi(xi)))
        inc = self.wm.targets(S0, S1)
        self.body_sum += (self.body_positions(S1[0], S1[1], S1[4]) - self.body_positions(S0[0], S0[1], S0[4])).pow(2).mean()
        self.body_count += 1
        self.wm.inc_norm.update(inc)
        self.wm.out_norm.update(self.wm.net_targets(S0, S1, inc))

    def update(self, buffer):
        clock, args = self.clock, self.args
        with clock.phase("replay_windows"):
            w = buffer.sample_windows(args.wm_batch, args.wm_window)
        with clock.phase("world_model_forward_backward_optimizer"):
            loss, error = self.graph(w)
            self.apply_grads()
        self.valid_predictions.add_(w["mask"].sum(dtype=torch.int64))
        counters = clock.counters
        counters["nominal_model_predictions"] = counters.get("nominal_model_predictions", 0) + args.wm_batch * args.wm_window
        counters["world_model_batches"] += 1
        counters["sampled_model_windows"] += args.wm_batch
        # Graph outputs use persistent storage; logging must own each result.
        return loss.clone() / args.wm_window, error.clone()
