# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/networks.py.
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

"""World model f_phi, reflection-equivariant policy (motion encoder + shared decoder) and twin critic."""

from __future__ import annotations

import torch
import torch.nn as nn

from .mdp import INV_DIM, NUM_J, XI_DIM, invariant_features
from .rotations import so3_exp, yaw_mat


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``.

    The trainer replaces ``update`` of every normalizer by a compiled ``update_resident``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)

    @torch.no_grad()
    def update_resident(self, x: torch.Tensor):
        """Ordered mean/variance update in place (stable buffers), with a device-side freeze predicate."""
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        enabled = self.count < self.max_count
        self.mean.copy_(torch.where(enabled, mean, self.mean))
        self.var.copy_(torch.where(enabled, var, self.var))
        self.count.copy_(torch.where(enabled, tot, self.count))

    update = update_resident


WM_OUT = 3 + 3 + 3 + 3 + NUM_J + NUM_J

# bf16 autocast for MLP matmuls only (state integration, FK, rewards stay fp32)
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None:
        return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE):
        return net(x).float()


class WorldModel(nn.Module):
    """World model f_phi: deterministic dynamics s_{t+1} = f_phi(s_t, a_t, xi) predicting frame-local state increments.

    Semi-implicit integration with weight w = ``semi_implicit``: positions follow the velocities (drift
    dt * ((1 - w) * old + w * new velocity)) and the network predicts the velocity increments plus position
    corrections on top of that drift.
    """

    def __init__(self, hidden=(2048, 2048, 2048), semi_implicit=0.625):
        super().__init__()
        if not semi_implicit > 0:
            raise ValueError("semi_implicit must be > 0")
        self.in_dim = INV_DIM + NUM_J + XI_DIM
        self.semi_implicit = float(semi_implicit)
        self.net_in, self.net_out = self.in_dim, WM_OUT
        self.net = mlp(self.net_in, list(hidden), self.net_out, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)
        self.inc_norm = RunningNorm(WM_OUT, eps=1e-4)  # scale of the plain increments (loss normalization)

    def _drift(self, S, v1, w1, qd1):
        """Position change implied by the old and the new velocities, in the frames of the increments
        (yaw frame for the root position, body frame for the rotation vector)."""
        from .motion import CONTROL_DT

        p, R, v, w, q, qd = S
        b = CONTROL_DT * self.semi_implicit
        a = CONTROL_DT - b
        H = yaw_mat(R)
        return ((H.transpose(-1, -2) @ (a * v + b * v1).unsqueeze(-1)).squeeze(-1),
                (R.transpose(-1, -2) @ (a * w + b * w1).unsqueeze(-1)).squeeze(-1), a * qd + b * qd1)

    def net_targets(self, S, S1, inc):
        """What the network regresses: the increments ``inc`` minus the velocity drift."""
        dp, dth, dv, dw, dq, dqd = inc.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        return torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)

    def add_drift(self, S, d):
        """Network output (denormalized) -> full frame-local increments."""
        p, R, v, w, q, qd = S
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        gp, gth, gq = self._drift(S, v + (R @ dv.unsqueeze(-1)).squeeze(-1), w + (R @ dw.unsqueeze(-1)).squeeze(-1),
                                  qd + dqd)
        return torch.cat((dp + gp, dth + gth, dv, dw, dq + gq, dqd), -1)

    def error_std(self):
        return self.inc_norm.std()

    def inputs(self, S, a, xi_n):
        return torch.cat((invariant_features(S), a, xi_n), -1)

    @staticmethod
    def targets(S, S1):
        """Frame-local increments from S to S1 (the regression targets)."""
        from .rotations import so3_log

        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def step(self, S, a, xi_n):
        p, R, v, w, q, qd = S
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, xi_n)))
        d = y * self.out_norm.std() + self.out_norm.mean
        d = self.add_drift(S, d)
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, NUM_J, NUM_J), -1)
        p1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1)
        R1 = R @ so3_exp(dth)
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        q1, qd1 = q + dq, qd + dqd
        return (p1, R1, v1, w1, q1, qd1)

    @staticmethod
    def state_error(S_hat, S):
        """Frame-local state error components (same layout as ``targets``)."""
        from .rotations import so3_log

        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (H.transpose(-1, -2) @ (ph - p).unsqueeze(-1)).squeeze(-1),
                so3_log(Rt @ Rh),
                (Rt @ (vh - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (wh - w).unsqueeze(-1)).squeeze(-1),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-9:t}) plus the reference action prior; deterministic, latent z in R^32 bounded by tanh."""

    def __init__(self, obs_dim: int, goal_dim: int, hist: int = 10, z_dim: int = 32,
                 hidden=(2048, 1024, 512, 256), action_prior="off", action_prior_rho=0.,
                 encoder_hidden=None):
        super().__init__()
        self.hist = hist
        self.encoder_hidden = tuple(hidden if encoder_hidden is None else encoder_hidden)
        if not self.encoder_hidden or min(self.encoder_hidden) < 1:
            raise ValueError("Policy encoder requires positive hidden widths")
        self.enc = mlp(goal_dim, list(self.encoder_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, list(hidden), NUM_J)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)
        from .action_prior import ReferenceActionPrior
        self.prior = ReferenceActionPrior(action_prior, action_prior_rho)

    # Exact reflection equivariance: the action is the mean of the network on the inputs and its mirrored output on
    # the mirrored inputs, pi(o, g) = (f(o, g) + M f(M o, M g)) / 2, so pi(M o, M g) = M pi(o, g) holds for any weights
    # (a clip and its mirror twin get mirrored actions). One network; both passes run as one batch.
    symmetric = False

    def set_symmetric(self, on: bool = True):
        self.symmetric = bool(on)
        if self.symmetric and not hasattr(self, "m_obs_perm"):
            from .symmetry import Mirror
            m = Mirror(self.hist, "cpu")
            dev = self.dec[-1].weight.device
            for name in ("obs_perm", "obs_sign", "goal_perm", "goal_sign", "act_perm", "act_sign"):
                self.register_buffer("m_" + name, getattr(m, name).to(dev), persistent=False)
        return self

    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        if self.symmetric:  # travels with the weights, so every loader (evaluator included) rebuilds the structure
            sd["symmetric_policy"] = torch.ones((), device=self.dec[-1].weight.device)
        return sd

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        flag = sd.pop("symmetric_policy", None)
        self.set_symmetric(flag is not None and bool(flag))
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        if self.symmetric:
            n = obs_hist.shape[0]
            o2 = torch.cat((obs_hist, obs_hist[..., self.m_obs_perm] * self.m_obs_sign), 0)
            g2 = torch.cat((goal, goal[..., self.m_goal_perm] * self.m_goal_sign), 0)
            a2 = self.total_action(self.decode(o2, self.encode(g2)), g2)
            return 0.5 * (a2[:n] + a2[n:][..., self.m_act_perm] * self.m_act_sign)
        z = self.encode(goal)
        return self.total_action(self.decode(obs_hist, z), goal)

    def total_action(self, residual: torch.Tensor, raw_goal: torch.Tensor) -> torch.Tensor:
        return self.prior(residual, raw_goal)

    # exact: act in full fp32 (no bf16 autocast, no TF32), so the action is a function of the input alone and not
    # of the batch layout's kernel choice; set while the policy acts (collection, evaluation), not for its updates.
    exact = False

    def _mlp(self, net: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if not self.exact:
            return run_mlp(net, x)
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return net(x.float())
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self._mlp(self.enc, self.goal_norm(goal)))

    def decode(self, obs_hist: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        o = self.obs_norm(obs_hist).flatten(-2)
        return self._mlp(self.dec, torch.cat((z, o), -1))


class TwinCritic(nn.Module):
    """Twin critic V(s, g): two value heads on shared input statistics, each fitted to the same targets.

    The actor objective uses the minimum of the heads (clipped double estimate: the actor cannot ride on one head's
    overestimate); the bootstrap value is their mean, so the fitted lambda-return targets carry no compounding
    downward bias. The fitting loss adds ``smoothness`` x the squared input-gradient norm of each head (normalized
    inputs): a smooth critic offers the actor no sharp spurious maxima to exploit."""

    def __init__(self, in_dim: int, smoothness: float):
        super().__init__()
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim)
        self.smoothness = smoothness
        self.net2 = mlp(in_dim, [256, 128], 1)

    def heads(self, x):
        x = self.norm(x)
        return run_mlp(self.net, x).squeeze(-1), run_mlp(self.net2, x).squeeze(-1)

    def forward(self, x):
        a, b = self.heads(x)
        return (a + b) / 2

    def actor_value(self, x):
        a, b = self.heads(x)
        return torch.minimum(a, b)

    def _gradient_penalty(self, nets, x):
        xn = self.norm(x).detach().requires_grad_(True)
        total = 0.
        for net in nets:
            (g,) = torch.autograd.grad(run_mlp(net, xn).float().sum(), xn, create_graph=True)
            total = total + g.pow(2).sum(-1).mean()
        return self.smoothness * total

    def loss(self, x, y):
        a, b = self.heads(x)
        mse = ((a - y) ** 2).mean() + ((b - y) ** 2).mean()
        return mse + self._gradient_penalty([self.net, self.net2], x)
