# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/soap.py.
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

"""SOAP: Adam run in the eigenbasis of a Shampoo preconditioner (second-order information for the actor).

The actor's gradient through H imagined steps is badly conditioned: a few directions (the joints whose errors
compound through the world model) dominate it, and a diagonal method like Adam cannot rotate towards the curvature.
For every weight matrix W (out x in) with gradient G, SOAP keeps EMAs of the Kronecker factors L = E[G G^T] and
R = E[G^T G] (Shampoo's estimate of the Gauss-Newton curvature), takes their eigenbases Q_L, Q_R, and runs Adam on
the rotated gradient Q_L^T G Q_R, rotating the step back. Bases are computed with eigh at the first refresh and
afterwards refreshed every ``precondition_every`` steps by one step of subspace (QR) iteration, as in the SOAP paper.
Vectors and sides wider than ``max_side`` keep the identity basis (plain Adam along that side).

``found_inf`` (a 0/1 tensor, as torch's fused Adam; set by the caller before every step) skips a step on device:
statistics and parameters are left unchanged, without a host synchronization. Steps between basis refreshes are
replayed from one CUDA graph (same arithmetic, no per-kernel launch overhead); refresh steps run eagerly and update
the captured buffers in place.
"""
import torch


class SOAP(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, betas=(.9, .95), eps=1e-8, shampoo_beta=None, precondition_every=50,
                 max_side=4096):
        defaults = dict(lr=lr, betas=betas, eps=eps, shampoo_beta=betas[1] if shampoo_beta is None else shampoo_beta)
        super().__init__(params, defaults)
        self.precondition_every, self.max_side = precondition_every, max_side
        self.found_inf = None
        self.steps = 0
        self._graph, self._keep = None, None
        for group in self.param_groups:  # device learning rates: the captured step reads them
            if not isinstance(group["lr"], torch.Tensor):
                dev = group["params"][0].device
                group["lr"] = torch.tensor(float(group["lr"]), device=dev)

    def _side(self, n):
        return n <= self.max_side

    @staticmethod
    def _refresh(P, Q, v, dim, first):
        """New eigenbasis of P (eigh the first time, else one QR step ordered by the current estimates);
        the second moment is permuted along ``dim`` to follow the reordered basis."""
        if first:
            # float32: the float64 solver workspace competes with the simulator for device memory.
            jitter = 1e-12 * P.diagonal().mean().clamp_min(1e-30)
            _, vectors = torch.linalg.eigh(P + jitter * torch.eye(P.shape[0], device=P.device, dtype=P.dtype))
            return vectors.flip(-1), v
        estimate = (Q.T @ P @ Q).diagonal()
        order = torch.argsort(estimate, descending=True)
        Q = Q[:, order]
        v = v.index_select(dim, order)
        Q, _ = torch.linalg.qr(P @ Q)
        return Q, v

    @torch.no_grad()
    def step(self):
        self.steps += 1
        refresh = self.steps == 1 or self.steps % self.precondition_every == 0
        if self._keep is None:
            self._keep = torch.ones((), device=self.param_groups[0]["params"][0].device)
        self._keep.copy_(1. - self.found_inf)
        if refresh or self.steps <= 3:
            self._step(self._keep, refresh)
            return
        if self._graph is None:
            torch.cuda.synchronize()
            self._graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            # capture only records; the replay below performs this step
            with torch.cuda.graph(self._graph, stream=stream):
                self._step(self._keep, False)
            torch.cuda.current_stream().wait_stream(stream)
        self._graph.replay()

    def _step(self, keep, refresh):
        """One step gated by the device scalar ``keep`` (0 = skip); ``refresh``: renew the eigenbases."""
        for group in self.param_groups:
            lr = group["lr"]
            b1, b2 = group["betas"]
            bs, eps = group["shampoo_beta"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = torch.nan_to_num(p.grad.float(), nan=0., posinf=0., neginf=0.)
                state = self.state[p]
                if not state:
                    state["t"] = torch.zeros((), device=p.device)
                    state["m"] = torch.zeros_like(g)
                    state["v"] = torch.zeros_like(g)
                    if g.dim() == 2:
                        if self._side(g.shape[0]):
                            state["L"] = torch.zeros(g.shape[0], g.shape[0], device=p.device)
                            state["QL"] = torch.eye(g.shape[0], device=p.device)
                        if self._side(g.shape[1]):
                            state["R"] = torch.zeros(g.shape[1], g.shape[1], device=p.device)
                            state["QR"] = torch.eye(g.shape[1], device=p.device)
                k = keep
                state["t"].add_(k)
                matrix = g.dim() == 2
                if matrix:
                    # Rotate with the current basis (the factors below include this gradient from next step on).
                    rot = lambda x: (state["QL"].T @ x if "QL" in state else x) @ (state["QR"] if "QR" in state else 1.)
                    unrot = lambda x: (state["QL"] @ x if "QL" in state else x) @ (state["QR"].T if "QR" in state else 1.)
                else:
                    rot = unrot = lambda x: x
                state["m"].lerp_(g, (1 - b1) * k)
                gr = rot(g)
                state["v"].lerp_(gr * gr, (1 - b2) * k)
                t = state["t"].clamp_min(1.)
                m_hat = rot(state["m"]) / (1 - b1 ** t)
                v_hat = state["v"] / (1 - b2 ** t)
                update = unrot(m_hat / (v_hat.sqrt() + eps))
                p.add_((-lr * k * update).to(p.dtype))
                if matrix:
                    if "L" in state:
                        state["L"].lerp_(g @ g.T, (1 - bs) * k)
                    if "R" in state:
                        state["R"].lerp_(g.T @ g, (1 - bs) * k)
                    if refresh:
                        first = self.steps == 1 or not state.get("eig_done", False)
                        # in place: a captured step reads these buffers
                        if "L" in state:
                            Q, v = self._refresh(state["L"], state["QL"], state["v"], 0, first)
                            state["QL"].copy_(Q)
                            state["v"].copy_(v)
                        if "R" in state:
                            Q, v = self._refresh(state["R"], state["QR"], state["v"], 1, first)
                            state["QR"].copy_(Q)
                            state["v"].copy_(v)
                        state["eig_done"] = True
        if refresh and self.steps == 1 and torch.cuda.is_available():
            torch.cuda.empty_cache()  # hand the one-off eigh workspace back (the simulator allocates outside torch)
