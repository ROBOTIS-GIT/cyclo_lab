# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/fp8.py.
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

"""FP8 tensor-core Linear layers (forward and input gradient), bf16 weight gradients.

At the world model's 2048-wide shapes FP8 GEMMs run ~3.4x faster than bf16. Activations use per-tensor e4m3
scales, incoming gradients per-tensor e5m2 scales; weights are quantized with per-tensor scales. Weight gradients
stay bf16 (from the saved bf16 input), so trainable layers keep full-precision updates. Only Linear layers with
in/out widths divisible by 16 are converted; parameter names and checkpoints are unchanged.

Converted layers run FP8 only inside ``active()`` (read when a graph is traced or captured): the world model in the
actor's imagined rollouts and in its own training windows, the policy inside the actor graph; collection and
evaluation stay bf16 / fp32. Weights that stay fixed during a graph replay are quantized once per replay with
``prepare()``; the cached tensors are updated in place so compiled code keeps its inputs.
"""
from contextlib import contextmanager

import torch
import torch.nn as nn

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
E4M3_MAX, E5M2_MAX = torch.finfo(E4M3).max, torch.finfo(E5M2).max
ENABLED = False
_LAYERS = []  # converted layers, for prepare()


@contextmanager
def active(on=True):
    """Run converted layers in FP8 while tracing/capturing inside this block."""
    global ENABLED
    previous, ENABLED = ENABLED, on
    try:
        yield
    finally:
        ENABLED = previous


def _quantize_eager(x, dtype, maximum):
    scale = (x.abs().amax().float() / maximum).clamp_min(1e-12)
    return (x.float() / scale).to(dtype), scale


_quantize = _quantize_eager


def compile_quantization():
    """Fuse the per-call quantization (amax, scale, cast) into one compiled kernel per shape."""
    global _quantize
    import torch._dynamo
    # One graph per dtype/autocast state with dynamic shapes; many call sites share it.
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)
    _quantize = torch.compile(_quantize_eager, dynamic=True)


class _FP8Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, cache=None):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).to(torch.bfloat16)
        x8, sx = _quantize(x2, E4M3, E4M3_MAX)
        w8, sw = _quantize(weight, E4M3, E4M3_MAX) if cache is None else cache[:2]
        y = torch._scaled_mm(x8, w8.t(), scale_a=sx, scale_b=sw,
                             bias=None if bias is None else bias.to(torch.bfloat16), out_dtype=torch.bfloat16)
        ctx.save_for_backward(x2 if weight.requires_grad else None, weight)
        ctx.shape, ctx.has_bias, ctx.cache = shape, bias is not None, cache
        return y.reshape(*shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        x2, weight = ctx.saved_tensors
        g2 = grad.reshape(-1, grad.shape[-1])
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            g8, sg = _quantize(g2, E5M2, E5M2_MAX)
            # mat2 must be column-major: transpose of a row-major (in, out) copy.
            wt8, sw = _quantize(weight.t().contiguous(), E4M3, E4M3_MAX) if ctx.cache is None else ctx.cache[2:]
            grad_x = torch._scaled_mm(g8, wt8.t(), scale_a=sg, scale_b=sw, out_dtype=torch.bfloat16).reshape(ctx.shape)
        if ctx.needs_input_grad[1]:
            grad_w = (g2.to(torch.bfloat16).t() @ x2).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = g2.float().sum(0).to(weight.dtype)
        return grad_x, grad_w, grad_b, None


class FP8Linear(nn.Linear):
    def forward(self, x):
        if not ENABLED:
            return super().forward(x)
        return _FP8Matmul.apply(x, self.weight, self.bias, getattr(self, '_fp8_cache', None))

    @torch.no_grad()
    def prepare(self):
        """Quantize the (frozen) weight once: forward copy and transposed copy for the input gradient."""
        w8, sw = _quantize(self.weight, E4M3, E4M3_MAX)
        wt8, swt = _quantize(self.weight.t().contiguous(), E4M3, E4M3_MAX)
        cache = getattr(self, '_fp8_cache', None)
        if cache is None:
            self._fp8_cache = (w8, sw, wt8, swt)
        else:
            for dst, src in zip(cache, (w8, sw, wt8, swt)):
                dst.copy_(src)


def prepare(module=None):
    """Refresh weight caches of the converted layers whose weights are frozen right now, or of all converted layers
    of ``module``: call at the start of a captured graph whose weights stay fixed during the replay (gradients of
    trainable weights stay bf16)."""
    layers = _LAYERS if module is None else [m for m in module.modules() if isinstance(m, FP8Linear)]
    for layer in layers:
        if module is not None or not layer.weight.requires_grad:
            layer.prepare()


def convert(module):
    """Switch eligible nn.Linear layers of ``module`` to FP8Linear in place; returns the count."""
    count = 0
    for layer in module.modules():
        if type(layer) is nn.Linear and layer.in_features % 16 == 0 and layer.out_features % 16 == 0:
            layer.__class__ = FP8Linear
            _LAYERS.append(layer)
            count += 1
    return count
