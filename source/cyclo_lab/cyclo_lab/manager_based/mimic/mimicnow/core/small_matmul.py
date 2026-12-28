# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/small_matmul.py.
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

"""Exact FP32 broadcast products for tiny-contraction matmuls in compiled code.

The learner's rotation/FK/goal code multiplies 3x3 matrices and 3-vectors with ``@``. Inside torch.compile those
become cuBLAS batched GEMV/GEMM calls (TF32 when globally enabled): thousands of tiny launches per actor graph that
cannot fuse with the surrounding pointwise work. ``enable`` (called by the trainer before compiling) registers an
Inductor decomposition that rewrites only FP32 ``mm``/``bmm`` whose contraction and output dims are tiny into
``(a[..., :, :, None] * b[..., None, :, :]).sum(-2)``, which Inductor fuses into Triton kernels. Every MLP GEMM
keeps its original kernel. A dedicated compile-cache tag keeps these compiled artifacts separate.
"""
import torch
from torch.fx.experimental.symbolic_shapes import statically_known_true

MAX_DIM = 4
CACHE_TAG = "small_matmul_elementwise_v1"
_enabled = False


def _small(*sizes):
    return all(statically_known_true(size <= MAX_DIM) for size in sizes)


def _wrap(original, rewrite):
    def decomposition(*args, **kwargs):
        if not kwargs.get("out_dtype") and rewrite is not None:
            result = rewrite(*args)
            if result is not NotImplemented:
                return result
        return original(*args, **kwargs)
    return decomposition


def _mm(a, b):
    # (M, K) @ (K, N); M is a flattened batch and may be large.
    if a.dtype != torch.float32 or b.dtype != torch.float32 or not _small(a.shape[1], b.shape[1]):
        return NotImplemented
    return (a.unsqueeze(2) * b.unsqueeze(0)).sum(1)


def _bmm(a, b):
    # (B, M, K) @ (B, K, N)
    if a.dtype != torch.float32 or b.dtype != torch.float32 or not _small(a.shape[1], a.shape[2], b.shape[2]):
        return NotImplemented
    return (a.unsqueeze(-1) * b.unsqueeze(1)).sum(2)


def enable():
    global _enabled
    if _enabled:
        return
    from torch._inductor import decomposition
    aten = torch.ops.aten
    for op, rewrite in ((aten.mm.default, _mm), (aten.bmm.default, _bmm)):
        decomposition.decompositions[op] = _wrap(decomposition.decompositions[op], rewrite)
    decomposition.fast_random_decomps.cache_clear()
    torch.compiler.config.cache_key_tag = CACHE_TAG
    _enabled = True
