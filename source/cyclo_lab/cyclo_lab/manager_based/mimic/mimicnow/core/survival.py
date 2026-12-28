# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/survival.py.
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

"""Zero-safe cumulative-product derivative without the native backward's host read."""
import torch


@torch.compile(fullgraph=True)
def _backward(q, alive, grad):
    before = torch.cat((torch.ones_like(alive[:1]), alive[:-1]), 0)
    carry = torch.zeros_like(q[0])
    out = []
    for t in range(q.shape[0] - 1, -1, -1):
        adjoint = grad[t] + carry
        out.append(adjoint * before[t])
        carry = adjoint * q[t]
    return torch.stack(out[::-1])


class _Cumprod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q):
        alive = torch.cumprod(q, 0)
        ctx.save_for_backward(q, alive)
        return alive

    @staticmethod
    def backward(ctx, grad):
        return _backward(*ctx.saved_tensors, grad)


def cumulative_survival(q):
    return _Cumprod.apply(q)
