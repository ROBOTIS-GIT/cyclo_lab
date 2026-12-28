# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/ordered_target_kernel.py.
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

"""Forward-only ordered lambda-return for detached critic targets.

One lane follows one batch element backwards through time. Disable FMA to
preserve the reference FP32 multiply/add boundaries instead of relaxing gates.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _targets(R,D,V,O,B:tl.constexpr,H:tl.constexpr,GAMMA:tl.constexpr,LAM:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    value=tl.load(V+H*B+i,i<B,other=0)
    for j in tl.static_range(H):
        t=H-1-j
        reward=tl.load(R+t*B+i,i<B,other=0)
        done=tl.load(D+t*B+i,i<B,other=0)
        following=tl.load(V+(t+1)*B+i,i<B,other=0)
        discount=GAMMA*(1.-done)
        boot=(1.-LAM)*following+LAM*value
        value=reward+discount*boot
        tl.store(O+t*B+i,value,i<B)


def ordered_lambda_targets(rewards,dones,values,gamma,lam):
    if rewards.ndim!=2 or dones.shape!=rewards.shape or values.shape!=(rewards.shape[0]+1,rewards.shape[1]):
        raise ValueError('Expected H,B rewards/dones and H+1,B values')
    if any(t.dtype!=torch.float32 or not t.is_cuda or not t.is_contiguous() for t in (rewards,dones,values)):
        raise ValueError('Ordered targets require contiguous CUDA FP32 inputs')
    if torch.is_grad_enabled() and any(t.requires_grad for t in (rewards,dones,values)):
        raise ValueError('Critic targets must be explicitly detached/no_grad')
    h,b=rewards.shape;out=torch.empty_like(rewards)
    _targets[(triton.cdiv(b,128),)](rewards,dones,values,out,b,h,gamma,lam,128,enable_fp_fusion=False)
    return out
