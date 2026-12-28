# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/actor_optimizer.py.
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

"""Actor parameter groups (motion encoder at a reduced learning rate) and learning-rate updates."""
import math

import torch


def actor_param_groups(policy, lr, encoder_lr_multiplier):
    """Two parameter groups: the motion encoder at ``lr x encoder_lr_multiplier``, everything else at ``lr``.
    ``lr_scale`` keeps the ratio when ``set_optimizer_lr`` changes the base rate."""
    if not math.isfinite(encoder_lr_multiplier) or encoder_lr_multiplier <= 0:
        raise ValueError('Encoder LR multiplier must be finite and positive')
    encoder = list(policy.enc.parameters())
    ids = {id(p) for p in encoder}
    other = [p for p in policy.parameters() if id(p) not in ids]
    return [{'params': encoder, 'lr': lr * encoder_lr_multiplier, 'lr_scale': encoder_lr_multiplier},
            {'params': other, 'lr': lr, 'lr_scale': 1.}]


def set_optimizer_lr(optimizer, base_lr):
    """Preserve group ratios and existing tensor-LR storage addresses."""
    for group in optimizer.param_groups:
        value = base_lr * group.get('lr_scale', 1.)
        if isinstance(group['lr'], torch.Tensor):
            group['lr'].fill_(value)
        else:
            group['lr'] = value
