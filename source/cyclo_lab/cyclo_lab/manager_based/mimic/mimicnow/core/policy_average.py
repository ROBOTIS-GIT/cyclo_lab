# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/policy_average.py.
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

"""Exponential moving average of the policy weights: the hand-in policy."""
import copy

import torch


class PolicyAverage:
    """EMA of ``policy``'s parameters with per-update ``decay``; before ``start_seconds`` of process time the average
    copies the live policy. Normalizers and other buffers are not averaged: ``inference_policy`` copies the live ones."""

    def __init__(self, policy, decay, start_seconds):
        if not 0 <= decay < 1 or start_seconds < 0:
            raise ValueError("Policy average needs decay in [0, 1) and a nonnegative start time")
        self.module = copy.deepcopy(policy).requires_grad_(False)
        self.decay, self.start_seconds = decay, start_seconds
        self.updates, self.averaged_updates = 0, 0
        self.parameters = list(self.module.parameters())

    @torch.no_grad()
    def update_gated(self, policy, cumulative_process_seconds, finite):
        """Device-gated update: a skipped (nonfinite) actor step leaves the average unchanged.

        Host counters count attempts, since reading ``finite`` would synchronize."""
        copy_live = self.updates == 0 or cumulative_process_seconds < self.start_seconds
        weight = finite.float() * (1. if copy_live else 1 - self.decay)
        for average, source in zip(self.parameters, policy.parameters()):
            average.lerp_(source, weight)
        self.averaged_updates += 0 if copy_live else 1
        self.updates += 1

    @torch.no_grad()
    def inference_policy(self, policy):
        """The averaged policy with the live policy's buffers (input normalizers, static joint buffers)."""
        buffers = dict(policy.named_buffers())
        for name, value in self.module.named_buffers():
            value.copy_(buffers[name])
        return self.module
