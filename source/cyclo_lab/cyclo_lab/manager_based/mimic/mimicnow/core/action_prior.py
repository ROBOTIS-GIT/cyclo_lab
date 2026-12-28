# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/action_prior.py.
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

"""Reference action prior: the policy outputs a residual on top of the PD action that tracks the reference
(q_ref - q_0 + rho * kd / kp * qd_ref) / action_scale; all public policy outputs are total actions."""
import torch
from torch import nn


class ReferenceActionPrior(nn.Module):
    def __init__(self, mode="off", rho=0.):
        super().__init__()
        if mode not in ("off", "reference_pd") or rho not in (0., .25, .5):
            raise ValueError("Preregistered modes: off; reference_pd with rho=0, 0.25 or 0.5")
        if mode == "off" and rho != 0:
            raise ValueError("Off mode requires rho=0; rho=0 alone does not disable the prior")
        self.mode, self.rho = mode, rho
        if mode == "reference_pd":
            from .robot import JOINT_NAMES, _kd, _kp, action_scale, default_joint_pos_list, motor_of
            self.register_buffer("default_q", torch.tensor(default_joint_pos_list(), dtype=torch.float32))
            self.register_buffer("alpha", torch.tensor([action_scale(n) for n in JOINT_NAMES], dtype=torch.float32))
            self.register_buffer("kd_over_kp", torch.tensor([_kd(motor_of(n)[1]) / _kp(motor_of(n)[1])
                                                           for n in JOINT_NAMES], dtype=torch.float32))

    def from_reference(self, q, qd):
        return (q.float() - self.default_q + self.rho * self.kd_over_kp * qd.float()) / self.alpha

    def forward(self, residual, raw_goal):
        if self.mode == "off":
            return residual
        # Out-of-place decoding preserves the original raw goal and its normalizer.
        n = self.alpha.numel()
        reference_velocity = raw_goal[..., 15 + n:15 + 2 * n].float() * 10.
        prior = self.from_reference(raw_goal[..., 15:15 + n], reference_velocity)
        return prior + residual.float()
