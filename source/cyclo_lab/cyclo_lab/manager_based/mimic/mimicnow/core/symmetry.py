# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/symmetry.py.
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

"""Left-right (sagittal-plane) mirror maps for the policy inputs and actions.

Reflection y -> -y: joints swap left/right, and roll and yaw joints change sign (pitch, knee and elbow keep it);
polar vectors in a body or heading frame negate y, angular velocities (axial vectors) negate x and z, and a
rotation matrix becomes M R M with M = diag(1, -1, 1). The maps are checked against the dataset's own mirrored clips
(``X`` vs ``X_M``). They make the policy exactly reflection-equivariant (networks.Policy.set_symmetric):
pi(M o, M g) = M pi(o, g), so a clip and its mirror twin share their skill.
"""
import torch

from .mdp import OBS_DIM
from .motion import goal_dim
from .robot import JOINT_NAMES, NUM_J


def _joint_maps():
    perm, sign = [], []
    for name in JOINT_NAMES:
        other = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
        perm.append(JOINT_NAMES.index(other))
        sign.append(-1. if ("_roll_" in name or "_yaw_" in name) else 1.)
    return perm, sign


JOINT_PERM, JOINT_SIGN = _joint_maps()
VEC = (1., -1., 1.)       # polar vector (position, linear velocity, gravity)
AXIAL = (-1., 1., -1.)    # axial vector (angular velocity)
ROT6 = (1., -1., -1., 1., 1., -1.)  # first two columns of M R M, flattened row-major (mat_to_6d)


class Mirror:
    """Index/sign maps of the observation, the goal (``goal_frames`` frames) and the action, on ``device``."""

    def __init__(self, goal_frames, device):
        J = list(range(NUM_J))
        jp = lambda off: [off + JOINT_PERM[i] for i in J]  # noqa: E731
        js = list(JOINT_SIGN)
        # Observation: q - q0, qd, body angular velocity (3), body gravity (3), previous action, rel rot (6).
        obs_perm = jp(0) + jp(NUM_J) + list(range(2 * NUM_J, 2 * NUM_J + 6)) + jp(2 * NUM_J + 6) + list(range(3 * NUM_J + 6, OBS_DIM))
        obs_sign = js + js + list(AXIAL) + list(VEC) + js + list(ROT6)
        # Goal frame: dp (3), rot (6), v (3), w (3), q, qd * 0.1.
        g_perm = [0, 1, 2] + list(range(3, 9)) + [9, 10, 11] + [12, 13, 14] + jp(15) + jp(15 + NUM_J)
        g_sign = list(VEC) + list(ROT6) + list(VEC) + list(AXIAL) + js + js
        assert len(obs_perm) == OBS_DIM and len(g_perm) == 15 + 2 * NUM_J
        G = len(g_perm)
        goal_perm = [k * G + i for k in range(goal_frames) for i in g_perm]
        g_sign = g_sign * goal_frames
        assert len(goal_perm) == len(g_sign) == goal_dim(goal_frames)
        t = lambda x, dt=torch.long: torch.tensor(x, device=device, dtype=dt)  # noqa: E731
        self.obs_perm, self.obs_sign = t(obs_perm), t(obs_sign, torch.float32)
        self.goal_perm, self.goal_sign = t(goal_perm), t(g_sign, torch.float32)
        self.act_perm, self.act_sign = t(JOINT_PERM), t(JOINT_SIGN, torch.float32)
