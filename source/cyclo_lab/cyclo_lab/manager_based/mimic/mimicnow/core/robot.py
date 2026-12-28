# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/robot.py.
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

"""ROBOTIS AI Sapiens K1 (23 DoF): joint order, tracked bodies, motors, nominal pose and action scale of the policy.

Shared by the K1 revisions; the asset definitions carry the same values (tests/mimicnow/test_core.py)."""

from __future__ import annotations

import re

ARMATURE_QC060 = 0.00564892
ARMATURE_QC080 = 0.01936542

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10 Hz
DAMPING_RATIO = 2.0


def _kp(arm):
    return arm * NATURAL_FREQ**2


def _kd(arm):
    return 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ


# Joint order of the reference motions and the policy (MJCF order).
JOINT_NAMES = [
    *(f"{side}_{j}_joint" for side in ("left", "right")
      for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")),
    "waist_yaw_joint",
    *(f"{side}_{j}_joint" for side in ("left", "right")
      for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")),
]
NUM_J = len(JOINT_NAMES)

# The anchor/root is the pelvis.
TRACKED_BODIES = [
    "pelvis",
    "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_roll_rubber_hand",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_roll_rubber_hand",
]  # fmt: skip
COM_BODY = "torso_link"  # its centre of mass is randomized

# Per-joint (effort limit, armature) by motor type.
_QC060, _QC080 = (47.277, ARMATURE_QC060), (96.864, ARMATURE_QC080)
JOINT_MOTORS = {k: _QC080 for k in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "waist_yaw")} | {
    k: _QC060 for k in ("ankle_roll", "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")}


def motor_of(joint_name: str) -> tuple[float, float]:
    key = joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")
    return JOINT_MOTORS[key]


def action_scale(joint_name: str) -> float:
    effort, arm = motor_of(joint_name)
    return 0.25 * effort / _kp(arm)


DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.3,
    ".*_knee_joint": 0.63,
    ".*_ankle_pitch_joint": -0.33,
    ".*_elbow_joint": 0.95,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


def default_joint_pos_list() -> list[float]:
    out = []
    for name in JOINT_NAMES:
        val = 0.0
        for pat, v in DEFAULT_JOINT_POS.items():
            if re.fullmatch(pat, name):
                val = v
        out.append(val)
    return out
