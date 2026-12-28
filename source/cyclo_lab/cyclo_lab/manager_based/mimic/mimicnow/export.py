# Copyright 2026 ROBOTIS CO., LTD.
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

"""Deployment contract and ONNX wrapper of a MimicNow policy: BlinkMimic's inputs, outputs and schema."""

from pathlib import Path

from cyclo_lab.manager_based.mimic.blinkmimic.export import FlatPolicy
from cyclo_lab.manager_based.mimic.blinkmimic.observation_spec import observation_config

from .core.robot import NUM_J

DYNAMIC_BATCH = True
LICENSE_FILE = Path(__file__).with_name("LICENSE.mimicnow")


def commands(encoder):
    return {}


def actor_contract(runner, encoder):
    return {
        "blinkmimic": dict(
            schema="cyclo.blinkmimic.csv.v1",
            **observation_config(runner.cfg["hist"], runner.cfg["goal_frames"], NUM_J),
            input_name="observations",
            normalization_in_onnx=True,
            reference_skip_in_onnx=True,
            imu_frame="pelvis",
            motion_fps=1 / runner.bridge.step_dt,
            reference_velocity="central_difference",
        )
    }


def actor_module(runner, encoder):
    return FlatPolicy(runner.policy), "observations"
