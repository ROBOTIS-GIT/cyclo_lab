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

"""MimicNow's training options as an Isaac Lab agent configuration (``agent.<option>=<value>``)."""

from argparse import Namespace

from .core.config import parse_args

# Set by the command line, not by agent.* overrides.
COMMAND_LINE = ("motion_dir", "log_dir", "max_wall_seconds", "num_envs")


def learner_cfg():
    return {name: value for name, value in vars(parse_args(["--motion_dir", ""])).items() if name not in COMMAND_LINE}


def training_args(cfg, *, motion_dir, log_dir, max_wall_seconds, num_envs):
    if unknown := cfg.keys() - learner_cfg().keys():
        raise ValueError(f"Unknown learner options: {', '.join(sorted(unknown))}")
    return Namespace(**cfg, motion_dir=str(motion_dir), log_dir=str(log_dir), max_wall_seconds=max_wall_seconds,
                     num_envs=num_envs)
