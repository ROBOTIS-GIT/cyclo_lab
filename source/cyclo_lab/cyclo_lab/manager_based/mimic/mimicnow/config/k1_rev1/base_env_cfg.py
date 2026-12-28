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

"""K1 scene of the MimicNow tasks: BlinkMimic's robot and solver with MimicNow's nominal pose."""

from isaaclab.utils import configclass

from cyclo_lab.manager_based.mimic._shared.motion_library_env_cfg import K1MotionLibraryEnvCfg
from ...core.robot import DEFAULT_JOINT_POS


@configclass
class MimicNowLibraryEnvCfg(K1MotionLibraryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4320
        self.scene.robot.init_state.joint_pos = dict(DEFAULT_JOINT_POS)
        self.scene.contact_forces = None
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 500
