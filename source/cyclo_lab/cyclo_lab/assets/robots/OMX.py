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
# Author: Sunghyun Park

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from cyclo_lab.assets.robots import CYCLO_LAB_ASSETS_DATA_DIR

OMX_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{CYCLO_LAB_ASSETS_DATA_DIR}/robots/OMX/OMX.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            # Gravity on: the follower servos have no I gain (omx_f.ros2_control.xacro), so the real arm sags.
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=32,
            solver_velocity_iteration_count=1,
        ),
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Follower start pose from open_manipulator_bringup/config/omx_f_follower_ai/initial_positions.yaml.
        joint_pos={
            "joint1": 0.0,
            "joint2": -1.57,
            "joint3": 1.57,
            "joint4": 1.57,
            "joint5": 0.0,
            "gripper_joint_1": 0.0,
            "gripper_joint_2": 0.0,
        },
    ),
    # Effort limits are DYNAMIXEL stall torques: XL430-W250-T 1.5 N*m at 12 V, XL330-M288-T 0.52 N*m at 5 V.
    # Velocity limits follow the OMX-F URDF (4.8 rad/s).
    # Stiffness and damping were fitted on the real OMX: teleop recordings (2026-12-14) replayed in Isaac Lab.
    # Damping / stiffness 0.1 gives the follower's delay of about 0.1 s.
    # OMX.usd stores the same drive values, so the USD behaves the same when it is used on its own.
    # Joint limits in OMX.usd: joint2-5 use the follower servo position limits (omx_f.ros2_control.xacro);
    # joint1 keeps the URDF +-360 deg (multi-turn servo, no position limit); gripper 0-100 deg.
    actuators={
        "XL430": ImplicitActuatorCfg(
            joint_names_expr=["joint[1-3]"],
            joint_velocity_limit=4.8,
            joint_effort_limit=1.5,
            stiffness=10.0,
            damping=1.0,
        ),
        "XL330": ImplicitActuatorCfg(
            joint_names_expr=["joint[4-5]"],
            joint_velocity_limit=4.8,
            joint_effort_limit=0.52,
            stiffness=10.0,
            damping=1.0,
        ),
        # Gripper jaws: link6 is the motorized jaw (gripper_joint_1, DYNAMIXEL ID 16), link7 the gear jaw following it.
        # Gripper torque is bounded by the follower Current Limit (600 mA x 0.354 N*m/A).
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint_1"],
            joint_velocity_limit=4.8,
            joint_effort_limit=0.21,
            stiffness=10.0,
            damping=0.75,
        ),
        # gripper_joint_2 follows gripper_joint_1 through the PhysX mimic joint authored in OMX.usd.
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=["gripper_joint_2"],
            joint_velocity_limit=4.8,
            joint_effort_limit=0.21,
            stiffness=0.0,
            damping=0.0,
        ),
    },
)
"""Configuration of the OMX-F follower arm using implicit actuator models."""
