^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cyclo_lab
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

3.5.0 (2026-12-28)
------------------
* Added MimicNow tasks for K1 Rev.1, Rev.2 and Rev.3 on Newton MJWarp: world-model motion tracking within a wall-clock budget, with training, playback, clip evaluation and ONNX export in the BlinkMimic deployment contract.
* Added the MimicNow learner adapted from wangyenjen/MimicNow (``mimic/mimicnow/core``) with its Apache-2.0 license.
* Contributors: Eunsung Kim

3.4.0 (2026-12-24)
------------------
* Updated the AI WORKER SG2 and BG2 grippers from four to six joints per hand.
  Hard tips remain the default. Separate soft-tip USD assets are available for both models.
* Restored mimic joint compliance on the standard and soft-tip grippers to improve grasp stability.
* Updated BG2 Pick & Place gripper commands and Reach fingertip names for the new linkage.
* Contributors: Doyeon Lee, Taehyeong Kim

3.3.0 (2026-12-11)
------------------
* Added K1 Rev.3 tasks and motions for Velocity, BeyondMimic, SuperMimic, and BlinkMimic.
* Contributors: Kiwoong Park

3.2.2 (2026-12-09)
------------------
* Improved BlinkMimic training speed and GPU memory usage for large motion libraries.
* Moved BlinkMimic exploration probes to a separate evaluation process.
* Added optional critic value bounds and Newton CCD workspace limits.
* Contributors: Kiwoong Park

3.2.1 (2026-11-30)
------------------
* Updated the BlinkMimic submodule pointer to include CUDA graph warmup stream reuse.
* Contributors: Kiwoong Park

3.2.0 (2026-11-25)
------------------
* Added native SuperMimic and BlinkMimic motion tracking with training, checkpoint resume,
  playback, and export of ONNX policies and ``sim2real.yaml`` deployment settings.
* Added K1 Rev.2 tasks for Velocity, BeyondMimic, SuperMimic, and BlinkMimic.
  The K1 motion conversion and replay tools now default to Rev.2 and accept ``--robot k1_rev1`` for Rev.1.
* Contributors: Kiwoong Park

3.1.0 (2026-11-17)
------------------
* Added an HX5-D20 fingertip tactile sensor (HandTactile) that turns PhysX contacts into 3x3 readings per fingertip pad, laid out like the real hand's sensors, with a fingertip overlay and a heatmap window per hand.
* Added a hand tactile demo (scripts/demos/sensors/hand_tactile.py) that presses each fingertip without hardware.
* Added Cyclo-Bringup-FFW-SH5-Tactile-v0, the FFW-SH5 bringup task with tactile sensors on both hands for VR teleoperation.
* Contributors: Sunghyun Park

3.0.0 (2026-11-13)
------------------
* Migrated to Isaac Lab 3.0 and Isaac Sim 6.2, with a locked Python environment in Docker.
* Added Newton backend support for K1 locomotion and Mimic tasks alongside Isaac Sim PhysX.
* Migrated actuator limits, articulation state access, reset events, and RTX LiDAR integration to the updated APIs.
* Aligned reinforcement learning entrypoints with Isaac Lab 3.0, preserving checkpoint resume, Sim2Real configuration export, and single-file ONNX export.
* Updated the IsaacLab-Arena integration to a pinned upstream main commit for the Lab 3.0 migration.
* Preserved legacy K1 motion NPZ compatibility and ROS XYZW quaternion conventions.
* Contributors: Kiwoong Park, Taehyeong Kim

2.2.1 (2026-11-10)
------------------
* Add standalone HX5-D20 (rev2) left and right hand assets, converted from the official robotis_hand 1.0.2 description.
* Add HX5_D20_LEFT_CFG and HX5_D20_RIGHT_CFG. The hand base is fixed by default; set fix_root_link=False to free it.
* Contributors: Sunghyun Park

2.2.0 (2026-10-29)
------------------
* Replaced direct DDS bindings with ROS2-compatible Zenoh transport for
  simulation bringup and existing Sim2Real interfaces.
* Added common manager-based bringup, robot specifications, state publishers,
  and operator camera views for FFW-SH5 and FFW-SG2.
* Added an FFW-SG2 task using the upstream IsaacLab-Arena Galileo
  pick-and-place scene.
* Added an empty 5 m Robotis showroom with randomized local wall backgrounds
  and SG2 mobile-base control.
* Improved Sim2Real recording diagnostics, incremental HDF5 flushing, action
  conversion, and timestamp-based LeRobot resampling.
* Added packaged snack-object assets and corrected legacy object material
  references to use portable relative paths.
* Contributors: Taehyeong Kim

2.1.3 (2026-10-07)
------------------
* AIW Base movement: Corrected wheel limits, collisions, and articulation root settings that interfered with movement. Separated steering and wheel drive control.
* AIW Mass properties: Corrected mass, center of mass, and inertia to match the reference URDF. Stored these values in the USD and removed the Python overrides.
* AIW Cameras: Added wrist RGB/depth configuration, preserved USD mounting poses, and enabled previously disabled wrist image DDS publishing.
* AIW LiDAR: Fixed missing scan returns by updating the RTX profile and point cloud reader for both sensors.
* AIW Grippers: Disabled follower-joint stiffness and damping to prevent conflicts with mimic constraints.
* Contributors: Sunghyun Park

2.1.2 (2026-09-17)
------------------
* Updated the ``ai_sapiens`` submodule to ``611a070`` for the revised K1
  URDF/MJCF inertial properties and mesh assets.
* Preserved the existing K1 joint names and transforms while updating the
  robot mass, centers of mass, and inertia tensors.
* Contributors: Kiwoong Park

2.1.1 (2026-09-16)
------------------
* Applied the configured RSL-RL action clipping to exported ONNX policy outputs
  so deployment uses the same action bounds as the simulation wrapper.
* Preserved unclipped exports when ``clip_actions`` is ``None`` and left
  recurrent state outputs unchanged. Existing policies require re-exporting.
* Contributors: Kiwoong Park

2.1.0 (2026-08-26)
------------------
* Unified real-world and simulation task packages under
  ``cyclo_lab.manager_based`` while preserving all existing Gym task IDs.
* Updated Python package discovery for manager-based task subpackages.
* Stabilized the Isaac Sim 5.1 Docker dependency installation.
* Aligned the RSL-RL, SB3, SKRL, and RL-Games training paths with IsaacLab 2.3.
* Contributors: Taehyeong Kim

2.0.4 (2026-08-24)
------------------
* Regenerated the K1 Rev.1 dance motion datasets to match the current URDF
  joint and body layout.
* Contributors: Kiwoong Park

2.0.3 (2026-08-13)
------------------
* Updated the K1 ankle pitch and roll actuators to use their per-actuator
  armature, stiffness, and damping values without closed-loop doubling.
* Contributors: Kiwoong Park

2.0.2 (2026-07-24)
------------------
* Updated the K1 ankle pitch actuator configuration to use the Q80 actuator.
* Added nominal joint positions to the sim-to-real configuration export.
* Updated the ``ai_sapiens`` submodule pointer.
* Contributors: Kiwoong Park

2.0.1 (2026-07-22)
------------------
* Updated the ``ai_sapiens`` submodule pointer.
* Contributors: Woojin Wie

2.0.0 (2026-06-26)
------------------
* Renamed the extension package from ``robotis_lab`` to ``cyclo_lab``.
* Added AI Sapiens K1 Rev.1 robot asset configuration.
* Added K1 Rev.1 locomotion and mimic tracking task configurations.
* Added K1 Rev.1 dance motion datasets.
* Added motion conversion and kinematics-only replay tools.
* Added ``ai_sapiens`` as a third-party submodule.
* Contributors: Woojin Wie, Woojae Lee, Kiwoong Park

1.2.1 (2026-06-02)
------------------
* Added swerve odometry calculation.
* Updated `/odom` publishing in SH5 DDS bringup.
* Contributors: Howon Kim

1.2.0 (2026-05-28)
------------------
* Updated FFW_SH5.usd for visualize simulation
* Added SH5 robot configuration for swerve base, lift, arms, hands, and head actuators.
* Added environment helpers for Simple Warehouse spawning and graspable card boxes.
* Added swerve drive inverse kinematics helper for converting `cmd_vel` into wheel commands.
* Added SH5 DDS bringup using the DDS SDK for robot command input and state publishing.
* Contributors: Howon Kim, Bosung Kwon

1.1.0 (2025-12-15)
------------------
Added
^^^^^
* FFW_SG2 Sim2Real Imitation Learning Pipeline:
    * Implemented full sim2real pipeline for FFW_SG2 dual-arm humanoid robot
    * Added ``ffw_sg2_sdk.py`` DDS SDK for real robot teleoperation and state publishing
    * Created pick-and-place task environment with dual-arm support (``FFW_SG2/pick_place/``)
    * Implemented MDP components: observations, terminations, and event handlers for pick-and-place task
    * Added support for data recording, sub-task annotation, action conversion, and LeRobot dataset export
* New 3D Object Assets:
    * brush_ring, pliers_ring, scissors_ring, screw_driver_ring, silicone_tube_ring, tooth_brush
    * plastic_basket2, robotis_net_table
    * background_cube for visual domain randomization
    * Added corresponding texture files (AO, normal, diffuse maps) for all new objects
* Documentation:
    * Updated README with inference command for simulation
    * Updated keyboard control instructions for FFW_SG2 robot including joystick button mappings

Fixed
^^^^^
* Actuator Configuration Improvements:
    * Tuned actuator parameters (stiffness, damping, effort limits) for FFW_SG2, FFW_BG2, and OMY robots for improved simulation-to-real transfer
    * Split arm actuators into motor-specific groups (DY_80, DY_70, DP-42) matching real hardware specifications
    * Adjusted solver iteration counts for better physics stability
* Updated FFW_BG2.usd, FFW_SG2.usd, and OMY.usd for enhanced simulation fidelity
* Renamed camera references from ``cam_head_left`` to ``cam_head`` for consistency
* Updated ``robotis_dds_python`` submodule to latest version

* Contributors: Taehyeong Kim

1.0.0 (2025-11-17)
------------------
### Added
* Added comprehensive Docker containerization for consistent development environment
* Docker Infrastructure:
    * Created `Dockerfile.base` based on NVIDIA Isaac Sim container image
    * Implemented multi-stage build with Isaac Lab and Cyclo Lab integration
    * Added `docker-compose.yaml` with volume management for caches, logs, and datasets
    * Created `container.sh` management script with build, start, enter, stop, clean, and logs commands
    * Implemented X11 forwarding support for GUI applications through `x11.yaml`
    * Added `entrypoint.sh` for runtime symbolic link setup
    * Configured `.dockerignore` files to optimize build context
* Dependencies Installation:
    * Automated CycloneDDS build and installation from third_party submodule
    * Integrated robotis_dds_python installation from third_party submodule
    * Created separate Python virtual environment for LeRobot with version 0.3.3
    * Installed Isaac Lab and all required dependencies
* Container Features:
    * Volume persistence for Isaac Sim caches, logs, and data
    * Bind mounts for source code, scripts, datasets, and third_party submodules
    * GPU acceleration support via NVIDIA Container Toolkit
    * Bash history preservation across container sessions
    * Pre-configured environment variables and command aliases
    * Network host mode for seamless communication
* Configuration:
    * Added `.env.base` for centralized environment configuration
    * Support for Isaac Sim 5.1.0 as default version
    * Customizable paths and container naming

* Contributors: Taehyeong Kim

0.2.2 (2025-11-14)
------------------
### Fixed
* Resolved a problem where the initial pose for the pick-and-place task using the FFW_BG2 model was not being applied correctly.
* Addressed an issue where the gripper could not grasp objects due to the mimic joint configuration, and updated the gripper setup accordingly.
* Contributors: Taehyeong Kim

0.2.1 (2025-11-13)
------------------
### OMY Reach Sim2Real Reinforcement Learning Pipeline
* Refactored OMY reach policy inference code to use DDS for joint state handling and trajectory publishing
* Removed ROS 2 dependency by integrating robotis_dds_python library for direct communication

### Documentation Update
* Renamed ReleaseNote.md to CHANGELOG.rst for better standardization and readability.

0.2.0 (2025-10-28)
------------------
### OMY Sim2Real Imitation Learning Pipeline
* Sim2Real Pipeline Implementation:
    * Task Recording: Added functionality to record demonstrations for the OMY plastic bottle pick-and-place task in simulation.
    * Sub-task Annotation: Introduced annotation tools for splitting demonstrations into meaningful sub-tasks, improving policy learning efficiency.
    * Action Representation Conversion: Converted control commands from joint-space to IK-based end-effector pose commands for better real-world transfer.
    * Data Augmentation: Added augmentation techniques to increase dataset diversity and enhance policy generalization.
    * Dataset Conversion: Integrated data conversion to the LeRobot dataset format, enabling compatibility with LeRobot’s training framework.
* ROS 2 Integration:
    * Modified to receive the leader’s /joint_trajectory values using the robotis_dds_python library without any ROS 2 dependency.

0.1.2 (2025-07-29)
------------------
### FFW BG2 Pick-and-Place Imitation Learning Environment
Built an imitation learning environment for cylindrical rod pick-and-place using the FFW BG2 robot.

* Implemented the full pipeline:
    * Data recording
    * Sub-task annotation
    * Data augmentation
    * Training

Enabled observation input support for right_wrist_cam and head_cam.
Fixed the issue with OMY STACK task not functioning correctly.
Performed parameter tuning and code cleanup for OMY Reach task's Sim2Real code (no functional issues, just improvements).

0.1.1 (2025-07-16)
------------------
### Sim2Real Deployment Support Added
* Developed Sim2Real deployment pipeline for the OMY Reach task.
* Enabled running policies trained in Isaac Sim on real-world OMY robots.
* Provided detailed usage instructions and demonstration videos in the README.
* Refactored folder structure for source and scripts to improve maintainability.

0.1.0 (2025-07-01)
------------------
### Initial Release
* Developed as an external package for Isaac Lab
* Verified compatibility with the following environments:
    * Isaac Sim 4.5.0 and 5.0.0
    * Isaac Lab 2.1.0 and feature/isaacsim_5_0 branch
* Introduced simulation environments for reinforcement learning and imitation learning, featuring two Robotis robots:
    * OMY
    * FFW
* Enables users to conduct training and research using Robotis robots with Isaac Lab, including full support for custom tutorials in reinforcement and imitation learning scenarios.
