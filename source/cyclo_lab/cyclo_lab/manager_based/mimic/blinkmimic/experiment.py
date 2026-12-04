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
# Author: Kiwoong Park

"""BlinkMimic settings and evaluation for an Isaac tracking run."""

from .evaluation import probe_world_count, run_training_probe_if_due as training_probe, write_evaluation_report as evaluate
from .training.runner import BlinkCfg, IsaacBlinkMimicRunner as Runner

__all__ = ["Runner", "restore_config", "configure_learner", "configure_environment", "training_probe", "evaluate"]


def configure_environment(cfg, action, args, settings=None):
    cfg.probe_num_envs = 0
    cfg.commands.reference_trajectory.no_body_cache = settings.no_body_cache if settings is not None else False
    if (action == "train" and settings is not None and settings.eprobe_every > 0
            and cfg.events.physics_material is not None):
        reference = cfg.commands.reference_trajectory
        cfg.probe_num_envs = probe_world_count(
            (reference.trajectory_file, *reference.additional_motions), settings.eprobe_max
        )
        cfg.scene.num_envs += cfg.probe_num_envs
        if cfg.terminations.time_out is not None:
            from .training.probe import training_time_out
            cfg.terminations.time_out.func = training_time_out
    if action != "train" and cfg.events.physics_material:
        cfg.events.physics_material.params["evaluation"] = True
        cfg.events.joint_home_offset_noise = None
        ref = cfg.commands.reference_trajectory
        ref.reset_pose_noise = {}
        ref.reset_velocity_noise = {}
        ref.reset_joint_position_noise = (0.0, 0.0)
    if args.evaluate or args.probe_report:
        cfg.terminations.time_out = None


def restore_config(saved):
    return BlinkCfg(**saved)


def configure_learner(settings, args, bundle):
    if settings.eprobe_max < 0:
        raise ValueError("agent.eprobe_max must be nonnegative (0: no limit)")
    if settings.amp not in ("none", "bf16"):
        raise ValueError("agent.amp must be 'none' or 'bf16'")
    for name in ("pi_opt", "wm_opt"):
        if getattr(settings, name) not in ("adam", "muon"):
            raise ValueError(f"agent.{name} must be 'adam' or 'muon'")
    if bundle and args.world_model_checkpoint:
        settings.wm_hidden = restore_config(bundle["cfg"]).wm_hidden
    if min(settings.wm_batch, settings.pi_batch, settings.wm_batches, settings.horizon, settings.hist) < 1:
        raise ValueError("BlinkMimic batch sizes, horizons and history must be positive")
    if settings.utd <= 0 or not 2 <= settings.wm_window <= settings.buffer_steps:
        raise ValueError("Invalid BlinkMimic update rate or world-model window")
    return settings
