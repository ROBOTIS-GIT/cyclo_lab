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

"""Train, play and evaluate the MimicNow tasks. One process: the wall-clock budget starts after the library is ready."""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

from .. import REPO_ROOT


def parse_cli(action, argv):
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-file", nargs="+", type=Path, help="Track these NPZ files instead of the task's")
    parser.add_argument("--num-envs", "--num_envs", type=int)
    parser.add_argument("--max-wall-seconds", type=float, default=900.0,
                        help="Training budget from the simulator launch to the saved policy (default: 900)")
    parser.add_argument("--checkpoint", type=Path, help="Play: policy file or run directory (default: the latest run)")
    parser.add_argument("--evaluate", action="store_true", help="Play: score each clip from its first frame")
    parser.add_argument("--play-steps", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.set_defaults(velocity_command=None)  # read by the shared playback loop
    add_launcher_args(parser)
    if "--physics" not in parser._option_string_actions:
        parser.add_argument("--physics", choices=("newton_mjwarp",))
    # Keep key=value overrides out of argparse's variable-length motion list.
    options, overrides = [], []
    for value in argv:
        (overrides if "=" in value and not value.startswith("-") else options).append(value)
    args, unknown = parser.parse_known_args(options)
    if unknown:
        parser.error(f"Unknown options: {' '.join(unknown)}; use agent.<setting>=<value> for learner settings")
    if action == "train" and (args.checkpoint or args.evaluate):
        parser.error("--checkpoint and --evaluate apply to play; MimicNow runs start from scratch")
    return args, overrides


def find_checkpoint(path, root):
    """``path`` if it is a file, else the policy of that run directory or of the latest run in ``root``."""
    if path is not None and path.is_file():
        return path.resolve()
    runs = [path] if path is not None else sorted((p for p in root.glob("*") if p.is_dir()), reverse=True)
    for run in runs:
        if (run / "final.pt").is_file():
            return (run / "final.pt").resolve()
        if timed := sorted(run.glob("at_*s.pt")):
            return timed[-1].resolve()
    raise FileNotFoundError(f"No MimicNow policy in {path or root}")


def load_checkpoint(path):
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("checkpoint_type") != "evaluation" or "architecture" not in checkpoint:
        raise ValueError(f"Expected a MimicNow policy checkpoint: {path}")
    return checkpoint


def train(env, args, settings, library, mjcf, output, start):
    from isaaclab_rl.entrypoints.common import dump_train_configs

    from cyclo_lab.manager_based.mimic._shared.export import export_sim2real_cfg
    from cyclo_lab.utils.export_git_state import export_git_state
    from cyclo_lab.utils.wandb_models import model_upload_run, upload_checkpoint

    from .core.train import train as run_training
    from .learner_cfg import training_args
    from .playback import Deployment
    from .simulator import simulator_class

    dump_train_configs(str(output), env.unwrapped.cfg, settings)
    export_sim2real_cfg(Deployment(env, settings), output)
    export_git_state(output, __file__)
    learner = training_args(settings, motion_dir=library, log_dir=output, max_wall_seconds=args.max_wall_seconds,
                            num_envs=env.unwrapped.num_envs)
    with model_upload_run(output, args.task) as upload:
        run_training(learner, simulator_class(env), mjcf, start)
        if upload is not None:
            upload_checkpoint(upload, output / "final.pt")
    print(f"[INFO] Trained policy: {output / 'final.pt'}", flush=True)


def evaluate(env, checkpoint, path, library, mjcf, output):
    from .core.evaluate import evaluate as run_evaluation
    from .simulator import simulator_class

    result = run_evaluation(checkpoint, library, simulator_class(env), mjcf, width=env.unwrapped.num_envs)
    result["checkpoint"] = str(path)
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, clip in result["per_clip_precise"].items():
        print(f"{name}: {'FAILED' if clip['failed'] else 'completed'} {clip['survived_steps']}/{clip['full_reference_steps']}"
              f" steps, body position error {100 * clip['body_position_rmse_m']:.1f} cm,"
              f" normalized return {clip['norm_return']:.3f}", flush=True)


def play(env, args, checkpoint, path, library, mjcf, motions):
    from cyclo_lab.manager_based.mimic._shared.export import export_actors, export_sim2real_cfg
    from cyclo_lab.manager_based.mimic._shared.motion_tracker import play as run_viewer

    from .playback import Playback

    env.reset()
    runner = Playback(env, checkpoint, library, mjcf)
    output = args.output or path.parent
    export_sim2real_cfg(runner, output)
    export_actors(runner, output / "exported")
    run_viewer(runner, args, "motion", motions)


def main(action, task, argv, *, family="mimicnow"):
    os.environ.setdefault("TORCHINDUCTOR_WORKER_START", "spawn")
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab.utils.version import standalone_importers_available
    from isaaclab_tasks.utils import resolve_task_config

    from cyclo_lab.manager_based.mimic._shared.motion_tracker import select_motions
    from cyclo_lab.manager_based.mimic._shared.tracking_contract import validate_native_cfg

    from .prepare import mjcf_path, prepare_library
    from .simulator import require_newton

    args, overrides = parse_cli(action, argv)
    root = REPO_ROOT / "logs" / family / task
    path = None if action == "train" else find_checkpoint(args.checkpoint, root)
    checkpoint = None if path is None else load_checkpoint(path)
    cfg, settings = resolve_task_config(
        task, "learner_cfg_entry_point", play_mode=action != "train",
        overrides=[*([f"physics={args.physics}"] if args.physics else []), *overrides],
    )
    require_newton(cfg)
    validate_native_cfg(cfg)
    motions, _ = select_motions(cfg, action, args)
    direct = action == "train" or args.evaluate  # The learner drives the scene and samples its own dynamics.
    if direct:
        cfg.events.physics_material = cfg.events.joint_home_offset_noise = None
    else:
        cfg.events.physics_material.params["evaluation"] = True
        cfg.events.joint_home_offset_noise = None
        ref = cfg.commands.reference_trajectory
        ref.reset_pose_noise, ref.reset_velocity_noise, ref.reset_joint_position_noise = {}, {}, (0.0, 0.0)
    if args.evaluate:
        cfg.scene.num_envs = min(args.num_envs or 4096, len(motions))
    elif args.num_envs is not None:
        cfg.scene.num_envs = args.num_envs
    urdf = cfg.scene.robot.spawn.asset_path
    mjcf, library = mjcf_path(urdf), prepare_library(motions, urdf)

    start = time.monotonic()
    args.task, args.physics = task, None
    args.require_kit = not standalone_importers_available()  # Otherwise Newton runs without Isaac Sim.
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    with launch_simulation(cfg, args):
        env = gym.make(task, cfg=cfg)
        try:
            if action == "train":
                output = args.output or root / stamp
                output.mkdir(parents=True)
                train(env, args, settings, library, mjcf, output, start)
            elif args.evaluate:
                evaluate(env, checkpoint, path, library, mjcf, args.output or path.parent / "play" / stamp)
            else:
                play(env, args, checkpoint, path, library, mjcf, motions)
        finally:
            env.close()
