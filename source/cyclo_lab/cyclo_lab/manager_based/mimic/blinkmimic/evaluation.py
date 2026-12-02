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

"""Evaluate the deployed EMA policy on deterministic reference segments in Isaac."""

from datetime import datetime
import json

import torch

from .. import REPO_ROOT
from .core.sampling_bins import ProbeCycle


def evaluation_segments(ends, *, tiles=False, lead=0):
    """Stable clip order shared by the parent probe selector and evaluation child."""
    segments = []
    begin = 0
    for index, end in enumerate(ends):
        stride = 300 if tiles else end - begin
        for start in range(begin, end - 1, stride):
            segments.append((index, max(begin, start - lead), min(end - 1, start + stride)))
        begin = end
    return segments


@torch.no_grad()
def evaluate(runner, *, tiles=False, selection=None):
    command = runner.bridge.env.command_manager.get_term("reference_trajectory")
    lead = int(torch.randint(200, 451, ()).item()) if tiles else 0
    segments = evaluation_segments(command.motion_ends.tolist(), tiles=tiles, lead=lead)
    if selection is not None:
        segments = [segments[index] for index in selection]

    if not segments:
        return []
    envs = runner.bridge.env.num_envs
    starts = torch.tensor([start for _, start, _ in segments], device=runner.device)
    stops = torch.tensor([stop for _, _, stop in segments], device=runner.device)
    failures = torch.full_like(stops, -1)
    assigned = torch.full((envs,), -1, dtype=torch.long, device=runner.device)
    next_segment = 0
    runner.history = None
    runner.steps.zero_()
    runner.previous.zero_()

    def assign(env_ids):
        nonlocal next_segment
        count = min(len(env_ids), len(segments) - next_segment)
        if count == 0:
            return
        env_ids = env_ids[:count]
        indices = torch.arange(next_segment, next_segment + count, device=runner.device)
        command.playback_frames = runner.bridge.frame_ids()
        command.playback_frames[env_ids] = starts[indices]
        try:
            runner.bridge.env.reset(env_ids=env_ids)
        finally:
            command.playback_frames = None
        # step() rebuilds history only for rows whose step counter is zero.
        runner.steps[env_ids] = 0
        runner.previous[env_ids] = 0
        assigned[env_ids] = indices
        next_segment += count

    assign(torch.arange(envs, device=runner.device))
    while (assigned >= 0).any():
        frames = runner.bridge.frame_ids()
        terminated, done = runner.step(False)
        finished = (assigned >= 0) & (done | (frames + 1 >= stops[assigned.clamp_min(0)]))
        env_ids = finished.nonzero(as_tuple=False).flatten()
        failures[assigned[env_ids]] = torch.where(terminated[env_ids], frames[env_ids], -1)
        assigned[env_ids] = -1
        assign(env_ids)
    return [
        dict(clip=clip, start=start, end=end, failure_frame=failure)
        for (clip, start, end), failure in zip(segments, failures.tolist(), strict=True)
    ]


def write_evaluation_report(runner, checkpoint, probe_report=None, *, selection_path=None):
    report = probe_report or (
        checkpoint.parent / "evaluation" / f"{datetime.now():%Y%m%dT%H%M%S%f}" / "clips.json"
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    selection = json.loads(selection_path.read_text()) if selection_path else None
    report.write_text(json.dumps(evaluate(runner, tiles=bool(probe_report), selection=selection), indent=2))
    print(f"[INFO] Wrote evaluation to {report}", flush=True)


def run_training_probe_if_due(runner, task, output, backend, save_checkpoint, motions):
    step = runner.iteration
    interval = runner.cfg.eprobe_every
    if runner.sampler is None or interval <= 0 or step < runner.cfg.eprobe_start or step % interval:
        return

    save_checkpoint()
    directory = output / "evaluation" / f"{step}-{datetime.now():%Y%m%dT%H%M%S%f}"
    physics = "newton_mjwarp" if backend == "MJWarpSolverCfg" else "isaacsim_physx"
    run_training_probe(runner, task, output / "last.pt", physics, directory, motions)


def run_training_probe(runner, task, checkpoint, backend, directory, motions):
    """A separate Isaac process owns evaluation physics. Training replay is untouched."""
    import subprocess
    import sys

    directory.mkdir(parents=True, exist_ok=False)
    report = directory / "segments.json"
    script = REPO_ROOT / "scripts/reinforcement_learning/play.py"
    options = []
    fraction = 1.0
    if runner.cfg.no_body_cache:
        options.append("agent.no_body_cache=true")
    if runner.cfg.eprobe_max:
        total = len(evaluation_segments((runner.motion.clip_end + 1).tolist(), tiles=True))
        if runner.cfg.eprobe_max < total:
            if runner.probe_cycle is None:
                runner.probe_cycle = ProbeCycle(
                    total, runner.cfg.eprobe_max, "cpu", torch.initial_seed() + runner.iteration
                )
            indices, count = runner.probe_cycle.next()
            selection = directory / "selection.json"
            selection.write_text(json.dumps(indices[:count].tolist()))
            options.extend(["--probe-selection", str(selection.resolve())])
            fraction = count / total
    with (directory / "console.log").open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(script),
                task,
                "--checkpoint",
                str(checkpoint.resolve()),
                "--headless",
                "--physics",
                backend,
                "--num-envs",
                str(min(32, runner.bridge.env.num_envs)),
                "--probe-report",
                str(report.resolve()),
                *options,
                # Probe failure frames index the training library in this order.
                "--motion-file",
                *map(str, motions),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    failures = [row["failure_frame"] for row in json.loads(report.read_text()) if row["failure_frame"] >= 0]
    if fraction == 1.0:
        runner.sampler.record_probe(failures)
    else:
        # Preserve the original total decay per cycle; policy snapshots may differ.
        runner.sampler.record_probe(failures, cycle_fraction=fraction)
