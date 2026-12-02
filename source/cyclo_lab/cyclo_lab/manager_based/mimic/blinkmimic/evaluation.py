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
from zipfile import ZipFile

import numpy as np
import torch


PROBE_TILE_FRAMES = 300


def probe_world_count(paths, limit=0):
    """Count probe tiles from NPZ headers without loading motion arrays twice."""
    count = 0
    for path in paths:
        with ZipFile(path) as archive, archive.open("joint_pos.npy") as array:
            version = np.lib.format.read_magic(array)
            read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                           else np.lib.format.read_array_header_2_0)
            shape, _, _ = read_header(array)
        count += len(range(0, shape[0] - 1, PROBE_TILE_FRAMES))
    return min(count, limit) if limit else count


def evaluation_segments(ends, *, tiles=False, lead=0):
    """Stable clip order shared by training probes and standalone evaluation."""
    segments = []
    begin = 0
    for index, end in enumerate(ends):
        stride = PROBE_TILE_FRAMES if tiles else end - begin
        for start in range(begin, end - 1, stride):
            segments.append((index, max(begin, start - lead), min(end - 1, start + stride)))
        begin = end
    return segments


class EvaluationQueue:
    """Assign segments to reusable worlds and retain results in input order."""

    def __init__(self, segments, env_ids, reset):
        self.segments, self.env_ids, self.reset = segments, env_ids, reset
        self.starts = torch.tensor([s for _, s, _ in segments], device=env_ids.device, dtype=torch.long)
        self.stops = torch.tensor([e for _, _, e in segments], device=env_ids.device, dtype=torch.long)
        self.failures = torch.full_like(self.starts, -1)
        self.assigned = torch.full_like(env_ids, -1)
        self.next_segment = 0
        self._assign(torch.arange(len(env_ids), device=env_ids.device))

    @property
    def active(self):
        return bool((self.assigned >= 0).any())

    def _assign(self, slots):
        count = min(len(slots), len(self.segments) - self.next_segment)
        if count == 0:
            return
        slots = slots[:count]
        indices = torch.arange(self.next_segment, self.next_segment + count, device=slots.device)
        self.reset(self.env_ids[slots], self.starts[indices])
        self.assigned[slots] = indices
        self.next_segment += count

    def advance(self, frames, terminated, done):
        if not self.segments:
            return
        finished = (self.assigned >= 0) & (done | (frames + 1 >= self.stops[self.assigned.clamp_min(0)]))
        slots = finished.nonzero(as_tuple=False).flatten()
        self.failures[self.assigned[slots]] = torch.where(terminated[slots], frames[slots], -1)
        self.assigned[slots] = -1
        self._assign(slots)

    def records(self):
        return [dict(clip=c, start=s, end=e, failure_frame=f)
                for (c, s, e), f in zip(self.segments, self.failures.tolist(), strict=True)]


@torch.no_grad()
def evaluate(runner, *, tiles=False, selection=None):
    command = runner.bridge.env.command_manager.get_term("reference_trajectory")
    lead = int(torch.randint(200, 451, ()).item()) if tiles else 0
    segments = evaluation_segments(command.motion_ends.tolist(), tiles=tiles, lead=lead)
    if selection is not None:
        segments = [segments[index] for index in selection]
    runner.history = None
    runner.steps.zero_()
    runner.previous.zero_()

    def reset(env_ids, frames):
        command.playback_frames = runner.bridge.frame_ids()
        command.playback_frames[env_ids] = frames
        try:
            runner.bridge.env.reset(env_ids=env_ids)
        finally:
            command.playback_frames = None
        # step() rebuilds history only for rows whose step counter is zero.
        runner.steps[env_ids] = 0
        runner.previous[env_ids] = 0

    queue = EvaluationQueue(segments, torch.arange(runner.bridge.env.num_envs, device=runner.device), reset)
    while queue.active:
        frames = runner.bridge.frame_ids()
        terminated, done = runner.step(False)
        queue.advance(frames, terminated, done)
    return queue.records()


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
    if (runner.probe is None or runner.probe.active or interval <= 0
            or step < runner.cfg.eprobe_start or step % interval):
        return
    save_checkpoint()
    directory = output / "evaluation" / f"{step}-{datetime.now():%Y%m%dT%H%M%S%f}"
    runner.probe.start(directory)
