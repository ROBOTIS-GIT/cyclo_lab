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

from .core.eprobe import probe_tiles, sweep_bounds
from .training.runner import push_history, split_state

PROBE_TILE_FRAMES = 300  # native --eprobe_tile


def evaluation_segments(ends, *, tiles=False, lead=0):
    """(clip, first frame, stop frame) in clip order, shared by training probes and evaluation.

    Tiles and their bounds use native BlinkMimic's eprobe formulas; without tiles each clip
    is one segment over all its transitions.
    """
    ends = torch.as_tensor(ends, dtype=torch.long)
    clip_start = torch.cat((ends.new_zeros(1), ends[:-1]))
    clip_end = ends - 1
    if not tiles:
        return [(index, start, end) for index, (start, end)
                in enumerate(zip(clip_start.tolist(), clip_end.tolist())) if end > start]
    starts = probe_tiles(clip_start, clip_end, PROBE_TILE_FRAMES)
    clip = torch.bucketize(starts, ends, right=True)
    first, stop, _ = sweep_bounds(starts, lead, clip, clip_start, clip_end, PROBE_TILE_FRAMES)
    return list(zip(clip.tolist(), first.tolist(), stop.tolist()))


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


class EvaluationRollout:
    """Run a policy over queued segments on every world, as native eprobe sweeps do.

    Standalone evaluation and the eprobe worker both evaluate through this class.
    ``context`` returns the privileged dynamics context of the current step.
    """

    def __init__(self, env, bridge, mdp, motion, policy, *, goal_frames, hist, context):
        self.env, self.bridge, self.mdp, self.motion, self.policy = env, bridge, mdp, motion, policy
        self.goal_frames, self.hist, self.context = goal_frames, hist, context
        self.command = env.command_manager.get_term("reference_trajectory")
        self.env_ids = torch.arange(env.num_envs, device=env.device)
        self.previous = torch.zeros(env.num_envs, bridge.num_actions, device=env.device)
        self.steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self.history = None
        self.queue = None

    @property
    def active(self):
        return self.queue is not None and self.queue.active

    @property
    def finished(self):
        return self.queue is not None and not self.queue.active

    def start(self, segments):
        self.history = None
        self.steps.zero_()
        self.previous.zero_()
        self.queue = EvaluationQueue(segments, self.env_ids, self._reset)

    def take_records(self):
        """The finished queue's results; the rollout is then idle."""
        records, self.queue = self.queue.records(), None
        return records

    @torch.no_grad()
    def _reset(self, env_ids, frames):
        self.command.playback_frames = self.bridge.frame_ids()
        self.command.playback_frames[env_ids] = frames
        try:
            self.env.reset(env_ids=env_ids)
        finally:
            self.command.playback_frames = None
        # step() rebuilds history only for rows whose step counter is zero.
        self.steps[env_ids] = 0
        self.previous[env_ids] = 0

    @torch.no_grad()
    def step(self):
        frames = self.bridge.frame_ids()
        state = split_state(self.bridge.generalized_state(), self.bridge.num_actions)
        observation = self.mdp.obs(state, self.previous, self.context(), frames)
        self.history = push_history(self.history, observation, self.steps, self.hist)
        action = self.policy(self.history, self.motion.goal(frames, self.goal_frames))
        # Native sweeps count a non-finite action as a failure. Keep NaN out of the simulator.
        nonfinite = ~torch.isfinite(action).all(-1)
        action = torch.where(nonfinite[:, None], 0.0, action)
        resets = self.bridge.reset_counts()
        _, _, terminated, truncated, _ = self.env.step(action)
        done = terminated | truncated | (self.bridge.reset_counts() != resets) | nonfinite
        terminated = terminated | nonfinite
        self.steps = torch.where(done, 0, self.steps + 1)
        self.previous = torch.where(done[:, None], 0.0, action)
        self.queue.advance(frames, terminated, done)

    def run(self, count=None):
        """Step until the queue is finished, or at most ``count`` steps; return the steps taken."""
        steps = 0
        while self.active and (count is None or steps < count):
            self.step()
            steps += 1
        return steps


def evaluate(runner, *, tiles=False, segments=None):
    """Evaluate ``segments`` (clip, first frame, stop frame), or every clip or tile."""
    command = runner.bridge.env.command_manager.get_term("reference_trajectory")
    if segments is None:
        lead = int(torch.randint(200, 451, ()).item()) if tiles else 0
        segments = evaluation_segments(command.motion_ends.tolist(), tiles=tiles, lead=lead)
    rollout = EvaluationRollout(
        runner.bridge.env, runner.bridge, runner.mdp, runner.motion, runner.average.module,
        goal_frames=runner.cfg.goal_frames, hist=runner.cfg.hist, context=runner.current_context,
    )
    rollout.start(segments)
    rollout.run()
    return rollout.take_records()


def write_evaluation_report(runner, checkpoint, probe_report=None, *, segments_path=None):
    report = probe_report or (
        checkpoint.parent / "evaluation" / f"{datetime.now():%Y%m%dT%H%M%S%f}" / "clips.json"
    )
    report.parent.mkdir(parents=True, exist_ok=True)
    segments = None
    if segments_path:
        segments = [(row["clip"], row["start"], row["end"]) for row in json.loads(segments_path.read_text())]
    report.write_text(json.dumps(evaluate(runner, tiles=bool(probe_report), segments=segments), indent=2))
    print(f"[INFO] Wrote evaluation to {report}", flush=True)
