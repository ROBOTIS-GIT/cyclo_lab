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

"""Evaluate frozen EMA policies alongside training, sharing the motion library."""

from copy import deepcopy
import json

import torch

from ..core.sampling_bins import ProbeCycle
from ..evaluation import EvaluationQueue, evaluation_segments


def training_time_out(env):
    done = env.episode_length_buf >= env.max_episode_length
    done[env.num_envs - env.cfg.probe_num_envs:] = False
    return done


class TrainingProbe:
    def __init__(self, runner):
        self.runner = runner
        self.env = runner.bridge.env
        self.motion = runner.motion
        self.command = self.env.command_manager.get_term("reference_trajectory")
        self.env_ids = torch.arange(runner.num_train_envs, self.env.num_envs, device=runner.device)
        self.policy = deepcopy(runner.average.module).eval()
        self.previous = torch.zeros(len(self.env_ids), runner.bridge.num_actions, device=runner.device)
        self.steps = torch.zeros(len(self.env_ids), device=runner.device, dtype=torch.long)
        self.history = None
        self.queue = None
        self.cycle = None  # Resume keeps completed failure statistics, but starts a fresh cycle.
        self.generator = torch.Generator().manual_seed(torch.initial_seed() + runner.iteration)

    @property
    def active(self):
        return self.queue is not None and self.queue.active

    @torch.no_grad()
    def _reset(self, env_ids, frames):
        self.command.playback_frames = self.runner.bridge.frame_ids()
        self.command.playback_frames[env_ids] = frames
        try:
            self.env.reset(env_ids=env_ids)
        finally:
            self.command.playback_frames = None
        slots = env_ids - self.runner.num_train_envs
        self.steps[slots] = 0
        self.previous[slots] = 0

    @torch.no_grad()
    def start(self, directory):
        r = self.runner
        lead = int(torch.randint(200, 451, (), generator=self.generator))
        segments = evaluation_segments(self.command.motion_ends.tolist(), tiles=True, lead=lead)
        total = len(segments)
        limit = r.cfg.eprobe_max
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        if limit and limit < total:
            if self.cycle is None:
                self.cycle = ProbeCycle(total, limit, "cpu", torch.initial_seed() + r.iteration)
            indices, count = self.cycle.next()
            selected = indices[:count].tolist()
            segments = [segments[index] for index in selected]
            (directory / "selection.json").write_text(json.dumps(selected))
        self.fraction = len(segments) / total
        self.start_iteration = r.iteration
        self.policy.load_state_dict(r.average.module.state_dict())
        self.history = None
        self.steps.zero_()
        self.previous.zero_()
        self.queue = EvaluationQueue(segments, self.env_ids, self._reset)
        print(f"[INFO] Started eprobe at iteration {r.iteration}: {len(segments)} segments, "
              f"{len(self.env_ids)} shared-process worlds", flush=True)

    @torch.no_grad()
    def actions(self):
        if not self.active:
            return torch.zeros_like(self.previous)
        r, env = self.runner, self.env
        self.frames = r.bridge.frame_ids()[self.env_ids]
        state = r.state(r.bridge.generalized_state()[self.env_ids])
        xi = torch.cat((env.tracking_friction[self.env_ids], -env.encoder_bias[self.env_ids],
                        env.tracking_com_delta[self.env_ids]), -1)
        observation = r.mdp.obs(state, self.previous, xi, self.frames)
        initial = observation[:, None].expand(-1, r.cfg.hist, -1)
        self.history = initial if self.history is None else torch.where(
            self.steps[:, None, None] == 0, initial,
            torch.cat((self.history[:, 1:], observation[:, None]), dim=1),
        )
        self.action = self.policy(self.history, self.motion.goal(self.frames, r.cfg.goal_frames))
        return self.action

    @torch.no_grad()
    def advance(self, terminated, done):
        if not self.active:
            return
        self.steps = torch.where(done, 0, self.steps + 1)
        self.previous = torch.where(done[:, None], 0.0, self.action)
        self.queue.advance(self.frames, terminated, done)
        if not self.queue.active:
            failures = self.queue.failures[self.queue.failures >= 0].tolist()
            if self.fraction == 1.0:
                self.runner.sampler.record_probe(failures)
            else:
                self.runner.sampler.record_probe(failures, cycle_fraction=self.fraction)
            (self.directory / "segments.json").write_text(json.dumps(self.queue.records(), indent=2))
            print(f"[INFO] Completed eprobe from iteration {self.start_iteration} "
                  f"at iteration {self.runner.iteration}: {len(failures)}/{len(self.queue.segments)} failures", flush=True)
