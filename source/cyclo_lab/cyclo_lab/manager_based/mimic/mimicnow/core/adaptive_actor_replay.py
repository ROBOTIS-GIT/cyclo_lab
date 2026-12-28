# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/adaptive_actor_replay.py.
# See LICENSE.mimicnow for the upstream Apache-2.0 license.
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

"""Adaptive actor starts: a fixed share of each actor batch drawn by clip, with a diversity floor.

Half of the adaptive mass is spread over the motion taxonomy (groups, then families, then underexposed clips), the
other half follows each clip's recent rate of hard terminations in training. Priorities start neutral every run;
labels come only from the training environments.
"""
import hashlib
import json
from pathlib import Path

import torch


def normalize_priority(score, fallback):
    """``score`` normalized to sum 1, or ``fallback`` if it has no positive mass."""
    total = score.sum()
    denominator = torch.where(total > 0, total, torch.ones_like(total))
    return torch.where(total > 0, score / denominator, fallback)


def load_taxonomy(path, motion):
    """The library's clip taxonomy (taxonomy.json); its clip order must be the library's."""
    data = json.loads(Path(path).read_text())
    names_hash = hashlib.sha256(json.dumps(list(motion.names), separators=(',', ':')).encode()).hexdigest()
    if data['format'] != 'bones_categories_v1' or data['motion_names_sha256'] != names_hash \
            or data['motion_count'] != len(motion.names):
        raise ValueError('Adaptive taxonomy does not match the motion library')
    return data


class AdaptiveActorReplay:
    def __init__(self, buffer, motion, taxonomy, horizon, share=.1):
        self.buffer, self.motion, self.share, self.horizon = buffer, motion, share, horizon
        d = buffer.device
        self.C, self.G, self.F = len(motion.clip_end), len(taxonomy['groups']), len(taxonomy['families'])
        self.group = torch.tensor(taxonomy['clip_group_ids'], device=d, dtype=torch.long)
        self.family = torch.tensor(taxonomy['clip_family_ids'], device=d, dtype=torch.long)
        self.family_group = torch.tensor([x['group_id'] for x in taxonomy['families']], device=d, dtype=torch.long)
        # per replay slot: its clip and whether an imagination of ``horizon`` steps fits in the clip from there
        self.slot_clips = torch.full((buffer.T, buffer.N), -1, device=d, dtype=torch.int32)
        self.valid = torch.zeros((buffer.T, buffer.N), device=d, dtype=torch.bool)
        self.counts = torch.zeros(self.C, device=d, dtype=torch.long)  # valid replay slots per clip
        self.cdf = torch.empty(buffer.T * buffer.N, device=d, dtype=torch.float64)
        self.episodes = torch.zeros(self.C, device=d, dtype=torch.long)  # finished training episodes
        self.last_done = torch.zeros(self.C, device=d, dtype=torch.long)  # vector step of the last finished one
        self.accepted = torch.zeros(self.C, device=d, dtype=torch.long)  # accepted actor starts
        self.failure_ema = torch.full((self.C,), .5, device=d)  # recent hard-termination rate of finished episodes
        self.sums = torch.zeros(self.C, device=d)
        self.batch_counts = torch.zeros_like(self.sums)
        self.observed_insertions = 0
        self.total_steps = 0
        self.cache_key = None  # replay generation of the cached cdf (None: rebuild)

    @torch.no_grad()
    def observe_after_add(self, out):
        """Update the slot table and the per-clip failure statistics after each replay insertion."""
        b = self.buffer
        if b.insertions != self.observed_insertions + 1:
            raise ValueError('Adaptive replay missed an insertion')
        row = (b.ptr - 1) % b.T
        old = self.slot_clips[row].long().clamp_min(0)
        frames = b.data['f'][row]
        clips = self.motion.clip_id[frames].long()
        eligible = frames + self.horizon <= self.motion.clip_end[clips]
        self.counts.scatter_add_(0, old, -self.valid[row].long())
        self.counts.scatter_add_(0, clips, eligible.long())
        self.slot_clips[row].copy_(clips)
        self.valid[row].copy_(eligible)
        # training environments only
        done = out['done'][:b.N].bool()
        hard = out['term'][:b.N].bool() & done
        self.sums.zero_()
        self.batch_counts.zero_()
        self.sums.scatter_add_(0, clips, hard.float())
        self.batch_counts.scatter_add_(0, clips, done.float())
        self.failure_ema.copy_(torch.where(self.batch_counts > 0,
                                           .9 * self.failure_ema + .1 * self.sums / self.batch_counts.clamp_min(1),
                                           self.failure_ema))
        self.episodes.add_(self.batch_counts.long())
        self.total_steps += 1
        ticks = torch.where(done, torch.full_like(clips, self.total_steps), torch.zeros_like(clips))
        self.last_done.scatter_reduce_(0, clips, ticks, reduce='amax', include_self=True)
        self.observed_insertions = b.insertions
        self.cache_key = None

    @torch.no_grad()
    def components(self):
        """(balanced, priority) distributions over clips."""
        present = self.counts > 0
        # Half the adaptive bucket preserves class/family diversity, favoring underexposed clips within a family.
        # Every represented group stays live.
        coverage = (self.accepted.float() + 1).rsqrt() * present
        family_sum = torch.zeros(self.F, device=self.buffer.device).scatter_add_(0, self.family, coverage)
        group_families = torch.zeros(self.G, device=self.buffer.device).scatter_add_(
            0, self.family_group, (family_sum > 0).float())
        groups = (group_families > 0).sum().clamp_min(1)
        balanced = coverage / (family_sum[self.family].clamp_min(1e-20) * group_families[self.group].clamp_min(1) * groups)
        # Confidence shrinks sparse labels; a 2000-vector-step time scale ages old failures out. The fourth power
        # emphasizes persistent current failures.
        confidence = self.episodes.float() / (self.episodes.float() + 2)
        age = (self.total_steps - self.last_done).clamp_min(0).float()
        risk = self.failure_ema * confidence * torch.exp(-age / 2000.)
        priority = normalize_priority(risk.pow(4) * present, balanced)
        return balanced, priority

    @torch.no_grad()
    def slot_weights(self):
        ids = self.slot_clips.flatten().long().clamp_min(0)
        balanced, priority = self.components()
        weights = ((.5 * balanced + .5 * priority) / self.counts.clamp_min(1))[ids]
        return weights.masked_fill(~self.valid.flatten(), 0.)

    @torch.no_grad()
    def replace_actor_starts(self, start, history, hist):
        """Overwrite the first ``share`` of the actor batch with replay starts drawn by the adaptive weights."""
        b = self.buffer
        if self.observed_insertions != b.insertions or not b.size:
            raise ValueError('Adaptive replay metadata is stale/empty')
        B = len(start['f'])
        n = int(B * self.share)
        if self.cache_key is None:
            weights = self.slot_weights().double()
            torch.cumsum(weights, 0, out=self.cdf)
            self.cache_key = b.insertions
        total = self.cdf[-1]
        upper = torch.nextafter(total, torch.zeros_like(total))
        values = torch.minimum(torch.rand(n, device=b.device, dtype=torch.float64) * total, upper).clamp_min(0)
        flat = torch.searchsorted(self.cdf, values, right=True).clamp_max(self.cdf.numel() - 1)
        row = torch.where(total > 0, flat // b.N, torch.full_like(flat, (b.ptr - b.size) % b.T))
        env = torch.where(total > 0, flat % b.N, torch.zeros_like(flat))
        age = (row - (b.ptr - b.size)) % b.T
        fresh = b.sample_starts(n, hist, indices=(age, env))
        for dst, src in zip((start, history), fresh):
            for key in dst:
                dst[key][:n].copy_(torch.where(total > 0, src[key], dst[key][:n]))
        return start, history

    @torch.no_grad()
    def record_accepted(self, frames):
        clips = self.motion.clip_id[frames].long()
        self.accepted.scatter_add_(0, clips, torch.ones_like(clips))
        self.cache_key = None
