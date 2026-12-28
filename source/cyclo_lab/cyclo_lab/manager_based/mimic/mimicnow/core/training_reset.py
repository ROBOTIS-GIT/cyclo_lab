# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/training_reset.py.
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

"""Reset distribution of the training simulators.

Base draws are type-balanced over reference-state clusters (a cluster uniformly, then one of its bins
uniformly); the failure sampler (``failure_segment_reset.FailureSegmentReset``) then replaces a share of them by
review and run-up starts. Training simulators reset through masked writes (``masked_reset``), without host
synchronization; evaluation keeps the indexed reset of ``TrackingSim``.
"""
import torch

from .motion import BIN_FRAMES


def frames_for_bins(motion, bins, device):
    """A uniformly drawn frame of each bin (never a clip's last frame)."""
    start = motion.bin_start[bins]
    end = torch.minimum(start + BIN_FRAMES, motion.clip_end[motion.bin_clip[bins]])
    frames = start + (torch.rand(bins.numel(), device=device) * (end - start).float()).long()
    return frames, bins


def training_sim_class(base, training_envs):
    """The training simulator class: ``base`` (a TrackingSim) with the training reset distribution and masked resets (the review
    share of the failure sampler is set by ``FailureSegmentReset.enable_review``)."""
    from .failure_segment_reset import FailureSegmentReset
    from .masked_reset import masked_reset_class

    class TrainingTrackingSim(base):
        base_cluster = None  # (offset, size, order) of the reference-state clusters over bins, set by the trainer

        def __init__(self, num_envs, motion, mdp, device, *args, **kwargs):
            self.failure_sampler = FailureSegmentReset(motion, training_envs, device)
            super().__init__(num_envs, motion, mdp, device, *args, **kwargs)

        def sample_frames(self, count):
            if self.base_cluster is None:  # the initial reset in TrackingSim.__init__, before the clusters are set
                frames, bins = super().sample_frames(count)
            else:
                offset, size, order = self.base_cluster
                c = torch.randint(len(size), (count,), device=self.device)
                pick = offset[c] + (torch.rand(count, device=self.device) * size[c]).long().clamp_max(size[c] - 1)
                frames, bins = frames_for_bins(self.motion, order[pick], self.device)
            return frames, bins

        def reset(self, env_ids, frames=None):
            # Indexed path: only the initial all-environment reset in TrackingSim.__init__.
            if frames is None and len(env_ids):
                frames, bins = self.sample_frames(len(env_ids))
                frames, _ = self.failure_sampler.mix(frames, bins, env_ids)
            return super().reset(env_ids, frames)

    return masked_reset_class(TrainingTrackingSim)
