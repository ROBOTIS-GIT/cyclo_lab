# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/failure_segment_reset.py.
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

"""Failure-segment resets: review of the segments where the policy fails, and run-ups into them.

Per 1 s segment (bin) of the library, decayed statistics of the training episodes: falls (hard terminations,
attributed to the bin where they happen), traversals, near misses (transitions whose termination margin
max(height error / 0.25 m, tilt error / 0.8) exceeds ``near_miss_start``, counted as fractional falls) and the
excess tracking deficit over the library mean. They give each bin's failure hazard. The world-model screen adds its
near-failing bins to the falls (``observe_screen``).

A share of the training reset requests is replaced (one uniform draw ``draw`` per request):

* review, ``draw < share``: Thompson sampling over the review candidates, the segments flagged by the last world-model
  exams (``ucb_flag``, set by the trainer) and the segments the simulator recently fell on. Each candidate's fall
  rate per crossing has a Beta posterior from its decayed falls and crossings (a pass counts only if its episode ran
  from the clip's first frame, as the evaluator's do), with an empirical-Bayes prior of one pseudo-crossing at the
  candidates' pooled rate. Every ``refresh_every`` vector steps one draw per candidate is taken and the
  ``rv_capacity`` highest draws form the practice cache, drawn uniformly. A review reset starts in the segment or
  its predecessor; half of them start the clip from its first frame. Review episodes that start inside the clip
  end a bin after their segment.
* run-ups, ``share <= draw < share + reverse_share``: a reverse curriculum by parallel bisection over the run-up
  length. Targets are the segments with recent simulator falls (ranked by their falls) and, after them, the
  segments the exam flagged that the simulator has not crossed for ``unverified_steps`` steps since. Per target,
  lo = the longest run-up (in bins) known to pass, hi = the shortest known to fail; each run-up reset starts the
  midpoint while the interval is open and the frontier hi once it has closed, and its episode ends a bin after the
  target.

Mirror twins (clip ``X`` and ``X_M``) pool their statistics and flags. Everything stays on the device without host
reads in the reset path; validation environments never update or receive these resets.
"""
import torch

from .mdp import MAX_STEP_REWARD
from .motion import BIN_FRAMES

DECAY = .9995  # per vector step, for all decayed statistics
PREDECESSOR_PROBABILITY = .5  # a review reset starts in the segment's predecessor (same clip) with this probability
START_STEPS = 1000  # vector steps of plain base resets before the first replaced reset
NEAR_MISS_START = .5  # termination margin above which a transition counts as a fractional fall
TERM_HEIGHT, TERM_TILT = .25, .8  # the evaluator's termination limits
FALLS_TO_JOIN = 2.  # training falls of a segment that add it to the review levels


@torch.no_grad()
def reference_rarity(motion, clusters=1024, iters=12, seed=0, chunk=200000, return_labels=False):
    """Per-bin rarity of the reference motion: k-means over per-bin mean reference features (root height, gravity
    direction in the root frame, horizontal and vertical root speed, body-frame angular velocity, joint angles;
    standardized, root features weighted x2), rarity = 1 / (cluster share x clusters). The cluster labels define the
    type-balanced base reset distribution."""
    m = motion
    R = m.root_R
    g = R[:, 2, :]  # gravity direction in the root frame (third row of R)
    wb = torch.einsum('nji,nj->ni', R, m.root_w)
    v = m.root_v
    f = torch.cat((m.root_p[:, 2:3], g, v[:, :2].norm(dim=-1, keepdim=True), v[:, 2:3], wb, m.q), -1).float()
    B = m.num_bins
    cnt = torch.zeros(B, device=f.device).index_add_(0, m.frame_bin, torch.ones(len(f), device=f.device))
    x = torch.zeros(B, f.shape[1], device=f.device).index_add_(0, m.frame_bin, f) / cnt.clamp_min(1)[:, None]
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
    x[:, :9] *= 2.
    gen = torch.Generator(device='cpu').manual_seed(seed)
    k = min(clusters, B)
    c = x[torch.randperm(B, generator=gen)[:k].to(x.device)].clone()
    for _ in range(iters):
        lab = torch.cat([torch.cdist(x[i:i + chunk], c).argmin(1) for i in range(0, B, chunk)])
        n = torch.bincount(lab, minlength=k).float()
        c = torch.zeros_like(c).index_add_(0, lab, x) / n.clamp_min(1)[:, None]
        empty = n == 0
        if bool(empty.any()):
            c[empty] = x[torch.randint(B, (int(empty.sum()),), generator=gen).to(x.device)]
    r = 1. / (n[lab] / B * k).clamp_min(1e-6)
    return (r, lab) if return_labels else r


class FailureSegmentReset:
    def __init__(self, motion, training_envs, device, deficit_weight=.5, severity_power=2., refresh_every=8,
                 near_miss_weight=1.):
        """The review share is set by ``enable_review``."""
        nb, dev = motion.num_bins, device
        self.motion, self.training_envs, self.device = motion, training_envs, device
        self.deficit_weight, self.severity_power, self.refresh_every = deficit_weight, severity_power, refresh_every
        self.near_miss_weight, self.near_miss_start = near_miss_weight, NEAR_MISS_START
        self.decay, self.start_steps = DECAY, START_STEPS
        # decayed per-bin statistics of the training episodes (falls also take the screen's near misses)
        self.failures = torch.zeros(nb, device=dev)
        self.visits = torch.zeros(nb, device=dev)
        self.deficits = torch.zeros(nb, device=dev)
        self.near = torch.zeros(nb, device=dev)
        self.sim_failures = torch.zeros(nb, device=dev)  # real training falls only
        self.fs_visits = torch.zeros(nb, device=dev)  # steps of episodes that started at their clip's first frame
        self.fs_failures = torch.zeros(nb, device=dev)  # and their falls
        self.flag_visits = torch.full((nb,), float('inf'), device=dev)  # training steps since the exam last flagged
        self.unverified_steps = 100  # a flagged segment stays a run-up target until crossed this many steps
        self.last_hazard = None  # per-bin failure hazard at the last refresh (also read by the local search)
        self.clip_mass = torch.zeros(len(motion.clip_start), device=dev)  # summed hazard per clip
        self.cdf = torch.empty(nb, device=dev, dtype=torch.float64)  # review weights
        torch.randperm(len(motion.clip_start), device=dev)  # keeps the random stream of the reference runs
        self.total_steps, self.cache_step = 0, -1
        self.share = 0.  # review share (enable_review)
        self.mirror_bin = self.mirror_has = None  # set_mirror_pooling
        # review: candidates flagged by the exams (the trainer replaces ucb_flag after each exam), practice cache size,
        # and the review levels shown in the exam log (rv_member, rv_level; enable_review)
        self.ucb_flag = torch.zeros(nb, dtype=torch.bool, device=dev)
        self.rv_capacity = 1024
        self.rv_levels = 2
        self.rv_level = torch.zeros(nb, device=dev)
        self.rv_member = torch.zeros(nb, dtype=torch.bool, device=dev)
        self.rv_falls = torch.zeros(nb, device=dev)
        self.rv_safe = torch.zeros(nb, device=dev)
        self.env_rv_target = torch.full((training_envs,), -1, device=dev, dtype=torch.long)  # review segment per env
        # run-ups: binary search per bin (lo passes, hi fails; last slot spare) and the target of each env's episode
        self.reverse_share, self.reverse_max_lead, self.reverse_top_k, self.reverse_refresh_every = .2, 8, 512, 50
        self.lo = torch.full((nb + 1,), -1, device=dev, dtype=torch.long)
        self.hi = torch.full((nb + 1,), 1 << 20, device=dev, dtype=torch.long)  # clamped to max_lead + 1 on use
        self.env_target = torch.full((training_envs,), -1, device=dev, dtype=torch.long)
        self.env_lead = torch.zeros((training_envs,), device=dev, dtype=torch.long)
        self.env_deadline = torch.full((training_envs,), -1, device=dev, dtype=torch.long)
        self.reverse_set, self.reverse_set_step = None, -1
        # truncation a window of bins after the review or run-up target; force_timeout is the environment's (N,)
        # truncation-request mask, shared with it (set by the training simulator)
        self.window_bins, self.force_timeout = 1, None

    def enable_review(self, share, mode='levels', levels=2):
        """Review share of the reset requests; ``levels``: review levels of the exam log (``mode`` is 'levels')."""
        self.share, self.rv_levels = share, levels

    @torch.no_grad()
    def set_mirror_pooling(self, names):
        """Pool the bin statistics of mirror twins: clip ``X`` and ``X_M`` are the same motion reflected left-right,
        so one skill; evidence that either side fails (or nearly fails) raises both. Bins are matched by their index
        within the clip (clamped to the twin's length). Returns the number of twin pairs."""
        m, dev = self.motion, self.device
        index = {n: i for i, n in enumerate(names)}
        twin = torch.arange(len(names), device=dev)
        pairs = [(index[n[:-2]], i) for i, n in enumerate(names) if n.endswith('_M') and n[:-2] in index]
        if pairs:
            a, b = torch.tensor(pairs, device=dev).T
            twin[a], twin[b] = b, a
        first, last = m.frame_bin[m.clip_start], m.frame_bin[m.clip_end]
        clip = m.bin_clip
        local = torch.arange(m.num_bins, device=dev) - first[clip]
        other = twin[clip]
        self.mirror_bin = first[other] + torch.minimum(local, last[other] - first[other])
        self.mirror_has = (other != clip).float()
        return len(pairs)

    def _pool(self, x):
        """Bin statistic plus its mirror twin's."""
        return x + self.mirror_has * x[self.mirror_bin]

    def _with_twins(self, j):
        """A flagged segment together with its mirror twin's segment."""
        return j | (j[self.mirror_bin] & (self.mirror_has > 0))

    # ---------------------------------------------------------------- hazard and review weights
    @torch.no_grad()
    def _hazard(self):
        """Per-bin failure hazard: falls per traversal (one prior traversal shrinks single samples), plus the excess
        tracking deficit and the near misses, shrunk the same way, to the power ``severity_power``."""
        failures, visits = self._pool(self.failures), self._pool(self.visits)
        hazard = failures / (visits / BIN_FRAMES + 1.)
        deficits = self._pool(self.deficits)
        mean = self.deficits.sum() / self.visits.sum().clamp_min(1e-30)
        excess = (deficits - mean * visits).clamp_min(0) / (visits + BIN_FRAMES)
        hazard = hazard + self.deficit_weight * excess
        hazard = hazard + self.near_miss_weight * (self._pool(self.near) / BIN_FRAMES) / (visits / BIN_FRAMES + 1.)
        return hazard.pow(self.severity_power)

    @torch.no_grad()
    def refresh_hazard(self):
        """Recompute ``last_hazard`` and the per-clip hazard mass ``clip_mass`` from the current statistics."""
        hazard = self._hazard()
        self.last_hazard = hazard
        self.clip_mass.zero_().scatter_add_(0, self.motion.bin_clip, hazard)

    @torch.no_grad()
    def _review_weights(self):
        """Practice cache of the review: weight 1 on the top Thompson draws among the candidates (see module doc)."""
        sf = self.sim_failures
        cand = self.ucb_flag | (sf >= 0.5)
        idx = cand.nonzero().flatten()
        w = torch.zeros_like(sf)
        if len(idx) == 0:
            return w
        # every fall counts; a pass counts only if its episode ran from the clip's first frame
        f = sf[idx]
        n = self.fs_visits[idx] / BIN_FRAMES + (f - self.fs_failures[idx]).clamp_min(0)
        m = (f.sum() / n.sum().clamp_min(1e-9)).clamp(1e-4, 1 - 1e-4)  # pooled fall rate: the prior mean
        a = (f + m).clamp_min(1e-3)
        b = ((n + 1 - f).clamp_min(0) + (1 - m)).clamp_min(1e-3)
        draw = torch.distributions.Beta(a, b).sample()
        k = min(self.rv_capacity, len(idx))
        w[idx[torch.topk(draw, k).indices]] = 1.
        return w

    # ---------------------------------------------------------------- resets
    @torch.no_grad()
    def mix(self, frames, bins, env_ids, active=None):
        """Replace a share of the reset requests (frames, bins) of ``env_ids`` by review and run-up starts."""
        from .training_reset import frames_for_bins
        m = self.motion
        training = env_ids < self.training_envs
        if active is not None:
            training = training & active
        if self.total_steps < self.start_steps or not len(frames):
            return frames, bins
        if self.cache_step < 0 or self.total_steps - self.cache_step >= self.refresh_every:
            self.refresh_hazard()
            torch.cumsum(self._review_weights().double(), 0, out=self.cdf)
            self.cache_step = self.total_steps
        total = self.cdf[-1]
        count = len(frames)
        draws = torch.minimum(torch.rand(count, device=self.device, dtype=torch.float64) * total,
                              torch.nextafter(total, torch.zeros_like(total)))
        picked = torch.searchsorted(self.cdf, draws, right=True).clamp_max(m.num_bins - 1)
        previous = (picked - 1).clamp_min(0)
        back = ((torch.rand(count, device=self.device) < PREDECESSOR_PROBABILITY) &
                (m.bin_clip[previous] == m.bin_clip[picked]))
        picked = torch.where(back, previous, picked)
        extra_frames, extra_bins = frames_for_bins(m, picked, self.device)
        draw = torch.rand(count, device=self.device)
        selected = (draw < self.share) & training & (total > 0)
        # half of the review draws start the segment's clip from its first frame, as evaluated
        head = torch.rand(count, device=self.device) < .5
        starts = m.clip_start[m.bin_clip[picked]].to(extra_frames.dtype)
        extra_frames = torch.where(head, starts, extra_frames)
        extra_bins = torch.where(head, m.frame_bin[starts], extra_bins)
        frames, bins = torch.where(selected, extra_frames, frames), torch.where(selected, extra_bins, bins)
        # each training reset sets its env's review target (truncated episodes only) or clears it
        envs = env_ids.clamp_max(self.training_envs - 1)
        trunc = selected & ~head
        self.env_rv_target.index_put_((envs,), torch.where(trunc, picked, torch.full_like(picked, -1)).where(
            training, self.env_rv_target[envs]))
        return self._mix_reverse(frames, bins, env_ids, draw, training, count)

    def _mix_reverse(self, frames, bins, env_ids, draw, training, count):
        """Run-up resets: ``lead`` bins before a target segment, the lead chosen by its binary search."""
        m = self.motion
        low = self.share
        total = self.cdf[-1]
        rev = (draw >= low) & (draw < low + self.reverse_share) & training & (total > 0)
        if self.reverse_set is None or self.total_steps - self.reverse_set_step >= self.reverse_refresh_every:
            self._refresh_reverse_set()
        target = self.reverse_set[torch.randint(len(self.reverse_set), (count,), device=self.device)]
        clip = m.bin_clip[target]
        first_bin = m.frame_bin[m.clip_start[clip]]
        top = self.reverse_max_lead + 1
        lo, hi = self.lo[target], self.hi[target].clamp_max(top)
        lead = torch.where(hi - lo > 1, (lo + hi) // 2, hi).clamp(0, self.reverse_max_lead)
        start_bin = torch.maximum(target - lead, first_bin)
        start = m.bin_start[start_bin]
        frames, bins = torch.where(rev, start, frames), torch.where(rev, start_bin, bins)
        envs = env_ids.clamp_max(self.training_envs - 1)
        # every training reset clears its env's target; run-up resets set it
        self.env_target.index_put_((envs,), torch.where(rev, target, torch.full_like(target, -1)).where(
            training, self.env_target[envs]))
        self.env_lead.index_put_((envs,), torch.where(rev, target - start_bin, self.env_lead[envs]))
        self.env_deadline.index_put_((envs,), torch.where(training, torch.full_like(target, -1), self.env_deadline[envs]))
        return frames, bins

    @torch.no_grad()
    def _refresh_reverse_set(self):
        """Run-up targets, every ``reverse_refresh_every`` steps: the bins with recent simulator falls (by their falls),
        then exam-flagged bins not yet crossed ``unverified_steps`` times (by hazard), at most ``reverse_top_k``;
        without any recent fall the top bins by hazard. Bins whose search is still open keep their place (up to half
        the set), so searches finish instead of churning when the ranking moves."""
        k = min(self.reverse_top_k, self.motion.num_bins)
        hazard = self.last_hazard
        sim = self.sim_failures
        if bool((sim >= 1).any()):
            hazard = torch.where(sim >= 1, sim, torch.zeros_like(sim))
            unver = (self.flag_visits < self.unverified_steps) & (sim < 1)
            base = self.last_hazard
            hazard = torch.where(sim >= 1, sim + base.max() + 1, torch.where(unver, base.clamp_min(1e-12), hazard))
            k = min(k, int(((sim >= 1) | unver).sum()))
        keep = torch.zeros(0, dtype=torch.long, device=hazard.device) if self.reverse_set is None else self.reverse_set
        if len(keep):
            top = self.reverse_max_lead + 1
            lo, hi = self.lo[keep], self.hi[keep].clamp_max(top)
            started = (lo >= 0) | (hi < top)  # probed at least once, interval not yet closed
            keep = keep[started & ((hi - lo) > 1)][:k // 2]
        cand = torch.topk(hazard, min(k + len(keep), self.motion.num_bins), sorted=True).indices
        cand = cand[~torch.isin(cand, keep)][:k - len(keep)]
        self.reverse_set = torch.cat((keep, cand))
        self.reverse_set_step = self.total_steps

    # ---------------------------------------------------------------- evidence
    @torch.no_grad()
    def observe(self, out):
        """Statistics of one collected vector step (training environments only)."""
        m, n = self.motion, self.training_envs
        frames = out['f'][:n]
        clips = m.clip_id[frames]
        hard = (out['term'][:n] & out['done'][:n]).float()
        # The terminating transition ends at f+1, inside the same clip.
        bins = m.frame_bin[torch.minimum(frames + 1, m.clip_end[clips])]
        self.failures.mul_(self.decay).scatter_add_(0, bins, hard)
        self.visits.mul_(self.decay).scatter_add_(0, bins, torch.ones_like(hard))
        self.sim_failures.mul_(self.decay).scatter_add_(0, bins, hard)
        lead = ((frames - out['ep_step'][:n]) == m.clip_start[clips]).float()
        self.fs_visits.mul_(self.decay).scatter_add_(0, bins, lead)
        self.fs_failures.mul_(self.decay).scatter_add_(0, bins, hard * lead)
        self.flag_visits.scatter_add_(0, bins, torch.ones_like(hard))
        deficit = (1 - out['terms']['track'][:n] / MAX_STEP_REWARD).clamp(0, 1)
        self.deficits.mul_(self.decay).scatter_add_(0, bins, deficit)
        self._observe_reverse(frames, hard)
        # review episodes: truncated window_bins after their segment
        t = self.env_rv_target
        tc = t.clamp_min(0)
        tclip = m.bin_clip[tc]
        end = torch.minimum(m.bin_start[tc] + BIN_FRAMES * (1 + self.window_bins), m.clip_end[tclip])
        due = (t >= 0) & (clips == tclip) & (frames + 1 >= end)
        self.force_timeout[:n] |= due
        self.env_rv_target.masked_fill_(due, -1)
        # near misses: the evaluator's termination test at the transition's end frame
        s1 = out['s1'][:n]
        f1 = torch.minimum(frames + 1, m.clip_end[clips])
        x, y = s1[:, 4], s1[:, 5]  # flattened root quaternion (w, x, y, z)
        e_z = (m.root_p[f1, 2] - s1[:, 2]).abs()
        e_tilt = (m.root_R[f1, 2, 2] - (1 - 2 * (x * x + y * y))).abs()
        margin = torch.maximum(e_z / TERM_HEIGHT, e_tilt / TERM_TILT)
        near = ((margin - self.near_miss_start) / (1 - self.near_miss_start)).clamp(0, 1) * (1 - hard)
        self.near.mul_(self.decay).scatter_add_(0, bins, near)
        self._review_observe(bins, hard)
        self.total_steps += 1

    @torch.no_grad()
    def _observe_reverse(self, frames, hard):
        """Binary-search update of the run-up episodes: a pass through the target extends lo, a fall before it
        lowers hi; a pass ends the episode window_bins later."""
        m = self.motion
        target = self.env_target
        active = target >= 0
        t = target.clamp_min(0)
        clip = m.bin_clip[t]
        passed = active & (frames + 1 >= torch.minimum(m.bin_start[t] + BIN_FRAMES, m.clip_end[clip]))
        failed = active & (hard > 0) & ~passed
        dummy = torch.full_like(t, m.num_bins)  # writes for inactive envs land in a spare slot
        top, lead = self.reverse_max_lead + 1, self.env_lead
        lo, hi = self.lo[t], self.hi[t].clamp_max(top)
        # A pass that reaches the clip start (no further lead possible) also closes the search above; a pass at or
        # beyond hi re-opens the search upwards, a fall at or below lo lowers lo.
        room = t - m.frame_bin[m.clip_start[clip]]
        lo_p = torch.maximum(lo, lead)
        hi_p = torch.where(hi <= lo_p, torch.where(lead >= room, lo_p + 1, torch.full_like(hi, top)), hi)
        hi_f = torch.minimum(hi, lead)
        lo_f = torch.where(lo >= hi_f, hi_f - 1, lo)
        self.lo.scatter_(0, torch.where(passed, t, dummy), lo_p)
        self.hi.scatter_(0, torch.where(passed, t, dummy), hi_p)
        self.lo.scatter_(0, torch.where(failed, t, dummy), lo_f)
        self.hi.scatter_(0, torch.where(failed, t, dummy), hi_f)
        self.env_target.masked_fill_(passed | failed, -1)
        n = len(frames)
        self.env_deadline.copy_(torch.where(passed, frames + 1 + self.window_bins * BIN_FRAMES, self.env_deadline))
        due = (self.env_deadline >= 0) & (frames + 1 >= self.env_deadline)
        self.force_timeout[:n] |= due
        self.env_deadline.masked_fill_(due, -1)

    @torch.no_grad()
    def observe_screen(self, bin_peak):
        """World-model screen: every bin was crossed once under the evaluator's protocol; its peak margin above the
        near-miss level counts as a fractional fall (1 at a predicted fall), and its near-failing segments are
        flagged (``_burst_join``)."""
        near = ((bin_peak - self.near_miss_start) / (1 - self.near_miss_start)).clamp(0, 1)
        self.failures.add_(near)
        self._burst_join(self._with_twins(bin_peak > self.near_miss_start))

    # ---------------------------------------------------------------- exam flags and review levels
    def _burst_join(self, j):
        """Segments ``j`` flagged by a screen or exam: unverified until crossed anew (run-up targets); a new one
        enters the review levels at level 1."""
        self.flag_visits.masked_fill_(j, 0.)
        j = j & ~self.rv_member
        self.rv_member |= j
        self.rv_safe.masked_fill_(j, 0.)
        self.rv_level.masked_fill_(j, 1.)

    def _review_observe(self, bins, hard):
        """Review levels: a segment that fell ``FALLS_TO_JOIN`` times joins at level 1; a fall sends a member back to
        level 1, a traversal without a fall moves it up one level (at most ``rv_levels``)."""
        fell = torch.zeros_like(self.rv_falls).scatter_add_(0, bins, hard) > 0
        self.rv_falls.scatter_add_(0, bins, hard)
        self.rv_safe.scatter_add_(0, bins, (1 - hard) / BIN_FRAMES)
        self.rv_safe.masked_fill_(fell, 0.)
        join = self._with_twins(self.rv_falls >= FALLS_TO_JOIN) & ~self.rv_member
        self.rv_member |= join
        self.rv_safe.masked_fill_(join, 0.)
        self.rv_level.copy_(torch.where(join | (fell & self.rv_member), 1., self.rv_level))
        up = self.rv_member & (self.rv_safe >= 1 - 1e-4)  # one traversal (sums of 1/BIN_FRAMES round down)
        self.rv_level.add_(up.float())
        self.rv_safe.sub_(up.float())
        self.rv_level.clamp_(max=self.rv_levels)

    def exam_pass(self, clean):
        """Segments of clips that passed an exam cleanly leave the review levels if practice took them to the top
        level; returns their number."""
        leave = self.rv_member & clean & (self.rv_level >= self.rv_levels)
        self.rv_member &= ~leave
        self.rv_falls.masked_fill_(leave, 0.)
        self.rv_level.masked_fill_(leave, 0.)
        self.rv_safe.masked_fill_(leave, 0.)
        return int(leave.sum())
