# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/wm_screen.py.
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

"""World-model screening: every clip rolled out under the evaluator's protocol inside the learned world model.

From each clip's first reference frame at rest, with nominal physics (friction 1, no offsets), the policy acts
deterministically on a fresh repeated-observation history and the world model predicts the next state. Each clip's
score is its peak termination margin (height / tilt error in termination widths, as the evaluator measures it, capped
at 1 = a predicted fall). Slots are refilled with the next clip as soon as theirs ends (longest clips first), so the
cost is the library's total frame count over the width, not the longest clip.

``segment`` > 0: a clip longer than ``segment`` frames is screened in pieces of ``segment`` frames that run in
parallel, each started ``runup`` frames early from the reference state there, so the cost no longer waits for the
library's longest clips; a clip's score is the largest over its pieces.

``bin_peak`` (a tensor over the library's bins): filled with each bin's peak margin over the rollouts that crossed it.
``peak_frame`` (a tensor over clips): filled with the frame of each clip's peak margin.
``body_peak`` (a tensor over clips): filled with each clip's peak body position error (m, anchored as the evaluator's
tracking error), sampled every ``BODY_EVERY`` steps.
"""
import copy

import torch

from .mdp import NUM_J, XI_DIM, normalize_xi
from .rotations import so3_exp, yaw_mat

REFILL_EVERY = 8  # steps between refills of finished slots
BODY_EVERY = 4  # steps between body-error samples


@torch.no_grad()
def screen_clips(motion, mdp, pi, wm, goal_frames, hist_len, width=32768, segment=0, runup=0, bin_peak=None,
                 peak_frame=None, body_peak=None):
    """Peak termination margin of every clip of the library -> (peak over clips, steps run)."""
    dev = motion.clip_start.device
    n = len(motion.clip_start)
    lengths = motion.clip_end - motion.clip_start + 1
    clips = torch.arange(n, device=dev)
    seg_clip, seg_start = clips, motion.clip_start[clips]
    if segment:
        pieces = (lengths[clips] + segment - 1) // segment
        seg_clip = torch.repeat_interleave(clips, pieces)
        first = torch.cumsum(pieces, 0) - pieces
        k = torch.arange(len(seg_clip), device=dev) - torch.repeat_interleave(first, pieces)
        seg_start = torch.clamp(motion.clip_start[seg_clip] + k * segment - runup, min=motion.clip_start[seg_clip])
    seg_end = motion.clip_end[seg_clip]
    if segment:
        seg_end = torch.minimum(seg_end, motion.clip_start[seg_clip] + (k + 1) * segment - 1)
    order = torch.argsort(seg_end - seg_start, descending=True)
    total = len(order)
    W = min(width, total)
    kin, cfg = mdp.kin, mdp.cfg
    # bf16 weight copy of the world model's network (normalizers stay fp32): the screen is a ranking, and the copy
    # runs the dominant matmuls about 3x faster than fp32 or autocast
    net = copy.deepcopy(wm.net).to(torch.bfloat16)

    def wm_step(S, a):
        """WorldModel.step with the bf16 copy of its network."""
        p, R, v, w, q, qd = S
        x = wm.in_norm(wm.inputs(S, a, xn))
        y = net(x.to(net[0].weight.dtype)).float()
        d = y * wm.out_norm.std() + wm.out_norm.mean
        d = wm.add_drift(S, d)
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, q.shape[-1], qd.shape[-1]), -1)
        q1, qd1 = q + dq, qd + dqd
        p1, R1, v1 = p + (H @ dp.unsqueeze(-1)).squeeze(-1), R @ so3_exp(dth), v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        return (p1, R1, v1, w + (R @ dw.unsqueeze(-1)).squeeze(-1), q1, qd1)

    peak = torch.zeros(n, device=dev)
    xi = torch.zeros(W, XI_DIM, device=dev)
    xi[:, 0] = 1.  # the evaluator's foot friction
    xn = normalize_xi(xi)

    def start(ids, sg):
        f0 = seg_start[sg]
        p, R, v, w, q, qd = motion.ref_state(f0)
        q = torch.clamp(q, kin.q_lo, kin.q_hi)
        o = mdp.obs((p, R, v, w, q, qd), torch.zeros(len(ids), NUM_J, device=dev), xi[:len(ids)], f0)
        return f0, (p, R, v, w, q, qd), o.unsqueeze(1).repeat(1, hist_len, 1)

    slot_seg = order[:W].clone()
    f, S, hist = start(torch.arange(W, device=dev), slot_seg)
    S = list(S)
    end = seg_end[slot_seg].clone()
    speak = torch.zeros(W, device=dev)
    sbody = torch.zeros(W, device=dev)

    def body_error(S, f):
        # anchored body position error, as the evaluator's tracking error (reference bodies moved to the robot's xy
        # and heading, the reference root height kept)
        p, R = S[0], S[1]
        ref_bp = motion.reference_bodies(f)[0]
        bp = kin.forward(*S)[0]
        rp, rR = motion.root_p[f], motion.root_R[f]
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref = anchor.unsqueeze(-2) + (dR.unsqueeze(-3) @ (ref_bp - rp.unsqueeze(-2)).unsqueeze(-1)).squeeze(-1)
        return ((ref - bp) ** 2).sum(-1).mean(-1).sqrt()

    spf = f.clone()
    done = torch.zeros(W, dtype=torch.bool, device=dev)
    active = torch.ones(W, dtype=torch.bool, device=dev)
    nxt, steps = W, 0
    while True:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            g = motion.goal(f, goal_frames)
            a = pi(hist, g).float()
        S = list(wm_step(tuple(S), a))
        f1 = torch.minimum(f + 1, end)
        m = torch.maximum((motion.root_p[f1, 2] - S[0][:, 2]).abs() / cfg.term_height,
                          (motion.root_R[f1, 2, 2] - S[1][:, 2, 2]).abs() / cfg.term_tilt)
        live = active & ~done
        if peak_frame is not None:
            spf = torch.where(live & (m.clamp(max=1.) > speak), f1, spf)
        speak = torch.where(live, torch.maximum(speak, m.clamp(max=1.)), speak)
        if body_peak is not None and steps % BODY_EVERY == 0:
            sbody = torch.where(live, torch.maximum(sbody, body_error(S, f1)), sbody)
        if bin_peak is not None:
            bin_peak.scatter_reduce_(0, motion.frame_bin[f1], torch.where(live, m.clamp(max=1.), 0.), 'amax')
        done = done | (live & ((m > 1) | (f + 1 >= end)))
        f = f1
        hist = torch.cat((hist[:, 1:], mdp.obs(tuple(S), a, xi, f).unsqueeze(1)), 1)
        steps += 1
        if steps % REFILL_EVERY:
            continue
        fin = (done & active).nonzero().flatten()
        if len(fin):
            peak.scatter_reduce_(0, seg_clip[slot_seg[fin]], speak[fin], 'amax')
            if body_peak is not None:
                body_peak.scatter_reduce_(0, seg_clip[slot_seg[fin]], sbody[fin], 'amax')
            if peak_frame is not None:
                c = seg_clip[slot_seg[fin]]
                top = speak[fin] >= peak[c]
                peak_frame.index_put_((c[top],), spf[fin][top])
            take = min(len(fin), total - nxt)
            if take:
                ids, sg = fin[:take], order[nxt:nxt + take]
                nxt += take
                f0, S0, h0 = start(ids, sg)
                f[ids], hist[ids], end[ids], slot_seg[ids] = f0, h0, seg_end[sg], sg
                for x, x0 in zip(S, S0):
                    x[ids] = x0
                speak[ids], done[ids] = 0., False
                sbody[ids] = 0.
                spf[ids] = f0
            active[fin[take:]] = False
        if nxt == total:
            alive = active.nonzero().flatten()
            if not len(alive):
                break
            if len(alive) <= len(active) // 2:
                # library exhausted: drop finished slots so the tail of long clips runs on a narrow batch
                f, hist, end, slot_seg = f[alive], hist[alive], end[alive], slot_seg[alive]
                S = [x[alive] for x in S]
                speak, done, active = speak[alive], done[alive], active[alive]
                sbody = sbody[alive]
                spf = spf[alive]
                xi, xn = xi[:len(alive)], xn[:len(alive)]
    return peak, steps
