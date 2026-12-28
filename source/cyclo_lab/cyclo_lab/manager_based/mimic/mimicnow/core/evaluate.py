# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) scripts/evaluate.py.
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

"""Full-library evaluation of a policy checkpoint (streaming schedule).

Every clip of the motion library is played once from its first frame to its end, in the simulator the policy was
trained in (self-collisions on) with the evaluator's physics: friction 1, no randomization, no reset or observation
noise, deterministic fp32 policy, repeated-observation history at the start. A clip fails when the pelvis height
error exceeds 0.25 m or the R_zz tilt error exceeds 0.8. Start states follow the training rule (start_state.py).

``width`` simulator slots run in parallel; a slot whose clip has ended is refilled with the next clip (checked every
``refill_every`` steps). The normalized return of a clip is its summed reward over (frames - 1) x the maximum step
reward, so a failure loses the rest of the clip.
"""
import json

import torch

from . import networks
from .kinematics import Kinematics
from .mdp import MAX_STEP_REWARD, MDP, OBS_DIM
from .motion import MotionLib, goal_dim
from .networks import Policy
from .robot import default_joint_pos_list
from .start_state import LegSeparator


def load_policy(checkpoint):
    """The deterministic policy of a checkpoint written by ``runtime.save_evaluation`` (fp32, on the CPU)."""
    arch = checkpoint['architecture']
    pi = Policy(OBS_DIM, goal_dim(arch['goal_frames']), hist=arch['hist'], hidden=tuple(arch['policy_hidden']),
                action_prior=arch['action_prior'], action_prior_rho=arch['action_prior_rho'])
    pi.load_state_dict(checkpoint['pi'])  # a symmetric policy rebuilds its mirror structure from the state dict
    return pi.eval()


@torch.no_grad()
def evaluate(checkpoint, motion_dir, sim_class, mjcf_path, width=4096, refill_every=10):
    dev = 'cuda:0'
    K, Hh = checkpoint['args']['goal_frames'], checkpoint['args']['hist']
    start_gap = checkpoint['args']['start_gap']
    kin = Kinematics(dev, mjcf_path)
    motion = MotionLib(motion_dir, kin, dev, reserve_gib=4.)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev))
    total = len(motion.names)
    W = min(width, total)
    # the policy acts in fp32, as in training: no bf16 autocast, no TF32 matmuls
    networks.AMP_DTYPE = None
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pi = load_policy(checkpoint).to(dev)
    clip_ret = torch.zeros(total, device=dev)
    clip_steps = torch.zeros(total, device=dev)
    clip_failed = torch.zeros(total, device=dev, dtype=torch.bool)
    clip_pos_sq = torch.zeros(total, device=dev)
    # largest termination margin max(height error / term_height, tilt error / term_tilt) over the clip; > 1 = fail
    clip_margin = torch.zeros(total, device=dev)
    steps_run = 0
    env = sim_class(W, motion, mdp, dev, eval_mode=True)
    if start_gap:
        env.start_separator = LegSeparator(motion_dir, kin, dev, start_gap)
    slot_clip = torch.arange(W, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(torch.arange(W, device=dev), motion.clip_start[slot_clip].clone())
    slot_end = motion.clip_end[slot_clip].clone()
    ret = torch.zeros(W, device=dev)
    steps = torch.zeros(W, device=dev)
    pos_sq = torch.zeros(W, device=dev)
    margin = torch.zeros(W, device=dev)
    fresh = torch.ones(W, device=dev, dtype=torch.bool)
    active = torch.ones(W, device=dev, dtype=torch.bool)
    hist = None
    next_clip = W
    completed = failed_so_far = 0
    while True:
        S = env.state()
        o = mdp.obs(S, env.a_prev, env.xi, env.f)
        m = torch.maximum((motion.root_p[env.f, 2] - S[0][:, 2]).abs() / mdp.cfg.term_height,
                          (motion.root_R[env.f, 2, 2] - S[1][:, 2, 2]).abs() / mdp.cfg.term_tilt)
        margin = torch.where(active & ~env.done_eval, torch.maximum(margin, m), margin)
        repeated = o.unsqueeze(1).repeat(1, Hh, 1)
        hist = repeated if hist is None else torch.where(fresh[:, None, None], repeated,
                                                         torch.cat((hist[:, 1:], o.unsqueeze(1)), 1))
        fresh.zero_()
        a = pi(hist, motion.goal(env.f, K))
        alive = ~env.done_eval & active
        out = env.step(a)
        ret += torch.where(alive, out['r'], 0.)
        pos_sq += torch.where(alive, out['terms']['e_body_pos'], 0.)
        steps += alive.float()
        env.f = torch.minimum(env.f, slot_end - 1)  # a finished clip holds its last frame
        steps_run += 1
        if steps_run % refill_every:
            continue
        finished = (env.done_eval & active).nonzero().flatten()
        if len(finished):
            clips = slot_clip[finished]
            clip_ret[clips] = ret[finished]
            clip_steps[clips] = steps[finished]
            clip_pos_sq[clips] = pos_sq[finished]
            clip_margin[clips] = torch.where(env.failed_eval[finished], torch.ones_like(margin[finished]).clamp_min(margin[finished]), margin[finished])
            clip_failed[clips] = env.failed_eval[finished]
            active[finished] = False
            count = min(len(finished), total - next_clip)
            if count > 0:
                ids = finished[:count]
                new = torch.arange(next_clip, next_clip + count, device=dev)
                next_clip += count
                slot_clip[ids] = new
                slot_end[ids] = motion.clip_end[new]
                env.reset(ids, motion.clip_start[new].clone())
                env.done_eval[ids] = False
                env.failed_eval[ids] = False
                ret[ids] = 0.
                steps[ids] = 0.
                pos_sq[ids] = 0.
                margin[ids] = 0.
                fresh[ids] = True
                active[ids] = True
            completed += len(finished)
            failed_so_far += int(env.failed_eval[finished].sum())
            if steps_run % 500 == 0:
                print(json.dumps({'steps': steps_run, 'assigned': next_clip, 'active': int(active.sum()),
                                  'completed': completed, 'failed_so_far': failed_so_far}), flush=True)
        if not bool(active.any()):
            break
    torch.cuda.synchronize()
    full_steps = (motion.clip_len - 1).cpu().tolist()
    norm = (clip_ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)).cpu().tolist()
    failed = clip_failed.cpu().tolist()
    survived = clip_steps.cpu().tolist()
    body_rmse = (clip_pos_sq / clip_steps.clamp_min(1)).sqrt().cpu().tolist()
    max_margin = clip_margin.cpu().tolist()
    per_clip = {name: {'norm_return': norm[i], 'failed': failed[i], 'full_reference_steps': int(full_steps[i]),
                                  'survived_steps': int(survived[i]), 'body_position_rmse_m': body_rmse[i],
                                  'first_failure_seconds': survived[i] * .02 if failed[i] else None,
                                  'max_termination_margin': max_margin[i]}
                for i, name in enumerate(motion.names)}
    return {
        'norm_return': sum(norm) / total, 'n_failed': int(sum(failed)), 'evaluated_clips': total,
        'mean_body_position_rmse_m': sum(body_rmse) / total,
        # robustness proxy: clips whose worst moment came within 20% / 10% of a termination threshold
        'n_margin_over_0p8': sum(x > .8 for x in max_margin), 'n_margin_over_0p9': sum(x > .9 for x in max_margin),
        'margin_definition': 'per clip max over alive steps of max(|ref-robot root height|/term_height, |ref-robot R_zz|/term_tilt); failed clips >= 1',
        'tracking_error_definition': 'per clip sqrt(mean over alive steps of mean-over-tracked-bodies squared anchored body position error), then unweighted clip mean',
        'failed': [n for n, v in per_clip.items() if v['failed']], 'per_clip_precise': per_clip,
        'width': W, 'refill_every': refill_every, 'vector_steps': steps_run, 'start_gap': start_gap}
