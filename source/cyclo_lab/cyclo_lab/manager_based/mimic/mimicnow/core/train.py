# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/train.py and scripts/train.py.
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

"""MimicNow training: collect -> fit the world model -> actor and critic on imagined rollouts.

On top of SuperMimic's loop: world-model exams of every clip, review resets of the segments at risk, reverse
bisection resets, carried simulator states, a replay archive, paired local search in the held-out environments,
and a learning-rate schedule in units of the run's own learning time t1.

The deadline covers initialization, compilation, CUDA-graph capture and saving the hand-in checkpoint; its clock
starts at the process start that the caller passes in.
"""
from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import time

import torch
import torch._inductor.config as inductor_config
from torch.utils.tensorboard import SummaryWriter

from . import fp8, networks
from .actor_critic import ActorCriticLearner
from .actor_optimizer import set_optimizer_lr
from .adaptive_actor_replay import AdaptiveActorReplay, load_taxonomy
from .body_positions import BodyPositions
from .buffer import FIELDS, ReplayBuffer
from .collection import compile_collection
from .collector import Collector
from .compact_motion import CompactMotionLib
from .failure_segment_reset import reference_rarity
from .kinematics import Kinematics
from .local_search import LocalSearch
from .mdp import CRITIC_EXTRA, INV_DIM, MDP, OBS_DIM, RewardCfg
from .motion import goal_dim
from .networks import Policy, RunningNorm, TwinCritic, WorldModel
from .policy_average import PolicyAverage
from .replay_archive import ReplayArchive
from .robot import default_joint_pos_list
from .runtime import RunClock, atomic_json, save_evaluation
from .small_matmul import enable as enable_small_matmul
from .start_state import LegSeparator
from .training_reset import training_sim_class
from .wm_screen import screen_clips
from .world_learner import WorldModelLearner


# train_log.csv columns shown in TensorBoard
SCALAR_TAGS = {
    "sim_rew": "Train/mean_reward",
    "ep_len": "Train/mean_episode_length",
    "ep_ret_norm": "MimicNow/normalized_episode_return",
    "term_frac": "MimicNow/termination_fraction",
    "wm_loss": "Loss/world_model",
    "wm_err8": "MimicNow/world_model_error_8_steps",
    "pi_loss": "Loss/policy",
    "v_loss": "Loss/value_function",
    "lr": "Loss/learning_rate",
    "actor_lr": "Loss/policy_learning_rate",
    "pi_gradnorm": "Policy/gradient_norm",
    "action_rate": "Policy/action_rate",
    "imag_rew": "MimicNow/imagined_reward",
    "imag_survival": "MimicNow/imagined_survival",
    "sim_steps": "Perf/total_steps",
    "it_per_s": "Perf/iterations_per_second",
    "wall_h": "Perf/wall_hours",
}


class Replay:
    """Replay of every environment's transitions (the held-out search environments are replay columns too)."""

    def __init__(self, steps, envs, device):
        self.training_envs = envs
        self.training = ReplayBuffer(steps, envs, device)

    def add(self, transition):
        self.training.add({key: transition[key][:self.training_envs] for key in FIELDS})


def train(args, sim_class, mjcf_path, process_start):
    """Train within ``args.max_wall_seconds`` of ``process_start`` (a ``time.monotonic()`` value).

    ``sim_class``: the backend's TrackingSim; ``args.motion_dir``: a library written by ``prepare``.
    """
    # ---- process clock, run directory ------------------------------------------------------------------------------------
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one GPU must be visible; set CUDA_VISIBLE_DEVICES=0")
    clock = RunClock(process_start, args.max_wall_seconds)
    os.makedirs(args.log_dir, exist_ok=True)
    atomic_json(os.path.join(args.log_dir, "args.json"), vars(args))

    # Kernel choices by fixed heuristics, never by timing: the same compiled code on every run and machine.
    inductor_config.max_autotune = inductor_config.max_autotune_gemm = False
    inductor_config.triton.autotune_pointwise = False
    inductor_config.coordinate_descent_tuning = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    networks.AMP_DTYPE = torch.bfloat16
    enable_small_matmul()
    dev = "cuda:0"
    K, H = args.goal_frames, args.imagination_steps

    # ---- reference library, MDP and networks -----------------------------------------------------------------------------
    kin = Kinematics(dev, mjcf_path)
    # training only: the reference is kept in float16 (root position float32); the evaluator loads float32
    motion = CompactMotionLib.from_dir(args.motion_dir, kin, dev)
    train_cfg = RewardCfg(term_height=args.train_term_height, term_tilt=args.train_term_tilt)
    mdp = MDP(kin, motion, torch.tensor(default_joint_pos_list(), device=dev), cfg=train_cfg)
    if not bool((motion.clip_len > H).any()):
        raise ValueError("Motion library has no valid imagination horizon")
    wm = WorldModel(hidden=tuple(args.wm_hidden), semi_implicit=args.wm_semi_implicit).to(dev)
    # FP8 world model (its training and the actor's imagination) and FP8 policy inside the actor graph only;
    # collection and evaluation stay bf16.
    fp8.compile_quantization()
    print(f"FP8 world-model layers: {fp8.convert(wm)}", flush=True)
    pi = Policy(OBS_DIM, goal_dim(K), hist=args.hist, hidden=tuple(args.policy_hidden),
                action_prior=args.action_prior, action_prior_rho=args.action_prior_rho).to(dev)
    pi.set_symmetric(True)  # left-right symmetric by construction: one network, mirrored second pass
    print(f"FP8 policy layers (actor update): {fp8.convert(pi)}", flush=True)
    critic = TwinCritic(INV_DIM + CRITIC_EXTRA + goal_dim(K), args.critic_smoothness).to(dev)
    for module in (wm, pi, critic):
        for norm in module.modules():
            if isinstance(norm, RunningNorm):
                norm.update = torch.compile(norm.update_resident, fullgraph=True)

    # Hand-in policy: exponential moving average of the policy weights (half-life in actor updates; before
    # handin_ema_start_s the average copies the live policy).
    handin = PolicyAverage(pi, 0.5 ** (1. / args.handin_ema_halflife), args.handin_ema_start_s)
    world = WorldModelLearner(wm, args, clock, dev)
    world.body_positions = BodyPositions(kin)  # the window loss adds the tracked bodies' position error
    learner = ActorCriticLearner(pi, wm, critic, mdp, motion, args, clock, handin, dev)

    # ---- learning-rate schedule -------------------------------------------------------------------------------------------
    # Every phase is a multiple of the run's own learning time t1: the moment the number of clips with live failure
    # hazard falls to state_half of its peak (detected in the loop). t0: the moment that number starts to fall.
    state = {"t1": None, "peak": 0, "source": None}


    def state_lr_factor(t):
        """LR multiplier at process time t: lr_boost until t1, a cosine back to 1x by state_boost_end x t1, then 1 / t."""
        t1 = state["t1"]
        if t1 is None:
            return args.lr_boost
        phase = min(max((t - t1) / max((args.state_boost_end - 1) * t1, 1e-6), 0.), 1.)
        f = 1 + (args.lr_boost - 1) * 0.5 * (1 + math.cos(math.pi * phase))
        return f * min(1., args.state_boost_end * t1 / max(t, 1e-6))


    def set_lrs(it):
        """Cosine decay to 3% over lr_decay_iters times the time schedule; critic and actor keep their LR ratios."""
        progress = min(it, args.lr_decay_iters) / args.lr_decay_iters
        lr = args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * progress)))
        lr *= state_lr_factor(clock.elapsed())
        set_optimizer_lr(world.opt, lr)
        set_optimizer_lr(learner.opt_v, lr * args.critic_lr_multiplier)
        set_optimizer_lr(learner.opt_pi, lr * args.policy_lr / args.lr)
        return lr


    # ---- simulator --------------------------------------------------------------------------------------------------------
    TrackingSim = training_sim_class(sim_class, training_envs=args.num_envs - args.validation_envs)
    collection_mdp = MDP(kin, motion, mdp.default_q, cfg=mdp.cfg)
    env = TrackingSim(args.num_envs, motion, collection_mdp, dev, max_episode_steps=args.max_episode_steps)
    if args.start_gap:  # feasible start states: legs closer than start_gap at a clip's first frame are moved apart
        env.start_separator = LegSeparator(args.motion_dir, kin, dev, args.start_gap)
    fs = env.failure_sampler

    # review: segments at risk are practised from their start, climbing review levels until a clean exam
    fs.enable_review(args.failure_review_share, mode="levels", levels=args.failure_review_levels)

    # base curriculum: a reference-state cluster uniformly, then one of its bins uniformly
    _, lab = reference_rarity(motion, return_labels=True)
    lab = lab.to(dev).long()
    order = torch.argsort(lab)
    size = torch.bincount(lab)
    keep = size > 0
    offset = torch.cumsum(size, 0) - size
    env.base_cluster = (offset[keep], size[keep], order)
    torch.cuda.empty_cache()  # the k-means scratch goes back to the device before the simulator's graphs need it
    print(f"type-balanced base curriculum: {int(keep.sum())} reference-state clusters", flush=True)

    # replay (+ archive of older chunks) and the adaptive share of actor starts
    replay = Replay(args.buffer_steps, args.num_envs, dev)
    buffer = replay.training
    buffer.archive = ReplayArchive(FIELDS, buffer.N, args.replay_archive_levels, args.replay_archive_chunks,
                                   args.replay_archive_chunk_steps, dev)
    buffer.archive_mix = args.replay_archive_mix
    print(f"replay archive: {args.replay_archive_levels} levels x {args.replay_archive_chunks} chunks x "
          f"{args.replay_archive_chunk_steps} steps (main {args.buffer_steps})", flush=True)
    taxonomy = load_taxonomy(os.path.join(args.motion_dir, "taxonomy.json"), motion)
    adaptive = AdaptiveActorReplay(buffer, motion, taxonomy, H, args.adaptive_actor_share)
    learner.adaptive_sampler = adaptive
    learner.start_hooks += [adaptive.record_accepted]

    collector = Collector(env, pi, mdp, compile_collection(collection_mdp, K), replay, world, args, clock)

    n = fs.set_mirror_pooling(motion.names)  # mirror twins share their failure statistics
    print(f"mirror pooling: hazard statistics shared by {n} twin clip pairs", flush=True)
    collector.observers += [fs.observe]

    # paired local search in the held-out environments (their transitions are replay columns too)
    collector.search = LocalSearch(env, args.num_envs - args.validation_envs, args.search_groups, args.search_variants,
                                   args.search_horizon, args.search_push, args.search_sigma, args.search_opening_share,
                                   hazard_source=lambda: getattr(env.failure_sampler, "last_hazard", None))
    collector.search.start_round(collector.obs_hist)
    print(f"paired local search: {args.search_groups} anchors x {args.search_variants} variants, horizon "
          f"{args.search_horizon}, push {args.search_push}, sigma {args.search_sigma:g}", flush=True)
    collector.learner_observers += [adaptive.observe_after_add]

    def save_policies(name):
        """name.pt: the hand-in policy (weight EMA); name_live.pt: the live policy."""
        common = (args, clock, completed_it, collector.sim_steps)
        result = save_evaluation(os.path.join(args.log_dir, name + ".pt"), handin.inference_policy(pi), *common,
                                 policy_source=f"ema half-life {args.handin_ema_halflife:g}")
        save_evaluation(os.path.join(args.log_dir, name + "_live.pt"), pi, *common, policy_source="live")
        return result

    # ---- initial collection -------------------------------------------------------------------------------------------
    stats_keys = ("r", "ep_len", "ep_ret", "term", "done", "clamp", "action_rate")
    stats = {k: [] for k in stats_keys}
    torch.cuda.synchronize()
    with clock.first_update("initial_collection", True), clock.phase("initial_collection"):
        collector.collect(max(args.warmup_steps, args.wm_window), stats)
    fs.refresh_hazard()  # the sampler's hazard (last_hazard, per-clip mass), refreshed again at every log line

    log_f = open(os.path.join(args.log_dir, "train_log.csv"), "a")
    columns = ("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,"
               "sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr,actor_lr,action_clamp_fraction,action_rate,"
               "critic_target_var")
    log_f.write(columns + "\n")
    writer = SummaryWriter(args.log_dir, flush_secs=10)
    agg = {k: [] for k in ("wm", "wm8", "pi", "v", "ir", "gn", "surv", "tv")}
    checkpoints_due = sorted(t for t in args.checkpoint_seconds if t < args.max_wall_seconds)
    t_start = t_log = time.time()
    step_acc, completed_it = 0.0, 0
    # Overlapped collection: learning on its own stream while the next collection runs (see Collector).
    overlap_stream, overlap_ready = None, None

    # ---- world-model exam ---------------------------------------------------------------------------------------------
    exam = {}

    @torch.no_grad()
    def world_model_exam():
        """From t1 on, every screen_evidence_every_s: a frozen copy of the policy plays every clip from its first frame
        under the evaluator's protocol in the world model. A clip fails when its risk (peak termination margin plus
        peak tracking error in termination heights) exceeds certify_wm_exam; the segment at its peak becomes a review
        candidate (with its mirror twin's), as do the flags of the last review_recent exams. Review segments of clips
        that pass leave once practice took them to the top level."""
        if clock.elapsed() < exam.get("next", 0.):
            return
        # an exam starts only if it can finish inside the budget
        if args.max_wall_seconds - clock.elapsed() < max(20, exam.get("seconds", 30.) + 12.):
            return
        if exam.get("pi") is None:
            exam["pi"] = copy.deepcopy(pi).requires_grad_(False)
            exam["pi"].exact = True
        pi_c = exam["pi"]
        pi_c.load_state_dict(pi.state_dict())
        t_exam = time.monotonic()
        bin_peak = torch.zeros(motion.num_bins, device=dev)
        peak_frame = torch.zeros(len(motion.clip_start), dtype=torch.long, device=dev)
        body_peak = torch.zeros(len(motion.clip_start), device=dev)
        risk, _ = screen_clips(motion, mdp, pi_c, wm, K, args.hist, segment=args.certify_screen_segment,
                               runup=args.certify_screen_runup, bin_peak=bin_peak, peak_frame=peak_frame,
                               body_peak=body_peak)
        fs.observe_screen(bin_peak)
        torch.cuda.empty_cache()
        score = risk + body_peak / mdp.cfg.term_height
        fail = score > args.certify_wm_exam
        flag = torch.zeros(motion.num_bins, dtype=torch.bool, device=dev)
        flag[motion.frame_bin[peak_frame[fail]]] = True
        fs.ucb_flag = fs._with_twins(flag)
        recent = exam.setdefault("recent_flags", [])
        recent.append(fs.ucb_flag.clone())
        del recent[:-args.review_recent]
        for f_ in recent[:-1]:
            fs.ucb_flag = fs.ucb_flag | f_
        fs._burst_join(fs._with_twins(flag))
        learned = fs.exam_pass((~fail)[motion.bin_clip])
        exam["round"] = exam.get("round", 0) + 1
        levels = fs.rv_level[fs.rv_member].long()
        exam["seconds"] = time.monotonic() - t_exam
        state["exam_iteration"] = True
        print(f"world-model exam {exam['round']} at {clock.elapsed():.0f} s ({exam['seconds']:.1f} s): "
              f"{int(fail.sum())} clips fail (risk > {args.certify_wm_exam:g}), {int((risk >= 1).sum())} predicted "
              f"falls; {int(fs.ucb_flag.sum())} candidate segments; review {int(fs.rv_member.sum())} segments by level "
              f"{torch.bincount(levels, minlength=args.failure_review_levels + 1)[1:].tolist()}, {learned} learned",
              flush=True)
        exam["next"] = clock.elapsed() + args.screen_evidence_every_s

    @torch.no_grad()
    def screen_evidence():
        """Before the first exam: the world model screens every clip with the live policy and each bin's peak margin
        goes to the reset sampler's posterior."""
        t_screen = time.monotonic()
        bin_peak = torch.zeros(motion.num_bins, device=dev)
        peak_frame = torch.zeros(len(motion.clip_start), dtype=torch.long, device=dev)
        risk, _ = screen_clips(motion, mdp, pi, wm, K, args.hist, segment=args.certify_screen_segment,
                               runup=args.certify_screen_runup, bin_peak=bin_peak, peak_frame=peak_frame)
        fs.observe_screen(bin_peak)
        torch.cuda.empty_cache()
        exam["next_evidence"] = clock.elapsed() + args.screen_evidence_every_s
        print(f"screen evidence at {clock.elapsed():.0f} s: {time.monotonic() - t_screen:.1f} s, "
              f"{int((risk >= 1).sum())} predicted falls, {int((bin_peak > .5).sum())} bins above the near-miss "
              f"level", flush=True)

    # ---- training loop ------------------------------------------------------------------------------------------------
    actor_start_it = None
    for it in range(args.iterations):
        if not clock.can_update():
            break
        iteration_start, compile_before = time.monotonic(), clock.compile_s
        if state["t1"] is None and it % 50 == 0:  # the state clock: t0 and t1 from the number of failing clips
            failing = int((fs.clip_mass > 1e-3).sum())
            state["peak"] = max(state["peak"], failing)
            now = clock.elapsed()
            if state.get("t0") is None and now > 60 and state["peak"] > 0 and failing < args.screen_evidence_half * state["peak"]:
                state["t0"] = now  # the collapse has begun: the world-model screen starts finding hard segments
                print(f"screen evidence from {now:.1f} s (failing clips {failing}, peak {state['peak']})", flush=True)
            if now > 60 and state["peak"] > 0 and failing < args.state_half * state["peak"]:
                state["t1"], state["source"] = now, "failing clips"
            elif now >= 0.8 * args.max_wall_seconds:
                state["t1"], state["source"] = now, "fallback: no collapse by 80% of the budget"
            if state["t1"] is not None:
                print(f"state schedule: t1 = {state['t1']:.1f} s ({state['source']}; failing clips {failing}, peak "
                      f"{state['peak']}); LR boost to 1x by {args.state_boost_end * state['t1']:.0f} s", flush=True)
        if state["t1"] is not None and it % 10 == 0 and clock.elapsed() >= args.certify_at_t1 * state["t1"]:
            world_model_exam()
        ev_from = state["t1"] if state.get("t0") is None else state["t0"]
        if (ev_from is not None and it % 10 == 0 and exam.get("pi") is None
                and clock.elapsed() >= exam.get("next_evidence", ev_from)):
            screen_evidence()
        lr = set_lrs(it)
        if actor_start_it is None and it >= args.wm_only_iters:
            actor_start_it = it
        step_acc += 1.0 / args.utd
        n = int(step_acc)
        step_acc -= n
        overlap = actor_start_it is not None and it >= actor_start_it + 50
        if overlap and overlap_stream is None:
            # Both snapshot slots hold the current policy; graphs were captured during the serial warmup.
            overlap_stream = torch.cuda.Stream()
            collector.enable_overlap()
            overlap_ready = [torch.cuda.Event(), torch.cuda.Event()]
            for e in overlap_ready:
                e.record()
        if overlap:
            # Slot it % 2 was written after update it - 2 (the update running now writes the other slot).
            torch.cuda.current_stream().wait_event(overlap_ready[it % 2])
            collector.load(it % 2)
        with clock.phase("simulator_collection_reset_observation"):
            collector.collect(n, stats, deferred=overlap)
        if overlap:
            overlap_stream.wait_stream(torch.cuda.current_stream())
            stream_context = torch.cuda.stream(overlap_stream)
        else:
            stream_context = contextlib.nullcontext()
        stream_context.__enter__()
        if overlap:
            collector.apply_staged(overlap_stream)
        with clock.first_update("wm", True):
            for _ in range(args.wm_batches_after_warmup if it >= args.wm_batch_switch_iter else args.wm_batches):
                wm_loss, wm_err = world.update(buffer)
        agg["wm"].append(wm_loss), agg["wm8"].append(wm_err)
        if actor_start_it is not None:
            with clock.first_update("actor_critic", True), clock.phase("actor_and_critic"):
                pl, vl, ir, gn, surv = learner.update(buffer, clock.elapsed())
            agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
            agg["tv"].append(learner.last_target_var)
        if overlap:
            collector.snapshot(it % 2)
            overlap_ready[it % 2].record()
        stream_context.__exit__(None, None, None)

        if (it + 1) % args.log_every == 0:
            if overlap:
                torch.cuda.current_stream().wait_stream(overlap_stream)  # logged values come from the learning stream
            mean = lambda x: torch.stack([torch.as_tensor(v, device=dev) for v in x]).mean().item() if x else 0.0  # noqa: E731
            ips = args.log_every / (time.time() - t_log)
            t_log = time.time()
            term_frac = mean(stats["term"]) / max(mean(stats["done"]), 1e-8)
            row = [it + 1, (time.time() - t_start) / 3600, collector.sim_steps, mean(agg["wm"]), mean(agg["wm8"]),
                   mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]), mean(agg["gn"]), mean(agg["surv"]),
                   mean(stats["r"]), mean(stats["ep_len"]), mean(stats["ep_ret"]), term_frac, ips, lr,
                   float(learner.opt_pi.param_groups[-1]["lr"]), mean(stats["clamp"]), mean(stats["action_rate"]),
                   mean(agg["tv"])]
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n")
            log_f.flush()
            values = dict(zip(columns.split(","), row, strict=True))
            for column, tag in SCALAR_TAGS.items():
                writer.add_scalar(tag, values[column], it + 1)
            fs.refresh_hazard()  # the state clock reads the per-clip hazard mass
            print(f"it {it + 1} | {clock.elapsed():.0f} s | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} "
                  f"v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} | sim_r {row[10]:.3f} ep_len {row[11]:.1f} "
                  f"ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s", flush=True)
            stats = {k: [] for k in stats_keys}
            agg = {k: [] for k in agg}
        completed_it = it + 1
        exam_iteration = state.pop("exam_iteration", False)
        if clock.compile_s == compile_before and not exam_iteration:
            # an exam iteration (about 30 s) is not an update: it does not set the time an update may take
            clock.max_update = max(time.monotonic() - iteration_start, clock.max_update * .95)
        if checkpoints_due and clock.elapsed() >= checkpoints_due[0]:
            torch.cuda.synchronize()
            save_policies(f"at_{int(checkpoints_due.pop(0)):04d}s")

    # ---- hand-in ------------------------------------------------------------------------------------------------------
    torch.cuda.synchronize()
    final = save_policies("final")
    log_f.close(), writer.close()
    atomic_json(os.path.join(args.log_dir, "timing.json"), {
        **final, "phase_timings": clock.phases, "t0_s": state.get("t0"), "t1_s": state["t1"],
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
        "phase_accounting": "CPU enqueue wall times; subphases overlap their parents."})
    print(json.dumps({"final": final["checkpoint_path"], "process_to_checkpoint_s": final["process_to_checkpoint_s"],
                      "deadline_met": final["deadline_met"], "iteration": completed_it}), flush=True)
