# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/config.py.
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

"""Training configuration. Every default is the method's value."""
import argparse


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    # Run
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--log_dir", default='runs/run', help='Run directory')
    p.add_argument("--max_wall_seconds", type=float, default=900.0, help='Budget [s] from process start to the hand-in checkpoint')
    p.add_argument("--iterations", type=int, default=250000, help='Upper bound on iterations (the budget ends the run)')
    p.add_argument("--checkpoint_seconds", type=float, nargs='*', default=[], help='Process times [s] at which to also save at_XXXXs.pt (+ _live)')
    p.add_argument("--log_every", type=int, default=50)
    # Benchmark and data
    p.add_argument("--motion_dir", required=True, help="Library written by the task's prepare step")
    # Feasible start states (P_init)
    p.add_argument("--start_gap", type=float, default=0.01, help="Feasible start states: legs closer than this [m] at a clip's first frame are moved apart")
    # Environments, collection and replay
    p.add_argument("--num_envs", type=int, default=4320)
    p.add_argument("--validation_envs", type=int, default=256, help="Held-out environments (the local search's)")
    p.add_argument("--max_episode_steps", type=int, default=1000)
    p.add_argument("--buffer_steps", type=int, default=1000)
    p.add_argument("--utd", type=float, default=0.4, help='Updates per vectorized simulator step')
    p.add_argument("--warmup_steps", type=int, default=64)
    p.add_argument("--action_noise", type=float, default=0.1)
    p.add_argument("--action_noise_share", type=float, default=0.5, help='Share of environments that collect with action noise')
    p.add_argument("--replay_archive_levels", type=int, default=6)
    p.add_argument("--replay_archive_chunks", type=int, default=4)
    p.add_argument("--replay_archive_chunk_steps", type=int, default=16)
    p.add_argument("--replay_archive_mix", type=float, default=0.15, help='Share of replay draws from the archive')
    # Networks
    p.add_argument("--policy_hidden", type=int, nargs='+', default=[2048, 1024, 512, 256])
    p.add_argument("--wm_hidden", type=int, nargs='+', default=[2048, 2048, 2048])
    p.add_argument("--goal_frames", type=int, default=10)
    p.add_argument("--hist", type=int, default=10)
    p.add_argument("--action_prior", default='reference_pd')
    p.add_argument("--action_prior_rho", type=float, default=0.25)
    # World model
    p.add_argument("--wm_window", type=int, default=8)
    p.add_argument("--wm_batch", type=int, default=2048)
    p.add_argument("--wm_batches", type=int, default=10, help='World-model batches per iteration')
    p.add_argument("--wm_batches_after_warmup", type=int, default=4)
    p.add_argument("--wm_batch_switch_iter", type=float, default=1500.0)
    p.add_argument("--wm_only_iters", type=float, default=250.0, help='Iterations of world-model fitting before the actor starts')
    p.add_argument("--wm_semi_implicit", type=float, default=0.625)
    p.add_argument("--wm_body_loss", type=float, default=1.0)
    # Actor and critic
    p.add_argument("--horizon", type=int, default=32, help='Imagined steps per actor rollout')
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--pi_batch", type=int, default=1024)
    p.add_argument("--critic_epochs", type=int, default=2)
    p.add_argument("--critic_minibatches", type=int, default=4)
    p.add_argument("--critic_smoothness", type=float, default=0.001)
    p.add_argument("--adjoint_clip", type=float, default=3.0)
    p.add_argument("--actor_memory_share", type=float, default=0.25)
    p.add_argument("--adaptive_actor_share", type=float, default=0.1)
    # Learning rates and schedule (units of t1)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--policy_lr", type=float, default=0.0006)
    p.add_argument("--critic_lr_multiplier", type=float, default=3.0)
    p.add_argument("--encoder_lr_multiplier", type=float, default=0.1)
    p.add_argument("--lr_decay_iters", type=int, default=250000)
    p.add_argument("--lr_boost", type=float, default=3.0, help='LR factor until t1')
    p.add_argument("--state_half", type=float, default=0.82, help='t1: the number of failing clips falls to this share of its peak')
    p.add_argument("--state_boost_end", type=float, default=1.2, help='LR boost back to 1x by this multiple of t1, then 1/t decay')
    # Self-clearance costs in the imagined objective
    p.add_argument("--leg_clearance", type=float, default=1.0)
    p.add_argument("--leg_clearance_margin", type=float, default=0.05)
    p.add_argument("--admissible_cost", type=float, default=0.1)
    p.add_argument("--admissible_margin", type=float, default=0.01)
    p.add_argument("--admissible_floor", type=float, default=0.01)
    # World-model exams
    p.add_argument("--certify_at_t1", type=float, default=1.0, help='First exam at this multiple of t1')
    p.add_argument("--screen_evidence_every_s", type=float, default=60.0, help='Seconds between exams (and between screens before t1)')
    p.add_argument("--screen_evidence_half", type=float, default=0.95, help='t0: screens start when the failing clips fall to this share of their peak')
    p.add_argument("--certify_wm_exam", type=float, default=0.6, help='A clip fails the exam above this risk')
    p.add_argument("--certify_screen_segment", type=int, default=500)
    p.add_argument("--certify_screen_runup", type=int, default=100)
    # Resets: review, reverse bisection, carried states
    p.add_argument("--failure_review_share", type=float, default=0.6)
    p.add_argument("--failure_review_levels", type=int, default=2)
    p.add_argument("--review_recent", type=int, default=3, help='Review candidates: segments flagged in any of the last this many exams')
    # Local search
    p.add_argument("--search_groups", type=int, default=32)
    p.add_argument("--search_variants", type=int, default=8)
    p.add_argument("--search_horizon", type=int, default=32)
    p.add_argument("--search_push", type=int, default=8)
    p.add_argument("--search_sigma", type=float, default=1.0)
    p.add_argument("--search_opening_share", type=float, default=0.5)
    # Hand-in
    p.add_argument("--handin_ema_halflife", type=float, default=150.0, help='Hand-in = EMA of the policy weights with this half-life [actor updates]')
    p.add_argument("--handin_ema_start_s", type=float, default=300.0)
    # Read by other modules (the method's fixed values)
    p.add_argument("--actor_eps", type=float, default=1e-08)
    p.add_argument("--actor_spike_scale", type=float, default=2.0)
    p.add_argument("--actor_spike_window", type=int, default=200)
    p.add_argument("--critic_target_tau", type=float, default=0.005)
    p.add_argument("--soap_precondition_every", type=int, default=50)
    p.add_argument("--train_term_height", type=float, default=0.25)
    p.add_argument("--train_term_tilt", type=float, default=0.8)
    return p


def parse_args(argv=None):
    p = build_parser()
    args = p.parse_args(argv)
    if args.hist != 10 or args.goal_frames != 10:
        p.error("The benchmark's observation protocol needs hist=10 and goal_frames=10")
    if args.search_groups * args.search_variants != args.validation_envs:
        p.error("The local search needs validation_envs = search_groups x search_variants")
    args.imagination_steps = args.horizon  # control steps covered by one imagined rollout
    return args
