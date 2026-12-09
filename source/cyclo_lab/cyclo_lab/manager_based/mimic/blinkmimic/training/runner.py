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

"""BlinkMimic learning from Isaac articulation transitions, with torch imagination."""

from dataclasses import dataclass
import math
import time

import torch

from cyclo_lab.utils.episode_metrics import EpisodeMetrics
from .. import export
from ..core import networks, rotations
from cyclo_lab.manager_based.mimic._shared.motion_bridge import IsaacMotionBridge
from ..core.buffer import ReplayBuffer
from ..core.cuda_graph import Graphed
from ..core.kinematics import Kinematics
from ..core.mirror import Mirror
from ..core.motion import GOAL_Q_OFFSET
from ..core.optim import MuonAdam
from ..core.mdp import MDP, RewardCfg, flatten_state, inv_dim
from ..core.networks import Critic, Policy, RunningNorm, WorldModel
from ..core.learner import PolicyLearner, PolicyUpdateCfg, WorldModelLearner
from ..reference.motion import IsaacMotionLib
from ..core.rotations import quat_to_mat


def _prepare_optimizer_for_graph(optimizer, device):
    """Keep restored moments, but put learning rates and Adam steps on the GPU.

    Do this after loading a checkpoint: an eager optimizer state may carry CPU
    step counters and replace the constructor's fused/capturable group options.
    """
    if isinstance(optimizer, MuonAdam):
        optimizer.capturable = True
        optimizers = (optimizer.muon, optimizer.adam)
    else:
        optimizers = (optimizer,)
    for opt in optimizers:
        if isinstance(opt, torch.optim.Adam):
            options = dict(fused=True, capturable=True, foreach=None)
            opt.defaults.update(options)
            for group in opt.param_groups:
                group.update(options)
            for state in opt.state.values():
                if "step" in state:
                    state["step"] = state["step"].to(device)
        for group in opt.param_groups:
            group["lr"] = torch.as_tensor(group["lr"], device=device, dtype=torch.float32)


def configure_numerics(cfg, device):
    """Match native train.py: autocast MLPs only; state integration, FK and
    rewards retain FP32. ELEMENTWISE lets compile fuse small rotations."""
    is_cuda = torch.device(device).type == "cuda"
    networks.AMP_DTYPE = torch.bfloat16 if is_cuda and cfg.amp == "bf16" else None
    rotations.ELEMENTWISE = cfg.fused_rot
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return is_cuda


def make_mdp(bridge, motion, default, context_dim):
    reward_cfg = RewardCfg(term_height=bridge.anchor_pos_threshold, term_tilt=bridge.anchor_ori_threshold,
                           foot_contact_z=bridge.env.cfg.foot_contact_z)
    mdp = MDP(Kinematics(bridge), motion, default, context_dim, cfg=reward_cfg)
    mdp.feet = [bridge.fk.body_names.index(side + "_ankle_roll_link") for side in ("left", "right")]
    return mdp


def make_policy(cfg, bridge, mdp, motion, default):
    scale, _ = bridge.action_transform()
    skip = (GOAL_Q_OFFSET, default.tolist(), scale.tolist()) if cfg.pi_ref_skip else None
    return Policy(
        mdp.obs_dim,
        motion.goal_dim(cfg.goal_frames),
        bridge.num_actions,
        hist=cfg.hist,
        enc_hidden=cfg.enc_hidden,
        dec_hidden=cfg.dec_hidden,
        ref_skip=skip,
    ).to(bridge.device)


def split_state(x, n):
    return (
        x[:, :3],
        quat_to_mat(x[:, 3:7]),
        x[:, 7 + n : 10 + n],
        x[:, 10 + n : 13 + n],
        x[:, 7 : 7 + n],
        x[:, 13 + n :],
    )


def context(env):
    """Privileged dynamics context: friction, encoder offsets and torso COM shift."""
    return torch.cat((env.tracking_friction, -env.encoder_bias, env.tracking_com_delta), -1)


def push_history(history, observation, steps, length):
    """Append ``observation``; a world whose episode just started repeats it ``length`` times."""
    initial = observation[:, None].expand(-1, length, -1)
    if history is None:
        return initial
    shifted = torch.cat((history[:, 1:], observation[:, None]), dim=1)
    return torch.where(steps[:, None, None] == 0, initial, shifted)


@dataclass
class BlinkCfg:
    compile_kernels: bool = True
    cuda_graph: bool = True
    amp: str = "bf16"
    fused_rot: bool = True
    log_every: int = 50
    hist: int = 10
    goal_frames: int = 10
    wm_batch: int = 2048
    pi_batch: int = 2048
    utd: float = 0.4
    warmup_steps: int = 64
    eprobe_start: int = 1000
    eprobe_every: int = 125
    eprobe_max: int = 0  # 0: evaluate every tile; otherwise cycle through partial sweeps.
    eprobe_steps: int = 20  # Evaluation steps launched per training iteration (native --eprobe_async 20).
    # Reference body states by FK on demand instead of a per-frame cache. Body poses then come from
    # FK rather than the NPZ body arrays: equal up to float32 rounding (about 6e-4 mm on the K1 dances).
    no_body_cache: bool = False
    wm_window: int = 8
    horizon: int = 32
    enc_hidden: tuple = (2048, 1024, 512, 256)
    dec_hidden: tuple = (2048, 1024, 512, 256)
    wm_hidden: tuple = (1024, 1024, 1024)
    pi_ref_skip: bool = True
    wm_structured: bool = True
    wm_batches: int = 5
    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_value_cap: bool = False
    contact_reward: float = 0.25
    pi_ema: float = 0.995
    buffer_steps: int = 1024
    action_noise: float = 0.1
    pi_opt: str = "muon"
    wm_opt: str = "muon"
    lr: float = 4e-4
    gamma: float = 0.99
    lam: float = 0.95


class IsaacBlinkMimicRunner:
    actor_export = export
    family = "blinkmimic"
    active_encoders = ("motion",)

    def __init__(self, env, cfg):
        self.cfg, self.env = cfg, env
        self.bridge = bridge = IsaacMotionBridge(env)
        self.device = bridge.device
        is_cuda = configure_numerics(cfg, self.device)
        compile_kernels = cfg.compile_kernels and is_cuda
        self.cuda_graph = cfg.cuda_graph and is_cuda
        # Native train.py sets this separately from PolicyUpdateCfg.no_sync.
        # Running statistics must not read CUDA scalars on the host during capture.
        RunningNorm.no_sync = self.cuda_graph
        self.metrics = EpisodeMetrics(bridge.env.num_envs, self.device, reward_scale=0.1)
        self.motion = IsaacMotionLib(bridge, cache_bodies=not cfg.no_body_cache)
        self.sampler = None
        if hasattr(bridge.env, "encoder_bias"):
            from .reset_sampling import BlinkResetSampler

            command = bridge.env.command_manager.get_term("reference_trajectory")
            self.sampler = command.sampler = BlinkResetSampler(bridge.env, command, cfg.gamma)
        joints = bridge.num_actions
        default = bridge.robot.data.default_joint_pos.torch[0]
        self.xi = default.new_zeros(bridge.env.num_envs, 1 + joints + 3)
        self.mdp = make_mdp(bridge, self.motion, default, self.xi.shape[-1])
        self.motion.set_ref_contact(self.mdp.feet)
        self.mirror = Mirror(
            bridge.robot,
            {"joint_offset": slice(1, joints + 1), "com": slice(joints + 1, joints + 4)},
            self.device,
        )
        goal_dim = self.motion.goal_dim(cfg.goal_frames)
        self.actor = make_policy(cfg, bridge, self.mdp, self.motion, default)
        self.dynamics = WorldModel(
            joints,
            self.xi.shape[-1],
            hidden=cfg.wm_hidden,
            structured=cfg.wm_structured,
            dt=bridge.step_dt,
        ).to(self.device)
        self.critic = Critic(inv_dim(joints) + self.mdp.critic_extra + goal_dim).to(self.device)
        self.average = torch.optim.swa_utils.AveragedModel(
            self.actor, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg.pi_ema), use_buffers=True
        )
        self.decay_start = None
        self.optimizers = {
            "dynamics": MuonAdam(
                self.dynamics, [self.dynamics.net], lr=cfg.lr, betas=(0.9, 0.999), fused=default.is_cuda
            ) if cfg.wm_opt == "muon" else torch.optim.Adam(
                self.dynamics.parameters(), lr=cfg.lr, fused=default.is_cuda
            ),
            "actor": MuonAdam(
                self.actor, [self.actor.enc, self.actor.dec], lr=4 * cfg.lr, fused=default.is_cuda
            ) if cfg.pi_opt == "muon" else torch.optim.Adam(
                self.actor.parameters(), lr=4 * cfg.lr, betas=(0.9, 0.95), fused=default.is_cuda
            ),
            "critic": torch.optim.Adam(self.critic.parameters(), lr=cfg.lr),
        }
        self.buffer = ReplayBuffer(
            cfg.buffer_steps, bridge.env.num_envs, self.device, joints, self.xi.shape[-1]
        )
        self.wm_learner = WorldModelLearner(
            self.dynamics, self.optimizers["dynamics"], self.normalized_context,
            num_joints=joints, window=cfg.wm_window, batch_size=cfg.wm_batch,
            mirror=self.mirror, mirror_fraction=0.5,
            compile_kernels=compile_kernels,
        )
        self.policy_learner = PolicyLearner(
            PolicyUpdateCfg(
                hist=cfg.hist, goal_frames=cfg.goal_frames, horizon=cfg.horizon,
                pi_batch=cfg.pi_batch, gamma=cfg.gamma, lam=cfg.lam, contact_reward=cfg.contact_reward,
                critic_epochs=cfg.critic_epochs, critic_minibatches=cfg.critic_minibatches,
                critic_value_cap=cfg.critic_value_cap,
                pi_clip_value=0.1, pi_ema=cfg.pi_ema,
                no_sync=self.cuda_graph, cuda_graph=self.cuda_graph,
            ),
            self.actor, self.critic, self.dynamics, self.optimizers["actor"], self.optimizers["critic"],
            self.mdp, self.motion, self.normalized_context, average=self.average,
            bounded_starts=True, keep_partial_minibatches=True, check_finite=not self.cuda_graph,
            compile_kernels=compile_kernels, compile_bootstrap=compile_kernels,
            compile_critic=compile_kernels,
        )
        self._wm_update = self._update_world_model
        if self.policy_learner.value_cap is not None:
            print(f"critic value cap: {self.policy_learner.value_cap:g}")
        self._policy_update = lambda: self.policy_learner.update(self.buffer)
        self._updates_ready = False
        self.steps = torch.zeros(bridge.env.num_envs, device=self.device, dtype=torch.int32)
        self.previous = torch.zeros_like(bridge.robot.data.joint_pos.torch)
        self.history = None
        self.iteration = 0
        self.probe = None  # Created by the first eprobe schedule check; owns a separate process.
        # Compile collection tensors separately from simulator stepping, resets,
        # and variable-size filtering. Keep the modules unchanged for checkpoints
        # and export; playback continues to use the eager EMA policy.
        self._collect_obs = self.mdp.obs
        self._collect_goal = self.motion.goal
        self._collect_action = self.actor.forward
        self._collect_reward = self.mdp.reward
        self._wm_norm_data = self._world_model_norm_data
        if compile_kernels:
            self._collect_obs = torch.compile(self._collect_obs)
            self._collect_goal = torch.compile(self._collect_goal)
            self._collect_action = torch.compile(self._collect_action)
            self._collect_reward = torch.compile(self._collect_reward)
            self._wm_norm_data = torch.compile(self._wm_norm_data)

    def _world_model_norm_data(self, state, after, action, previous, xi):
        wm = self.dynamics
        return (
            wm.inputs(state, action, previous, self.normalized_context(xi)),
            wm.targets(state, after),
            wm.increments(state, after),
        )

    def normalized_context(self, raw):
        if not hasattr(self.bridge.env, "encoder_bias"):
            return raw
        return torch.cat(((raw[..., :1] - 0.75) / 0.45, raw[..., 1:-3] / 0.01, raw[..., -3:] / 0.05), -1)

    def state(self, x=None):
        return split_state(self.bridge.generalized_state() if x is None else x, self.bridge.num_actions)

    def current_context(self):
        """The dynamics context of this step; zeros without dynamics randomization."""
        if hasattr(self.bridge.env, "encoder_bias"):
            self.xi = context(self.bridge.env)
        return self.xi

    @torch.no_grad()
    def step(self, training):
        state, f = self.state(), self.bridge.frame_ids()
        observe = self._collect_obs if training else self.mdp.obs
        observation = observe(state, self.previous, self.current_context(), f)
        if training:
            observation = self.mdp.add_noise(observation)
        self.history = push_history(self.history, observation, self.steps, self.cfg.hist)
        make_goal = self._collect_goal if training else self.motion.goal
        goal = make_goal(f, self.cfg.goal_frames)
        if training:
            self.actor.obs_norm.update(observation)
            self.actor.goal_norm.update(goal)
        policy = self._collect_action if training else self.average.module
        action = policy(self.history, goal)
        if training:
            action = (action + torch.randn_like(action) * self.cfg.action_noise).clamp(-20, 20)
        resets = self.bridge.reset_counts()
        _, reward, term, trunc, extras = self.env.step(action)
        done = term | trunc | (self.bridge.reset_counts() != resets)
        if training:
            after = self.bridge.generalized_state()
            captured = "final_obs" in extras and "tracking_state" in extras["final_obs"]
            if captured:
                after = torch.where((term | trunc)[:, None], extras["final_obs"]["tracking_state"], after)
            after = self.state(after)
            if self.sampler is not None:
                next_frame = (f + 1).minimum(self.motion.clip_end[self.motion.clip_id[f]])
                reward = self._collect_reward(after, next_frame, action, self.previous)
                self.sampler.record(f, reward, term, done, self.steps)
            self.mean_step_reward = reward.mean() / 0.1
            if done.any():
                normalized = (self.metrics.returns + reward) / ((self.steps + 1) * 0.1)
                self.recent_tracking = float(normalized[done].mean())
            self.metrics.record(reward, done, terminated=term)
            wm = self.dynamics
            valid = (~done | captured) & torch.isfinite(flatten_state(after)).all(-1)
            if valid.any():
                wm_in, wm_out, wm_inc = self._wm_norm_data(
                    state, after, action, self.previous, self.xi
                )
                wm.in_norm.update(wm_in[valid])
                wm.out_norm.update(wm_out[valid])
                wm.inc_norm.update(wm_inc[valid])
            self.buffer.add(
                dict(
                    s=flatten_state(state),
                    s1=flatten_state(after),
                    a=action,
                    a_prev=self.previous,
                    xi=self.xi,
                    f=f,
                    ep_step=self.steps,
                    done=done,
                    cut=done,
                    r=reward,
                )
            )
        self.steps = torch.where(done, 0, self.steps + 1)
        self.previous = torch.where(done[:, None], 0.0, action)
        return term, done

    def actor_checkpoint(self):
        return dict(
            pi=self.average.module.state_dict(),
            pi_live=self.actor.state_dict(),
            pi_avg=self.average.state_dict(),
        )

    def restore_actor(self, bundle, *, training=False):
        def weights(saved):
            if not training or not self.cfg.pi_ref_skip:
                return saved
            # Transfer training uses the current action transform. Playback and
            # export retain the learned policy's reference skip unchanged.
            saved = saved.copy()
            current = self.actor.state_dict()
            for name in ("ref_q0", "ref_alpha"):
                saved[name] = current[name]
            return saved

        self.actor.load_state_dict(weights(bundle.get("actor_live", bundle["actor"])))
        average = bundle.get("average_actor", bundle["actor"]) if training else bundle["actor"]
        self.average.module.load_state_dict(weights(average))
        self.average.n_averaged.fill_(bundle["ema_updates"])
        self.decay_start = bundle["decay_start"]

    def checkpoint_optimizers(self):
        return {name: [optimizer] for name, optimizer in self.optimizers.items()}

    def start_playback(self, encoder, velocity_command, motions):
        from cyclo_lab.manager_based.mimic._shared.play_viewer import TrackingPlayViewer

        return TrackingPlayViewer.create(self, motions)

    def play_step(self):
        self.step(False)

    def reset_playback_history(self):
        self.history = None
        self.steps.zero_()
        self.previous.zero_()

    def train_iteration(self, collection_steps=None):
        collection_start = time.perf_counter()
        if self.buffer.size == 0:
            if torch.device(self.device).type == "cuda":
                # Newton captures its physics graph on the first collection step.
                torch.cuda.synchronize(self.device)
                torch.cuda.empty_cache()
            for _ in range(max(self.cfg.warmup_steps, self.cfg.wm_window, self.cfg.hist)):
                self.step(True)
        steps = collection_steps
        if steps is None:
            rate = self.cfg.utd
            steps = int((self.iteration + 1) / rate) - int(self.iteration / rate)
        rewards = []
        for _ in range(steps):
            self.step(True)
            rewards.append(self.mean_step_reward)
        logs = self.metrics.scalars(reset=False)
        if "Train/mean_reward" in logs:
            logs["Train/mean_episode_return"] = logs.pop("Train/mean_reward")
        logs["Train/mean_reward"] = (
            torch.stack(rewards).mean().item() if rewards else self.mean_step_reward.item()
        )
        logs["Perf/collection_time"] = time.perf_counter() - collection_start
        return logs | self.update()

    def update(self):
        if not self._updates_ready:
            if self.cuda_graph:
                # Prepare after checkpoint restoration, before the first update.
                for optimizer in self.optimizers.values():
                    _prepare_optimizer_for_graph(optimizer, self.device)
                self.buffer.use_device_ptr(device_size=True)
                self._wm_update = Graphed(self._wm_update, lambda: True)
                self._policy_update = Graphed(
                    self._policy_update, lambda: int(self.average.n_averaged) > 0
                )
            self._updates_ready = True
        if self.decay_start is None and (
            self.iteration >= 1400 or getattr(self, "recent_tracking", 0) >= 0.75
        ):
            self.decay_start = self.iteration
        progress = (
            min(1.0, (self.iteration - self.decay_start) / 300) if self.decay_start is not None else 0.0
        )
        lr = self.cfg.lr * (0.03 + 0.97 * (1 + math.cos(math.pi * min(self.iteration / 250000, 1.0))) / 2)
        for name, optimizer in self.optimizers.items():
            for group in optimizer.param_groups:
                value = lr * (4 - 3 * progress if name == "actor" else 1)
                if torch.is_tensor(group["lr"]):
                    group["lr"].fill_(value)
                else:
                    group["lr"] = value
        wm_start = time.perf_counter()
        world_results = [
            self._wm_update()
            for _ in range(self.cfg.wm_batches)
        ]
        wm_loss, wm_error = torch.stack([torch.stack(result) for result in world_results]).mean(0).tolist()
        wm_time = time.perf_counter() - wm_start
        policy_start = time.perf_counter()
        averaged = int(self.average.n_averaged)
        policy_loss, value_loss, reward, grad_norm, survival = self._policy_update()
        # The captured native EMA updates tensors; its host counter stays outside the graph.
        if self.cuda_graph and int(self.average.n_averaged) == averaged:
            self.average.n_averaged.add_(1)
        self.iteration += 1
        logs = {
            "Loss/world_model": wm_loss,
            f"BlinkMimic/world_model_error_{self.cfg.wm_window}_steps": wm_error,
            "Loss/policy": policy_loss.item(),
            "Loss/value_function": value_loss.item(),
            "Policy/gradient_norm": grad_norm.item(),
            "BlinkMimic/nonfinite_updates": self.policy_learner.nonfinite.item(),
            "BlinkMimic/imagined_reward": reward.item(),
            "BlinkMimic/imagined_survival": survival.item(),
            "Loss/learning_rate": lr,
            "Loss/policy_learning_rate": lr * (4 - 3 * progress),
            "Policy/learning_rate_multiplier": 4 - 3 * progress,
        }
        logs["Perf/world_model_learning_time"] = wm_time
        logs["Perf/policy_learning_time"] = time.perf_counter() - policy_start
        logs["Perf/learning_time"] = wm_time + logs["Perf/policy_learning_time"]
        return logs

    def _update_world_model(self):
        # Collectors without terminal observations cannot train on the reset transition.
        return self.wm_learner.update(
            self.buffer, exclude_cuts=self.sampler is None, check_finite=not self.cuda_graph
        )
