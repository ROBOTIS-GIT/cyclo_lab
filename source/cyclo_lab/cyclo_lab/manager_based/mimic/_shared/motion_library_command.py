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
# Authors: Kiwoong Park, Woojae Lee
# Reset adapted from Cyclo's ReferenceTrajectoryCommand (whole_body_tracking MIT
# attribution retained in THIRD_PARTY_LICENSES.md); link-velocity writes added.
"""Motion library targets and reset twists use world link-origin velocities."""

import warnings

import torch
from isaaclab.utils.math import quat_from_euler_xyz, quat_mul, sample_uniform
from cyclo_lab.manager_based.mimic.beyondmimic.mdp.commands import ReferenceTrajectoryCommand
from cyclo_lab.utils.k1_motion_physics import validate_motion_physics
from cyclo_lab.utils.k1_kinematics import UrdfKinematics
from .kinematic_reference import ROOT_BODY, KinematicReference, take_shared_reference


def at_motion_end(env, command_name):
    command = env.command_manager.get_term(command_name)
    # Super targets the next frame; Blink targets its current physical frame.
    ahead = 1 if command.cfg.targets_next_frame else 2
    return torch.isin(command.frame_ids + ahead, command.motion_ends)


class MotionLibraryCommand(ReferenceTrajectoryCommand):
    def anchor_pos_w_at(self, frames):
        if self._anchor_is_root:
            return self.reference.root_state(self._root_id)[0][frames] + self._env.scene.env_origins
        return super().anchor_pos_w_at(frames)

    def anchor_quat_w_at(self, frames):
        if self._anchor_is_root:
            return self.reference.root_state(self._root_id)[1][frames]
        return super().anchor_quat_w_at(frames)

    @property
    def termination_frame_ids(self):
        # Isaac tests for termination before advancing the command. Blink observes
        # frame f before the step and compares the resulting pose with frame f+1.
        if getattr(self.cfg, "clip_timeout", False) and not self.cfg.targets_next_frame:
            ends = self.motion_ends[torch.bucketize(self.frame_ids, self.motion_ends, right=True)]
            return (self.frame_ids + 1).minimum(ends - 1)
        return self.frame_ids

    def _load_reference(self, path):
        paths = [path, *getattr(self.cfg, "additional_motions", ())]
        if self.cfg.shared_reference is not None and not self.cfg.no_body_cache:
            raise ValueError("A shared reference provides root/joint motion only; set no_body_cache")
        if self.cfg.no_body_cache:
            options = dict(
                urdf=self.robot.cfg.spawn.asset_path, joint_names=self.robot.joint_names,
                body_names=self.robot.body_names, device=self.device,
            )
            if self.cfg.shared_reference is not None:
                reference = KinematicReference.from_shared(
                    take_shared_reference(self.cfg.shared_reference), self.tracked_body_ids, **options
                )
            else:
                reference = KinematicReference.from_files(paths, self.tracked_body_ids, **options)
            self.motion_ends = reference.motion_ends
            self.motion_contracts = reference.motion_contracts
            self.root_velocity = reference.root_linear_velocity
            return reference
        clips = [super(MotionLibraryCommand, self)._load_reference(p) for p in paths]
        if any(float(torch.as_tensor(clip.fps).item()) != 50 for clip in clips):
            raise ValueError("Native tracking requires 50 Hz references")
        self.motion_ends = torch.tensor([clip.num_frames for clip in clips], device=self.device).cumsum(0)
        contracts, velocities = zip(*(validate_motion_physics(p, self.robot.cfg.spawn.asset_path) for p in paths))
        self.motion_contracts = contracts
        self.root_velocity = torch.cat(velocities).to(self.device)
        reference = clips[0]
        if len(clips) > 1:
            for key in (
                "joint_position",
                "joint_velocity",
                "_body_position_w",
                "_body_orientation_w",
                "_body_linear_velocity_w",
                "_body_angular_velocity_w",
            ):
                setattr(reference, key, torch.cat([getattr(clip, key) for clip in clips]))
            reference.num_frames = int(self.motion_ends[-1])
        return reference

    def _sample_start_frames(self, env_ids):
        if getattr(self, "playback_frames", None) is not None:
            self.frame_ids[env_ids] = self.playback_frames[env_ids]
            return
        if not self.cfg.start_from_zero and getattr(self, "sampler", None) is not None:
            self.frame_ids[env_ids] = self.sampler.sample(env_ids)
            return
        if not self.cfg.start_from_zero or len(self.motion_ends) == 1:
            super()._sample_start_frames(env_ids)
            if getattr(self.cfg, "clip_timeout", False):
                frames = self.frame_ids[env_ids]
                self.frame_ids[env_ids] = frames - torch.isin(frames, self.motion_ends - 1).long()
            return
        # Replay each chosen clip from its beginning; the next clip follows a wrap.
        index = torch.bucketize(self.frame_ids[env_ids], self.motion_ends, right=True)
        starts = torch.cat((self.motion_ends.new_zeros(1), self.motion_ends[:-1]))
        if getattr(self.cfg, "clip_timeout", False):
            offset = 1 if self.cfg.targets_next_frame else 2
            at_end = self.frame_ids[env_ids] + offset >= self.motion_ends[index.clamp(max=len(starts) - 1)]
            index = index + at_end.long()
        self.frame_ids[env_ids] = starts[index.remainder(len(starts))]

    def sampling_state(self):
        return dict(
            clips=[c["sha256"] for c in self.motion_contracts],
            ends=self.motion_ends.cpu(),
            scores=self.failure_score_by_bin.cpu(),
            sampler=self._sampler_snapshot(),
            inactive=getattr(self, "inactive_sampling", {}),
        )

    def _sampler_snapshot(self):
        sampler = getattr(self, "sampler", None)
        if sampler is None:
            return None
        frames = torch.arange(self.reference.num_frames, device=self.device)
        return dict(
            mode=type(sampler).__name__,
            bins=sampler.bins_at(frames).cpu(),
            stats={key: value.cpu() for key, value in sampler.statistics().items()},
        )

    def restore_sampling(self, saved):
        """Keep exact bins on resume and map shared clips by local frame on transfer."""
        keys = [c["sha256"] for c in self.motion_contracts]
        sampler = getattr(self, "sampler", None)
        snapshot = saved.get("sampler")
        mode = type(sampler).__name__ if sampler is not None else None
        if (snapshot or {}).get("mode") != mode:
            warnings.warn("Sampler mode changed or is unknown; starting fresh statistics", stacklevel=2)
            return
        if sampler is not None and snapshot:
            statistics = sampler.statistics()
            unchanged = keys == saved["clips"] and torch.equal(self.motion_ends.cpu(), saved["ends"])
            if unchanged:
                for name, value in snapshot["stats"].items():
                    if name in statistics and statistics[name].shape == value.shape:
                        statistics[name].copy_(value.to(self.device))
                self.inactive_sampling = saved.get("inactive", {}).copy()
            else:
                # Measurements belong to clips. Probabilities and sampling effort
                # describe the old library and must start fresh when it changes.
                archive = saved.get("inactive", {}).copy()
                begin = 0
                for key, end in zip(saved["clips"], saved["ends"].tolist(), strict=True):
                    bins, inverse = snapshot["bins"][begin:end].unique(return_inverse=True)
                    archive[key] = dict(
                        bins=inverse,
                        stats={name: value[bins] for name, value in snapshot["stats"].items()
                               if name not in ("probs", "effort")},
                    )
                    begin = end
                centers = sampler.bin_centers()
                begin = 0
                for key, end in zip(keys, self.motion_ends.tolist(), strict=True):
                    clip = archive.get(key)
                    if clip is not None and len(clip["bins"]) == end - begin:
                        mask = (centers >= begin) & (centers < end)
                        bins = clip["bins"].to(self.device)[centers[mask] - begin]
                        for name, value in clip["stats"].items():
                            if name in statistics:
                                statistics[name][mask] = value.to(self.device)[bins]
                    begin = end
                self.inactive_sampling = {key: value for key, value in archive.items() if key not in keys}
        old_scores = saved["scores"].to(self.device)
        if keys == saved["clips"] and len(old_scores) == self.start_bin_count:
            self.failure_score_by_bin.copy_(old_scores)
            return
        previous = {}
        begin = 0
        for key, end in zip(saved["clips"], saved["ends"].tolist(), strict=True):
            previous[key] = (begin, end)
            begin = end
        total = self.reference.num_frames
        centers = (
            (torch.arange(self.start_bin_count, device=self.device) + 0.5) * total / self.start_bin_count
        ).long()
        self.failure_score_by_bin.zero_()
        begin = 0
        for key, end in zip(keys, self.motion_ends.tolist(), strict=True):
            if key in previous:
                old_begin, old_end = previous[key]
                mask = (centers >= begin) & (centers < end)
                frame = (old_begin + centers[mask] - begin).clamp(max=old_end - 1)
                self.failure_score_by_bin[mask] = old_scores[
                    frame * len(old_scores) // int(saved["ends"][-1])
                ]
            begin = end

    def _advance_reference(self):
        clip = torch.bucketize(self.frame_ids, self.motion_ends, right=True)
        if getattr(self.cfg, "clip_timeout", False):
            self.frame_ids += (self.reset_step != self._env.common_step_counter).long()
        else:
            self.frame_ids += 1
        if self.cfg.no_body_cache:
            self.reference.set_current_frames(self.frame_ids)
        return torch.where(self.frame_ids >= self.motion_ends[clip])[0]

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        # The root (the anchor tracking_contract requires) is read from the root arrays: the body
        # cache holds the same values, and FK passes the root state through unchanged, so neither
        # needs the full body arrays or chain.
        self._root_id = self.robot.body_names.index(ROOT_BODY)
        self._anchor_is_root = self.robot_anchor_body_id == self._root_id
        self._first_body_is_root = self.cfg.body_names[0] == ROOT_BODY
        self.reset_step = torch.full_like(self.frame_ids, -1)
        self.motion_contract = self.motion_contracts[0]
        root_velocity = self.root_velocity
        self.resample_counts = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        if cfg.no_body_cache:
            self.reference.use_cuda_graph(self.num_envs)
            return
        ref = self.reference
        root = self._root_id
        fk = UrdfKinematics(self.robot.cfg.spawn.asset_path, self.robot.joint_names, self.robot.body_names, self.device)
        _, _, link_velocity, angular_velocity = fk(
            ref._body_position_w[:, root],
            ref._body_orientation_w[:, root, [3, 0, 1, 2]],
            ref.joint_position,
            root_velocity.to(self.device),
            ref._body_angular_velocity_w[:, root],
            ref.joint_velocity,
        )
        # Canonicalize only the in-memory view. Source NPZ stays byte-for-byte intact.
        ref._body_linear_velocity_w = link_velocity
        ref._body_angular_velocity_w = angular_velocity

    @property
    def robot_body_lin_vel_w(self):
        return self.robot.data.body_link_lin_vel_w.torch[:, self.tracked_body_ids]

    @property
    def robot_body_ang_vel_w(self):
        return self.robot.data.body_link_ang_vel_w.torch[:, self.tracked_body_ids]

    @property
    def robot_anchor_lin_vel_w(self):
        return self.robot.data.body_link_lin_vel_w.torch[:, self.robot_anchor_body_id]

    @property
    def robot_anchor_ang_vel_w(self):
        return self.robot.data.body_link_ang_vel_w.torch[:, self.robot_anchor_body_id]

    def _resample_command(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        if len(env_ids) == 0:
            return
        self.resample_counts[env_ids] += 1
        self._sample_start_frames(env_ids)
        if getattr(self.cfg, "clip_timeout", False):
            self.reset_step[env_ids] = self._env.common_step_counter
            ends = self.motion_ends[torch.bucketize(self.frame_ids[env_ids], self.motion_ends, right=True)]
            self.frame_ids[env_ids] = self.frame_ids[env_ids].minimum(ends - 2)
        if self.cfg.no_body_cache:
            self.reference.refresh_current_frames(self.frame_ids, env_ids)
        if self._first_body_is_root:
            # Only the reset environments' root, not every environment's tracked bodies.
            frames = self.frame_ids[env_ids]
            root_state = self.reference.root_state(self._root_id)
            position, orientation, linear, angular = (value[frames] for value in root_state)
            root_pos = position + self._env.scene.env_origins[env_ids]
            root_ori = orientation
            root_vel = torch.cat([linear, angular], -1)
        else:
            root_pos = self.body_pos_w[env_ids, 0].clone()
            root_ori = self.body_quat_w[env_ids, 0].clone()
            root_vel = torch.cat([self.body_lin_vel_w[env_ids, 0], self.body_ang_vel_w[env_ids, 0]], -1)
        keys = ("x", "y", "z", "roll", "pitch", "yaw")
        ranges = torch.tensor(
            [self.cfg.reset_pose_noise.get(k, (0.0, 0.0)) for k in keys],
            device=self.device,
        )
        noise = sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 6), device=self.device)
        root_pos += noise[:, :3]
        root_ori = quat_mul(quat_from_euler_xyz(noise[:, 3], noise[:, 4], noise[:, 5]), root_ori)
        ranges = torch.tensor(
            [self.cfg.reset_velocity_noise.get(k, (0.0, 0.0)) for k in keys],
            device=self.device,
        )
        root_vel += sample_uniform(ranges[:, 0], ranges[:, 1], root_vel.shape, device=self.device)
        joint_pos = self.joint_pos[env_ids].clone()
        joint_pos += sample_uniform(*self.cfg.reset_joint_position_noise, joint_pos.shape, joint_pos.device)
        use_hard_limits = getattr(self.cfg, "clip_timeout", False) and not self.cfg.targets_next_frame
        limits = (
            self.robot.data.default_joint_pos_limits if use_hard_limits else self.robot.data.soft_joint_pos_limits
        ).torch[env_ids]
        joint_pos = torch.clamp(joint_pos, limits[:, :, 0], limits[:, :, 1])
        self.robot.write_joint_state_to_sim_index(
            position=joint_pos, velocity=self.joint_vel[env_ids], env_ids=env_ids
        )
        self.robot.write_root_link_pose_to_sim_index(
            root_pose=torch.cat([root_pos, root_ori], -1), env_ids=env_ids
        )
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=root_vel, env_ids=env_ids)
        if getattr(self.cfg, "targets_next_frame", False):
            self.frame_ids[env_ids] += 1
            if self.cfg.no_body_cache:
                self.reference.refresh_current_frames(self.frame_ids, env_ids)
