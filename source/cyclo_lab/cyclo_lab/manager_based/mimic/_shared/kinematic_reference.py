# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Kiwoong Park

"""Keep only root/joint motion on the GPU; reconstruct selected body frames."""

import torch

from cyclo_lab.utils.k1_kinematics import UrdfKinematics
from cyclo_lab.utils.k1_motion_physics import validate_motion_physics
from cyclo_lab.utils.motion_npz import load_motion_npz


class KinematicReference:
    def __init__(self, paths, tracked_body_ids, *, urdf, joint_names, body_names, device):
        self._tracked_body_ids = tracked_body_ids
        self.fk = UrdfKinematics(urdf, joint_names, body_names, device)
        self.root_id = body_names.index("pelvis")
        fields = ("joint_position", "joint_velocity", "root_position", "root_orientation",
                  "root_linear_velocity", "root_angular_velocity")
        chunks = {name: [] for name in fields}
        self.motion_contracts = []
        lengths = []
        # Load one clip on the CPU at a time. Never concatenate full-body arrays
        # or briefly allocate a full-body GPU cache before discarding it.
        for path in paths:
            contract, root_velocity = validate_motion_physics(path, urdf)
            data = load_motion_npz(path, joint_names=joint_names, body_names=body_names)
            self.motion_contracts.append(contract)
            lengths.append(contract["frames"])
            values = (
                data["joint_pos"], data["joint_vel"],
                data["body_pos_w"][:, self.root_id], data["body_quat_w"][:, self.root_id],
                root_velocity, data["body_ang_vel_w"][:, self.root_id],
            )
            for name, value in zip(fields, values, strict=True):
                chunks[name].append(torch.as_tensor(value, dtype=torch.float32).clone())
        for name in fields:
            setattr(self, name, torch.cat(chunks.pop(name)).to(device))
        self.motion_ends = torch.tensor(lengths, device=device).cumsum(0)
        self.num_frames = sum(lengths)
        self.fps = 50
        self._current_frames = None
        self._current_body_state = None

    def set_current_frames(self, frames):
        """Invalidate the shared FK result whenever the command changes its frame IDs.

        Only this environment-sized batch is cached. Other queries (such as
        next-frame termination checks or the viewer) remain independent.
        """
        self._current_frames = frames
        self._current_body_state = None

    def root_state(self, root):
        assert root == self.root_id
        return (self.root_position, self.root_orientation,
                self.root_linear_velocity, self.root_angular_velocity)

    def body_state(self, frames):
        if frames is self._current_frames and self._current_body_state is not None:
            return self._current_body_state
        p, q, v, w = self.fk(
            self.root_position[frames], self.root_orientation[frames][..., [3, 0, 1, 2]],
            self.joint_position[frames], self.root_linear_velocity[frames],
            self.root_angular_velocity[frames], self.joint_velocity[frames],
        )
        state = p, q[..., [1, 2, 3, 0]], v, w
        if frames is self._current_frames:
            self._current_body_state = state
        return state

    def body_position_at(self, frames):
        return self.body_state(frames)[0][:, self._tracked_body_ids]

    def body_orientation_at(self, frames):
        return self.body_state(frames)[1][:, self._tracked_body_ids]

    def body_linear_velocity_at(self, frames):
        return self.body_state(frames)[2][:, self._tracked_body_ids]

    def body_angular_velocity_at(self, frames):
        return self.body_state(frames)[3][:, self._tracked_body_ids]
