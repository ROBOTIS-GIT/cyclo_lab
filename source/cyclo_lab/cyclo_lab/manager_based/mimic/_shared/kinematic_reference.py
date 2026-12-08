# Copyright 2026 ROBOTIS CO., LTD.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Kiwoong Park

"""Keep only root/joint motion on the GPU; reconstruct selected body frames."""

import torch

from cyclo_lab.utils.k1_kinematics import UrdfKinematics
from cyclo_lab.utils.k1_motion_physics import validate_motion_physics
from cyclo_lab.utils.motion_npz import load_motion_npz

# The motion root, which tracking_contract also requires as the anchor.
ROOT_BODY = "pelvis"

FIELDS = ("joint_position", "joint_velocity", "root_position", "root_orientation",
          "root_linear_velocity", "root_angular_velocity")

# Tensors received from another process, keyed by MotionLibraryCommandCfg.shared_reference.
# A configclass copies its fields, so the configuration carries only the key.
_SHARED = {}


def register_shared_reference(key, payload):
    _SHARED[key] = payload


def take_shared_reference(key):
    try:
        return _SHARED.pop(key)
    except KeyError:
        raise KeyError(f"No shared reference registered as {key!r}") from None


def shared_reference_payload(command, root_orientation_wxyz):
    """Root/joint reference tensors of a command, without copying them.

    Works for cached and on-demand references. In the cached case the root
    tensors are strided views of the body arrays; CUDA IPC shares their storage.
    ``root_orientation_wxyz`` is the training process's wxyz copy (IsaacMotion.root_quat_w),
    shared so that the receiver does not allocate its own.
    """
    reference = command.reference
    position, orientation, _, angular = reference.root_state(command.robot.body_names.index(ROOT_BODY))
    return dict(
        joint_position=reference.joint_position,
        joint_velocity=reference.joint_velocity,
        root_position=position,
        root_orientation=orientation,
        # Link-origin velocity: the value training writes and integrates.
        root_linear_velocity=command.root_velocity,
        root_angular_velocity=angular,
        root_orientation_wxyz=root_orientation_wxyz,
        motion_ends=command.motion_ends,
        motion_contracts=list(command.motion_contracts),
    )


class KinematicReference:
    def __init__(self, motion, motion_ends, motion_contracts, tracked_body_ids, *, urdf, joint_names, body_names,
                 device, root_orientation_wxyz=None):
        """``motion`` maps each of FIELDS to its per-frame tensor on ``device``."""
        for name in FIELDS:
            setattr(self, name, motion[name])
        self.motion_ends = motion_ends
        self.motion_contracts = list(motion_contracts)
        self.num_frames = int(motion_ends[-1])
        # Set for a shared reference: the training process's wxyz copy, read by IsaacMotion.
        self.root_orientation_wxyz = root_orientation_wxyz
        self._tracked_body_ids = tracked_body_ids
        self.fk = UrdfKinematics(urdf, joint_names, body_names, device)
        self.root_id = body_names.index(ROOT_BODY)
        self.fps = 50
        self._current_frames = None
        self._current_body_state = None

    @classmethod
    def from_files(cls, paths, tracked_body_ids, *, urdf, joint_names, body_names, device):
        root = body_names.index(ROOT_BODY)
        chunks = {name: [] for name in FIELDS}
        contracts = []
        lengths = []
        # Load one clip on the CPU at a time. Never concatenate full-body arrays
        # or briefly allocate a full-body GPU cache before discarding it.
        for path in paths:
            contract, root_velocity = validate_motion_physics(path, urdf)
            data = load_motion_npz(path, joint_names=joint_names, body_names=body_names)
            contracts.append(contract)
            lengths.append(contract["frames"])
            values = (
                data["joint_pos"], data["joint_vel"],
                data["body_pos_w"][:, root], data["body_quat_w"][:, root],
                root_velocity, data["body_ang_vel_w"][:, root],
            )
            for name, value in zip(FIELDS, values, strict=True):
                chunks[name].append(torch.as_tensor(value, dtype=torch.float32).clone())
        motion = {name: torch.cat(chunks.pop(name)).to(device) for name in FIELDS}
        return cls(motion, torch.tensor(lengths, device=device).cumsum(0), contracts, tracked_body_ids,
                   urdf=urdf, joint_names=joint_names, body_names=body_names, device=device)

    @classmethod
    def from_shared(cls, payload, tracked_body_ids, *, urdf, joint_names, body_names, device):
        """Use another process's tensors as they are: no NPZ reads and no GPU copies."""
        for name in FIELDS:
            if payload[name].device != torch.device(device):
                raise ValueError(f"Shared reference {name} is on {payload[name].device}, not {device}")
        return cls({name: payload[name] for name in FIELDS}, payload["motion_ends"], payload["motion_contracts"],
                   tracked_body_ids, urdf=urdf, joint_names=joint_names, body_names=body_names, device=device,
                   root_orientation_wxyz=payload["root_orientation_wxyz"])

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
