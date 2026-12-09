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
        self._graph_batch = self._graph = self._graph_frames = self._graph_state = None
        # Device index tensors: a Python list index is copied from the host, which a capture forbids.
        self._to_wxyz = torch.tensor([3, 0, 1, 2], device=device)
        self._to_xyzw = torch.tensor([1, 2, 3, 0], device=device)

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

    def refresh_current_frames(self, frames, env_ids):
        """Keep the shared FK result after only ``frames[env_ids]`` changed.

        FK is computed row by row, so recomputing the changed rows gives the values a
        full recomputation would. Without a current result this is set_current_frames.
        """
        # A graph replay of the full batch costs less than eager FK of a few rows.
        graphed = self._graph_batch is not None and frames.shape == (self._graph_batch,)
        if graphed or frames is not self._current_frames or self._current_body_state is None:
            self.set_current_frames(frames)
            return
        for cached, fresh in zip(self._current_body_state, self._fk_at(frames[env_ids]), strict=True):
            cached[env_ids] = fresh

    def root_state(self, root):
        assert root == self.root_id
        return (self.root_position, self.root_orientation,
                self.root_linear_velocity, self.root_angular_velocity)

    def use_cuda_graph(self, batch):
        """Replay FK for ``batch`` frames from one CUDA graph.

        FK launches hundreds of small kernels; replaying them as a graph runs the same
        kernels without the launch overhead, so values equal eager FK. Other batch sizes
        stay eager.
        """
        if torch.device(self.root_position.device).type == "cuda":
            self._graph_batch = batch

    def _fk_at(self, frames):
        if self._graph_batch is None or frames.shape != (self._graph_batch,):
            return self._body_state_at(frames)
        if self._graph is None:
            self._capture(frames)
        self._graph_frames.copy_(frames)
        self._graph.replay()
        # Replays overwrite the graph outputs, and a cached result is refreshed in place.
        return tuple(value.clone() for value in self._graph_state)

    def _capture(self, frames):
        self._graph_frames = frames.clone()
        side = torch.cuda.Stream(device=frames.device)
        side.wait_stream(torch.cuda.current_stream(frames.device))
        with torch.cuda.stream(side):  # Warm up outside the capture, as CUDA graphs require.
            self._body_state_at(self._graph_frames)
        torch.cuda.current_stream(frames.device).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            self._graph_state = self._body_state_at(self._graph_frames)
        self._graph = graph

    def _body_state_at(self, frames):
        p, q, v, w = self.fk(
            self.root_position[frames], self.root_orientation[frames][..., self._to_wxyz],
            self.joint_position[frames], self.root_linear_velocity[frames],
            self.root_angular_velocity[frames], self.joint_velocity[frames],
        )
        return p, q[..., self._to_xyzw], v, w

    def body_state(self, frames):
        if frames is self._current_frames and self._current_body_state is not None:
            return self._current_body_state
        state = self._fk_at(frames)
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
