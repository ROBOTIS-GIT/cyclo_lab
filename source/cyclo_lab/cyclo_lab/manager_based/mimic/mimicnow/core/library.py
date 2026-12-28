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
# Author: Eunsung Kim

"""Build a motion library: reference states, clip taxonomy and the robot's gap networks."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import gap_nets
from .kinematics import Kinematics
from .rotations import quat_to_mat


def library_key(files, mjcf_path):
    """Hash of everything the library depends on: the clips, the robot model and the code that builds it."""
    code = [Path(__file__).with_name(name) for name in ("library.py", "gap_nets.py", "self_collision.py")]
    digest = hashlib.sha256()
    for path in (*files, Path(mjcf_path), *code):
        digest.update(path.name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:16]


def write_states(files, output, load_clip):
    """states.npy, library.json and taxonomy.json; returns the joint angles of every frame.

    ``load_clip(path)`` returns the 50 Hz arrays (p, quat wxyz, v, w, q, qd) of one clip: pelvis link position,
    orientation and world velocities, joints in robot.JOINT_NAMES order.
    """
    names = [path.stem for path in files]
    if len(set(names)) != len(names):
        raise ValueError("Reference basenames must be unique clip identifiers")
    clips = []
    for path in files:
        p, quat, v, w, q, qd = (np.asarray(x, dtype=np.float32) for x in load_clip(path))
        R = quat_to_mat(torch.from_numpy(quat)).flatten(1).numpy()
        clips.append(np.concatenate((p, R, v, w, q, qd), 1).astype(np.float32))
    states = np.concatenate(clips)
    np.save(output / "states.npy", states)
    (output / "library.json").write_text(json.dumps({
        "num_frames": len(states),
        "motions": [
            {"name": name, "resampled_frames": len(clip), "source": str(path),
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for name, clip, path in zip(names, clips, files, strict=True)
        ],
    }, indent=2) + "\n")
    # The actor's clip sampling is balanced over groups, then families: one group, one family per clip.
    (output / "taxonomy.json").write_text(json.dumps({
        "format": "bones_categories_v1",
        "motion_names_sha256": hashlib.sha256(json.dumps(names, separators=(",", ":")).encode()).hexdigest(),
        "motion_count": len(names),
        "groups": [{"id": 0, "category": "task"}],
        "families": [{"id": i, "group_id": 0, "content_name": name} for i, name in enumerate(names)],
        "clip_group_ids": [0] * len(names),
        "clip_family_ids": list(range(len(names))),
    }) + "\n")
    return states[:, 18:18 + q.shape[1]]


def prepare(root, robot_name, files, mjcf_path, load_clip):
    """Return the library of ``files``, building it once per set of clips, robot model and code version."""
    output = Path(root) / f"{robot_name}-{library_key(files, mjcf_path)}"
    if output.is_dir():
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    building = Path(tempfile.mkdtemp(prefix=".building-", dir=output.parent))
    try:
        print(f"[INFO] Preparing motion library {output} (once per motion set)", flush=True)
        q = write_states(files, building, load_clip)
        kin = Kinematics("cpu", str(mjcf_path))
        gap_nets.fit(q, (kin.q_lo, kin.q_hi), str(mjcf_path), building)
        os.chmod(building, 0o755)
        building.rename(output)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    return output
