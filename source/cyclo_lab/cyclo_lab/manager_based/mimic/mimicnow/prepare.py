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

"""Prepare the MimicNow motion library of a K1 revision (see ``core.library``)."""

from pathlib import Path

from cyclo_lab.assets.robots.K1_rev1 import AI_SAPIENS_DESCRIPTION_DIR
from cyclo_lab.manager_based.mimic._shared.kinematic_reference import KinematicReference

from .. import REPO_ROOT
from .core import library
from .core.kinematics import Kinematics
from .core.robot import JOINT_NAMES

LIBRARY_ROOT = REPO_ROOT / ".mimicnow-data"


def mjcf_path(urdf):
    """MuJoCo model of the revision that ``urdf`` describes: the learner's kinematics and collision geometry."""
    revision = Path(urdf).parent.name
    return str(Path(AI_SAPIENS_DESCRIPTION_DIR) / "mujoco" / {"k1_rev1": "k1"}.get(revision, revision) / "k1.xml")


def clip_loader(urdf):
    body_names = list(Kinematics("cpu", mjcf_path(urdf)).body_names)

    def load(path):
        clip = KinematicReference.from_files(
            [path], [], urdf=urdf, joint_names=JOINT_NAMES, body_names=body_names, device="cpu"
        )
        return (clip.root_position, clip.root_orientation[:, [3, 0, 1, 2]], clip.root_linear_velocity,
                clip.root_angular_velocity, clip.joint_position, clip.joint_velocity)

    return load


def prepare_library(files, urdf, library_root=LIBRARY_ROOT):
    files = [Path(path) for path in files]
    return library.prepare(library_root, Path(urdf).parent.name, files, mjcf_path(urdf), clip_loader(urdf))
