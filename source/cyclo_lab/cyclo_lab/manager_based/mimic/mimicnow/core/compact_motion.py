# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/compact_motion.py.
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

"""Training-only compact storage of the reference.

:class:`.motion.MotionLib` keeps every reference frame as float32 values on the GPU. ``CompactMotionLib`` loads it the same way and then keeps the root position in float32 and the other
values (rotation matrix, velocities, joint positions and velocities) in float16. Reads return
float32. The evaluator builds the float32 library.
"""
import torch

from .motion import MotionLib
from .robot import NUM_J


class HalfField:
    """A reference field stored in float16, read as float32. Indexing with frame indices converts only the rows
    read; whole-array use (a torch function or a tensor method on the field) converts the field once, temporarily."""

    def __init__(self, data, tail):
        self.data, self.tail = data, tuple(tail)  # data: (frames, prod(tail)) float16
        self.device, self.dtype = data.device, torch.float32
        self.shape = torch.Size((data.shape[0],) + self.tail)

    def __len__(self):
        return self.data.shape[0]

    def dim(self):
        return 1 + len(self.tail)

    def _full(self):
        return self.data.float().reshape(self.shape)

    def __getitem__(self, idx):
        first, rest = (idx[0], tuple(idx[1:])) if isinstance(idx, tuple) else (idx, ())
        if rest and len(rest) == len(self.tail) and all(isinstance(r, int) for r in rest):  # one element per frame
            col = 0
            for r, size in zip(rest, self.tail):
                col = col * size + (r % size)
            return self.data[first, col].float()
        rows = self.data[first].float()
        rows = rows.reshape(rows.shape[:-1] + self.tail)
        if not rest:
            return rows
        lead = rows.dim() - len(self.tail)
        return rows[(slice(None),) * lead + rest]

    def __getattr__(self, name):  # tensor methods and properties on the whole field
        if name.startswith('__'):
            raise AttributeError(name)
        return getattr(self._full(), name)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        def conv(x):
            if isinstance(x, HalfField):
                return x._full()
            if isinstance(x, (list, tuple)):
                return type(x)(conv(y) for y in x)
            return x
        return func(*conv(args), **{k: conv(v) for k, v in (kwargs or {}).items()})


class CompactMotionLib(MotionLib):
    def __init__(self, directory, kin, device, reserve_gib=14.):
        super().__init__(directory, kin, device, reserve_gib=reserve_gib)
        states = self.states
        self.root_p = states[:, :3].clone()
        half = torch.empty((states.shape[0], states.shape[1] - 3), dtype=torch.float16, device=states.device)
        for start in range(0, states.shape[0], 1 << 20):
            half[start:start + (1 << 20)] = states[start:start + (1 << 20), 3:]
        del states
        self.states = None
        self.root_R = HalfField(half[:, 0:9], (3, 3))
        self.root_v, self.root_w = HalfField(half[:, 9:12], (3,)), HalfField(half[:, 12:15], (3,))
        self.q, self.qd = HalfField(half[:, 15:15 + NUM_J], (NUM_J,)), HalfField(half[:, 15 + NUM_J:], (NUM_J,))
        torch.cuda.empty_cache()
