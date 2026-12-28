# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/buffer.py.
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

"""Fixed-size GPU replay buffer of simulator transitions, laid out as (time, env)."""

from __future__ import annotations

import torch

from .mdp import NUM_J, STATE_DIM, XI_DIM

FIELDS = {
    "s": (STATE_DIM, torch.float32),
    "s1": (STATE_DIM, torch.float32),
    "a": (NUM_J, torch.float32),
    "a_prev": (NUM_J, torch.float32),
    "xi": (XI_DIM, torch.float32),
    "r": ((), torch.float32),
    "f": ((), torch.long),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
}


class ReplayBuffer:
    def __init__(self, T: int, N: int, device: str):
        self.T, self.N, self.device = T, N, device
        self.data = {}
        for k, (shape, dt) in FIELDS.items():
            shp = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[k] = torch.zeros(shp, dtype=dt, device=device)
        self.ptr, self.size = 0, 0
        self.insertions = 0  # monotonic generation, including complete wrap cycles
        # Optional log-spaced archive of chunks about to be overwritten (replay_archive.ReplayArchive) and the share of
        # window / start draws taken from it.
        self.archive, self.archive_mix = None, 0.

    def add(self, tr: dict):
        a = self.archive
        if a is not None and self.size == self.T and self.ptr % a.C == 0:
            rows = (self.ptr + torch.arange(a.C, device=self.device)) % self.T  # the oldest chunk
            a.receive({k: self.data[k][rows] for k in FIELDS})
        for k in FIELDS:
            self.data[k][self.ptr] = tr[k]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        self.insertions += 1

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        return (self.ptr - self.size + age) % self.T

    def _archive_share(self, B: int) -> int:
        """Number of the first rows of a B-row draw that come from the archive (0 while it is empty)."""
        if self.archive is None or not self.archive.inserted:
            return 0
        return int(B * self.archive_mix)

    def sample_windows(self, B: int, k: int):
        """k-step windows; returns dict of (B, k, ...) tensors and a validity mask (B, k)."""
        if k < 1 or self.size < k:
            raise ValueError(f"Replay has {self.size} vector steps; need at least {k} before sampling")
        t0 = torch.randint(0, self.size - k + 1, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, e] for key in ("s", "s1", "a", "xi", "done", "f")}
        # transition j is valid if no episode ended at transitions 0..j-1
        d = out["done"].float()
        mask = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        out["mask"] = mask
        # the archive keeps chunks of C transitions: longer windows come from the FIFO replay only
        n = self._archive_share(B) if self.archive is not None and k <= self.archive.C else 0
        if n:
            for key, value in self.archive.windows(n, k).items():
                out[key][:n] = value
        return out

    def sample_starts(self, B: int, hist: int, *, indices=None):
        """Start points for imagination plus their observation history (oldest first). ``indices`` = (age, env)
        draws the given rows (no archive share)."""
        if self.size == 0 or hist < 1:
            raise ValueError("Start sampling requires nonempty replay and positive history")
        if indices is None:
            age = torch.randint(0, self.size, (B,), device=self.device)
            env = torch.randint(0, self.N, (B,), device=self.device)
        else:
            age, env = indices
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)  # hist-1 ... 0
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))  # stay inside the episode
        back = torch.minimum(back, age.unsqueeze(-1))  # stay inside the buffer
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.data[k][row, env] for k in ("s", "a_prev", "xi", "f")}
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
        n = self._archive_share(B) if indices is None else 0
        if n:
            a_start, a_hist = self.archive.starts(n, hist)
            for k in start:
                start[k][:n], hist_d[k][:n] = a_start[k], a_hist[k]
        return start, hist_d
