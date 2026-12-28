# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/replay_archive.py.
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

"""Log-spaced replay archive: old experience kept with exponentially growing spacing.

The main replay is a FIFO of ``T`` vector steps (about a minute of training), so a skill practised earlier
disappears from the world model's and the actor's data. The archive keeps chunks of ``C`` consecutive vector steps
in ``levels`` FIFO levels of ``chunks`` slots each: level 0 receives every chunk the main buffer is about to
overwrite, and a chunk evicted from level l moves to level l+1 only if it is every second one evicted there (like
the carries of a binary counter). Level l therefore spans about ``chunks * C * 2^l`` steps of history with
``chunks`` chunks: O(levels) memory covers an exponentially long past. Draws take uniform windows / starts from the
filled chunks.
"""
import torch


class ReplayArchive:
    def __init__(self, fields, envs, levels, chunks, chunk_steps, device):
        self.L, self.K, self.C, self.N, self.device = levels, chunks, chunk_steps, envs, device
        rows = levels * chunks * chunk_steps
        self.data = {k: torch.zeros((rows, envs) + ((shape,) if isinstance(shape, int) else shape), dtype=dt, device=device)
                     for k, (shape, dt) in fields.items()}
        self.head = [0] * levels      # next slot to write in each level's ring
        self.count = [0] * levels     # filled slots per level
        self.evicted = [0] * levels   # chunks evicted from each level so far (every second one carries)
        # filled slots, kept on the host (inserts are host-side), so draws need no device-to-host sync
        self._filled_slots, self.slots = [], None
        self.inserted = 0

    def _rows(self, slot):
        return slice(slot * self.C, (slot + 1) * self.C)

    def _insert(self, level, chunk):
        """chunk: dict of (C, N, ...) tensors (owned copies)."""
        if level >= self.L:
            return
        slot = level * self.K + self.head[level]
        if self.count[level] == self.K:  # ring full: the slot being overwritten is evicted
            carry = self.evicted[level] % 2 == 0
            self.evicted[level] += 1
            if carry:
                self._insert(level + 1, {k: v[self._rows(slot)].clone() for k, v in self.data.items()})
        else:
            self.count[level] += 1
        for k, v in chunk.items():
            self.data[k][self._rows(slot)].copy_(v)
        if slot not in self._filled_slots:
            self._filled_slots = sorted(self._filled_slots + [slot])
            self.slots = torch.tensor(self._filled_slots, dtype=torch.long, device=self.device)
        self.head[level] = (self.head[level] + 1) % self.K

    def receive(self, chunk):
        self._insert(0, chunk)
        self.inserted += 1

    def windows(self, B, k):
        """k-step windows from filled chunks: dict of (B, k, ...) and validity mask, as ReplayBuffer.sample_windows."""
        slots = self.slots
        pick = slots[torch.randint(len(slots), (B,), device=self.device)]
        t0 = torch.randint(0, self.C - k + 1, (B,), device=self.device)
        rows = (pick * self.C + t0).unsqueeze(-1) + torch.arange(k, device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device).unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, env] for key in ("s", "s1", "a", "xi", "done", "f")}
        d = out["done"].float()
        out["mask"] = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        return out

    def starts(self, B, hist):
        """Imagination starts and their observation history from filled chunks, as ReplayBuffer.sample_starts."""
        slots = self.slots
        pick = slots[torch.randint(len(slots), (B,), device=self.device)]
        off = torch.randint(0, self.C, (B,), device=self.device)
        env = torch.randint(0, self.N, (B,), device=self.device)
        row = pick * self.C + off
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1)), off.unsqueeze(-1))
        hrows = row.unsqueeze(-1) - back
        henv = env.unsqueeze(-1).expand_as(hrows)
        start = {k: self.data[k][row, env] for k in ("s", "a_prev", "xi", "f")}
        hist_d = {k: self.data[k][hrows, henv] for k in ("s", "a_prev", "xi", "f")}
        return start, hist_d
