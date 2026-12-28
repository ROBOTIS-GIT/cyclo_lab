# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/runtime.py.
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

"""Process clock and deadline, durable JSON and checkpoint writes."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import time


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class RunClock:
    """Seconds since the process started (``start``, a ``time.monotonic()`` value) against the budget ``limit``.

    ``can_update`` keeps room for one more iteration (the longest recent one, ``max_update``) and the final
    checkpoint before the deadline."""

    def __init__(self, start, limit):
        self.start, self.limit = start, limit
        self.phases = {}
        self.first = set()
        self.max_update = 1.0
        self.checkpoint_estimate = 3.0
        self.compile_s = 0.0
        self.diagnostics = {}
        self.counters = {"collection_vector_steps": 0, "world_model_batches": 0,
                         "sampled_model_windows": 0, "actor_attempts": 0,
                         "actor_updates": 0, "sampled_actor_starts": 0,
                         "critic_minibatch_updates": 0}

    def elapsed(self):
        return time.monotonic() - self.start

    def can_update(self):
        return self.elapsed() + max(5.0, self.max_update * 1.5) + self.checkpoint_estimate < self.limit

    @contextlib.contextmanager
    def phase(self, name):
        """Accumulate CPU enqueue wall time for a named phase (no synchronization)."""
        started = time.monotonic()
        yield
        self.phases[name] = self.phases.get(name, 0.0) + time.monotonic() - started

    @contextlib.contextmanager
    def first_update(self, name, compiled):
        """The first call of ``name`` is synchronized and its time counts as compilation / graph capture."""
        import torch
        first = name not in self.first
        if first:
            torch.cuda.synchronize()
        started = time.monotonic()
        yield
        if first:
            torch.cuda.synchronize()
            if compiled:
                self.compile_s += time.monotonic() - started
            self.first.add(name)


def save_evaluation(path, pi, args, clock, iteration, sim_steps, policy_source):
    """Write an evaluation checkpoint (policy weights, the run's arguments, the policy architecture) durably.

    ``core.evaluate``, playback and export read ``pi``, ``args``, ``architecture``,
    ``checkpoint_type``, ``policy_source`` and ``iteration``. Returns the checkpoint's timing."""
    import torch
    path = Path(path)
    started = time.monotonic()
    torch.cuda.synchronize()
    ck = {
        "checkpoint_type": "evaluation", "format_version": 1, "policy_source": policy_source,
        "pi": pi.state_dict(), "args": vars(args),
        "architecture": {"policy_hidden": args.policy_hidden, "hist": args.hist, "goal_frames": args.goal_frames,
                         "obs_dim": pi.obs_norm.mean.numel(), "z_dim": 32, "action_prior": args.action_prior,
                         "action_prior_rho": args.action_prior_rho},
        "seed": args.seed, "iteration": iteration,
        "sim_steps": sim_steps,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    }
    with open(str(path) + ".tmp", "wb") as f:
        torch.save(ck, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(path) + ".tmp", path)
    directory_fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    committed = clock.elapsed()
    checkpoint_s = time.monotonic() - started
    clock.checkpoint_estimate = max(clock.checkpoint_estimate, checkpoint_s * 1.5)
    return {"checkpoint_path": str(path.resolve()), "policy_source": policy_source,
            "process_to_checkpoint_s": committed, "checkpoint_s": checkpoint_s,
            "deadline_s": clock.limit, "deadline_met": committed <= clock.limit,
            "seed": args.seed, "iteration": iteration, "sim_steps": sim_steps}
