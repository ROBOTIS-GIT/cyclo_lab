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

"""Evaluate frozen EMA policies in a separate simulator, on the native async schedule.

Native BlinkMimic (``--eprobe_async 20``) starts a sweep every ``eprobe_every``
iterations, launches 20 sweep steps per training iteration on a side stream and
applies the first failures at the top of the iteration after the last launch.
Isaac Lab runs one simulator per process, so the sweep runs in a worker process
with its own evaluation-mode environment. The worker reads the training
process's reference tensors through CUDA IPC instead of loading the motions again.
"""

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import time

import torch

from ..core.eprobe import sweep_decay
from ..core.sampling_bins import ProbeCycle
from ..evaluation import PROBE_TILE_FRAMES, evaluation_segments
from .probe_worker import ProbeWorkerProcess, physics_launch_options, policy_bytes
from .reset_sampling import PROBE_DECAY


class AsyncSweepBudget:
    """Native ``--eprobe_async`` bookkeeping of ``train.py``: launch ``steps`` sweep steps per
    training iteration and apply the sweep at the top of the iteration after its last launch.

    Per iteration: ``ready()`` (apply if true, then ``finish()``), ``begin()`` if a sweep is due,
    then ``launch()``. A due sweep while another is running is an error, as in ``train.py``.
    """

    def __init__(self, steps: int):
        if steps < 1:
            raise ValueError("async sweep steps must be positive")
        self.steps = steps
        self.iteration = None
        self.left = 0

    @property
    def running(self) -> bool:
        return self.iteration is not None

    def begin(self, iteration: int, budget: int) -> None:
        if self.running:
            raise RuntimeError(f"eprobe sweep from iteration {self.iteration} is still running at iteration "
                               f"{iteration}: too few async steps for the sweep interval")
        self.iteration, self.left = iteration, budget

    def launch(self) -> int:
        count = min(self.steps, self.left)
        self.left -= count
        return count

    def ready(self) -> bool:
        return self.running and self.left == 0

    def finish(self) -> int:
        iteration, self.iteration = self.iteration, None
        return iteration


@dataclass
class Sweep:
    """A running sweep, from its start to the iteration that applies it."""

    directory: Path
    count: int  # Segments evaluated.
    total: int  # Segments of a full sweep.
    cycled: bool  # A partial sweep of a ProbeCycle.
    records: list | None = None  # Set by the worker's last step reply.
    worker_active: bool = True
    worker_seconds: float = 0.0
    waited: float = 0.0  # Training time spent waiting for replies.


def probe_world_count(motion_ends, limit=0):
    count = len(evaluation_segments(motion_ends, tiles=True))
    return min(count, limit) if limit else count


def shared_payload(runner):
    """Everything the worker needs that is proportional to the motion library, by reference."""
    from cyclo_lab.manager_based.mimic._shared.kinematic_reference import shared_reference_payload

    command = runner.bridge.env.command_manager.get_term("reference_trajectory")
    reference = shared_reference_payload(command, runner.bridge.motion.root_quat_w)
    return dict(reference=reference, motion=runner.motion.shared_tensors(), cfg=runner.cfg)


class TrainingProbe:
    """Training side of native ``--eprobe_async``: start a sweep, launch ``eprobe_steps`` per
    iteration, apply it once at the top of the iteration after its last launch."""

    def __init__(self, runner, *, worker):
        self.runner = runner
        self.worker = worker
        self.command = runner.bridge.env.command_manager.get_term("reference_trajectory")
        self.budget = AsyncSweepBudget(runner.cfg.eprobe_steps)
        self.cycle = None  # Resume keeps completed failure statistics, but starts a fresh cycle.
        self.generator = torch.Generator().manual_seed(torch.initial_seed() + runner.iteration)
        self.sweep = None
        self.pending = False

    @classmethod
    def launch(cls, runner, *, task, motions, output):
        ends = runner.bridge.env.command_manager.get_term("reference_trajectory").motion_ends.tolist()
        worlds = probe_world_count(ends, runner.cfg.eprobe_max)
        worker = ProbeWorkerProcess(
            shared_payload(runner), task=task, motions=motions, num_worlds=worlds,
            launch_options=physics_launch_options(runner.bridge.env.cfg), log_path=Path(output) / "eprobe_worker.log",
        )
        print(f"[INFO] Launching eprobe worker: {worlds} evaluation worlds, log {worker.log_path}", flush=True)
        return cls(runner, worker=worker)

    @property
    def active(self):
        return self.budget.running

    def _receive(self):
        start = time.perf_counter()
        reply = self.worker.recv()
        self.sweep.waited += time.perf_counter() - start
        self.pending = False
        self.sweep.worker_active = reply["active"]
        self.sweep.worker_seconds += reply["seconds"]
        self.sweep.records = reply.get("records", self.sweep.records)

    def collect(self):
        """Top of an iteration: receive the last launch; apply a sweep whose steps are all launched."""
        if self.pending:
            self._receive()
        if not self.budget.ready():
            return
        if self.sweep.records is None:
            # More segments than worlds: finish the queue first, as a sweep is applied once.
            print("[WARN] eprobe worker needs more than its step budget; waiting for it", flush=True)
            while self.sweep.records is None:
                self.worker.send({"op": "step", "steps": self.budget.steps})
                self.pending = True
                self._receive()
        self._finish()

    @torch.no_grad()
    def start(self, directory):
        r = self.runner
        lead = int(torch.randint(200, 451, (), generator=self.generator))
        # Native sweeps step lead + tile frames, whether or not every world finished earlier.
        self.budget.begin(r.iteration, lead + PROBE_TILE_FRAMES)
        segments = evaluation_segments(self.command.motion_ends.tolist(), tiles=True, lead=lead)
        total = len(segments)
        limit = r.cfg.eprobe_max
        directory.mkdir(parents=True, exist_ok=False)
        if limit and limit < total:
            if self.cycle is None:
                self.cycle = ProbeCycle(total, limit, "cpu", torch.initial_seed() + r.iteration)
            indices, count = self.cycle.next()
            selected = indices[:count].tolist()
            segments = [segments[index] for index in selected]
            (directory / "selection.json").write_text(json.dumps(selected))
        self.worker.send({"op": "start", "segments": segments, "policy": policy_bytes(r.average.module)})
        self.sweep = Sweep(directory, count=len(segments), total=total, cycled=self.cycle is not None)
        print(f"[INFO] Started eprobe at iteration {r.iteration}: lead {lead}, {len(segments)} segments", flush=True)

    def launch_steps(self):
        """After start/collect: launch this iteration's sweep steps; they run beside training."""
        if not self.budget.running:
            return
        count = self.budget.launch()
        if count and self.sweep.worker_active:
            self.worker.send({"op": "step", "steps": count})
            self.pending = True

    def _finish(self):
        sweep, self.sweep = self.sweep, None
        started = self.budget.finish()
        failures = [row["failure_frame"] for row in sweep.records if row["failure_frame"] >= 0]
        decay = sweep_decay(PROBE_DECAY, sweep.count, sweep.total, sweep.cycled)
        self.runner.sampler.record_probe(failures, decay=decay)
        (sweep.directory / "segments.json").write_text(json.dumps(sweep.records, indent=2))
        print(
            f"[INFO] Applied eprobe from iteration {started} at iteration {self.runner.iteration}: "
            f"{len(failures)}/{sweep.count} failures | worker {sweep.worker_seconds:.1f} s, "
            f"training waited {sweep.waited:.1f} s", flush=True,
        )

    def close(self):
        if self.worker is not None:
            self.worker.close()
            self.worker = None


def run_training_probe_if_due(runner, task, output, save_checkpoint, motions, *, launch=None):
    """Native order per iteration: apply a finished sweep, start a due sweep, launch its steps."""
    cfg = runner.cfg
    if runner.sampler is None or cfg.eprobe_every <= 0:
        return
    if runner.probe is None:
        runner.probe = (launch or TrainingProbe.launch)(runner, task=task, motions=motions, output=output)
    probe = runner.probe
    probe.collect()
    step = runner.iteration
    if step >= cfg.eprobe_start and step % cfg.eprobe_every == 0:
        save_checkpoint()
        probe.start(Path(output) / "evaluation" / f"{step}-{datetime.now():%Y%m%dT%H%M%S%f}")
    probe.launch_steps()
