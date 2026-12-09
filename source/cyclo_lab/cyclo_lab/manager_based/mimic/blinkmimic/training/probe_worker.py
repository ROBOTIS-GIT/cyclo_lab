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

"""The eprobe worker process: launched by the training process, evaluated in its own simulator.

The training side (:class:`ProbeWorkerProcess`) starts this module as a subprocess
and exchanges messages with it. The worker builds only the environment, the motion
adapter and an EMA policy copy: no world model, critic, optimizer or replay buffer.
Reference tensors arrive through CUDA IPC; no motion NPZ array is read.

Messages to the worker: ``start`` (segments, policy bytes), ``step`` (steps), ``close``.
Replies: ``step`` gets ``active``, ``seconds`` and, once finished, ``records``;
``close`` gets ``closed``.
"""

import argparse
import io
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

KEY_ENV = "CYCLO_EPROBE_KEY"


# Training process side.

def policy_bytes(module):
    """A frozen snapshot as bytes. Pickled CPU tensors would go through torch's fd sharing,
    which needs a multiprocessing authkey that an independently launched worker does not have."""
    import torch

    buffer = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in module.state_dict().items()}, buffer)
    return buffer.getvalue()


def load_policy_bytes(data, device):
    import torch

    return torch.load(io.BytesIO(data), map_location=device, weights_only=True)


def worker_launch_options(env_cfg):
    """The worker's --device/--physics/--nccdmax for the training environment. The device must
    match, since the shared motion tensors stay on the training process's GPU."""
    device = ["--device", str(env_cfg.sim.device)]
    solver = getattr(env_cfg.sim.physics, "solver_cfg", None)
    try:
        from isaaclab_newton.physics import MJWarpSolverCfg
    except ImportError:
        MJWarpSolverCfg = ()
    if isinstance(solver, MJWarpSolverCfg):
        nccdmax = getattr(solver, "nccdmax", None)
        return [*device, "--physics", "newton_mjwarp", *(["--nccdmax", str(nccdmax)] if nccdmax else [])]
    return [*device, "--physics", "isaacsim_physx"]


def kill_with_parent():
    """In the worker before exec: die with the training process even if it cannot close us
    (Kit ends the training process without running atexit handlers)."""
    if sys.platform.startswith("linux"):
        import ctypes
        import signal

        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


class ProbeWorkerProcess:
    """Launch the worker, hand it the shared tensors, and exchange messages with it."""

    def __init__(self, payload, *, task, motions, num_worlds, launch_options, log_path):
        from multiprocessing.connection import Listener
        import torch.multiprocessing  # noqa: F401  Registers CUDA IPC reductions for Connection.send.

        key = os.urandom(32)
        self.listener = Listener(("127.0.0.1", 0), authkey=key)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("w")
        command = [
            sys.executable, "-m", "cyclo_lab.manager_based.mimic.blinkmimic.training.probe_worker", task,
            "--address", f"127.0.0.1:{self.listener.address[1]}", "--num-envs", str(num_worlds),
            "--headless", *launch_options, "--motion-file", *map(str, motions),
        ]
        self.process = subprocess.Popen(
            command, stdout=self._log, stderr=subprocess.STDOUT, env=dict(os.environ, **{KEY_ENV: key.hex()}),
            preexec_fn=kill_with_parent,
        )
        self.connection = None
        self.info = None
        self._ready = threading.Event()
        self._error = None
        self._reported = False
        # Kit takes a while to start; training continues until the first sweep needs the worker.
        threading.Thread(target=self._handshake, args=(payload,), daemon=True).start()

    def _handshake(self, payload):
        try:
            connection = self.listener.accept()
            connection.send(payload)
            self.info = connection.recv()
            self.connection = connection
        except BaseException as error:  # Reported by wait_ready on the training thread.
            self._error = error
        finally:
            self._ready.set()

    def _check_alive(self):
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"eprobe worker exited with status {code}; see {self.log_path}")

    def wait_ready(self):
        if not self._reported:
            start = time.perf_counter()
            while not self._ready.wait(1.0):
                self._check_alive()
            self._reported = True
            if self._error is None:
                print(
                    f"[INFO] eprobe worker ready after waiting {time.perf_counter() - start:.1f} s: "
                    f"{self.info['worlds']} worlds, worker allocations {self.info['allocated'] / 2**20:.1f} MiB",
                    flush=True,
                )
        if self._error is not None:
            raise RuntimeError(f"eprobe worker handshake failed; see {self.log_path}") from self._error
        return self.info

    def send(self, message):
        self.wait_ready()
        self.connection.send(message)

    def recv(self):
        while not self.connection.poll(1.0):
            self._check_alive()
        return self.connection.recv()

    def close(self, timeout=120):
        if self.process.poll() is None:
            if self._ready.is_set() and self.connection is not None:
                try:
                    # The worker drops the shared tensors before the training process frees them.
                    self.connection.send({"op": "close"})
                    while self.connection.poll(timeout) and self.connection.recv().get("op") != "closed":
                        pass  # A step reply still in flight.
                except (EOFError, OSError):
                    pass
            else:
                self.process.terminate()  # Still starting: nothing to hand back.
                timeout = 10
            try:
                self.process.wait(timeout)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.connection is not None:
            self.connection.close()
        self.listener.close()
        self._log.close()


# Worker process side.

def parse_args(argv=None):
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("--address", required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--nccdmax", type=int)
    parser.add_argument("--motion-file", nargs="+", required=True)
    # Declared as in motion_tracker.parse_cli.
    parser.add_argument("--headless", action="store_true")
    add_launcher_args(parser)
    if "--physics" not in parser._option_string_actions:
        parser.add_argument("--physics", choices=("newton_mjwarp", "isaacsim_physx"))
    args = parser.parse_args(argv)
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    return args


def build_rollout(env, cfg, shared_motion):
    import torch

    from cyclo_lab.manager_based.mimic._shared.motion_bridge import IsaacMotionBridge
    from ..evaluation import EvaluationRollout
    from ..reference.motion import IsaacMotionLib
    from .runner import configure_numerics, context, make_mdp, make_policy

    bridge = IsaacMotionBridge(env)
    configure_numerics(cfg, bridge.device)
    motion = IsaacMotionLib(bridge, cache_bodies=False, shared=shared_motion)
    default = bridge.robot.data.default_joint_pos.torch[0]
    mdp = make_mdp(bridge, motion, default, 1 + bridge.num_actions + 3)
    policy = make_policy(cfg, bridge, mdp, motion, default).eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    rollout = EvaluationRollout(
        bridge.env, bridge, mdp, motion, policy, goal_frames=cfg.goal_frames, hist=cfg.hist,
        context=lambda: context(bridge.env),
    )
    torch.cuda.synchronize(bridge.device)
    return rollout


def reply_or_stop(connection, message):
    """False once the training process has gone away."""
    try:
        connection.send(message)
    except (BrokenPipeError, ConnectionResetError):
        return False
    return True


def serve(connection, rollout):
    """Answer start/step/close until the training process closes or disconnects."""
    while True:
        try:
            message = connection.recv()
        except EOFError:
            return
        op = message["op"]
        if op == "start":
            rollout.policy.load_state_dict(load_policy_bytes(message["policy"], rollout.env_ids.device))
            rollout.start(message["segments"])
        elif op == "step":
            start = time.perf_counter()
            rollout.run(message["steps"])
            reply = dict(active=rollout.active, seconds=time.perf_counter() - start)
            if rollout.finished:
                reply["records"] = rollout.take_records()
            if not reply_or_stop(connection, reply):
                return
        elif op == "close":
            reply_or_stop(connection, {"op": "closed"})
            return
        else:
            raise ValueError(f"Unknown eprobe message {op!r}")


def main(argv=None):
    from multiprocessing.connection import Client

    args = parse_args(argv)
    os.environ.setdefault("TORCHINDUCTOR_WORKER_START", "spawn")
    host, port = args.address.rsplit(":", 1)
    connection = Client((host, int(port)), authkey=bytes.fromhex(os.environ.pop(KEY_ENV)))

    import torch.multiprocessing  # noqa: F401  Rebuilds CUDA tensors received through IPC.
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import resolve_task_config

    from cyclo_lab.manager_based.mimic._shared.motion_tracker import select_motions

    overrides = [f"physics={args.physics}"] if args.physics else []
    args.physics = None
    cfg, _ = resolve_task_config(args.task, "learner_cfg_entry_point", play_mode=True, overrides=overrides)
    cfg.scene.num_envs = args.num_envs
    # Same clip order as training: segments and failure frames index the training library.
    select_motions(cfg, "play", argparse.Namespace(motion_file=args.motion_file))
    if args.nccdmax is not None:
        from cyclo_lab.utils.newton_ccd import set_ccd_capacity
        set_ccd_capacity(cfg.sim.physics, args.nccdmax)
    args.require_kit = True
    with launch_simulation(cfg, args):
        code = 1
        try:
            run_environment(args, cfg, connection)
            code = 0
        except BaseException:
            traceback.print_exc()
        finally:
            print(f"[INFO] eprobe worker exiting with status {code}", flush=True)
            sys.stderr.flush()
            # Nothing is left to save, and Kit's own application shutdown can hang in a headless worker.
            os._exit(code)


def run_environment(args, cfg, connection):
    import gymnasium as gym
    import torch

    from cyclo_lab.manager_based.mimic._shared.kinematic_reference import register_shared_reference
    from cyclo_lab.manager_based.mimic._shared.tracking_contract import validate_native_cfg
    from .. import experiment

    payload = connection.recv()
    settings = payload["cfg"]
    # Evaluation conditions: nominal dynamics, no reset noise, no timeout.
    experiment.configure_environment(cfg, "play", argparse.Namespace(evaluate=False, probe_report=True), settings)
    reference = cfg.commands.reference_trajectory
    reference.no_body_cache = True
    reference.shared_reference = "eprobe"
    register_shared_reference(reference.shared_reference, payload["reference"])
    validate_native_cfg(cfg)
    env = gym.make(args.task, cfg=cfg)
    try:
        env.reset()
        rollout = build_rollout(env, settings, payload.pop("motion"))
        del payload
        allocated = torch.cuda.memory_allocated(rollout.env_ids.device)
        connection.send(dict(worlds=env.unwrapped.num_envs, allocated=allocated))
        print(f"[INFO] eprobe worker ready: {env.unwrapped.num_envs} worlds", flush=True)
        serve(connection, rollout)
        del rollout
    finally:
        env.close()  # Releases the shared tensors before the training process frees them.
        connection.close()


if __name__ == "__main__":
    main()
