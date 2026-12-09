"""Training probes must evaluate the same ordered motion library as training."""

import json
from types import SimpleNamespace

import pytest
import torch

from cyclo_lab.manager_based.mimic.blinkmimic.training.runner import BlinkCfg

from cyclo_lab.manager_based.mimic.blinkmimic.training.probe import run_training_probe_if_due


class EvaluationRunner:
    """Small deterministic environment that also models automatic resets on failure."""

    def __init__(self, ends=(3, 7, 12), envs=2, failures=(), timeouts=()):
        self.device = "cpu"
        self.command = SimpleNamespace(motion_ends=torch.tensor(ends), playback_frames=None)
        env = SimpleNamespace(num_envs=envs, device="cpu", command_manager=SimpleNamespace(get_term=lambda _: self.command),
                              reset=self.reset, step=self.step)
        self.bridge = SimpleNamespace(
            env=env, num_actions=1, frame_ids=lambda: self.frames.clone(),
            generalized_state=lambda: torch.zeros(envs, 15), reset_counts=lambda: torch.zeros(envs, dtype=torch.long),
        )
        # The observation is the previous action, and the policy returns the world's age + 1.
        self.mdp = SimpleNamespace(obs=lambda state, previous, xi, frames: previous.clone())
        self.motion = SimpleNamespace(goal=lambda frames, count: torch.zeros(len(frames), 1))
        self.average = SimpleNamespace(module=self.policy)
        self.cfg = SimpleNamespace(goal_frames=1, hist=2)
        self.frames = torch.zeros(envs, dtype=torch.long)
        self.age = torch.zeros(envs)
        self.failures, self.timeouts = failures, timeouts
        self.resets, self.ticks = [], 0

    def current_context(self):
        return torch.zeros(len(self.frames), 1)

    def reset(self, env_ids):
        self.frames[env_ids] = self.command.playback_frames[env_ids]
        self.age[env_ids] = 0
        self.resets.append((self.ticks, env_ids.tolist(), self.frames[env_ids].tolist()))

    def policy(self, history, goal):
        # Newly assigned worlds need fresh history/actions; other worlds must keep theirs.
        assert torch.equal(history[:, -1, 0], self.age)
        assert torch.equal(history[:, 0, 0], (self.age - 1).clamp_min(0))
        return self.age[:, None] + 1

    def step(self, action):
        self.ticks += 1
        assert self.ticks < 100, "evaluation did not terminate"
        terminated = torch.isin(self.frames, torch.tensor(self.failures, dtype=torch.long))
        truncated = torch.isin(self.frames, torch.tensor(self.timeouts, dtype=torch.long))
        done = terminated | truncated
        self.frames += 1
        self.frames[done] = 1000  # Automatic reset must not replace the recorded failure frame.
        self.age = torch.where(done, 0, self.age + 1)
        return None, None, terminated, truncated, {}


def test_evaluation_refills_finished_world_without_resetting_busy_world():
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluate

    runner = EvaluationRunner()
    records = evaluate(runner)
    assert [(r["clip"], r["start"], r["end"]) for r in records] == [(0, 0, 2), (1, 3, 6), (2, 7, 11)]
    # World 0 starts the third clip while world 1 still evaluates the second.
    assert runner.resets == [(0, [0, 1], [0, 3]), (2, [0], [7])]
    assert runner.ticks == 6  # Batched evaluation would require 3 + 4 = 7 steps.
    assert all(r["failure_frame"] == -1 for r in records)


@pytest.mark.parametrize("envs", [1, 2, 5])
def test_evaluation_preserves_first_failure_and_input_order(envs):
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluate

    runner = EvaluationRunner(ends=(4, 10, 14, 18), envs=envs, failures=(0, 12), timeouts=(15,))
    records = evaluate(runner)
    assert [r["clip"] for r in records] == [0, 1, 2, 3]
    assert [r["failure_frame"] for r in records] == [0, -1, 12, -1]
    assert runner.command.playback_frames is None


def test_evaluation_refills_simultaneously_finished_worlds():
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluate

    runner = EvaluationRunner(ends=(3, 6, 9, 12, 15))
    assert len(evaluate(runner)) == 5
    assert runner.resets == [(0, [0, 1], [0, 3]), (2, [0, 1], [6, 9]), (4, [0], [12])]


def test_evaluation_replays_given_segments_and_native_tiles():
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluate, evaluation_segments

    replayed = evaluate(EvaluationRunner(), segments=[(2, 8, 11), (0, 1, 2)])
    assert [(r["clip"], r["start"], r["end"]) for r in replayed] == [(2, 8, 11), (0, 1, 2)]
    assert evaluate(EvaluationRunner(), segments=[]) == []
    # Native tiles: no tile starts at a clip's last two frames.
    assert evaluation_segments([301, 603], tiles=True) == [(0, 0, 300), (1, 301, 601)]
    assert evaluation_segments([301, 603], tiles=True, lead=200) == [(0, 0, 300), (1, 301, 601)]
    assert evaluation_segments([301, 1000], tiles=True, lead=200) == [
        (0, 0, 300), (1, 301, 601), (1, 401, 901), (1, 701, 999),
    ]


def test_schedule_applies_then_starts_then_launches_and_creates_worker_once(tmp_path):
    calls = []

    class Probe:
        def collect(self):
            calls.append("collect")

        def start(self, directory):
            calls.append(("start", directory.parent.name))

        def launch_steps(self):
            calls.append("launch")

    launches = []
    runner = SimpleNamespace(iteration=999, cfg=BlinkCfg(), probe=None, sampler=object())

    def launch(runner, **options):
        launches.append(options)
        return Probe()

    def save():
        calls.append("save")

    for iteration in (999, 1000, 1001):
        runner.iteration = iteration
        run_training_probe_if_due(runner, "task", tmp_path, save, ["a.npz"], launch=launch)
    assert launches == [dict(task="task", motions=["a.npz"], output=tmp_path)]
    assert calls == ["collect", "launch", "collect", "save", ("start", "evaluation"), "launch", "collect", "launch"]
    for runner in (SimpleNamespace(iteration=1000, cfg=BlinkCfg(), probe=None, sampler=None),
                   SimpleNamespace(iteration=1000, cfg=BlinkCfg(eprobe_every=0), probe=None, sampler=object())):
        run_training_probe_if_due(runner, "task", tmp_path, save, [], launch=launch)
        assert runner.probe is None
    assert len(launches) == 1


class FakeWorker:
    """Runs each world's segment to its stop; a world fails at its first frame when told to."""

    def __init__(self, fail=True):
        self.fail, self.sent, self.replies = fail, [], []
        self.segments = None

    def wait_ready(self):
        return {}

    def send(self, message):
        self.sent.append(message)
        if message["op"] == "start":
            from cyclo_lab.manager_based.mimic.blinkmimic.training.probe_worker import load_policy_bytes

            self.segments = message["segments"]
            self.policy = load_policy_bytes(message["policy"], "cpu")
            self.elapsed = 0
            return
        self.elapsed += message["steps"]
        longest = max(stop - start for _, start, stop in self.segments)
        reply = dict(active=self.elapsed < longest, seconds=0.0)
        if not reply["active"]:
            reply["records"] = [dict(clip=c, start=s, end=e, failure_frame=s if self.fail else -1)
                                for c, s, e in self.segments]
        self.replies.append(reply)

    def recv(self):
        return self.replies.pop(0)


def probe_runner(limit, ends=(602, 904)):
    from cyclo_lab.manager_based.mimic.blinkmimic.training.reset_sampling import BlinkResetSampler

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(1.0))

    command = SimpleNamespace(motion_ends=torch.tensor(ends))
    env = SimpleNamespace(device="cpu", num_envs=2, command_manager=SimpleNamespace(get_term=lambda _: command))
    return SimpleNamespace(
        iteration=0, cfg=BlinkCfg(eprobe_max=limit), probe=None,
        bridge=SimpleNamespace(env=env), average=SimpleNamespace(module=Policy()),
        sampler=BlinkResetSampler(env, command, .99),
    )


@pytest.mark.parametrize("limit", [0, 2, 5, 10])
def test_worker_probe_follows_native_async_schedule(tmp_path, limit):
    from cyclo_lab.manager_based.mimic.blinkmimic.training.probe import TrainingProbe

    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluation_segments

    runner = probe_runner(limit, ends=(602, 1504))
    total = len(evaluation_segments([602, 1504], tiles=True))
    assert total == 5
    worker = FakeWorker()
    runner.sampler.probe_failures.fill_(10)
    selected, applied, started = [], [], []

    def launch(runner, **_):
        return TrainingProbe(runner, worker=worker)

    for iteration in range(1000, 1000 + 125 * (3 if limit == 2 else 1)):
        runner.iteration = iteration
        before = runner.sampler.probe_failures.clone()
        sent = len(worker.sent)
        rng = torch.random.get_rng_state()
        run_training_probe_if_due(runner, "task", tmp_path, lambda: None, [], launch=launch)
        assert torch.equal(rng, torch.random.get_rng_state())  # Training random draws are untouched.
        budget = runner.probe.budget
        messages = worker.sent[sent:]
        if messages and messages[0]["op"] == "start":
            # This iteration already launched the first steps of its lead + tile budget.
            started.append((iteration, budget.left + messages[1]["steps"]))
            # The snapshot is a CPU copy: later EMA updates cannot reach the running sweep.
            expected = runner.average.module.bias.item()
            with torch.no_grad():
                runner.average.module.bias.add_(1)
            assert worker.policy["bias"].item() == expected
        steps = [m["steps"] for m in messages if m["op"] == "step"]
        assert len(steps) <= 1 and all(0 < count <= 20 for count in steps)
        if not torch.equal(before, runner.sampler.probe_failures):
            directory = next(d for d in (tmp_path / "evaluation").iterdir()
                             if d.name.startswith(f"{started[len(applied)][0]}-"))
            rows = json.loads((directory / "segments.json").read_text())
            expected = before * (.7 ** (len(rows) / total))
            for row in rows:
                expected[runner.sampler.bins_at(torch.tensor([row["failure_frame"]])).item()] += 1
            torch.testing.assert_close(runner.sampler.probe_failures, expected)
            applied.append(iteration)
            if limit == 2:
                selected.extend(json.loads((directory / "selection.json").read_text()))
    assert len(applied) == len(started) > 0
    for (start, budget), done in zip(started, applied, strict=True):
        # Native: eprobe_steps launched per iteration, applied at the top of the next iteration.
        assert done == start + -(-budget // 20)
    if limit == 2:
        assert sorted(selected) == list(range(total))


def test_worker_probe_refuses_to_start_over_a_running_sweep(tmp_path):
    from cyclo_lab.manager_based.mimic.blinkmimic.training.probe import TrainingProbe

    runner = probe_runner(0)
    runner.cfg = BlinkCfg(eprobe_every=5, eprobe_start=0)
    probe = TrainingProbe(runner, worker=FakeWorker(fail=False))
    runner.probe = probe
    with pytest.raises(RuntimeError, match="still running"):
        for iteration in range(20):
            runner.iteration = iteration
            run_training_probe_if_due(runner, "task", tmp_path, lambda: None, [])
    assert runner.iteration == 5


def test_evaluation_rollout_counts_nonfinite_actions_and_keeps_them_out_of_the_simulator():
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import EvaluationRollout
    from cyclo_lab.manager_based.mimic.blinkmimic.training.probe_worker import load_policy_bytes, policy_bytes

    class Env:
        num_envs, device = 2, "cpu"

        def __init__(self):
            self.command = SimpleNamespace(motion_ends=torch.tensor([5, 9]), playback_frames=None)
            self.command_manager = SimpleNamespace(get_term=lambda _: self.command)
            self.frames = torch.zeros(2, dtype=torch.long)
            self.counts = torch.zeros(2, dtype=torch.long)
            self.actions = []

        def reset(self, env_ids):
            self.frames[env_ids] = self.command.playback_frames[env_ids]
            self.counts[env_ids] += 1

        def step(self, action):
            self.actions.append(action.clone())
            self.frames += 1
            none = torch.zeros(2, dtype=torch.bool)
            return None, None, none, none, {}

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))

        def forward(self, history, goal):
            frame = history[:, -1]
            return torch.where(frame == 6, float("nan"), frame * self.scale)

    env = Env()
    bridge = SimpleNamespace(num_actions=1, frame_ids=lambda: env.frames.clone(),
                             generalized_state=lambda: torch.zeros(2, 15), reset_counts=lambda: env.counts.clone())
    rollout = EvaluationRollout(
        env, bridge, SimpleNamespace(obs=lambda state, previous, xi, f: f[:, None].float()),
        SimpleNamespace(goal=lambda f, k: torch.zeros(len(f), 1)), Policy(), goal_frames=1, hist=2,
        context=lambda: torch.zeros(2, 1),
    )
    source = Policy()
    with torch.no_grad():
        source.scale.fill_(2.0)
    # The worker loads each sweep's policy from bytes.
    rollout.policy.load_state_dict(load_policy_bytes(policy_bytes(source), "cpu"))
    rollout.start([(0, 0, 4), (1, 5, 8)])
    assert rollout.run(100) == 4
    assert rollout.finished and not rollout.active
    assert [r["failure_frame"] for r in rollout.take_records()] == [-1, 6]
    assert rollout.queue is None
    assert all(torch.isfinite(action).all() for action in env.actions)
    assert env.actions[0].flatten().tolist() == [0.0, 10.0]  # Loaded policy state, not the initial one.


def test_async_budget_launches_steps_and_applies_after_the_last_launch():
    from cyclo_lab.manager_based.mimic.blinkmimic.training.probe import AsyncSweepBudget

    budget = AsyncSweepBudget(20)
    launched, applied = [], []
    for iteration in range(1000, 1100):
        if budget.ready():
            applied.append((budget.finish(), iteration))
        if iteration in (1000, 1050):
            budget.begin(iteration, 45)
        launched.append(budget.launch())
    assert applied == [(1000, 1003), (1050, 1053)]
    assert launched[:4] == [20, 20, 5, 0] and sum(launched) == 90
    budget.begin(1200, 45)
    with pytest.raises(RuntimeError, match="still running"):
        budget.begin(1201, 45)
    with pytest.raises(ValueError):
        AsyncSweepBudget(0)


def test_worker_launches_on_the_training_device_and_backend():
    from isaaclab_newton.physics import MJWarpSolverCfg

    from cyclo_lab.manager_based.mimic.blinkmimic.training.probe_worker import worker_launch_options
    from cyclo_lab.utils.newton_ccd import LimitedCCDSolverCfg

    def env_cfg(device, solver):
        return SimpleNamespace(sim=SimpleNamespace(device=device, physics=SimpleNamespace(solver_cfg=solver)))

    # Shared motion tensors stay on the training GPU, so the worker must start there too.
    assert worker_launch_options(env_cfg("cuda:1", None)) == ["--device", "cuda:1", "--physics", "isaacsim_physx"]
    assert worker_launch_options(env_cfg("cuda:0", MJWarpSolverCfg())) == [
        "--device", "cuda:0", "--physics", "newton_mjwarp"]
    assert worker_launch_options(env_cfg("cuda:1", LimitedCCDSolverCfg(nccdmax=32))) == [
        "--device", "cuda:1", "--physics", "newton_mjwarp", "--nccdmax", "32"]
