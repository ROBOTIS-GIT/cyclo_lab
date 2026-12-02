"""Training probes must evaluate the same ordered motion library as training."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cyclo_lab.manager_based.mimic.blinkmimic.training.runner import BlinkCfg

from cyclo_lab.manager_based.mimic._shared import motion_tracker
from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import run_training_probe_if_due


@pytest.mark.parametrize("names", [("custom walk",), ("z_walk", "a_dance", "z_walk")])
def test_training_probe_preserves_selected_motions(tmp_path, monkeypatch, names):
    motions = [str(tmp_path / f"{name}.npz") for name in names]
    for motion in motions:
        Path(motion).touch()
    runner = SimpleNamespace(
        iteration=1000,
        cfg=BlinkCfg(eprobe_every=125, eprobe_start=1000),
        bridge=SimpleNamespace(env=SimpleNamespace(num_envs=64)),
        sampler=Mock(),
    )
    save = Mock()

    def run_probe(command, **kwargs):
        save.assert_called_once_with()
        args, overrides = motion_tracker.parse_cli("play", command[3:])
        assert overrides == []
        reference = SimpleNamespace(
            trajectory_file=tmp_path / "default_dance1.npz",
            additional_motions=(tmp_path / "default_dance2.npz",),
        )
        cfg = SimpleNamespace(commands=SimpleNamespace(reference_trajectory=reference))
        selected, _ = motion_tracker.select_motions(cfg, "play", args)
        assert selected == motions
        assert [reference.trajectory_file, *reference.additional_motions] == motions
        args.probe_report.write_text(json.dumps([{"failure_frame": 12}, {"failure_frame": -1}]))

    monkeypatch.setattr("subprocess.run", run_probe)
    run_training_probe_if_due(
        runner, "Cyclo-BlinkMimic-K1-Rev2-001", tmp_path, "PhysxCfg", save, motions
    )
    runner.sampler.record_probe.assert_called_once_with([12])


@pytest.mark.parametrize("limit", [0, 2, 5, 10])
def test_probe_cycle_coverage_child_options_and_decay(tmp_path, monkeypatch, limit):
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import run_training_probe

    runner = SimpleNamespace(
        iteration=1000, cfg=BlinkCfg(eprobe_max=limit, no_body_cache=True),
        bridge=SimpleNamespace(env=SimpleNamespace(num_envs=64)),
        motion=SimpleNamespace(clip_end=torch.tensor([601, 903])),
        sampler=Mock(), probe_cycle=None,
    )
    # Three tiles in the first clip, two in the second.
    batches = []
    def child(command, **kwargs):
        args, overrides = motion_tracker.parse_cli("play", command[3:], family="blinkmimic")
        assert args.num_envs == 32
        assert overrides == ["agent.no_body_cache=true"]
        selected = json.loads(args.probe_selection.read_text()) if args.probe_selection else list(range(5))
        batches.append(selected)
        args.probe_report.write_text(json.dumps([{"failure_frame": -1} for _ in selected]))

    monkeypatch.setattr("subprocess.run", child)
    rng = torch.random.get_rng_state()
    for i in range(3 if limit == 2 else 1):
        run_training_probe(runner, "task", tmp_path / "last.pt", "isaacsim_physx", tmp_path / str(i), [tmp_path / "motion.npz"])
    assert torch.equal(rng, torch.random.get_rng_state())
    assert sorted(index for batch in batches for index in batch) == list(range(5))
    if limit == 2:
        assert list(map(len, batches)) == [2, 2, 1]
        assert [c.kwargs["cycle_fraction"] for c in runner.sampler.record_probe.call_args_list] == [0.4, 0.4, 0.2]
    else:
        assert batches == [list(range(5))]
        assert runner.probe_cycle is None
        runner.sampler.record_probe.assert_called_once_with([])


class EvaluationRunner:
    """Small deterministic environment that also models automatic resets on failure."""

    def __init__(self, ends=(3, 7, 12), envs=2, failures=(), timeouts=()):
        self.device = "cpu"
        self.command = SimpleNamespace(motion_ends=torch.tensor(ends))
        self.bridge = SimpleNamespace(
            env=SimpleNamespace(
                num_envs=envs, command_manager=SimpleNamespace(get_term=lambda _: self.command), reset=self.reset
            ),
            frame_ids=lambda: self.frames.clone(),
        )
        self.frames = torch.zeros(envs, dtype=torch.long)
        self.steps = torch.zeros(envs)
        self.previous = torch.zeros(envs, 1)
        self.age = torch.zeros(envs)
        self.failures, self.timeouts = failures, timeouts
        self.resets, self.ticks = [], 0

    def reset(self, env_ids):
        self.frames[env_ids] = self.command.playback_frames[env_ids]
        self.age[env_ids] = 0
        self.resets.append((self.ticks, env_ids.tolist(), self.frames[env_ids].tolist()))

    def step(self, training):
        assert not training
        # Newly assigned worlds need fresh history/actions; other worlds must keep theirs.
        assert torch.equal(self.steps, self.age)
        assert torch.equal(self.previous[:, 0], self.age)
        self.ticks += 1
        assert self.ticks < 100, "evaluation did not terminate"
        terminated = torch.isin(self.frames, torch.tensor(self.failures, dtype=torch.long))
        done = terminated | torch.isin(self.frames, torch.tensor(self.timeouts, dtype=torch.long))
        self.frames += 1
        self.frames[done] = 1000  # Automatic reset must not replace the recorded failure frame.
        self.age = torch.where(done, 0, self.age + 1)
        self.steps = self.age.clone()
        self.previous = self.age[:, None].clone()
        return terminated, done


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


def test_evaluation_selected_tiles_and_empty_selection():
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluate, evaluation_segments

    selected = evaluate(EvaluationRunner(), tiles=True, selection=[2, 0])
    assert [r["clip"] for r in selected] == [2, 0]
    assert evaluate(EvaluationRunner(), selection=[]) == []
    assert evaluation_segments([301, 603], tiles=True) == [(0, 0, 300), (1, 301, 601), (1, 601, 602)]
