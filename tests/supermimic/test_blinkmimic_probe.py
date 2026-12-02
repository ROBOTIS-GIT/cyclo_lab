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


def test_evaluation_batches_cover_all_or_selected_segments():
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluate, evaluation_segments

    class Runner:
        def __init__(self):
            self.device = "cpu"
            self.command = SimpleNamespace(motion_ends=torch.tensor([3, 7, 12]))
            self.bridge = SimpleNamespace(
                env=SimpleNamespace(num_envs=2, command_manager=SimpleNamespace(get_term=lambda _: self.command)),
                frame_ids=lambda: self.frames.clone(),
            )
            self.env = SimpleNamespace(reset=self.reset)
            self.steps = torch.zeros(2)
            self.previous = torch.zeros(2)
            self.starts = []
        def reset(self):
            self.frames = self.command.playback_frames.clone()
            self.starts.append(self.frames.tolist())
        def step(self, training):
            assert not training
            self.frames += 1
            return torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)

    runner = Runner()
    records = evaluate(runner)
    assert [(r["clip"], r["start"], r["end"]) for r in records] == [(0, 0, 2), (1, 3, 6), (2, 7, 11)]
    assert runner.starts == [[0, 3], [7, 7]]
    assert all(r["failure_frame"] == -1 for r in records)
    selected = evaluate(Runner(), tiles=True, selection=[2, 0])
    assert [r["clip"] for r in selected] == [2, 0]
    assert evaluation_segments([301, 603], tiles=True) == [(0, 0, 300), (1, 301, 601), (1, 601, 602)]
