"""Training probes must evaluate the same ordered motion library as training."""

import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pytest
import torch

from cyclo_lab.manager_based.mimic.blinkmimic.training.runner import BlinkCfg

from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import run_training_probe_if_due


def test_probe_schedule_skips_running_probe_and_saves_before_start(tmp_path):
    probe = SimpleNamespace(active=False, start=Mock())
    runner = SimpleNamespace(iteration=1000, cfg=BlinkCfg(), probe=probe)
    save = Mock()
    run_training_probe_if_due(runner, "task", tmp_path, "PhysxCfg", save, [])
    save.assert_called_once_with()
    probe.start.assert_called_once()
    probe.active = True
    run_training_probe_if_due(runner, "task", tmp_path, "PhysxCfg", save, [])
    assert probe.start.call_count == 1
    runner.probe = None
    run_training_probe_if_due(runner, "task", tmp_path, "PhysxCfg", save, [])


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


@pytest.mark.parametrize('limit', [0, 2, 5, 10])
def test_shared_probe_snapshot_coverage_and_failure_statistics(tmp_path, limit):
    from cyclo_lab.manager_based.mimic.blinkmimic.training.probe import TrainingProbe
    from cyclo_lab.manager_based.mimic.blinkmimic.training.reset_sampling import BlinkResetSampler

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, history, goal):
            return self.bias.expand(len(history), 1)

    frames = torch.zeros(4, dtype=torch.long)
    command = SimpleNamespace(motion_ends=torch.tensor([602, 904]))
    resets = []
    def reset(env_ids):
        assert (env_ids >= 2).all()
        frames[env_ids] = command.playback_frames[env_ids]
        resets.append(env_ids.tolist())
    env = SimpleNamespace(
        device='cpu', num_envs=4, reset=reset,
        command_manager=SimpleNamespace(get_term=lambda _: command),
        tracking_friction=torch.ones(4, 1), encoder_bias=torch.zeros(4, 1), tracking_com_delta=torch.zeros(4, 3),
    )
    motion = SimpleNamespace(goal=lambda f, k: torch.zeros(len(f), 1))
    runner = SimpleNamespace(
        device='cpu', num_train_envs=2, iteration=1000, cfg=BlinkCfg(eprobe_max=limit, hist=2),
        bridge=SimpleNamespace(env=env, num_actions=1, frame_ids=lambda: frames.clone(),
                               generalized_state=lambda: torch.zeros(4, 3)),
        motion=motion, mdp=SimpleNamespace(obs=lambda state, previous, xi, f: state),
        average=SimpleNamespace(module=Policy()), state=lambda x: x,
        sampler=BlinkResetSampler(env, command, .99, num_envs=2),
    )
    probe = TrainingProbe(runner)
    assert probe.motion is motion
    runner.sampler.probe_failures.fill_(10)
    selected = []
    for sweep in range(3 if limit == 2 else 1):
        before = runner.sampler.probe_failures.clone()
        directory = tmp_path / str(sweep)
        rng = torch.random.get_rng_state()
        probe.start(directory)
        assert torch.equal(rng, torch.random.get_rng_state())
        expected_policy = probe.policy.bias.item()
        with torch.no_grad():
            runner.average.module.bias.add_(1)
        while probe.active:
            torch.testing.assert_close(probe.actions(), torch.full((2, 1), expected_policy))
            frames[2:] += 1
            probe.advance(torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
        rows = json.loads((directory / 'segments.json').read_text())
        # Same recurrence as the previous evaluator: decay once, then add each first failure.
        expected = before * (.7 ** (len(rows) / 5))
        for row in rows:
            assert row['failure_frame'] == row['start']
            expected[runner.sampler.bins_at(torch.tensor([row['failure_frame']])).item()] += 1
        torch.testing.assert_close(runner.sampler.probe_failures, expected)
        probe.advance(torch.ones(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool))
        torch.testing.assert_close(runner.sampler.probe_failures, expected)  # No second application.
        selected.extend(json.loads((directory / 'selection.json').read_text()) if limit == 2 else range(5))
    assert sorted(selected) == list(range(5))
    assert frames[:2].tolist() == [0, 0]


@pytest.mark.parametrize("worlds,interval,context,limit,expected", [
    (2, 125, True, 0, 34), (64, 125, True, 0, 34),
    (2, 125, True, 3, 3), (2, 125, True, 4096, 34),
    (2, 0, True, 0, 0), (2, 125, False, 0, 0),
])
def test_probe_world_allocation_preserves_requested_training_count(tmp_path, worlds, interval, context, limit, expected):
    from cyclo_lab.manager_based.mimic.blinkmimic.experiment import configure_environment
    from cyclo_lab.manager_based.mimic.blinkmimic.training.probe import training_time_out

    paths = [tmp_path / "first.npz", tmp_path / "second.npz"]
    for path, frames in zip(paths, (9901, 301), strict=True):
        np.savez_compressed(path, joint_pos=np.zeros((frames, 23), dtype=np.float32))
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=worlds),
        terminations=SimpleNamespace(time_out=SimpleNamespace(func=None)),
        events=SimpleNamespace(physics_material=object() if context else None),
        commands=SimpleNamespace(reference_trajectory=SimpleNamespace(
            trajectory_file=paths[0], additional_motions=(paths[1],),
        )),
    )
    configure_environment(
        cfg, "train", SimpleNamespace(evaluate=False, probe_report=None),
        BlinkCfg(eprobe_every=interval, eprobe_max=limit),
    )
    assert cfg.probe_num_envs == expected
    assert cfg.scene.num_envs == worlds + expected
    if expected:
        env = SimpleNamespace(cfg=cfg, num_envs=cfg.scene.num_envs,
                              episode_length_buf=torch.ones(cfg.scene.num_envs), max_episode_length=1)
        assert training_time_out(env).tolist() == [True] * worlds + [False] * expected


@pytest.mark.parametrize("version", [(1, 0), (2, 0)])
def test_probe_world_count_matches_clip_boundaries_without_reading_array_payload(tmp_path, version):
    from cyclo_lab.manager_based.mimic.blinkmimic.evaluation import evaluation_segments, probe_world_count

    lengths = (1, 2, 300, 301, 302, 601, 602, 9901)
    paths = []
    for index, frames in enumerate(lengths):
        path = tmp_path / f"{index}.npz"
        header = BytesIO()
        write_header = (np.lib.format.write_array_header_1_0 if version == (1, 0)
                        else np.lib.format.write_array_header_2_0)
        write_header(header, dict(descr="<f4", fortran_order=False, shape=(frames, 23)))
        with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
            # Header-only entries: counting must never materialize the motion data.
            archive.writestr("joint_pos.npy", header.getvalue())
        paths.append(path)
    assert probe_world_count(paths) == 43
    assert probe_world_count(paths) == len(evaluation_segments(np.cumsum(lengths), tiles=True))
    assert probe_world_count(paths, 4096) == 43
    assert probe_world_count(paths, 7) == 7
