"""Optional memory settings preserve motion targets and backend defaults."""

from types import SimpleNamespace as NS

import torch


def test_cache_clear_only_precedes_initial_collection_warmup(monkeypatch):
    from cyclo_lab.manager_based.mimic.blinkmimic.training.runner import BlinkCfg, IsaacBlinkMimicRunner

    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append("sync"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("clear"))
    runner = NS(device="cuda:0", buffer=NS(size=0), cfg=BlinkCfg(warmup_steps=2, wm_window=2, hist=2),
                metrics=NS(scalars=lambda **kw: {}), mean_step_reward=torch.tensor(0.), update=lambda: {})

    def step(training):
        calls.append("step")
        runner.buffer.size += 1

    runner.step = step
    IsaacBlinkMimicRunner.train_iteration(runner, 1)
    IsaacBlinkMimicRunner.train_iteration(runner, 1)
    assert calls == ["sync", "clear", "step", "step", "step", "step"]
