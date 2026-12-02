# Copyright (c) 2026 Fuyi Chen
# Copyright (c) 2026 Huy-Quang-Dao (InstantTrack)
# Copyright 2026 ROBOTIS CO., LTD.
#
# SPDX-License-Identifier: MIT
# See third_party/blinkmimic/LICENSE for the full license text.
#
# Graphed adapts blinkmimic.train.Graphed; that entry point starts training on import.

"""Native BlinkMimic update capture, independent of its simulator entry point."""

import time

import torch

from ..core.optim import MuonAdam


class Graphed:
    """Warm up on one side stream, then replay one update per call."""

    def __init__(self, fn, ready, warmup=3):
        self.fn, self.ready, self.warmup = fn, ready, warmup
        self.calls, self.graph, self.out = 0, None, None
        self.warmup_stream = torch.cuda.Stream()

    def __call__(self):
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            self.warmup_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.warmup_stream):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(self.warmup_stream)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            start = time.perf_counter()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self.fn()
            torch.cuda.synchronize()
            print(f"CUDA Graph: captured BlinkMimic update in {time.perf_counter() - start:.1f}s", flush=True)
        self.graph.replay()
        return tuple(value.clone() for value in self.out)


def prepare_optimizer_for_graph(optimizer, device):
    """Keep restored moments, but put learning rates and Adam steps on the GPU.

    Do this after loading a checkpoint: an eager optimizer state may carry CPU
    step counters and replace the constructor's fused/capturable group options.
    """
    if isinstance(optimizer, MuonAdam):
        optimizer.capturable = True
        optimizers = (optimizer.muon, optimizer.adam)
    else:
        optimizers = (optimizer,)
    for opt in optimizers:
        if isinstance(opt, torch.optim.Adam):
            options = dict(fused=True, capturable=True, foreach=None)
            opt.defaults.update(options)
            for group in opt.param_groups:
                group.update(options)
            for state in opt.state.values():
                if "step" in state:
                    state["step"] = state["step"].to(device)
        for group in opt.param_groups:
            group["lr"] = torch.as_tensor(group["lr"], device=device, dtype=torch.float32)
