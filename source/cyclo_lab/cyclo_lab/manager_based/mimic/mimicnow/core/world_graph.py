# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/world_graph.py.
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

"""Captured world-model forward/loss/backward of one window batch (FP8 GEMMs), without host launch gaps.

The optimizer step stays outside the capture. The disposable warmup never changes learned state or statistics and
restores the RNG. New replay windows are copied into stable input storage before every replay.
"""
import torch

from . import fp8


class WorldGraph:
    def __init__(self, model, rollout, objective):
        self.model, self.rollout, self.objective = model, rollout, objective
        self.graph = None

    def _run(self, w):
        fp8.prepare(self.model)  # quantize the weights once per batch, not per rollout step
        predicted = self.rollout(w["s"], w["a"], w["xi"])
        loss, last = self.objective(predicted, w["s1"], w["mask"])
        self.model.zero_grad(set_to_none=False)
        loss.backward()
        mask = w["mask"][:, -1]
        return loss.detach(), (last.detach() * mask).sum() / mask.sum().clamp(min=1)

    def build(self, window):
        self.window = {k: v.clone() for k, v in window.items()}
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with fp8.active(True), torch.cuda.stream(stream):
                for _ in range(3):
                    self._run(self.window)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with fp8.active(True), torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self._run(self.window)
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng])

    def __call__(self, window):
        if self.graph is None:
            self.build(window)
        for key, value in window.items():
            self.window[key].copy_(value)
        self.graph.replay()
        return self.outputs
