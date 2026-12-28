# Copyright 2026 ROBOTIS CO., LTD.
# Adapted from wangyenjen/MimicNow (5b88138) mimicnow/critic_graph.py.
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

"""Captured critic minibatch: forward, loss, backward and the (capturable) optimizer step in one CUDA graph.

Permutation/gathering, target construction and normalizer updates stay outside the capture. The warmup's
optimizer steps are undone before capture, so the warmup never updates learned state.
"""
import torch


class CriticGraph:
    def __init__(self, critic, post, state):
        # post: optimizer step captured with the backward; ``state()``: the tensors it updates (restored after warmup)
        self.critic, self.post, self.state = critic, post, state
        self.graph = None
        self.norm_storage = None

    def _statistics_storage(self):
        return tuple((name, value.data_ptr()) for name, value in self.critic.norm.named_buffers())

    def _check_statistics_storage(self):
        if self.norm_storage is not None and self.norm_storage != self._statistics_storage():
            raise RuntimeError('Critic capture statistics storage changed; use in-place resident updates and checkpoint loading')

    def _run(self, x, y):
        loss = self.critic.loss(x, y)
        self.critic.zero_grad(set_to_none=False)
        loss.backward()
        self.post()
        return loss.detach()

    def build(self, x, y):
        self.x, self.y = x.clone(), y.clone()
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        saved = [t.detach().clone() for t in self.state()]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._run(self.x, self.y)
            with torch.cuda.stream(stream), torch.no_grad():  # undo the warmup's optimizer steps before capture
                for t, v in zip(self.state(), saved):
                    t.copy_(v)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.loss = self._run(self.x, self.y)
            self.norm_storage = self._statistics_storage()
        finally:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng])

    def __call__(self, x, y):
        if self.graph is None:
            self.build(x, y)
        self._check_statistics_storage()
        self.x.copy_(x)
        self.y.copy_(y)
        self.graph.replay()
        return self.loss
