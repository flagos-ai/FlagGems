# Copyright 2026 FlagOS Contributors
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

import os

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.topk,
    pytest.mark.skipif(
        os.getenv("FLAG_GEMS_ENABLE_PLATFORM_TOPK") != "1",
        reason="requires the optional SM90 or MP31 row TopK extension",
    ),
]


def inputs(rows, width, dtype, state):
    gen = torch.Generator().manual_seed(421 + state)
    x = torch.randint(-4, 5, (rows, width), generator=gen).to(dtype)
    if state == 1:
        x.zero_()
    x[:, 1::13] = -0.0
    x[:, 2::13] = torch.inf
    x[:, 3::13] = -torch.inf
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    x.view(bits)[:, 4::13] = 0x7FC3 if dtype == torch.bfloat16 else 0x7FC00013
    return x


def check(actual, host, k, largest, ordered):
    values, indices = actual
    bits = torch.int16 if host.dtype == torch.bfloat16 else torch.int32
    idx = indices.cpu()
    assert idx.dtype == torch.int64
    assert ((idx >= 0) & (idx < host.size(-1))).all()
    assert (idx.sort(dim=-1).values.diff(dim=-1) != 0).all()
    assert torch.equal(host.view(bits).gather(-1, idx), values.view(bits).cpu())
    expected = host.float().sort(dim=-1, descending=largest).values[:, :k]
    got = values.cpu().float()
    if not ordered:
        got = got.sort(dim=-1, descending=largest).values
    torch.testing.assert_close(got, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,width,k",
    [(3, 31, 1), (8, 2047, 8), (64, 4097, 128), (4, 10013, 63), (2, 65537, 2048)],
)
@pytest.mark.parametrize(
    "largest,ordered", [(False, False), (False, True), (True, False), (True, True)]
)
def test_platform_topk(dtype, rows, width, k, largest, ordered):
    host = inputs(rows, width, dtype, 0)
    # The public reduction has a noncontiguous input and a non-last axis.
    x = host.to(flag_gems.device).T
    with flag_gems.use_gems(include=["topk"]):
        v, i = torch.topk(x, k, dim=0, largest=largest, sorted=ordered)
    check((v.T, i.T), host, k, largest, ordered)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("entry", ["torch", "flag_gems"])
def test_platform_topk_compiled_graph(dtype, entry):
    dev = flag_gems.device
    api = getattr(torch, dev)
    graph_type = api.CUDAGraph if dev == "cuda" else api.MUSAGraph
    sample = inputs(4, 65537, dtype, 0)
    x = sample.to(dev)

    select_topk = torch.topk if entry == "torch" else flag_gems.topk

    def select(t):
        return select_topk(t, 128, sorted=True)

    with flag_gems.use_gems(include=["topk"]):
        compiled = torch.compile(select, backend="inductor", fullgraph=True)
        compiled(x)
        api.synchronize()
        graph = graph_type()
        with api.graph(graph):
            output = compiled(x)
        for state in (0, 1, 2, 0):
            host = inputs(4, 65537, dtype, state)
            x.copy_(host)
            for _ in range(2):
                output[0].fill_(71)
                output[1].fill_(-1)
                graph.replay()
                api.synchronize()
                check(output, host, 128, True, True)

        x = sample.to(dev).requires_grad_()
        values, indices = compiled(x)
        weights = torch.arange(
            1, values.shape[-1] + 1, dtype=dtype, device=dev
        ).expand_as(values)
        (values * weights).sum().backward()
        expected = torch.zeros_like(sample)
        expected.scatter_(1, indices.cpu(), weights.cpu())
        assert torch.equal(x.grad.cpu(), expected)
