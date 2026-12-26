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

from contextlib import contextmanager

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    REPEAT_INTERLEAVE_SHAPES = [
        (1024, 1024),
        (20, 320, 15),
    ]
    REPEAT_INTERLEAVE_DIM = [-1, 0]
else:
    REPEAT_INTERLEAVE_SHAPES = [
        (1024, 1024),
        (20, 320, 15),
        (16, 128, 64, 60),
        (16, 7, 57, 32, 29),
    ]
    REPEAT_INTERLEAVE_DIM = [-1, 0, None]


@contextmanager
def _registered_dispatch(*ops):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=list(ops))
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.repeat_interleave
@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES + [(1,)])
@pytest.mark.parametrize("dim", REPEAT_INTERLEAVE_DIM)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    repeats = 2
    ref_inp = utils.to_reference(inp)

    ref_out = torch.repeat_interleave(ref_inp, repeats, dim)
    res_out = flag_gems.repeat_interleave_self_int(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_int
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", REPEAT_INTERLEAVE_DIM)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_int_non_contiguous(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)[::2]
    repeats = 2
    ref_inp = utils.to_reference(inp)

    ref_out = torch.repeat_interleave(ref_inp, repeats, dim)
    res_out = flag_gems.repeat_interleave_self_int(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_tensor
@pytest.mark.parametrize("shape", utils.UT_SHAPES_1D)
@pytest.mark.parametrize("dtype", [torch.int32])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_tensor(shape, dtype):
    repeats = torch.randint(0, 30, shape, dtype=dtype, device=flag_gems.device)
    ref_repeats = utils.to_reference(repeats)
    ref_out = torch.repeat_interleave(ref_repeats)

    res_out = flag_gems.repeat_interleave_tensor(repeats)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave_self_tensor
@pytest.mark.parametrize("shape", REPEAT_INTERLEAVE_SHAPES)
@pytest.mark.parametrize("dim", [-1, 0, 1])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_repeat_interleave_self_tensor(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    repeats = torch.randint(0, 30, (shape[dim],), device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_repeats = utils.to_reference(repeats)

    ref_out = torch.repeat_interleave(ref_inp, ref_repeats, dim)
    res_out = flag_gems.repeat_interleave_self_tensor(inp, repeats, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.repeat_interleave
@pytest.mark.parametrize("dim", [0, 1, None])
@pytest.mark.parametrize("scalar", [False, True])
def test_repeat_interleave_output_size_and_strides(dim, scalar):
    x = torch.arange(9).reshape(3, 3).T
    repeats = torch.tensor(2) if scalar else torch.tensor([0, 2, 1])
    if dim is None and not scalar:
        repeats = torch.tensor([0, 2, 1] * 3)
    expected = torch.repeat_interleave(x, repeats, dim)
    output_size = expected.numel() if dim is None else expected.shape[dim]
    actual = flag_gems.repeat_interleave_self_tensor(
        x.to(flag_gems.device),
        repeats.to(flag_gems.device),
        dim,
        output_size=output_size,
    )
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.repeat_interleave
def test_repeat_interleave_empty_overloads():
    repeats = torch.empty(0, dtype=torch.int64, device=flag_gems.device)
    assert flag_gems.repeat_interleave_tensor(repeats, output_size=0).shape == (0,)
    x = torch.empty(0, 3, device=flag_gems.device)
    assert flag_gems.repeat_interleave_self_tensor(x, repeats).shape == (0,)
    assert flag_gems.repeat_interleave_self_int(x, 0, 1).shape == (0, 0)


@pytest.mark.repeat_interleave
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA graph API")
def test_repeat_interleave_graph_consumes_new_counts():
    x = torch.tensor([10.0, 20.0, 30.0], device=flag_gems.device)
    counts = torch.tensor([1, 2, 0], device=flag_gems.device)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            flag_gems.repeat_interleave_self_tensor(x, counts, output_size=3)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = flag_gems.repeat_interleave_self_tensor(x, counts, output_size=3)
    counts.copy_(torch.tensor([0, 1, 2], device=counts.device))
    out.fill_(-1)
    graph.replay()
    utils.gems_assert_equal(out.cpu(), torch.tensor([20.0, 30.0, 30.0]))


@pytest.mark.repeat_interleave
@pytest.mark.parametrize("counts", [[0, 0, 0], [0, 2, 1], [1, 0, 2]])
def test_repeat_interleave_zero_counts_public(counts):
    repeats = torch.tensor(counts, dtype=torch.int64)
    inp = torch.tensor([3.0, 7.0, 11.0])
    total = sum(counts)
    expected = torch.ops.aten.repeat_interleave.self_Tensor(
        inp, repeats, 0, output_size=total
    )
    with _registered_dispatch("repeat_interleave_self_tensor"):
        actual = torch.ops.aten.repeat_interleave.self_Tensor(
            inp.to(flag_gems.device), repeats.to(flag_gems.device), 0, output_size=total
        )
    utils.gems_assert_equal(actual.cpu(), expected)
