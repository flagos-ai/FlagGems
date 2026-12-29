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

import importlib
import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

device = flag_gems.device

EMPTY_SHAPES = [(0,), (3, 0), (2, 0, 4)]


@pytest.mark.full_like
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.BOOL_TYPES + utils.ALL_INT_DTYPES + utils.ALL_FLOAT_DTYPES
)
@pytest.mark.parametrize(
    "fill_value", [3.1415926, 2, False, float("inf"), float("nan")]
)
def test_full_like(shape, dtype, fill_value):
    if isinstance(fill_value, float) and (
        math.isinf(fill_value) or math.isnan(fill_value)
    ):
        if dtype not in utils.ALL_FLOAT_DTYPES:
            # Skipping inf/nan test for non-float dtypes
            return

    inp = torch.empty(size=shape, dtype=dtype, device=device)
    ref_inp = utils.to_reference(inp)

    # without dtype
    ref_out = torch.full_like(ref_inp, fill_value)
    res_out = flag_gems.full_like(inp, fill_value)
    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)

    # with dtype
    ref_out = torch.full_like(ref_inp, fill_value, dtype=dtype)
    res_out = flag_gems.full_like(inp, fill_value, dtype=dtype)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.full_like
@pytest.mark.parametrize("shape", EMPTY_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32, torch.bool])
def test_full_like_empty(shape, dtype, monkeypatch):
    # Regression test for issue #11875: empty inputs must return early without
    # compiling or launching a zero-element kernel.
    ops = importlib.import_module(flag_gems.full_like.__module__)

    class NoLaunch:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            pytest.fail(f"full_like must not launch {self.name} for empty input")

        def __call__(self, *args, **kwargs):
            pytest.fail(f"full_like must not launch {self.name} for empty input")

    for attr in ("full_kernel", "full_func", "full_func_scalar"):
        if hasattr(ops, attr):
            monkeypatch.setattr(ops, attr, NoLaunch(attr))

    fill_value = False if dtype == torch.bool else -1
    inp = torch.empty(size=shape, dtype=dtype, device=device)
    ref_out = torch.full_like(utils.to_reference(inp), fill_value)
    res_out = flag_gems.full_like(inp, fill_value)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    assert res_out.stride() == ref_out.stride()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.full_like
@pytest.mark.parametrize(
    "memory_format",
    [None, torch.preserve_format, torch.contiguous_format],
)
def test_full_like_transposed_memory_format(memory_format):
    # Regression test for issue #11876: honor memory_format on strided inputs.
    # Compute reference strides on CPU (as in test_full_like_4d_memory_format /
    # test_zeros_like) because torch_npu eager full_like drops transposed strides.
    cpu_inp = torch.arange(12, dtype=torch.int64).reshape(3, 4).t()
    assert cpu_inp.stride() == (1, 4)
    inp = torch.empty_strided(
        cpu_inp.shape, cpu_inp.stride(), dtype=torch.int64, device=device
    )
    kwargs = {} if memory_format is None else {"memory_format": memory_format}

    ref_out = torch.full_like(cpu_inp, -1, **kwargs)
    res_out = flag_gems.full_like(inp, -1, **kwargs)

    assert res_out.stride() == ref_out.stride()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.full_like
@pytest.mark.parametrize(
    "memory_format",
    [torch.preserve_format, torch.contiguous_format, torch.channels_last],
)
@pytest.mark.parametrize("shape", [(2, 3, 4, 5), (0, 3, 4, 5)])
def test_full_like_4d_memory_format(shape, memory_format):
    cpu_inp = torch.empty(shape, dtype=torch.float32, memory_format=torch.channels_last)
    inp = torch.empty_strided(
        shape, cpu_inp.stride(), dtype=torch.float32, device=device
    )

    ref_out = torch.full_like(cpu_inp, -1.5, memory_format=memory_format)
    res_out = flag_gems.full_like(inp, -1.5, memory_format=memory_format)

    assert res_out.stride() == ref_out.stride()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.full_like
@pytest.mark.parametrize("shape", [(), (8,)])
@pytest.mark.parametrize("fill_value", [3.1415926, 2, 0.5, 256, -5.5, 0.0, False, True])
def test_full_like_bool_canonical_bytes(shape, fill_value):
    inp = torch.empty(size=shape, dtype=torch.bool, device=device)
    ref_out = torch.full_like(utils.to_reference(inp), fill_value)
    res_out = flag_gems.full_like(inp, fill_value)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(
        res_out.reshape(-1).view(torch.uint8),
        ref_out.reshape(-1).view(torch.uint8),
    )
