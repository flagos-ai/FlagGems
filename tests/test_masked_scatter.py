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
import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    THRESHOLD_SHAPE = [(0.3, utils.REDUCTION_SHAPES[0])]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    THRESHOLD_SHAPE = list(zip([0.3, 0.5, 0.7], utils.REDUCTION_SHAPES))

# Make sure every thread has same seed.
random.seed(time.time() // 100)


@pytest.mark.masked_scatter
@pytest.mark.parametrize("threshold, shape", THRESHOLD_SHAPE)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_masked_scatter(shape, dtype, threshold):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    numel = mask.sum().item()
    src = torch.randn((numel,), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_src = utils.to_reference(src)
    ref_out = torch.masked_scatter(ref_inp, ref_mask, ref_src)
    res_out = flag_gems.masked_scatter(inp, mask, src)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.masked_scatter_
@pytest.mark.parametrize("threshold, shape", THRESHOLD_SHAPE)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_masked_scatter_(shape, dtype, threshold):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.randn(shape, dtype=dtype, device=flag_gems.device) < threshold
    numel = mask.sum().item()
    src = torch.randn((numel,), dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_src = utils.to_reference(src)
    ref_inp.masked_scatter_(ref_mask, ref_src)
    flag_gems.masked_scatter_(inp, mask, src)

    utils.gems_assert_equal(inp, ref_inp)


# Zero-element inputs have nothing to scatter and must return without building a
# kernel: ``triton.next_power_of_2(0)`` is 0, so the single-pass block size used
# to become ``tl.arange(0, 0)``, which fails to compile. The mask is all-False
# and the source empty; ``((0, 8), (1, 8))`` also covers mask broadcasting.
EMPTY_CASES = [
    ((0,), (0,)),
    ((0, 8), (0, 8)),
    ((2, 0, 8), (2, 0, 8)),
    ((0, 8), (1, 8)),
]


@pytest.mark.masked_scatter
@pytest.mark.parametrize("shape, mask_shape", EMPTY_CASES)
def test_accuracy_masked_scatter_empty(shape, mask_shape):
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    mask = torch.zeros(mask_shape, dtype=torch.bool, device=flag_gems.device)
    src = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    ref_out = torch.masked_scatter(
        utils.to_reference(inp), utils.to_reference(mask), utils.to_reference(src)
    )
    res_out = flag_gems.masked_scatter(inp, mask, src)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out.shape == inp.shape


@pytest.mark.masked_scatter_
@pytest.mark.parametrize("shape, mask_shape", EMPTY_CASES)
def test_accuracy_masked_scatter_empty_(shape, mask_shape):
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    mask = torch.zeros(mask_shape, dtype=torch.bool, device=flag_gems.device)
    src = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    ref_inp = utils.to_reference(inp)
    ref_mask = utils.to_reference(mask)
    ref_src = utils.to_reference(src)
    ref_inp.masked_scatter_(ref_mask, ref_src)
    flag_gems.masked_scatter_(inp, mask, src)

    utils.gems_assert_equal(inp, ref_inp)


def _empty_inputs(shape, dtype, scalar_mask, source_size):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    mask = torch.ones(
        () if scalar_mask else shape, dtype=torch.bool, device=flag_gems.device
    )
    src = torch.arange(source_size, dtype=dtype, device=flag_gems.device)
    return inp, mask, src


EMPTY_SHAPES = [(0,), (0, 8), (2, 0, 3), (3, 0)]
EMPTY_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
if flag_gems.runtime.device.support_int64:
    EMPTY_DTYPES.append(torch.int64)


@pytest.mark.masked_scatter
@pytest.mark.parametrize("shape", EMPTY_SHAPES)
@pytest.mark.parametrize("dtype", EMPTY_DTYPES)
@pytest.mark.parametrize("scalar_mask", [False, True], ids=["same_mask", "scalar_mask"])
@pytest.mark.parametrize("source_size", [0, 5], ids=["empty_source", "nonempty_source"])
def test_masked_scatter_empty(shape, dtype, scalar_mask, source_size, caplog):
    inp, mask, src = _empty_inputs(shape, dtype, scalar_mask, source_size)
    expected = torch.masked_scatter(inp.cpu(), mask.cpu(), src.cpu())
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.masked_scatter)
    ):
        actual = flag_gems.masked_scatter(inp, mask, src)
    assert (
        f"{utils.gems_log_prefix(flag_gems.masked_scatter)} MASKED_SCATTER"
        in caplog.text
    )
    assert actual.shape == expected.shape
    assert actual.dtype == inp.dtype and actual.device == inp.device
    utils.gems_assert_equal(actual, expected)


@pytest.mark.masked_scatter_
@pytest.mark.parametrize("shape", EMPTY_SHAPES)
@pytest.mark.parametrize("dtype", EMPTY_DTYPES)
@pytest.mark.parametrize("scalar_mask", [False, True], ids=["same_mask", "scalar_mask"])
@pytest.mark.parametrize("source_size", [0, 5], ids=["empty_source", "nonempty_source"])
def test_masked_scatter_inplace_empty(shape, dtype, scalar_mask, source_size, caplog):
    inp, mask, src = _empty_inputs(shape, dtype, scalar_mask, source_size)
    expected = inp.cpu().masked_scatter_(mask.cpu(), src.cpu())
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.masked_scatter_)
    ):
        actual = flag_gems.masked_scatter_(inp, mask, src)
    assert (
        f"{utils.gems_log_prefix(flag_gems.masked_scatter_)} MASKED_SCATTER_"
        in caplog.text
    )
    assert actual is inp
    assert actual.shape == expected.shape
    assert actual.dtype == inp.dtype and actual.device == inp.device
    utils.gems_assert_equal(actual, expected)


EMPTY_BROADCAST_SHAPES = [
    pytest.param((1, 0), (2, 0), id="expand_empty"),
    pytest.param((0,), (2, 0), id="add_dimension"),
    pytest.param((1, 1), (2, 0), id="broadcast_to_empty"),
]


def _generic_masked_scatter(inplace):
    op = flag_gems.masked_scatter_ if inplace else flag_gems.masked_scatter
    if op.__module__ != "flag_gems.ops.masked_scatter":
        pytest.skip("checks the generic masked_scatter implementation")
    return op


@pytest.mark.masked_scatter
@pytest.mark.parametrize("input_shape,mask_shape", EMPTY_BROADCAST_SHAPES)
def test_masked_scatter_empty_broadcast(input_shape, mask_shape):
    op = _generic_masked_scatter(inplace=False)
    inp = torch.ones(input_shape, dtype=torch.float32, device=flag_gems.device)
    mask = torch.ones(mask_shape, dtype=torch.bool, device=flag_gems.device)
    src = torch.empty(0, dtype=inp.dtype, device=inp.device)

    expected = torch.masked_scatter(inp.cpu(), mask.cpu(), src.cpu())
    actual = op(inp, mask, src)

    assert actual.shape == expected.shape
    assert actual.stride() == expected.stride()
    assert actual.dtype == inp.dtype and actual.device == inp.device


@pytest.mark.masked_scatter_
@pytest.mark.parametrize("input_shape,mask_shape", EMPTY_BROADCAST_SHAPES)
def test_masked_scatter_inplace_empty_rejects_shape_change(input_shape, mask_shape):
    op = _generic_masked_scatter(inplace=True)
    inp = torch.ones(input_shape, dtype=torch.float32, device=flag_gems.device)
    mask = torch.ones(mask_shape, dtype=torch.bool, device=flag_gems.device)
    src = torch.empty(0, dtype=inp.dtype, device=inp.device)
    original = inp.clone()

    with pytest.raises(RuntimeError, match="expand|broadcast"):
        inp.cpu().masked_scatter_(mask.cpu(), src.cpu())
    with pytest.raises(RuntimeError, match="expand|broadcast"):
        op(inp, mask, src)

    assert inp.shape == original.shape
    assert inp.dtype == original.dtype
    assert inp.layout == original.layout
    assert inp.device == original.device
    unchanged = inp.cpu() == original.cpu()
    utils.gems_assert_close(unchanged, torch.ones_like(unchanged), torch.bool, atol=0)


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    "mask_dtype,source_dtype,error",
    [
        (torch.int32, torch.float32, "boolean mask"),
        (torch.bool, torch.int32, "same dtypes"),
    ],
    ids=["invalid_mask_dtype", "mismatched_source_dtype"],
)
def test_masked_scatter_empty_rejects_invalid_dtype(
    inplace, mask_dtype, source_dtype, error
):
    op = _generic_masked_scatter(inplace)
    inp = torch.empty((1, 0), dtype=torch.float32, device=flag_gems.device)
    mask = torch.empty_like(inp, dtype=mask_dtype)
    src = torch.empty(0, dtype=source_dtype, device=inp.device)
    native = torch.Tensor.masked_scatter_ if inplace else torch.masked_scatter

    with pytest.raises(RuntimeError, match=error):
        native(inp.cpu(), mask.cpu(), src.cpu())
    with pytest.raises(RuntimeError, match=error):
        op(inp, mask, src)


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("cpu_arg", ["mask", "source"])
def test_masked_scatter_empty_rejects_mixed_devices(inplace, cpu_arg):
    op = _generic_masked_scatter(inplace)
    inp, mask, src = _empty_inputs((1, 0), torch.float32, False, 0)
    if inp.device.type == "cpu":
        pytest.skip("requires an accelerator and CPU tensors")
    if cpu_arg == "mask":
        mask = mask.cpu()
    else:
        src = src.cpu()
    native = torch.Tensor.masked_scatter_ if inplace else torch.masked_scatter

    with pytest.raises(RuntimeError, match="device"):
        native(inp, mask, src)
    with pytest.raises(RuntimeError, match="same device"):
        op(inp, mask, src)


@pytest.mark.masked_scatter
@pytest.mark.masked_scatter_
@pytest.mark.parametrize("inplace", [False, True])
def test_masked_scatter_empty_no_launch(monkeypatch, inplace):
    op = _generic_masked_scatter(inplace)
    module = importlib.import_module(op.__module__)

    class UnexpectedLaunch:
        def __getitem__(self, grid):
            pytest.fail("empty masked_scatter must not launch a kernel")

    for name in (
        "masked_scatter_single_pass_kernel",
        "mask_part_sum_kernel",
        "masked_scatter_kernel",
    ):
        monkeypatch.setattr(module, name, UnexpectedLaunch())
    inp, mask, src = _empty_inputs((0, 8), torch.float32, False, 0)
    actual = op(inp, mask, src)
    assert actual.numel() == 0
    if inplace:
        assert actual is inp
