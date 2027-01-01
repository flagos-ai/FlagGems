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

import csv
import os
import subprocess
import sysconfig
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg
from .accuracy_utils import _SKIP_FP64

if cfg.QUICK_MODE:
    DIMS_LIST = [1]
    FLOAT_DTYPES = [torch.float32]
    KEEPDIM_DIMS_SHAPE = [(True, DIMS_LIST[0], utils.REDUCTION_SHAPES[0])]
else:
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    KEEPDIM_DIMS_SHAPE = list(
        zip([True, False] * 2, DIMS_LIST, utils.REDUCTION_SHAPES + [(7, 4, 11, 1)])
    )


def _aminmax_raw_cpu(value):
    return torch.empty(0, dtype=value.dtype, device="cpu").set_(
        value.untyped_storage().cpu(),
        value.storage_offset(),
        value.shape,
        value.stride(),
    )


def _aminmax_input_snapshot(value):
    metadata = (
        value.device,
        value.dtype,
        tuple(value.shape),
        value.stride(),
        value.storage_offset(),
        value.untyped_storage()._cdata,
        value.requires_grad,
        value.untyped_storage().data_ptr(),
        value.untyped_storage().nbytes(),
        value.is_conj(),
        value.is_neg(),
    )
    raw = _aminmax_raw_cpu(value).contiguous().reshape(-1).view(torch.uint8)
    if value.dtype == torch.float64 and flag_gems.vendor_name == "enflame":
        # GCU fp64 stores float32 in the first half and leaves the tail as scratch.
        metadata = metadata[:8] + (value.numel() * 4,) + metadata[9:]
        raw = raw[: value.numel() * 4]
    return metadata, raw.clone()


def _checked_aminmax(inp):
    metadata, contents = _aminmax_input_snapshot(inp)
    try:
        result = flag_gems._aminmax(inp)
    finally:
        after_metadata, after_contents = _aminmax_input_snapshot(inp)
        assert after_metadata == metadata, "candidate changed input metadata"
        assert torch.equal(after_contents, contents), "candidate changed input values"
    assert isinstance(result, (tuple, list)) and len(result) == 2
    output_ranges = []
    for output in result:
        assert isinstance(output, torch.Tensor)
        assert output.device == metadata[0]
        assert output.dtype == metadata[1]
        assert output.shape == torch.Size([])
        assert output.untyped_storage()._cdata != metadata[5]
        storage = output.untyped_storage()
        if output.numel() and storage.nbytes():
            output_start = storage.data_ptr()
            output_end = output_start + storage.nbytes()
            if output.device == metadata[0] and metadata[8]:
                input_start = metadata[7]
                input_end = input_start + metadata[8]
                assert (
                    output_end <= input_start or input_end <= output_start
                ), "candidate output storage must not overlap input"
            output_ranges.append((output.device, output_start, output_end))
    assert result[0].untyped_storage()._cdata != result[1].untyped_storage()._cdata
    if len(output_ranges) == 2 and output_ranges[0][0] == output_ranges[1][0]:
        _, first_start, first_end = output_ranges[0]
        _, second_start, second_end = output_ranges[1]
        assert (
            first_end <= second_start or second_end <= first_start
        ), "candidate min/max output storage must not overlap"
    return result


def _aminmax_numeric_cpu(value):
    if value.dtype == torch.float64 and flag_gems.vendor_name == "enflame":
        result = _aminmax_raw_cpu(value)
        if value.is_conj():
            result = result.conj()
        if value.is_neg():
            result = result.neg()
        return result
    return value.detach().cpu()


@pytest.mark.aminmax
@pytest.mark.parametrize("keepdim, dim, shape", KEEPDIM_DIMS_SHAPE)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_aminmax(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    # torch.aminmax only supports single dim, use torch.amin/amax for multi-dim
    if isinstance(dim, list):
        ref_min = torch.amin(ref_inp, dim=dim, keepdim=keepdim)
        ref_max = torch.amax(ref_inp, dim=dim, keepdim=keepdim)
    else:
        ref_min, ref_max = torch.aminmax(ref_inp, dim=dim, keepdim=keepdim)
    # Call the FlagGems entry points directly rather than dispatching through
    # use_gems(): the framework handles dispatch, and check-kernelgen-tests
    # forbids use_gems() in tests for KernelGen operators.
    if isinstance(dim, list):
        res_min = flag_gems.amin(inp, dim=dim, keepdim=keepdim)
        res_max = flag_gems.amax(inp, dim=dim, keepdim=keepdim)
    else:
        res_min, res_max = flag_gems.aminmax(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_equal(res_min, ref_min)
    utils.gems_assert_equal(res_max, ref_max)


@pytest.mark.aminmax
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_aminmax_no_dim(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_min, ref_max = torch.aminmax(ref_inp)
    res_min, res_max = flag_gems.aminmax(inp)

    utils.gems_assert_equal(res_min, ref_min)
    utils.gems_assert_equal(res_max, ref_max)


# ---------------------------------------------------------------------------
# aten::_aminmax / aten::_aminmax.out
#
# The operator ids stay `_aminmax` / `_aminmax_out`, but pytest refuses to build a
# marker from an attribute starting with an underscore, so the markers are spelled
# `underscore_aminmax` / `aminmax_out`. The earlier approach of
# registering the names on pytest's private MarkGenerator has been dropped.
# ---------------------------------------------------------------------------

# Shapes for the whole-tensor _aminmax reduction.
UNDERSCORE_AMINMAX_SHAPES = utils.REDUCTION_SHAPES + [(1, 8192), (32, 50257)]


@pytest.mark.underscore_aminmax
@pytest.mark.parametrize("shape", UNDERSCORE_AMINMAX_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test__aminmax(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    assert inp.dtype == dtype
    ref_inp = utils.to_reference(inp)

    ref_min, ref_max = torch._aminmax(ref_inp)
    res_min, res_max = _checked_aminmax(inp)

    utils.gems_assert_equal(res_min.detach(), ref_min.detach())
    utils.gems_assert_equal(res_max.detach(), ref_max.detach())


@pytest.mark.underscore_aminmax
@pytest.mark.parametrize("shape", UNDERSCORE_AMINMAX_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test__aminmax_zero(shape, dtype):
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    assert inp.dtype == dtype
    ref_inp = utils.to_reference(inp)

    ref_min, ref_max = torch._aminmax(ref_inp)
    res_min, res_max = _checked_aminmax(inp)

    utils.gems_assert_equal(res_min.detach(), ref_min.detach())
    utils.gems_assert_equal(res_max.detach(), ref_max.detach())


@pytest.mark.underscore_aminmax
@pytest.mark.parametrize("shape", UNDERSCORE_AMINMAX_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test__aminmax_inf(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp_flat = inp.float().flatten()
    inp_flat[0] = float("inf")
    inp_flat[1] = float("-inf")
    inp = inp_flat.reshape(shape).to(dtype)
    assert inp.dtype == dtype
    ref_inp = utils.to_reference(inp)

    ref_min, ref_max = torch._aminmax(ref_inp)
    res_min, res_max = _checked_aminmax(inp)

    utils.gems_assert_equal(res_min.detach(), ref_min.detach(), equal_nan=True)
    utils.gems_assert_equal(res_max.detach(), ref_max.detach(), equal_nan=True)


@pytest.mark.underscore_aminmax
@pytest.mark.parametrize("shape", UNDERSCORE_AMINMAX_SHAPES)
def test__aminmax_int(shape):
    inp = torch.randint(-100, 100, shape, dtype=torch.int32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_min, ref_max = torch._aminmax(ref_inp)
    res_min, res_max = _checked_aminmax(inp)

    utils.gems_assert_equal(res_min.detach(), ref_min.detach())
    utils.gems_assert_equal(res_max.detach(), ref_max.detach())


@pytest.mark.underscore_aminmax
def test__aminmax_scalar():
    inp = torch.randn((), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_min, ref_max = torch._aminmax(ref_inp)
    res_min, res_max = _checked_aminmax(inp)

    utils.gems_assert_equal(res_min.detach(), ref_min.detach())
    utils.gems_assert_equal(res_max.detach(), ref_max.detach())


@pytest.mark.aminmax_out
@pytest.mark.parametrize("shape", UNDERSCORE_AMINMAX_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test__aminmax_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_min = torch.empty((), dtype=dtype, device=ref_inp.device)
    ref_max = torch.empty((), dtype=dtype, device=ref_inp.device)
    torch.ops.aten._aminmax.out(ref_inp, out0=ref_min, out1=ref_max)

    min_out = torch.empty((), dtype=dtype, device=flag_gems.device)
    max_out = torch.empty((), dtype=dtype, device=flag_gems.device)
    flag_gems._aminmax_out(inp, out0=min_out, out1=max_out)

    utils.gems_assert_equal(min_out, ref_min)
    utils.gems_assert_equal(max_out, ref_max)


@pytest.mark.underscore_aminmax
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64), torch.float16],
)
@pytest.mark.parametrize("nan_pos", ["first", "middle", "last"])
def test_underscore_aminmax_nan(dtype, nan_pos):
    """A single NaN forces *both* outputs to NaN, as torch._aminmax does.

    tl.min / tl.max drop NaNs rather than propagating them, so this needs an
    explicit check in each reduction stage. The tensor is large enough that the
    NaN has to survive both stages, and the position is varied so a NaN in a
    non-first tile is covered too.
    """
    if dtype == torch.float64 and flag_gems.vendor_name == "iluvatar":
        pytest.skip("Iluvatar Double NaN reduction returns zero")
    if dtype == torch.float64 and not utils.TO_CPU:
        if flag_gems.vendor_name == "enflame":
            pytest.skip("native Double uses Float storage on Enflame")
        if flag_gems.vendor_name == "kunlunxin":
            pytest.skip("native Double NaN reduction returns Float on Kunlunxin")
    n = 100000
    idx = {"first": 0, "middle": n // 2, "last": n - 1}[nan_pos]
    if dtype == torch.float64 and flag_gems.vendor_name in {"kunlunxin", "enflame"}:
        # The device Double factory silently constructs Float. Preserve the
        # original normal Double input and NaN position through raw bytes.
        host = torch.randn(n, dtype=dtype, device="cpu")
        host[idx] = float("nan")
        inp = host.view(torch.uint8).to(flag_gems.device).view(dtype)
    else:
        inp = torch.randn(n, dtype=dtype, device=flag_gems.device)
        inp[idx] = float("nan")
    assert inp.dtype == dtype
    ref_inp = (
        _aminmax_numeric_cpu(inp)
        if dtype == torch.float64 and flag_gems.vendor_name == "enflame"
        else utils.to_reference(inp)
    )

    ref_min, ref_max = torch._aminmax(ref_inp)
    res_min, res_max = _checked_aminmax(inp)

    assert torch.isnan(ref_min) and torch.isnan(ref_max), "reference must be NaN"
    utils.gems_assert_equal(
        _aminmax_numeric_cpu(res_min), ref_min.detach().cpu(), equal_nan=True
    )
    utils.gems_assert_equal(
        _aminmax_numeric_cpu(res_max), ref_max.detach().cpu(), equal_nan=True
    )


@pytest.mark.underscore_aminmax
@pytest.mark.parametrize(
    "view", ["slice", "transpose", "narrow", "expand", "broadcast"]
)
def test_underscore_aminmax_non_contiguous(view):
    """Non-dense views must be read in the right order.

    The kernels index with a flat offset, so a sliced or transposed view would
    otherwise read the wrong elements, and an expanded view (stride 0) would read
    past its own storage.
    """
    base = torch.randn(8, 12, dtype=torch.float32, device=flag_gems.device)
    inp = {
        "slice": base[:, ::2],
        "transpose": base.t(),
        "narrow": base[2:6, 3:9],
        "expand": base[:1, :1].expand(6, 9),
        "broadcast": base[:1].expand(8, 12),
    }[view]
    ref_inp = utils.to_reference(inp)

    ref_min, ref_max = torch._aminmax(ref_inp)
    res_min, res_max = _checked_aminmax(inp)

    utils.gems_assert_equal(res_min.detach(), ref_min.detach())
    utils.gems_assert_equal(res_max.detach(), ref_max.detach())


@pytest.mark.aminmax_out
def test_underscore_aminmax_out_resizes_and_aliases():
    """Mis-shaped outputs are resized to scalars and the caller's objects returned."""
    inp = torch.randn(64, dtype=torch.float32, device=flag_gems.device)
    ref_min, ref_max = torch._aminmax(utils.to_reference(inp))

    out0 = torch.empty(5, dtype=torch.float32, device=flag_gems.device)
    out1 = torch.empty(3, 7, dtype=torch.float32, device=flag_gems.device)
    res0, res1 = flag_gems._aminmax_out(inp, out0=out0, out1=out1)

    assert res0 is out0 and res1 is out1, "returned tensors must alias out0/out1"
    assert out0.shape == torch.Size([]) and out1.shape == torch.Size([])
    utils.gems_assert_equal(out0, ref_min)
    utils.gems_assert_equal(out1, ref_max)


@pytest.mark.aminmax_out
@pytest.mark.parametrize("bad", ["dtype", "device"])
def test_underscore_aminmax_out_rejects_mismatch(bad):
    """A dtype or device mismatch on the outputs raises, as in ATen."""
    inp = torch.randn(32, dtype=torch.float32, device=flag_gems.device)
    if bad == "dtype":
        out0 = torch.empty((), dtype=torch.float64, device=flag_gems.device)
        out1 = torch.empty((), dtype=torch.float32, device=flag_gems.device)
        match = "dtype"
    else:
        if utils.TO_CPU or torch.device(flag_gems.device).type == "cpu":
            pytest.skip("device mismatch needs a non-CPU device under test")
        out0 = torch.empty((), dtype=torch.float32, device="cpu")
        out1 = torch.empty((), dtype=torch.float32, device="cpu")
        match = "device"
    with pytest.raises(RuntimeError, match=match):
        flag_gems._aminmax_out(inp, out0=out0, out1=out1)


@pytest.mark.underscore_aminmax
def test_underscore_aminmax_empty_matches_aten():
    """An empty input is rejected, matching ATen's "no identity" error."""
    inp = torch.empty(0, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        _checked_aminmax(inp)


@pytest.mark.aminmax
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("column", [0, 1])
def test_aminmax_coordinate_view(dtype, column):
    coords_cpu = torch.tensor([[0, 5], [2, 1], [3, 6]], dtype=dtype)
    coords = coords_cpu.to(flag_gems.device)
    inp = coords[:, column]
    assert inp.stride() == (2,)
    assert inp.storage_offset() == column

    expected = torch.aminmax(coords_cpu[:, column])
    actual = flag_gems.aminmax(inp)

    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)


def _aminmax_strided_view(base, view):
    return {
        "column": lambda: base[:, 1],
        "slice": lambda: base[:, 1::3],
        "transpose": lambda: base.t(),
        "narrow": lambda: base[2:6, 3:9],
        "expand": lambda: base[:1, :1].expand(6, 9),
        "broadcast": lambda: base[:1].expand(8, 12),
    }[view]()


@pytest.mark.aminmax
@pytest.mark.parametrize(
    "view", ["column", "slice", "transpose", "narrow", "expand", "broadcast"]
)
@pytest.mark.parametrize(
    "dtype",
    [
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int32,
        torch.int64,
    ],
)
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("with_out", [False, True])
def test_aminmax_no_dim_strided(view, dtype, keepdim, with_out):
    values = torch.arange(-50, 46)
    if dtype == torch.bool:
        values = values.remainder(3) == 0
    base_cpu = values.to(dtype).reshape(8, 12)
    base = base_cpu.to(flag_gems.device)
    inp = _aminmax_strided_view(base, view)
    ref_inp = _aminmax_strided_view(base_cpu, view)
    assert not inp.is_contiguous()
    expected = torch.aminmax(ref_inp, keepdim=keepdim)
    out = None
    if with_out:
        out = tuple(
            torch.empty(ref.shape, dtype=dtype, device=flag_gems.device)
            for ref in expected
        )

    actual = flag_gems.aminmax(inp, keepdim=keepdim, out=out)

    for i, (result, reference) in enumerate(zip(actual, expected)):
        assert result.dtype == dtype
        assert result.device == inp.device
        assert result.shape == reference.shape
        utils.gems_assert_equal(result, reference)
        if with_out:
            assert result.data_ptr() == out[i].data_ptr()
    utils.gems_assert_equal(base, base_cpu)


@pytest.mark.aminmax
@pytest.mark.parametrize("hole", [-(2**42), 2**42])
@pytest.mark.parametrize("stride", [1, 2])
def test_aminmax_global_int64_index_holes(hole, stride):
    base_cpu = torch.full((3 * stride + 1,), hole, dtype=torch.int64)
    ref_inp = base_cpu[1 : 1 + 3 * stride : stride]
    ref_inp.copy_(torch.tensor([2**40 + 3, -(2**40) - 9, 2**40 + 1]))
    base = base_cpu.to(flag_gems.device)
    inp = base[1 : 1 + 3 * stride : stride]
    assert inp.stride() == (stride,) and inp.storage_offset() == 1

    actual = flag_gems.aminmax(inp)
    expected = torch.aminmax(ref_inp)
    for result, reference in zip(actual, expected):
        utils.gems_assert_equal(result, reference)
    utils.gems_assert_equal(base, base_cpu)


@pytest.mark.aminmax
@pytest.mark.parametrize("n", [1, 31, 32, 33, 1023, 1024, 1025, 65537])
@pytest.mark.parametrize("keepdim", [False, True])
def test_aminmax_global_stride_boundaries(n, keepdim):
    base_cpu = torch.full((2 * n + 3,), 99, dtype=torch.int64)
    ref_inp = base_cpu[1 : 2 * n + 1 : 2]
    ref_inp.fill_(1)
    ref_inp[-1] = -7
    base = base_cpu.to(flag_gems.device)
    inp = base[1 : 2 * n + 1 : 2]

    expected = torch.aminmax(ref_inp, keepdim=keepdim)
    actual = flag_gems.aminmax(inp, keepdim=keepdim)
    for result, reference in zip(actual, expected):
        assert result.shape == reference.shape
        utils.gems_assert_equal(result, reference)
    utils.gems_assert_equal(base, base_cpu)


@pytest.mark.aminmax
@pytest.mark.parametrize("keepdim", [False, True])
def test_aminmax_global_nan_holes_out(keepdim):
    base_cpu = torch.tensor([float("nan"), -3, float("nan"), 5, float("nan"), 1])
    base = base_cpu.to(flag_gems.device)
    inp = base[1::2]
    expected = torch.aminmax(base_cpu[1::2], keepdim=keepdim)
    out = tuple(torch.empty_like(ref, device=inp.device) for ref in expected)

    actual = flag_gems.aminmax(inp, keepdim=keepdim, out=out)
    for result, reference, target in zip(actual, expected, out):
        assert result.shape == target.shape == reference.shape
        assert result.data_ptr() == target.data_ptr()
        utils.gems_assert_equal(result, reference)
    utils.gems_assert_equal(base, base_cpu, equal_nan=True)


@pytest.mark.aminmax
@pytest.mark.parametrize("keepdim", [False, True])
def test_aminmax_global_scalar(keepdim):
    inp_cpu = torch.tensor(-7, dtype=torch.int64)
    actual = flag_gems.aminmax(inp_cpu.to(flag_gems.device), keepdim=keepdim)
    expected = torch.aminmax(inp_cpu, keepdim=keepdim)
    for result, reference in zip(actual, expected):
        assert result.shape == reference.shape
        utils.gems_assert_equal(result, reference)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("dim", [None, 0, -1])
def test_aminmax_ascend_strided_nan(dim, caplog):
    base_cpu = torch.arange(9 * 259, dtype=torch.float32).reshape(9, 259)
    base_cpu[1, 2] = float("nan")
    base_cpu[2, 6] = float("inf")
    base_cpu[4, 4] = float("-inf")
    ref = torch.aminmax(base_cpu[1:, ::2], dim=dim, keepdim=True)
    base = base_cpu.to(flag_gems.device)
    inp = base[1:, ::2]

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.aminmax)):
        actual = flag_gems.aminmax(inp, dim=dim, keepdim=True)

    assert f"{utils.gems_log_prefix(flag_gems.aminmax)} AMINMAX" in caplog.text
    for result, expected in zip(actual, ref):
        utils.gems_assert_equal(result, expected, equal_nan=True)
    utils.gems_assert_equal(base, base_cpu, equal_nan=True)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
def test_aminmax_ascend_empty_axis():
    inp = torch.empty((0, 33), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(IndexError, match="non-zero size"):
        flag_gems.aminmax(inp, dim=0)
    for result in flag_gems.aminmax(inp, dim=1, keepdim=True):
        assert result.shape == (0, 1)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("dtype", [torch.float64, torch.int64])
def test_aminmax_ascend_wide_dtype(dtype):
    if dtype == torch.float64:
        step = 2.0**-50
        values = [
            [-1.0, -1.0 - step],
            [1.0, 1.0 + step],
            [float("-inf"), float("inf")],
            [float("nan"), 0.0],
        ]
    else:
        values = [[-(2**63), -(2**63) + 1], [2**63 - 2, 2**63 - 1]]
    cpu = torch.tensor(values, dtype=dtype)
    ref = torch.aminmax(cpu, dim=-1)
    actual = flag_gems.aminmax(cpu.to(flag_gems.device), dim=-1)
    for result, expected in zip(actual, ref):
        utils.gems_assert_equal(result, expected, equal_nan=True)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "enflame"),
    reason="Ascend reduction coverage",
)
def test_aminmax_ascend_strided_out():
    cpu = torch.arange(17 * 23 * 7, dtype=torch.float64).reshape(17, 23, 7)
    inp = cpu.to(flag_gems.device)
    out = tuple(
        torch.empty((7, 17), dtype=inp.dtype, device=inp.device).t() for _ in range(2)
    )
    ref = torch.aminmax(cpu, dim=1)
    actual = flag_gems.aminmax(inp, dim=1, out=out)
    for output, result, expected in zip(out, actual, ref):
        assert result is output
        utils.gems_assert_equal(result, expected)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("step", [2, 3, 4, 5, 7, 8, 9])
def test_aminmax_ascend_sampled_rows(step):
    base = torch.randn((41, 1031 * step + 2), device=flag_gems.device)
    inp = base[:, 1:-1:step]
    inp[0, -1] = float("nan")
    inp[1, 512] = float("inf")
    inp[2, 513] = -float("inf")
    saved = base.clone()
    ref = torch.aminmax(utils.to_reference(inp), dim=-1)
    result = flag_gems.aminmax(inp, dim=-1)
    for actual, expected in zip(result, ref):
        assert actual.device == inp.device and actual.dtype == inp.dtype
        assert actual.shape == expected.shape
        utils.gems_assert_equal(actual, expected, equal_nan=True)
    assert not torch._C._is_alias_of(*result)
    assert all(not torch._C._is_alias_of(inp, value) for value in result)
    utils.gems_assert_equal(base, utils.to_reference(saved), equal_nan=True)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
def test_aminmax_ascend_out_alias():
    inp = torch.randn((57, 109), device=flag_gems.device)
    saved = inp.clone()
    ref = torch.aminmax(utils.to_reference(saved), dim=1)
    out = inp[:, 0], inp[:, -1]
    result = flag_gems.aminmax(inp, dim=1, out=out)
    for actual, expected, target in zip(result, ref, out):
        assert actual is target
        utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(inp[:, 1:-1], utils.to_reference(saved[:, 1:-1]))


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
def test_aminmax_ascend_out_contract():
    inp = torch.randn((17, 513), device=flag_gems.device)
    out = tuple(inp.new_empty(0) for _ in range(2))
    ref = torch.aminmax(utils.to_reference(inp))
    result = flag_gems.aminmax(inp, out=out)
    for actual, expected, target in zip(result, ref, out):
        assert actual is target and actual.ndim == 0
        utils.gems_assert_equal(actual, expected)
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems.aminmax(inp, out=(out[0].half(), out[1]))
    with pytest.raises(RuntimeError, match="overlap"):
        flag_gems.aminmax(inp, dim=1, out=(inp.new_empty(1).expand(17), out[1]))
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        flag_gems.aminmax(inp.requires_grad_(), out=out)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("step", [1, 3])
def test_aminmax_ascend_negative_output(step):
    cpu = torch.arange(119, dtype=torch.float32).reshape(17, 7) - 10
    expected = torch.aminmax(cpu, dim=-1)
    inp = cpu.to(flag_gems.device)
    storage = inp.new_full((17 * step + 2,), 1234)
    lower = storage[1:-1:step]._neg_view()
    upper = inp.new_empty(17)
    result = flag_gems.aminmax(inp, dim=-1, out=(lower, upper))
    assert result[0] is lower and result[1] is upper
    assert lower.is_neg() and storage._version == upper._version == 1
    golden = torch.full(storage.shape, 1234.0)
    golden[1:-1:step] = -expected[0]
    utils.gems_assert_equal(storage, golden)
    utils.gems_assert_equal(result[1], expected[1])


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
def test_aminmax_ascend_validate_both_outputs_before_write():
    inp = torch.randn((17, 7), device=flag_gems.device)
    a = inp.new_full((17,), 123)
    b = inp.new_full((17,), 456)
    for targets in [
        (a, b[:1].expand(17)),
        (a, b._neg_view()),
        (a._neg_view(), b._neg_view()),
    ]:
        with pytest.raises(RuntimeError):
            flag_gems.aminmax(inp, dim=1, out=targets)
        assert a._version == b._version == 0
        utils.gems_assert_equal(a, torch.full((17,), 123.0))
        utils.gems_assert_equal(b, torch.full((17,), 456.0))


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
def test_aminmax_ascend_inference_output_guard():
    inp = torch.arange(6, dtype=torch.float32, device=flag_gems.device)
    first = inp.new_full((), 12)
    with torch.inference_mode():
        second = inp.new_full((), 15)
    with pytest.raises(RuntimeError, match="inference"):
        flag_gems.aminmax(inp, out=(first, second))
    assert first._version == 0
    utils.gems_assert_equal(first, torch.tensor(12.0))
    utils.gems_assert_equal(second, torch.tensor(15.0))
    with torch.inference_mode():
        flag_gems.aminmax(inp, out=(first, second))
    utils.gems_assert_equal(first, torch.tensor(0.0))
    utils.gems_assert_equal(second, torch.tensor(5.0))


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("offset", [0, 1, 5])
def test_aminmax_ascend_shared_output_version(offset):
    cpu = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    inp = cpu.to(flag_gems.device)
    # CPU may interleave stores into overlapping views. Ascend writes
    # the entire minimum first, then the entire maximum.
    expected = cpu.new_full((14,), -17)
    lower, upper = torch.aminmax(cpu, dim=1)
    expected[1:6] = lower
    expected[1 + offset : 6 + offset] = upper
    ref = inp.new_full((14,), -17)
    native = ref[1:6], ref[1 + offset : 6 + offset]
    torch.aminmax(inp, dim=1, out=native)
    utils.gems_assert_equal(ref, expected)
    buf = inp.new_full((14,), -17)
    targets = buf[1:6], buf[1 + offset : 6 + offset]
    result = flag_gems.aminmax(inp, dim=1, out=targets)
    assert result[0] is targets[0] and result[1] is targets[1]
    assert buf._version == ref._version == 2
    utils.gems_assert_equal(buf, utils.to_reference(ref))


@pytest.mark.aminmax_out
@pytest.mark.aminmax_out
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "enflame"),
    reason="Ascend reduction coverage",
)
@pytest.mark.parametrize("resize", [True, False])
def test_aminmax_ascend_private_output_version(resize):
    cpu = torch.tensor([-9.0, 1.0, 3.0])
    inp = cpu.to(flag_gems.device)
    expected = torch._aminmax(cpu)
    out = tuple(inp.new_empty((0,) if resize else ()) for _ in range(2))
    result = flag_gems._aminmax_out(inp, out0=out[0], out1=out[1])
    for target, actual, ref in zip(out, result, expected):
        assert actual is target and target._version == 1
        utils.gems_assert_equal(actual, ref)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "enflame"),
    reason="Ascend reduction coverage",
)
@pytest.mark.parametrize("dim", [None, -1, 0, (0, 2)])
def test_aminmax_ascend_grid_stride(dim):
    inp = torch.randn((257, 257, 33), device=flag_gems.device)
    ref = utils.to_reference(inp)
    expected = (
        _aminmax_reference(ref, dim)
        if isinstance(dim, tuple)
        else torch.aminmax(ref, dim=dim)
    )
    actual = flag_gems.aminmax(inp, dim=dim)
    for result, value in zip(actual, expected):
        utils.gems_assert_equal(result, value)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("rows", [15, 17, 31, 33, 63, 65])
def test_aminmax_ascend_column_tail(rows):
    inp = torch.randn((2, rows, 768), device=flag_gems.device)
    inp[0, 0, 0] = -float("inf")
    inp[0, -1, -1] = float("inf")
    inp[1, -2, 1] = float("nan")
    expected = torch.aminmax(utils.to_reference(inp), dim=1)
    actual = flag_gems.aminmax(inp, dim=1)
    for result, reference in zip(actual, expected):
        utils.gems_assert_equal(result, reference, equal_nan=True)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("n", [4097, 8193, 32771])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_aminmax_ascend_overlapping_tail(n, dtype):
    inp = torch.randn(n, device=flag_gems.device, dtype=dtype)
    inp[-1] = float("nan")
    expected = torch.aminmax(utils.to_reference(inp))
    for actual, reference in zip(flag_gems.aminmax(inp), expected):
        utils.gems_assert_equal(actual, reference, equal_nan=True)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("width", [4097, 8192, 8193])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_aminmax_ascend_odd_row_pairs(width, dtype):
    inp = torch.randn((129, width), device=flag_gems.device, dtype=dtype)
    inp[-1, -1] = float("nan")
    inp[-2, 0] = -float("inf")
    inp[-2, -1] = float("inf")
    expected = torch.aminmax(utils.to_reference(inp), dim=-1)
    actual = flag_gems.aminmax(inp, dim=-1)
    for result, ref in zip(actual, expected):
        utils.gems_assert_equal(result, ref, equal_nan=True)


@pytest.mark.aminmax
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize(
    "dim, keepdim", [(None, False), (0, False), (1, False), (-1, True), (-1, False)]
)
@pytest.mark.parametrize("resize", [False, True])
def test_aminmax_ascend_same_out(dim, keepdim, resize):
    cpu = torch.arange(24, dtype=torch.float32).reshape(2, 1, 12)
    inp = cpu.to(flag_gems.device)
    expected = torch.aminmax(cpu, dim=dim, keepdim=keepdim).max
    shape = (0,) if resize else expected.shape
    # CPU can squeeze the same TensorImpl twice. Native Ascend writes
    # the maximum last and retains the reduction's output shape.
    ref = inp.new_empty(shape)
    out = inp.new_empty(shape)
    torch.aminmax(inp, dim=dim, keepdim=keepdim, out=(ref, ref))
    actual = flag_gems.aminmax(inp, dim=dim, keepdim=keepdim, out=(out, out))
    assert actual[0] is out and actual[1] is out
    assert out.shape == ref.shape == expected.shape
    assert out._version == ref._version == 2
    utils.gems_assert_equal(out, utils.to_reference(ref))
    utils.gems_assert_equal(out, expected)


@pytest.mark.underscore_aminmax
@pytest.mark.aminmax_out
@pytest.mark.aminmax_out
@pytest.mark.skipif(
    flag_gems.vendor_name not in ("ascend", "enflame"),
    reason="Ascend reduction coverage",
)
@pytest.mark.parametrize("position", [0, 50000, -1])
def test_aminmax_ascend_legacy_double_nan(position):
    cpu = torch.randn(100000, dtype=torch.float64)
    cpu[position] = float("nan")
    inp = cpu.to(flag_gems.device)
    expected = torch._aminmax(cpu)
    values = _checked_aminmax(inp)
    out = tuple(inp.new_empty(0) for _ in range(2))
    actual = flag_gems._aminmax_out(inp, out0=out[0], out1=out[1])
    for result, target, direct, ref in zip(actual, out, values, expected):
        assert result is target
        utils.gems_assert_equal(result, ref, equal_nan=True)
        utils.gems_assert_equal(direct, ref, equal_nan=True)


# PyTorch does not register an aminmax derivative, so the mathematical
# reference composes its tie-aware amin and amax derivatives.
AMINMAX_BACKWARD_CASES = [
    ((), None, False),
    ((31, 47), 1, False),
    ((17, 33, 5), 0, False),
    ((8, 9, 10), -2, True),
]


def _aminmax_reference(inp, dim=None, keepdim=False):
    return (
        torch.amin(inp, dim=dim, keepdim=keepdim),
        torch.amax(inp, dim=dim, keepdim=keepdim),
    )


@pytest.mark.aminmax_backward
@pytest.mark.parametrize("shape, dim, keepdim", AMINMAX_BACKWARD_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_aminmax_backward(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    min_output, max_output = flag_gems.aminmax(inp, dim=dim, keepdim=keepdim)
    grad_min = torch.randn_like(min_output)
    grad_max = torch.randn_like(max_output)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    ref_min, ref_max = _aminmax_reference(ref_inp, dim=dim, keepdim=keepdim)
    expected = torch.autograd.grad(
        (ref_min, ref_max),
        ref_inp,
        (utils.to_reference(grad_min, False), utils.to_reference(grad_max, False)),
    )[0]
    result = flag_gems.aminmax_backward(
        grad_min,
        grad_max,
        inp,
        min_output,
        max_output,
        dim=dim,
        keepdim=keepdim,
    )
    utils.gems_assert_close(result, expected, dtype)


@pytest.mark.aminmax_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_aminmax_backward_ties(dtype):
    inp = torch.tensor(
        [[-2.0, -2.0, 3.0, 3.0], [1.0, 1.0, 1.0, 1.0]],
        dtype=dtype,
        device=flag_gems.device,
    )
    min_output, max_output = flag_gems.aminmax(inp, dim=1)
    grad_min = torch.tensor([2.0, -4.0], dtype=dtype, device=flag_gems.device)
    grad_max = torch.tensor([6.0, 8.0], dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    ref_min, ref_max = _aminmax_reference(ref_inp, dim=1)
    expected = torch.autograd.grad(
        (ref_min, ref_max),
        ref_inp,
        (utils.to_reference(grad_min, False), utils.to_reference(grad_max, False)),
    )[0]
    result = flag_gems.aminmax_backward(
        grad_min, grad_max, inp, min_output, max_output, dim=1
    )
    utils.gems_assert_close(result, expected, dtype)


@pytest.mark.aminmax_backward
@pytest.mark.parametrize("dim", (None, 1))
def test_aminmax_backward_zero_ties_in_tail(dim):
    # Five zeros per row require a masked tile tail. Padding shares the
    # extremum value and must contribute to neither tie count.
    inp = torch.zeros((2, 5), device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_min, ref_max = _aminmax_reference(ref_inp, dim=dim)
    min_output, max_output = flag_gems.aminmax(inp, dim=dim)
    grad_min = torch.full_like(min_output, 10)
    grad_max = torch.full_like(max_output, 20)
    expected = torch.autograd.grad(
        (ref_min, ref_max),
        ref_inp,
        (utils.to_reference(grad_min), utils.to_reference(grad_max)),
    )[0]
    actual = torch.autograd.grad((min_output, max_output), inp, (grad_min, grad_max))[0]

    utils.gems_assert_equal(actual, expected)


@pytest.mark.aminmax_backward
@pytest.mark.parametrize("use_min", [False, True])
def test_aminmax_backward_selective_gradient(use_min):
    dtype = utils.FLOAT_DTYPES[0]
    inp = torch.randn((31, 47), dtype=dtype, device=flag_gems.device)
    min_output, max_output = flag_gems.aminmax(inp, dim=1)
    selected_grad = torch.randn_like(min_output)
    zero_grad = torch.zeros_like(selected_grad)
    grad_min, grad_max = (
        (selected_grad, zero_grad) if use_min else (zero_grad, selected_grad)
    )
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    ref_output = torch.amin(ref_inp, dim=1) if use_min else torch.amax(ref_inp, dim=1)
    expected = torch.autograd.grad(
        ref_output, ref_inp, utils.to_reference(selected_grad, False)
    )[0]
    result = flag_gems.aminmax_backward(
        grad_min, grad_max, inp, min_output, max_output, dim=1
    )
    utils.gems_assert_close(result, expected, dtype)


@pytest.mark.aminmax_backward
def test_aminmax_backward_registered_dispatch():
    dtype = utils.FLOAT_DTYPES[0]
    inp = torch.randn(
        (31, 47), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    grad_min = torch.randn((31,), dtype=dtype, device=flag_gems.device)
    grad_max = torch.randn((31,), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    ref_min, ref_max = _aminmax_reference(ref_inp, dim=1)
    expected = torch.autograd.grad(
        (ref_min, ref_max),
        ref_inp,
        (utils.to_reference(grad_min, False), utils.to_reference(grad_max, False)),
    )[0]

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["aminmax"])
        min_output, max_output = torch.aminmax(inp, dim=1)
        assert "AminmaxFunction" in type(min_output.grad_fn).__name__
        result = torch.autograd.grad(
            (min_output, max_output), inp, (grad_min, grad_max)
        )[0]
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(result, expected, dtype)


@pytest.mark.aminmax_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("entry", ["direct", "registered", "explicit"])
@pytest.mark.parametrize("negative", ["input", "grad_min", "grad_max", "both"])
def test_aminmax_backward_negative_views(step, entry, negative):
    cpu = torch.tensor(
        [[-3.0, 2.0, 2.0], [4.0, -7.0, -7.0], [5.0, 5.0, 5.0]],
        requires_grad=True,
    )
    lower, upper = _aminmax_reference(cpu, dim=1)
    gl, gh = torch.tensor([2.0, 8.0, 6.0]), torch.tensor([-4.0, 5.0, 9.0])
    expected = torch.autograd.grad((lower, upper), cpu, (gl, gh))[0]

    def device_view(value, negate):
        # Keep logical values fixed while varying storage and metadata.
        raw = -value if negate else value
        base = raw.detach().unsqueeze(-1).expand(*raw.shape, step).contiguous()
        view = base.to(flag_gems.device)[..., 0]
        return view._neg_view() if negate else view

    inp = device_view(cpu, negative == "input").requires_grad_()
    grad_min = device_view(gl, negative in ("grad_min", "both"))
    grad_max = device_view(gh, negative in ("grad_max", "both"))
    if entry == "explicit":
        result = flag_gems.aminmax_backward(
            grad_min,
            grad_max,
            inp,
            device_view(lower, negative == "grad_max"),
            device_view(upper, negative == "grad_min"),
            dim=1,
        )
    else:
        if entry == "registered":
            lib = torch.library.Library("aten", "IMPL")
            previous = getattr(flag_gems, "current_work_registrar", None)
            try:
                flag_gems.only_enable(lib=lib, include=["aminmax"])
                pair = torch.aminmax(inp, dim=1)
            finally:
                lib._destroy()
                flag_gems.current_work_registrar = previous
        else:
            pair = flag_gems.aminmax(inp, dim=1)
        assert "AminmaxFunction" in type(pair[0].grad_fn).__name__
        result = torch.autograd.grad(pair, inp, (grad_min, grad_max))[0]
    utils.gems_assert_equal(result, expected)


@pytest.mark.aminmax_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend reduction coverage"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("step", [1, 3])
def test_aminmax_backward_rounded_ties(dtype, step):
    # Opposing gradients expose rounding after addition instead of after
    # each division. The NaN row has no matches for either extremum.
    base = torch.ones((4, 3 * step), dtype=dtype)
    base[1, 0] = float("nan")
    base[2, 0] = -1
    cpu = base[:, ::step].requires_grad_()
    inp = base.to(flag_gems.device)[:, ::step].requires_grad_()
    gl = torch.tensor([1.0, 4.0, -5.0, -1.0], dtype=dtype)
    gh = torch.tensor([-0.98046875, -2.0, 9.0, 0.98046875], dtype=dtype)
    expected = torch.autograd.grad(_aminmax_reference(cpu, dim=1), cpu, (gl, gh))[0]
    actual = torch.autograd.grad(
        flag_gems.aminmax(inp, dim=1),
        inp,
        (gl.to(inp.device), gh.to(inp.device)),
    )[0]
    utils.gems_assert_equal(actual, expected, equal_nan=True)


@pytest.mark.aminmax_backward
def test_aminmax_backward_noncontiguous_and_nan():
    dtype = utils.FLOAT_DTYPES[0]
    inp = torch.randn((13, 17, 19), dtype=dtype, device=flag_gems.device).transpose(
        0, 2
    )
    inp[0, 0, 0] = float("nan")
    min_output, max_output = flag_gems.aminmax(inp, dim=2)
    grad_min = torch.randn_like(min_output)
    grad_max = torch.randn_like(max_output)
    ref_inp = utils.to_reference(inp.detach(), False).requires_grad_()
    ref_min, ref_max = _aminmax_reference(ref_inp, dim=2)
    expected = torch.autograd.grad(
        (ref_min, ref_max),
        ref_inp,
        (utils.to_reference(grad_min, False), utils.to_reference(grad_max, False)),
    )[0]
    result = flag_gems.aminmax_backward(
        grad_min, grad_max, inp, min_output, max_output, dim=2
    )
    utils.gems_assert_close(result, expected, dtype, equal_nan=True)


def _msprof_env(lib_dir):
    # CANN's analysis module needs the unversioned SQLite name, which
    # runtime-only Linux images may omit. Scope the alias to this export.
    search = os.environ.get("LD_LIBRARY_PATH", "")
    dirs = [Path(p) for p in search.split(os.pathsep) if p]
    multiarch = sysconfig.get_config_var("MULTIARCH")
    if multiarch:
        dirs.extend([Path("/usr/lib") / multiarch, Path("/lib") / multiarch])
    dirs.extend(map(Path, ("/usr/lib64", "/lib64", "/usr/lib", "/lib")))
    if any((d / "libsqlite3.so").is_file() for d in dirs):
        return None
    for directory in dirs:
        runtime = directory / "libsqlite3.so.0"
        if runtime.is_file():
            (lib_dir / "libsqlite3.so").symlink_to(runtime.resolve())
            path = str(lib_dir) + (os.pathsep + search if search else "")
            return dict(os.environ, LD_LIBRARY_PATH=path)
    return None


def _ascend_kernel_launches(trace_dir):
    # Export the active step directly. The torch_npu timeline parser can fail
    # before it creates kernel_details.csv, even on a successful launch.
    captures = list(trace_dir.glob("*/PROF_*"))
    assert len(captures) == 1, captures
    capture = captures[0]
    with TemporaryDirectory(dir=trace_dir) as lib_dir:
        subprocess.run(
            ["msprof", "--export=on", "--type=text", f"--output={capture}"],
            env=_msprof_env(Path(lib_dir)),
            check=True,
            timeout=120,
        )
    events = Counter()
    for trace in capture.glob("mindstudio_profiler_output/op_summary_*.csv"):
        with trace.open(encoding="utf-8-sig", newline="") as stream:
            events.update(row["Op Name"] for row in csv.DictReader(stream))
    assert events, f"No Ascend kernel events in CANN op_summary: {capture}"
    return list(events.items())


@pytest.mark.aminmax_backward
def test_aminmax_backward_single_kernel(tmp_path):
    if flag_gems.vendor_name == "enflame":
        pytest.skip("torch.profiler reports no device_time_total for GCU kernel events")

    inp = torch.randn((64, 512), dtype=torch.float16, device=flag_gems.device)
    min_output, max_output = flag_gems.aminmax(inp, dim=1)
    grad_min = torch.randn_like(min_output)
    grad_max = torch.randn_like(max_output)

    def launch():
        flag_gems.aminmax_backward(
            grad_min, grad_max, inp, min_output, max_output, dim=1
        )
        flag_gems.runtime.torch_device_fn.synchronize()

    if flag_gems.vendor_name == "ascend":
        from torch_npu import profiler

        config = profiler._ExperimentalConfig(
            profiler_level=profiler.ProfilerLevel.Level1,
            data_simplification=False,
        )
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
            schedule=profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
            experimental_config=config,
            on_trace_ready=profiler.tensorboard_trace_handler(
                str(tmp_path), worker_name="aminmax", analyse_flag=False
            ),
        ) as prof:
            for _ in range(2):
                launch()
                prof.step()
        launches = _ascend_kernel_launches(tmp_path)
    else:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            launch()
        launches = [
            (event.key, event.count)
            for event in prof.key_averages()
            if event.device_time_total > 0
        ]

    backward = [(name, count) for name, count in launches if "aminmax" in name]
    assert len(backward) == 1 and backward[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches
