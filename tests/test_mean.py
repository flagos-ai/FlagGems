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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIMS_LIST = [1]
    KEEPDIM_DIMS = [(True, 1)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    KEEPDIM_DIMS = list(zip([True, False] * 2, DIMS_LIST))


@pytest.mark.mean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp)
    res_out = flag_gems.mean(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mean
@pytest.mark.parametrize("shape", [(0,), (2, 0, 3)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_mean_empty(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp)
    with flag_gems.use_gems():
        res_out = torch.mean(inp)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.mean
def test_mean_empty_explicit_dtype():
    inp = torch.empty((0,), dtype=torch.float16, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp, dtype=torch.float32)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dtype=torch.float32)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out.cpu(), ref_out, torch.float32, equal_nan=True)


@pytest.mark.mean
@pytest.mark.parametrize("dtype", [torch.int32, torch.bool])
def test_mean_empty_rejects_non_floating_input(dtype):
    inp = torch.empty((0,), dtype=dtype, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        with flag_gems.use_gems():
            torch.mean(inp)


@pytest.mark.mean
def test_mean_empty_rejects_non_floating_dtype():
    inp = torch.empty((0,), dtype=torch.float32, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        with flag_gems.use_gems():
            torch.mean(inp, dtype=torch.int32)


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("keepdim, dim", KEEPDIM_DIMS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim, keepdim)
    res_out = flag_gems.mean_dim(inp, dim, keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


MEAN_EMPTY_DIM_CASES = [
    ((2, 0), 1),
    ((0, 3), 0),
    ((0, 3), 1),
    ((2, 0), -1),
    ((2, 0, 3), [0, 1]),
    ((2, 0, 3), [1, 2]),
    ((0, 2, 3), [1, 2]),
]


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape, dim", MEAN_EMPTY_DIM_CASES)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_empty(shape, dim, keepdim, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp, dim, keepdim)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dim, keepdim)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_empty_explicit_dtype():
    inp = torch.empty((2, 0), dtype=torch.float16, device=flag_gems.device)
    ref_inp = inp.cpu()

    ref_out = torch.mean(ref_inp, dim=1, dtype=torch.float32)
    with flag_gems.use_gems():
        res_out = torch.mean(inp, dim=1, dtype=torch.float32)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out.cpu(), ref_out, torch.float32, equal_nan=True)


# Shapes where K (product of dims after the reduction axis) exceeds the CUDA
# grid-Y limit of 65535, which used to trigger "Triton Error [CUDA]: invalid
# argument" before the mean_heur_tile_k grid-overflow fix.
MEAN_LARGE_K_SHAPES = [
    (1, 8, 256, 256),  # dim=1 → M=1, N=8, K=65536 (just over limit)
    (1, 4, 512, 512),  # dim=1 → M=1, N=4, K=262144 (well over limit)
]


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape", MEAN_LARGE_K_SHAPES)
@pytest.mark.parametrize("dim", [1])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_large_k(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim, keepdim)
    res_out = flag_gems.mean_dim(inp, dim, keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


MEAN_LARGE_INNERDIM_SHAPES = [
    (1024, 1024, 1024),  # dim=1 → M=1, N=8, K=65536 (just over limit)
    (1024, 2048, 1024),  # dim=1 → M=1, N=4, K=262144 (well over limit)
]


@pytest.mark.mean_dim
@pytest.mark.parametrize("shape", MEAN_LARGE_INNERDIM_SHAPES)
@pytest.mark.parametrize("dim", [1])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_mean_dim_large_innerdim(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim, keepdim)
    res_out = flag_gems.mean_dim(inp, dim, keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Exercises the Ascend-specific mean_dim implementation",
)
@pytest.mark.parametrize("keepdim", [False, True])
def test_mean_dim_none_keepdim(keepdim):
    """dim=None must honour keepdim: scalar when False, [1] * ndim when True."""
    inp = torch.randn((2, 3, 4), device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.mean(ref_inp, dim=None, keepdim=keepdim)
    res_out = flag_gems.mean_dim(inp, None, keepdim)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, inp.dtype)


@pytest.mark.mean_dim
@pytest.mark.parametrize("dim", [0, 1, [0, 1], None])
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, pytest.param(torch.float64, marks=utils._SKIP_FP64)],
)
def test_reduction_mean_explicit_dtype(dim, dtype):
    x = torch.full((2, 2), 2**30, dtype=torch.int32, device=flag_gems.device)
    expected = torch.mean(x.cpu(), dim=dim, keepdim=True, dtype=dtype)
    actual = flag_gems.mean_dim(x, dim=dim, keepdim=True, dtype=dtype)
    assert actual.dtype == dtype
    assert actual.device == x.device
    _exact_actual = actual.cpu()
    _exact_expected = expected
    assert _exact_actual.dtype == expected.dtype == _exact_expected.dtype
    assert _exact_actual.device == _exact_expected.device
    utils.gems_assert_equal(_exact_actual, _exact_expected)


def _assert_ascend_fp64_mean(actual, expected, device):
    assert actual.dtype == expected.dtype == torch.float64
    assert actual.device == device
    actual_words = actual.reshape(-1).view(torch.int32)
    expected_words = expected.reshape(-1).view(torch.int32)
    assert actual_words.device == device
    assert actual_words.data_ptr() == actual.data_ptr()
    assert actual_words.shape == (2 * actual.numel(),)
    _exact_actual = actual.cpu()
    _exact_expected = expected
    assert _exact_actual.dtype == torch.float64 == _exact_expected.dtype
    assert _exact_actual.device == _exact_expected.device
    utils.gems_assert_equal(_exact_actual, _exact_expected)
    _exact_actual = actual_words.cpu()
    _exact_expected = expected_words
    assert _exact_actual.dtype == torch.int32 == _exact_expected.dtype
    assert _exact_actual.device == _exact_expected.device
    utils.gems_assert_equal(_exact_actual, _exact_expected)


@pytest.mark.mean
@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
@pytest.mark.parametrize("dim", [0, -1, [0, 1], None, []])
@pytest.mark.parametrize("keepdim", [False, True])
def test_reduction_mean_fp64_cancellation(dim, keepdim):
    pair = [2**30, -(2**30) + 1]
    cpu = torch.tensor([pair, pair[::-1]], dtype=torch.int32)
    x = cpu.to(flag_gems.device)
    dtype = torch.float64
    expected = torch.ops.aten.mean.dim(cpu, dim, keepdim, dtype=dtype)
    assert (expected == 0.5).all()

    actual = flag_gems.mean_dim(x, dim, keepdim, dtype=dtype)
    _assert_ascend_fp64_mean(actual, expected, x.device)

    with utils.scoped_reduction_registration("mean", "mean_dim"):
        assert {"mean", "mean.dim"}.issubset(flag_gems.all_registered_keys())
        actual = torch.ops.aten.mean.dim(x, dim, keepdim, dtype=dtype)
        if dim is None and not keepdim:
            full_result = torch.ops.aten.mean.default(x, dtype=dtype)
    _assert_ascend_fp64_mean(actual, expected, x.device)

    if dim is None and not keepdim:
        actual = flag_gems.mean(x, dtype=dtype)
        _assert_ascend_fp64_mean(actual, expected, x.device)
        _assert_ascend_fp64_mean(full_result, expected, x.device)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
def test_reduction_mean_fp64_across_tiles():
    cpu = torch.zeros((259, 2), dtype=torch.int32)
    cpu[0, 0], cpu[-1, 0] = 2**30, -(2**30) + 1
    cpu[:, 1] = -cpu[:, 0]
    x = cpu.to(flag_gems.device).t()
    assert not x.is_contiguous()
    expected = torch.mean(cpu.t(), dim=-1, dtype=torch.float64)
    with utils.scoped_reduction_registration("mean_dim"):
        assert "mean.dim" in flag_gems.all_registered_keys()
        actual = torch.mean(x, dim=-1, dtype=torch.float64)
    _assert_ascend_fp64_mean(actual, expected, x.device)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
@pytest.mark.parametrize("dim", [0, -1, []])
def test_reduction_mean_fp64_scalar(dim):
    cpu = torch.tensor(2**30 + 1, dtype=torch.int32)
    x = cpu.to(flag_gems.device)
    expected = torch.ops.aten.mean.dim(cpu, dim, True, dtype=torch.float64)
    with utils.scoped_reduction_registration("mean_dim"):
        assert "mean.dim" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.mean.dim(x, dim, True, dtype=torch.float64)
    _assert_ascend_fp64_mean(actual, expected, x.device)


@pytest.mark.mean_dim
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend FP64 integer mean regression"
)
def test_reduction_mean_fp64_partial_row_groups():
    # Two complete chunks plus a tail, across a full group and one more row.
    cpu = torch.zeros((513, 9), dtype=torch.int32)
    signs = torch.tensor([-1, 1] * 4 + [-1], dtype=torch.int32)
    cpu[0] = signs * (2**30)
    cpu[-1] = -cpu[0] + signs * torch.arange(1, 10, dtype=torch.int32)
    expected = torch.mean(cpu.t(), dim=-1, dtype=torch.float64)
    x = cpu.to(flag_gems.device).t()
    with utils.scoped_reduction_registration("mean_dim"):
        assert "mean.dim" in flag_gems.all_registered_keys()
        actual = torch.mean(x, dim=-1, dtype=torch.float64)
    _assert_ascend_fp64_mean(actual, expected, x.device)
