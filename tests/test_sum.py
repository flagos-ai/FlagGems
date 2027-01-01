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
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [0]
    KEEPDIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIM_LIST = [0, 1]
    KEEPDIM = [True, False]


def _assert_explicit_sum_close(result, expected, *, rtol, atol):
    # The Ascend grid/precision regressions pin both tolerances and require
    # matching dtype and device, including the on-device native comparison.
    torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)


@pytest.mark.sum
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sum(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sum(ref_inp)
    res_out = flag_gems.sum(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=inp.numel())


@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize("dim", [None, ()])
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_dim_full_reduction_fp16_partial_overflow(dim, keepdim):
    # Each first-stage partial exceeds FP16's range, but the final sum is zero.
    inp_cpu = torch.full((1024, 1024), 128.0, dtype=torch.float16)
    inp_cpu[512:] = -128.0
    expected = torch.sum(inp_cpu.float(), dim=dim, keepdim=keepdim).to(inp_cpu.dtype)
    inp = inp_cpu.to(flag_gems.device)

    result = flag_gems.sum_dim(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_large_ascend_reduction_tile(use_out):
    if flag_gems.device != "npu":
        pytest.skip("Ascend local-buffer reduction limit")

    # The old sqrt-based heuristic selected 32768, overflowing Ascend's UB.
    # At BLOCK_SIZE=4096 this also exceeds coreDim and needs multiple mid tiles.
    inp = torch.randn(2**28 + 97, dtype=torch.float32, device=flag_gems.device)
    if use_out:
        result = torch.empty((), dtype=inp.dtype, device=inp.device)
        flag_gems.sum_out(inp, out=result)
    else:
        result = flag_gems.sum(inp)
    expected = torch.sum(inp)
    _assert_explicit_sum_close(result, expected, rtol=1e-4, atol=1e-2)


@pytest.mark.sum
def test_sum_ascend_grid_stride(monkeypatch):
    if flag_gems.device != "npu":
        pytest.skip("Ascend launch-grid limit")

    sum_ops = importlib.import_module(flag_gems.sum.__module__)
    monkeypatch.setattr(sum_ops, "_ASCEND_MAX_CORE_DIM", 1)
    monkeypatch.setattr(sum_ops, "_ASCEND_SUM_MAX_BLOCK_SIZE", 128)
    inp = torch.randn(65537, dtype=torch.float32, device=flag_gems.device)
    expected = torch.sum(inp)
    result = flag_gems.sum(inp)
    _assert_explicit_sum_close(result, expected, rtol=1e-4, atol=1e-3)


SCALAR_DTYPES = [
    torch.bool,
    torch.int32,
    torch.float16,
    torch.bfloat16,
    torch.float32,
]
if flag_gems.runtime.device.support_int64:
    SCALAR_DTYPES.append(torch.int64)
if flag_gems.runtime.device.support_fp64:
    SCALAR_DTYPES.append(torch.float64)

_GENERIC_SCALAR_SUM = (
    flag_gems.sum_dim.__module__ == "flag_gems.ops.sum"
    and flag_gems.sum_dim_out.__module__ == "flag_gems.ops.sum"
)


@pytest.mark.sum_dim
@pytest.mark.skipif(
    not _GENERIC_SCALAR_SUM,
    reason="Regression targets the generic scalar sum path",
)
@pytest.mark.parametrize("dim", [0, -1, [0], [-1], (0,), (-1,), None, [], ()])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dtype", SCALAR_DTYPES)
@pytest.mark.parametrize("output_dtype", [None, torch.float32])
def test_sum_dim_scalar(dim, keepdim, dtype, output_dtype, caplog):
    value = 2**40 + 3 if dtype == torch.int64 else 3.5
    inp_cpu = torch.tensor(value, dtype=dtype)
    inp = inp_cpu.to(flag_gems.device)
    expected = torch.sum(inp_cpu, dim=dim, keepdim=keepdim, dtype=output_dtype)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sum_dim)):
        result = flag_gems.sum_dim(inp, dim=dim, keepdim=keepdim, dtype=output_dtype)
    assert f"{utils.gems_log_prefix(flag_gems.sum_dim)} SUM_DIM" in caplog.text
    assert result.shape == expected.shape == ()
    assert result.dtype == expected.dtype and result.device == inp.device
    assert result.layout == expected.layout
    assert result.data_ptr() != inp.data_ptr()
    matches = result.cpu() == expected
    utils.gems_assert_close(matches, torch.ones_like(matches), torch.bool, atol=0)


@pytest.mark.sum_dim_out
@pytest.mark.skipif(
    not _GENERIC_SCALAR_SUM,
    reason="Regression targets the generic scalar sum path",
)
@pytest.mark.parametrize("dim", [0, -1, [0], [-1], None, []])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("dtype", SCALAR_DTYPES)
@pytest.mark.parametrize("explicit_dtype", [False, True])
@pytest.mark.parametrize("out_shape", [(0,), (2, 3)])
def test_sum_dim_out_scalar(dim, keepdim, dtype, explicit_dtype, out_shape, caplog):
    inp_cpu = torch.tensor(3.5, dtype=dtype)
    inp = inp_cpu.to(flag_gems.device)
    out = torch.empty(out_shape, dtype=torch.float32, device=inp.device)
    output_dtype = out.dtype if explicit_dtype else None
    expected = torch.sum(inp_cpu, dim=dim, keepdim=keepdim, dtype=out.dtype)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.sum_dim_out)):
        result = flag_gems.sum_dim_out(
            inp, dim=dim, keepdim=keepdim, dtype=output_dtype, out=out
        )
    assert f"{utils.gems_log_prefix(flag_gems.sum_dim_out)} SUM_DIM_OUT" in caplog.text
    assert result is out
    assert result.shape == expected.shape == ()
    assert result.dtype == expected.dtype and result.device == inp.device
    assert result.layout == expected.layout
    matches = result.cpu() == expected
    utils.gems_assert_close(matches, torch.ones_like(matches), torch.bool, atol=0)


@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(
    not _GENERIC_SCALAR_SUM,
    reason="Regression targets the generic scalar sum path",
)
@pytest.mark.parametrize("dim", [1, -2, [1], [-2], [0, 1], [0, 0], [0, -1]])
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_scalar_invalid_dim(dim, use_out):
    inp_cpu = torch.tensor(3.0)
    inp = inp_cpu.to(flag_gems.device)
    dims = (dim,) if isinstance(dim, int) else dim
    error = IndexError if any(d not in (0, -1) for d in dims) else RuntimeError
    with pytest.raises(error):
        torch.sum(inp_cpu, dim=dim)
    with pytest.raises(error):
        if use_out:
            flag_gems.sum_dim_out(inp, dim=dim, out=torch.empty_like(inp))
        else:
            flag_gems.sum_dim(inp, dim=dim)


@pytest.mark.sum_dim_out
@pytest.mark.skipif(
    not _GENERIC_SCALAR_SUM,
    reason="Regression targets the generic scalar sum path",
)
@pytest.mark.parametrize("dim", [[0], None])
def test_sum_dim_out_scalar_dtype_mismatch(dim):
    inp_cpu = torch.tensor(3.0)
    inp = inp_cpu.to(flag_gems.device)
    with pytest.raises(RuntimeError):
        torch.sum(inp_cpu, dim=dim, dtype=torch.int64, out=torch.empty_like(inp_cpu))
    with pytest.raises(RuntimeError):
        flag_gems.sum_dim_out(
            inp, dim=dim, dtype=torch.int64, out=torch.empty_like(inp)
        )


INCLUDE_0_SHAPES = [(1, 0, 128, 512), (4096, 1, 256, 0), (200, 10, 0, 3)]


@pytest.mark.sum_dim
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES + INCLUDE_0_SHAPES)
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize(
    "dim",
    [
        0,
        1,
    ],
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sum_dim(shape, dim, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sum(ref_inp, dim=dim, keepdim=keepdim)
    # Direct GEMS call: the dispatcher lifts an int dim to IntList, so pass a
    # list here to match sum_dim's own contract.
    dims = [dim] if isinstance(dim, int) else list(dim)
    res_out = flag_gems.sum_dim(inp, dim=dims, keepdim=keepdim)

    dim_list = [d % inp.ndim for d in dims]
    _dim = 1
    for d in dim_list:
        _dim *= shape[d]
    if dim_list == []:
        _dim = inp.numel()
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=_dim)


@pytest.mark.sum_dim_out
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("keepdim", KEEPDIM)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sum_dim_out(shape, dim, keepdim, dtype):
    # Regression test: sum_dim_out must resize external out tensor and skip squeeze.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_result = torch.sum(ref_inp, dim=dim, keepdim=keepdim)

    # Pre-allocate out tensor with wrong shape to test resize logic
    out = torch.empty((1,), dtype=dtype, device=flag_gems.device)
    # Direct GEMS call: pass dim as a list (the dispatcher would lift int -> IntList).
    dims = [dim] if isinstance(dim, int) else list(dim)
    res_result = flag_gems.sum_dim_out(inp, dim=dims, keepdim=keepdim, out=out)

    dim_list = [d % inp.ndim for d in dims]
    _dim = 1
    for d in dim_list:
        _dim *= shape[d]
    if dim_list == []:
        _dim = inp.numel()
    utils.gems_assert_close(res_result, ref_result, dtype, reduce_dim=_dim)
    utils.gems_assert_close(out, ref_result, dtype, reduce_dim=_dim)


@pytest.mark.sum_out
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_sum_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.sum(ref_inp)

    out = torch.empty([], dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.sum_out(inp, out=out)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=inp.numel())
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=inp.numel())


# Ascend coreDim and large-tensor regressions.
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
TOLERANCES = {
    torch.float32: (1e-5, 1e-4),
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (8e-3, 8e-3),
}


@pytest.fixture
def sum_ops():
    # Import the actual registered module so monkeypatches affect dispatch too.
    return importlib.import_module(flag_gems.sum.__module__)


@pytest.fixture
def checked_launches(sum_ops, monkeypatch):
    launches = []

    class CheckedKernel:
        def __init__(self, name, kernel):
            self.name = name
            self.kernel = kernel

        def __getitem__(self, grid):
            def checked_grid(meta):
                resolved = grid(meta) if callable(grid) else grid
                assert 0 < math.prod(resolved) <= sum_ops._ASCEND_MAX_CORE_DIM
                launches.append((self.name, resolved))
                return resolved

            return self.kernel[checked_grid]

    for name in (
        "sum_kernel_1",
        "sum_kernel_2",
        "sum_dim_kernel_non_inner",
        "sum_dim_kernel_inner",
        "sum_dim_kernel",
    ):
        monkeypatch.setattr(sum_ops, name, CheckedKernel(name, getattr(sum_ops, name)))
    return launches


def _check_sum(inp_cpu, dim, keepdim, use_out, output_dtype=None):
    inp = inp_cpu.to(flag_gems.device)
    dtype = output_dtype or inp_cpu.dtype
    # FP64 CPU accumulation provides an independent precision reference.
    expected = torch.sum(inp_cpu.double(), dim=dim, keepdim=keepdim).to(dtype)
    native = torch.sum(inp, dim=dim, keepdim=keepdim, dtype=dtype)
    if use_out:
        out = torch.empty(0, dtype=dtype, device=inp.device)
        result = flag_gems.sum_dim_out(
            inp, dim=dim, keepdim=keepdim, dtype=dtype, out=out
        )
        assert result is out
    else:
        result = flag_gems.sum_dim(inp, dim=dim, keepdim=keepdim, dtype=dtype)
    # Force asynchronous launch errors to surface at the test that caused them.
    torch.npu.synchronize()
    assert result.shape == expected.shape
    assert result.dtype == dtype
    assert result.device == inp.device
    rtol, atol = TOLERANCES[dtype]
    _assert_explicit_sum_close(result.cpu(), expected, rtol=rtol, atol=atol)
    _assert_explicit_sum_close(result, native, rtol=rtol, atol=atol)


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
@pytest.mark.parametrize(
    "num_tiles,expected",
    [(1, 1), (65534, 65534), (65535, 65535), (65536, 65535), (131072, 65535)],
)
def test_sum_launch_grid_limit(sum_ops, num_tiles, expected):
    assert sum_ops._reduction_grid_size(num_tiles) == expected


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
@pytest.mark.parametrize("dim", [(0,), (-1,), (0, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_dim_empty_output_does_not_launch(
    sum_ops, monkeypatch, checked_launches, dim, keepdim, use_out
):
    def unexpected_zero_launch(out):
        pytest.fail("An empty output must not launch the zero_ kernel")

    monkeypatch.setattr(sum_ops, "zero_", unexpected_zero_launch)
    _check_sum(torch.empty((2, 0, 3)), dim, keepdim, use_out=use_out)
    assert not checked_launches


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
@pytest.mark.parametrize(
    "shape,dim",
    [
        pytest.param((65534, 3), (-1,), id="inner-below-limit"),
        pytest.param((65535, 3), (-1,), id="inner-at-limit"),
        pytest.param((65536, 3), (-1,), id="inner-above-limit"),
        pytest.param((131073, 3), (-1,), id="inner-multiple-strides-tail"),
        # TILE_K=4: both original grid axes fit, but their product does not.
        pytest.param((32768, 3, 5), (1,), id="non-inner-product-65536"),
        pytest.param((65536, 3, 5), (1,), id="non-inner-product-131072"),
        pytest.param((65537, 3, 5), (1,), id="non-inner-multiple-strides-tail"),
        # M exceeds the limit even with the largest autotuned BLOCK_M=8.
        pytest.param((524291, 2, 3), (1, 2), id="multi-dim-all-configs-tail"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_dim_real_core_dim_limit(
    checked_launches, shape, dim, dtype, keepdim, use_out
):
    generator = torch.Generator().manual_seed(20261020)
    inp_cpu = torch.randn(shape, generator=generator).to(dtype)
    _check_sum(inp_cpu, dim, keepdim, use_out)
    assert checked_launches


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
@pytest.mark.parametrize(
    "shape,dim",
    [
        pytest.param((13, 7), (-1,), id="inner-one-tile"),
        pytest.param((7, 32771), (-1,), id="inner-reduction-loop"),
        pytest.param((13, 7, 5), (1,), id="non-inner-one-tile"),
        pytest.param((13, 1027, 5), (1,), id="non-inner-reduction-loop"),
        pytest.param((1, 3, 257), (1,), id="non-inner-k-only"),
        pytest.param((1, 259, 257), (1,), id="non-inner-k-only-reduction-loop"),
        pytest.param((2, 37, 3), (0, 2), id="multi-dim-nonconsecutive"),
        pytest.param((3, 37, 683), (0, 2), id="multi-dim-reduction-loop"),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_dim_forced_grid_stride(
    sum_ops, monkeypatch, checked_launches, shape, dim, dtype, keepdim, use_out
):
    monkeypatch.setattr(sum_ops, "_ASCEND_MAX_CORE_DIM", 3)
    generator = torch.Generator().manual_seed(20261020)
    inp_cpu = torch.randn(shape, generator=generator).to(dtype)
    _check_sum(inp_cpu, dim, keepdim, use_out)
    assert checked_launches
    assert all(grid == (3,) for _, grid in checked_launches)


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
@pytest.mark.parametrize("dim", [(0,), (-1,), (0, 2)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_dim_grid_stride_noncontiguous_dtype(
    sum_ops, monkeypatch, checked_launches, dim, dtype, use_out
):
    monkeypatch.setattr(sum_ops, "_ASCEND_MAX_CORE_DIM", 3)
    generator = torch.Generator().manual_seed(20261020)
    inp_cpu = torch.randn((37, 5, 7), generator=generator).to(dtype).transpose(0, 1)
    assert not inp_cpu.is_contiguous()
    _check_sum(inp_cpu, dim, True, use_out, output_dtype=torch.float32)
    assert checked_launches


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
@pytest.mark.parametrize("dtype", DTYPES)
def test_sum_dim_broadcast_gradient_core_dim(checked_launches, dtype):
    # Explicitly run the reduction used by ExpandBackward through the public
    # API. Its original grid was (65536, 2, 1), i.e. 131072.
    generator = torch.Generator().manual_seed(20261020)
    grad_cpu = torch.randn((65536, 3, 5), generator=generator).to(dtype)
    bias = torch.zeros((65536, 1, 5), dtype=torch.float64, requires_grad=True)
    output = bias.expand(grad_cpu.shape)
    grad = grad_cpu.to(flag_gems.device)
    (expected,) = torch.autograd.grad(output, bias, grad_outputs=grad_cpu.double())
    result = flag_gems.sum_dim(grad, dim=[1], keepdim=True)
    torch.npu.synchronize()
    expected = expected.to(dtype)
    rtol, atol = TOLERANCES[dtype]
    _assert_explicit_sum_close(result.cpu(), expected, rtol=rtol, atol=atol)
    assert any(name == "sum_dim_kernel_non_inner" for name, _ in checked_launches)


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend coreDim limit")
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_full_reduction_forced_grid_stride(
    sum_ops, monkeypatch, checked_launches, use_out
):
    # Exercise both existing full-reduction stages alongside the dim kernels.
    monkeypatch.setattr(sum_ops, "_ASCEND_MAX_CORE_DIM", 3)
    monkeypatch.setattr(sum_ops, "_ASCEND_SUM_MAX_BLOCK_SIZE", 128)
    generator = torch.Generator().manual_seed(20261020)
    inp_cpu = torch.randn(65537, generator=generator)
    inp = inp_cpu.to(flag_gems.device)
    expected = inp_cpu.double().sum().float()
    if use_out:
        out = torch.empty((), device=inp.device)
        result = flag_gems.sum_out(inp, out=out)
        assert result is out
    else:
        result = flag_gems.sum(inp)
    torch.npu.synchronize()
    _assert_explicit_sum_close(result.cpu(), expected, rtol=1e-5, atol=1e-4)
    assert {name for name, _ in checked_launches} == {"sum_kernel_1", "sum_kernel_2"}


@pytest.fixture
def no_sum_reduction_launch(sum_ops, monkeypatch):
    class UnexpectedKernel:
        def __getitem__(self, grid):
            pytest.fail("Empty input must not launch a reduction kernel")

    for name in (
        "sum_kernel_1",
        "sum_kernel_2",
        "sum_dim_kernel_non_inner",
        "sum_dim_kernel_inner",
        "sum_dim_kernel",
    ):
        monkeypatch.setattr(sum_ops, name, UnexpectedKernel())
    zero = sum_ops.zero_

    def checked_zero(out):
        assert out.numel() > 0, "Empty output must not launch zero_"
        return zero(out)

    monkeypatch.setattr(sum_ops, "zero_", checked_zero)


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((2, 0, 3), 1),
        ((2, 0, 3), (1,)),
        ((2, 0, 3), (-2,)),
        ((2, 0, 3), (0, 1)),
        ((2, 0, 3), 0),
        ((2, 0, 3), (0, 2)),
        ((0, 2, 3), (1,)),
        ((2, 0, 3), None),
        ((2, 0, 3), ()),
        ((2, 0, 3), []),
    ],
)
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("use_out", [False, True])
@pytest.mark.parametrize(
    "dtype,output_dtype",
    [
        (torch.float32, None),
        (torch.bool, None),
        (torch.int32, None),
        (torch.float16, torch.float32),
        (torch.float32, torch.bool),
    ],
)
def test_sum_dim_empty_review(
    sum_ops, no_sum_reduction_launch, shape, dim, keepdim, use_out, dtype, output_dtype
):
    assert "_ascend" in sum_ops.__name__
    inp_cpu = torch.empty(shape, dtype=dtype)
    expected = torch.sum(inp_cpu, dim=dim, keepdim=keepdim, dtype=output_dtype)
    inp = inp_cpu.to(flag_gems.device)
    if use_out:
        out = torch.empty(0, dtype=expected.dtype, device=inp.device)
        result = flag_gems.sum_dim_out(
            inp, dim=dim, keepdim=keepdim, dtype=output_dtype, out=out
        )
        assert result is out
    else:
        result = flag_gems.sum_dim(inp, dim=dim, keepdim=keepdim, dtype=output_dtype)
    torch.npu.synchronize()
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.bool, torch.int32]
)
@pytest.mark.parametrize("output_dtype", [None, torch.float32])
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_empty_review(no_sum_reduction_launch, dtype, output_dtype, use_out):
    inp_cpu = torch.empty((2, 0, 3), dtype=dtype)
    expected = torch.sum(inp_cpu, dtype=output_dtype)
    inp = inp_cpu.to(flag_gems.device)
    if use_out:
        out = torch.empty(0, dtype=expected.dtype, device=inp.device)
        result = flag_gems.sum_out(inp, dtype=output_dtype, out=out)
        assert result is out
    else:
        result = flag_gems.sum(inp, dtype=output_dtype)
    torch.npu.synchronize()
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.sum_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize("layout", ["transpose", "slice", "permute"])
@pytest.mark.parametrize("output_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("explicit_dtype", [False, True])
def test_sum_out_noncontiguous_review(
    sum_ops, monkeypatch, checked_launches, layout, output_dtype, explicit_dtype
):
    assert "_ascend" in sum_ops.__name__
    monkeypatch.setattr(sum_ops, "_ASCEND_MAX_CORE_DIM", 3)
    generator = torch.Generator().manual_seed(20261117)
    base_cpu = torch.randn((17, 19, 23), generator=generator).half()
    base = base_cpu.to(flag_gems.device)

    def view(x):
        if layout == "transpose":
            return x.transpose(0, 1)
        if layout == "slice":
            return x[:, ::2]
        return x.permute(2, 0, 1)

    inp_cpu, inp = view(base_cpu), view(base)
    assert not inp.is_contiguous()
    expected = inp_cpu.double().sum().to(output_dtype)
    out = torch.empty(0, dtype=output_dtype, device=inp.device)
    result = flag_gems.sum_out(
        inp, dtype=output_dtype if explicit_dtype else None, out=out
    )
    assert result is out
    torch.npu.synchronize()
    _assert_explicit_sum_close(
        result.cpu(),
        expected,
        rtol=TOLERANCES[output_dtype][0],
        atol=TOLERANCES[output_dtype][1],
    )
    assert {name for name, _ in checked_launches} == {"sum_kernel_1", "sum_kernel_2"}


@pytest.mark.sum
@pytest.mark.sum_out
@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("case", ["overflow", "rounding"])
@pytest.mark.parametrize("entry", ["full", None, ()])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("use_out", [False, True])
def test_sum_partial_precision_review(
    sum_ops, monkeypatch, dtype, case, entry, keepdim, use_out
):
    monkeypatch.setattr(sum_ops, "_ASCEND_MAX_CORE_DIM", 3)
    if case == "overflow":
        inp_cpu = torch.full((1024, 1024), 128.0, dtype=dtype)
        inp_cpu[512:] = -128.0
    else:
        # First-stage tiles sum to +4097 and -4096. Rounding the positive
        # partial to FP16/BF16 loses the residual before cancellation.
        inp_cpu = torch.zeros((1024, 1024), dtype=dtype)
        inp_cpu[:512, 0] = 4096
        inp_cpu[:512, 1] = 1
        inp_cpu[512:, 0] = -4096
    expected = inp_cpu.double().sum().to(dtype)
    if entry != "full" and keepdim:
        expected = expected.reshape(1, 1)
    inp = inp_cpu.to(flag_gems.device)
    first_stage = sum_ops.sum_kernel_1
    launches = []

    class CheckedPartials:
        def __getitem__(self, grid):
            def launch(inp, mid, size, block):
                assert mid.dtype == torch.float32
                assert mid.numel() == math.ceil(size / block)
                assert mid.numel() > math.prod(grid)
                launches.append(grid)
                return first_stage[grid](inp, mid, size, block)

            return launch

    monkeypatch.setattr(sum_ops, "sum_kernel_1", CheckedPartials())
    if use_out:
        out = torch.empty(0, dtype=dtype, device=inp.device)
        if entry == "full":
            result = flag_gems.sum_out(inp, out=out)
        else:
            result = flag_gems.sum_dim_out(inp, dim=entry, keepdim=keepdim, out=out)
        assert result is out
    elif entry == "full":
        result = flag_gems.sum(inp)
    else:
        result = flag_gems.sum_dim(inp, dim=entry, keepdim=keepdim)
    torch.npu.synchronize()
    assert launches
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_dim_bool_counts_true(dim, keepdim):
    """A bool reduction must count True entries, not collapse into a logical OR.

    ``tl.sum`` over an i1 mask degenerates into ``any``, so the Ascend sum must
    cast bool inputs before reducing (Issue #6704).
    """
    inp_cpu = torch.tensor(
        [[True, True, False], [False, True, True], [True, False, True]]
    )
    expected = torch.sum(inp_cpu, dim=dim, keepdim=keepdim)
    inp = inp_cpu.to(flag_gems.device)

    result = flag_gems.sum_dim(inp, dim=dim, keepdim=keepdim)

    assert result.dtype == torch.int64
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.sum
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.sum_dim
@pytest.mark.parametrize("dtype", [torch.int64, torch.bool])
@pytest.mark.parametrize("dim", [None, 1, (0, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_evas_sum_strided_out(dtype, dim, keepdim):
    src = torch.arange(-771, 771).reshape(2, 257, 3)
    src = src % 3 == 0 if dtype == torch.bool else src * (2**33 + 1)
    x = src.to(flag_gems.device).transpose(0, 2)
    ref = src.transpose(0, 2).sum(dim=dim, keepdim=keepdim)
    if dim is None and not keepdim:
        utils.gems_assert_equal(flag_gems.sum(x), ref)
        out = torch.empty(0, device=x.device, dtype=torch.int64)
        result = flag_gems.sum_out(x, out=out)
    else:
        utils.gems_assert_equal(flag_gems.sum_dim(x, dim, keepdim), ref)
        out = torch.empty((*ref.shape, 2), device=x.device, dtype=torch.int64)[..., 1]
        result = flag_gems.sum_dim_out(x, dim, keepdim, out=out)
    assert result is out
    utils.gems_assert_equal(out, ref)


@pytest.mark.sum
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.sum_dim
@pytest.mark.parametrize("shape", [(65536, 3, 2), (2, 17, 8193)])
def test_evas_sum_non_inner_tiles(shape):
    x = torch.arange(math.prod(shape), dtype=torch.int64).reshape(shape) % 31 - 15
    result = flag_gems.sum_dim(x.to(flag_gems.device), 1)
    utils.gems_assert_equal(result, x.sum(1))


@pytest.mark.sum
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.sum_dim_out
def test_evas_sum_out_alias():
    src = torch.arange(42, dtype=torch.int64).reshape(2, 3, 7)
    x = src.to(flag_gems.device)
    out = x[:, 0, :]
    assert flag_gems.sum_dim_out(x, 1, out=out) is out
    utils.gems_assert_equal(out, src.sum(1))


@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize("dim", [0, 1])
def test_sum_dim_narrow_int_accumulates_in_int64(dim):
    """int8/int16 summations must accumulate in int64 instead of overflowing."""
    inp_cpu = torch.full((2, 300), 300, dtype=torch.int16)
    expected = torch.sum(inp_cpu, dim=dim)
    inp = inp_cpu.to(flag_gems.device)

    result = flag_gems.sum_dim(inp, dim=dim)
    full = flag_gems.sum(inp)

    assert result.dtype == torch.int64
    assert full.dtype == torch.int64
    utils.gems_assert_equal(result.cpu(), expected)
    utils.gems_assert_equal(full.cpu(), torch.sum(inp_cpu))


@pytest.mark.sum
@pytest.mark.mean
@pytest.mark.parametrize(
    "name,values", [("sum", [40000, 40000, -40000, -40000]), ("mean", [40000] * 4)]
)
def test_reduction_half_partial_accumulation(name, values):
    x = torch.tensor(values, dtype=torch.float16, device=flag_gems.device)
    expected = getattr(torch, name)(x.cpu())
    utils.gems_assert_close(
        getattr(flag_gems, name)(x).cpu(), expected, expected.dtype, atol=1e-5
    )


@pytest.mark.sum_out
@pytest.mark.sum_dim_out
@pytest.mark.parametrize("dim", [None, [1]])
@pytest.mark.parametrize("empty", [False, True])
def test_reduction_sum_out_resize_and_stride(dim, empty):
    x = torch.arange(12, dtype=torch.float32, device=flag_gems.device).reshape(3, 4).T
    if empty:
        x = x[:, :0]
    expected = torch.sum(x.cpu(), dim=dim)
    if dim is None:
        out = torch.empty(0, device=flag_gems.device)
        actual = flag_gems.sum_out(x, out=out)
    else:
        backing = torch.full((4, 2), -17.0, device=flag_gems.device)
        out = backing[:, 1]
        actual = flag_gems.sum_dim_out(x, dim=dim, out=out)
        assert torch.all(backing[:, 0].cpu() == -17)
    assert actual is out
    utils.gems_assert_close(out.cpu(), expected, expected.dtype, atol=1e-5)


@pytest.mark.sum_dim
@pytest.mark.mean_dim
@pytest.mark.prod_dim
@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize("shape,dim", [((2, 0, 3), 1), ((0, 2, 3), 1)])
def test_reduction_empty_reduction_identity(name, shape, dim):
    x = torch.empty(shape, device=flag_gems.device)
    expected = getattr(torch, name)(x.cpu(), dim=dim)
    actual = getattr(flag_gems, name + "_dim")(x, dim=dim)
    utils.gems_assert_equal(actual.cpu(), expected, equal_nan=True)


@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.mean
@pytest.mark.mean_dim
@pytest.mark.prod
@pytest.mark.prod_dim
@pytest.mark.parametrize("name", ["sum", "mean", "prod"])
@pytest.mark.parametrize("dim", [None, 1])
@pytest.mark.parametrize("shape", [(2, 3), (2, 0)])
@pytest.mark.parametrize("source_complex", [False, True])
@pytest.mark.skipif(
    not utils.complex_is_supported or flag_gems.vendor_name == "enflame",
    reason=(
        "backend does not advertise complex tensor storage support; "
        "enflame GCU Triton frontend cannot lower complex dtypes"
    ),
)
def test_review_reduction_complex_public_contract(
    name, dim, shape, source_complex, monkeypatch
):
    # Cover the public dispatch entry, including real input with an explicitly
    # requested complex result dtype. The shared guard remains for other ops.
    source = torch.ones(
        shape, dtype=torch.complex64 if source_complex else torch.float32
    )
    if source_complex:
        source = source * (1 + 0.25j)
    kwargs = {"dtype": torch.complex64}
    if dim is not None:
        kwargs["dim"] = dim
    expected = getattr(torch, name)(source, **kwargs)
    x = source.to(flag_gems.device)
    entry_name = name if dim is None else name + "_dim"
    original = getattr(flag_gems, entry_name)
    calls = []

    def observed(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    observed.__name__ = original.__name__
    monkeypatch.setattr(flag_gems, entry_name, observed)
    with utils.scoped_reduction_registration(entry_name):
        actual = getattr(torch, name)(x, **kwargs)
    assert calls == [True]
    utils.gems_assert_close(
        actual.cpu(), expected, expected.dtype, equal_nan=True, atol=1e-5
    )


@pytest.mark.sum_out
@pytest.mark.sum_dim_out
@pytest.mark.parametrize("dim", [None, [1]])
@pytest.mark.skipif(
    not utils.complex_is_supported,
    reason="backend does not advertise complex tensor storage support",
)
def test_review_sum_complex_out_public(dim):
    source = torch.tensor([[1 + 2j, 3 - 4j], [2 + 1j, -1 + 0j]], dtype=torch.complex64)
    x = source.to(flag_gems.device)
    expected = torch.sum(source, dim=dim, dtype=torch.complex64)
    if dim is None:
        out = torch.empty((), dtype=torch.complex64, device=flag_gems.device)
        entry_name, overload = "sum_out", torch.ops.aten.sum.out
    else:
        backing = torch.full((2, 2), -17 + 3j, dtype=torch.complex64).to(
            flag_gems.device
        )
        out = backing[:, 1]
        entry_name, overload = "sum_dim_out", torch.ops.aten.sum.IntList_out
    with utils.scoped_reduction_registration(entry_name):
        actual = (
            overload(x, out=out) if dim is None else overload(x, dim, False, out=out)
        )
    assert actual is out
    utils.gems_assert_close(actual.cpu(), expected, expected.dtype, atol=1e-5)
    if dim is not None:
        utils.gems_assert_equal(
            backing[:, 0].cpu(), torch.full((2,), -17 + 3j, dtype=torch.complex64)
        )


@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend sum reduction")
@pytest.mark.parametrize(
    "shape, dim", [((3, 4), (1,)), ((3, 0), (1,)), ((3, 2, 4), (1, 2))]
)
def test_sum_dim_out_preserves_strided_buffer(shape, dim):
    inp_cpu = torch.arange(math.prod(shape), dtype=torch.int16).reshape(shape)
    expected = inp_cpu.sum(dim=dim)
    inp = inp_cpu.to(flag_gems.device)
    backing = torch.full((6,), -77, dtype=expected.dtype, device=inp.device)
    out = backing[::2]
    pointer = out.data_ptr()

    result = flag_gems.sum_dim_out(inp, dim=dim, out=out)

    assert result is out
    assert out.data_ptr() == pointer
    utils.gems_assert_close(out, expected, expected.dtype, atol=0)
    expected_gaps = torch.full_like(expected, -77)
    utils.gems_assert_close(backing[1::2], expected_gaps, expected.dtype, atol=0)


def _bool_reduction_reference(op, inp, *args, **kwargs):
    if flag_gems.vendor_name == "kunlunxin" and kwargs.get("dtype") is torch.bool:
        # Native XPU rejects an explicit bool reduction dtype. Keep the device
        # result and use the corresponding CPU ATen operation as its reference.
        expected = op(inp.cpu(), *args, **kwargs)
        return expected if utils.TO_CPU else expected.to(inp.device)
    if flag_gems.vendor_name == "enflame" and kwargs.get("dtype") is torch.bool:
        # Native GCU aten bool reduction aborts the process; use the CPU ATen reference.
        expected = op(inp.cpu(), *args, **kwargs)
        return expected if utils.TO_CPU else expected.to(inp.device)
    try:
        expected = op(inp, *args, **kwargs)
    except RuntimeError as exc:
        # MUSA 5.2 rejects native bool reductions in muDNN. Keep testing
        # the registered device kernel against the same ATen call on CPU.
        if flag_gems.device != "musa" or "ReduceCall MUDNN failed in: Run" not in str(
            exc
        ):
            raise
        expected = op(inp.cpu(), *args, **kwargs).to(inp.device)
    # Compute the native result first, then follow the selected comparison device.
    return utils.to_reference(expected)


@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.prod
@pytest.mark.prod_dim
@pytest.mark.parametrize("name", ["sum", "prod"])
@pytest.mark.parametrize("dim", [None, 1])
def test_explicit_bool_fractional_cast(name, dim):
    inp = torch.tensor([[-0.5, 0.125], [0.0, 0.5]], device=flag_gems.device)
    reference = getattr(torch, name)
    entry = name if dim is None else f"{name}_dim"
    args = (inp,) if dim is None else (inp, dim)
    expected = _bool_reduction_reference(reference, *args, dtype=torch.bool)
    key = (
        name
        if dim is None
        else {"sum": "sum.dim_IntList", "prod": "prod.dim_int"}[name]
    )
    with utils.scoped_reduction_registration(entry):
        assert key in flag_gems.all_registered_keys()
        actual = reference(*args, dtype=torch.bool)
    assert actual.dtype == torch.bool
    utils.gems_assert_equal(actual, expected)


@pytest.mark.sum
@pytest.mark.sum_dim
@pytest.mark.parametrize("width", [256, 65536])
@pytest.mark.parametrize("dim", [None, 1, 0, (1, 2)])
def test_explicit_bool_sum_across_tiles(width, dim):
    inp = torch.zeros((2, width), dtype=torch.bool)
    if width == 256:
        inp[0] = True
    else:
        inp[0, 0] = inp[0, width // 2] = True
    if dim == 0:
        inp = inp.t().contiguous()
    elif dim == (1, 2):
        inp = inp.reshape(2, 2, width // 2)
    inp = inp.to(flag_gems.device)
    kwargs = {} if dim is None else {"dim": dim}
    expected = _bool_reduction_reference(torch.sum, inp, dtype=torch.bool, **kwargs)
    expected_count = _bool_reduction_reference(torch.sum, inp, **kwargs)
    entry = "sum" if dim is None else "sum_dim"
    key = "sum" if dim is None else "sum.dim_IntList"
    with utils.scoped_reduction_registration(entry):
        assert key in flag_gems.all_registered_keys()
        actual = torch.sum(inp, dtype=torch.bool, **kwargs)
        count = torch.sum(inp, **kwargs)
    assert actual.dtype == torch.bool
    assert count.dtype == torch.int64
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(actual.view(torch.uint8), expected.view(torch.uint8))
    utils.gems_assert_equal(count, expected_count)


@pytest.mark.sum_dim
@pytest.mark.sum_dim_out
@pytest.mark.skipif(not utils.complex_is_supported, reason="Complex storage required")
def test_explicit_bool_sum_complex_raw_storage():
    # Two non-zero elements must produce byte 1, and 256 must not wrap to 0.
    data = torch.zeros((6, 513), dtype=torch.complex64)
    data[0, :256] = 1j
    data[1, ::512] = 1j
    data[2, -1] = complex(0, float("nan"))
    data[3, 0] = complex(float("nan"), 0)
    data[4, :512] = 0.25
    expected = torch.sum(data, dim=1, dtype=torch.bool)
    inp = data.to(flag_gems.device)
    bank = torch.ones((6, 3), dtype=torch.bool, device=inp.device)
    out = bank[:, 1]
    with utils.scoped_reduction_registration("sum_dim", "sum_dim_out"):
        keys = flag_gems.all_registered_keys()
        assert "sum.dim_IntList" in keys and "sum.IntList_out" in keys
        result = torch.sum(inp, dim=1, dtype=torch.bool)
        returned = torch.ops.aten.sum.IntList_out(inp, [1], False, out=out)
    assert result.dtype == torch.bool
    assert returned is out
    utils.gems_assert_equal(result.view(torch.uint8).cpu(), expected.view(torch.uint8))
    reference = torch.ones((6, 3), dtype=torch.bool)
    reference[:, 1] = expected
    utils.gems_assert_equal(bank.view(torch.uint8).cpu(), reference.view(torch.uint8))


@pytest.mark.sum_dim_out
def test_explicit_bool_sum_strided_out():
    inp = torch.full((2, 256), 0.25, device=flag_gems.device)
    expected = _bool_reduction_reference(torch.sum, inp, dim=1, dtype=torch.bool)
    backing = torch.zeros((2, 2), dtype=torch.bool, device=inp.device)
    out = backing[:, 1]
    with utils.scoped_reduction_registration("sum_dim_out"):
        assert "sum.IntList_out" in flag_gems.all_registered_keys()
        actual = torch.ops.aten.sum.IntList_out(
            inp, [1], False, dtype=torch.bool, out=out
        )
    assert actual is out
    utils.gems_assert_equal(out, expected)
    utils.gems_assert_equal(backing[:, 0], torch.zeros_like(expected))


@pytest.mark.sum
@pytest.mark.sum_dim_out
@pytest.mark.skipif(flag_gems.vendor_name != "evas", reason="EVAS backend")
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.bool])
def test_evas_sum_float_to_integer(dtype):
    src = torch.tensor([[0.6, 0.6], [-1.9, 3.1]])
    x = src.to(flag_gems.device)
    utils.gems_assert_equal(flag_gems.sum(x, dtype=dtype), src.sum(dtype=dtype))
    out = torch.empty(2, dtype=dtype, device=x.device)
    result = flag_gems.sum_dim_out(x, 1, out=out)
    assert result is out
    utils.gems_assert_equal(out, src.sum(1, dtype=dtype))


@pytest.mark.sum
@pytest.mark.parametrize("dim", [None, [], ()])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("shape", [(3, 4), (0, 4), ()])
def test_sum_dim_optional_dimension(dim, keepdim, shape):
    source = torch.ones(shape, dtype=torch.float32)
    expected = torch.sum(source, dim=dim, keepdim=keepdim)
    actual = flag_gems.sum_dim(source.to(flag_gems.device), dim=dim, keepdim=keepdim)
    utils.gems_assert_equal(actual, expected)


@pytest.mark.sum
@pytest.mark.sum_backward
@pytest.mark.parametrize("shape", [(3, 4), (0, 4), ()])
@pytest.mark.parametrize("dim", [None, [], ()])
@pytest.mark.parametrize("keepdim", [False, True])
def test_sum_dim_optional_dimension_gradient(shape, dim, keepdim):
    source = torch.ones(shape, dtype=torch.float32, requires_grad=True)
    x = source.detach().to(flag_gems.device).requires_grad_(True)
    expected = torch.sum(source, dim=dim, keepdim=keepdim)
    actual = flag_gems.sum_dim(x, dim=dim, keepdim=keepdim)
    (ref_grad,) = torch.autograd.grad(expected, source, torch.ones_like(expected))
    (grad,) = torch.autograd.grad(actual, x, torch.ones_like(actual))
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(grad, ref_grad)
