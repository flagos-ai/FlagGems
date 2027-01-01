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

import random
import time
import warnings
from importlib import import_module

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIMS_LIST = [1]
    CORRECTION = [1]
    KEEP_DIM = [True]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIMS_LIST = [0, 1, [0, 1], [1, 0]]
    CORRECTION = [0, 1]
    KEEP_DIM = [True, False]

random.seed(time.time() // 100)


@pytest.mark.var_mean
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST)
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_mean(shape, dim, correction, keepdim, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float16:
        pytest.skip("Issue #8507: Skip fp16 var_mean test on tsingmicro platform")
    if shape[0] == 1:  # TODO: res is inf, while ref is nan
        shape = (2, 2)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_var, ref_mean = torch.var_mean(
        ref_inp, dim, correction=correction, keepdim=keepdim
    )
    # Direct GEMS call: the dispatcher lifts an int dim to IntList.
    dims = dim if isinstance(dim, (list, tuple)) or dim is None else [dim]
    res_var, res_mean = flag_gems.var_mean(
        inp, dims, correction=correction, keepdim=keepdim
    )

    is_enflame = flag_gems.vendor_name == "enflame"
    if is_enflame:
        # GCU's native max in the mismatch formatter can abort on Half.
        # Preserve the actual device, shape and dtype contract and perform
        # exactly the same comparison on CPU, including failure reporting.
        assert res_var.device == res_mean.device == inp.device
        assert res_var.dtype == res_mean.dtype == dtype
        res_var, res_mean = res_var.cpu(), res_mean.cpu()
        ref_var, ref_mean = ref_var.cpu(), ref_mean.cpu()
    try:
        utils.gems_assert_close(res_mean, ref_mean, dtype)
        utils.gems_assert_close(res_var, ref_var, dtype)
    except AssertionError:
        use_independent_gold = (
            flag_gems.vendor_name == "kunlunxin" and not utils.fp64_is_supported
        ) or (is_enflame and ref_inp.device.type != "cpu")
        if not use_independent_gold:
            raise
        # Resolve a native-device disagreement with the same represented
        # input promoted on CPU. Never accept a failed native comparison
        # unless the independent FP64 result passes both candidate checks
        # and rejects the native result under the original dtype tolerances.
        gold_var, gold_mean = torch.var_mean(
            inp.detach().cpu().double(), dim, correction=correction, keepdim=keepdim
        )
        utils.gems_assert_close(res_mean, gold_mean, dtype)
        utils.gems_assert_close(res_var, gold_var, dtype)
        with pytest.raises(AssertionError):
            utils.gems_assert_close(ref_mean.detach().cpu().to(dtype), gold_mean, dtype)
            utils.gems_assert_close(ref_var.detach().cpu().to(dtype), gold_var, dtype)
        native_var_error = (
            (ref_var.detach().cpu().double() - gold_var).abs().max().item()
        )
        candidate_var_error = (
            (res_var.detach().cpu().double() - gold_var).abs().max().item()
        )
        warnings.warn(
            f"{flag_gems.vendor_name} native reference disagrees with independent CPU FP64 "
            f"for shape={shape}, dim={dim}; variance max abs errors "
            f"native={native_var_error:.8g}, candidate={candidate_var_error:.8g}",
            RuntimeWarning,
        )


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.float32,
        pytest.param(
            torch.float64,
            marks=pytest.mark.skipif(
                not utils.fp64_is_supported, reason="Backend has no FP64"
            ),
        ),
    ],
)
def test_operator_contract_var_mean_partial_precision(dtype):
    values = (
        [-16.0, 16.0] * 512 if dtype != torch.float64 else [1e10 - 1, 1e10 + 1] * 1025
    )
    x_ref = torch.tensor(values, dtype=dtype)
    expected = torch.var_mean(x_ref)
    actual = flag_gems.var_mean(x_ref.to(flag_gems.device))
    atol = 1e-7 if dtype == torch.float64 else 1e-5
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got.cpu(), ref, dtype, atol=atol)


@pytest.mark.var_mean
@pytest.mark.var_mean_backward
@pytest.mark.parametrize("seed", [910301, 910302])
@pytest.mark.parametrize(
    "dtype,count,offset,spread,alternating",
    [
        (torch.float16, 32769, 0.0, 16.0, False),
        (torch.float32, 32769, 4096.0, 0.25, False),
        (torch.bfloat16, 32768, 160.0, 0.4, True),
    ],
)
def test_var_mean_large_partial_precision_and_gradient(
    seed, dtype, count, offset, spread, alternating, dispatch_through_gems
):
    # Generate the same quantized logical values on every device. The
    # independently promoted CPU FP64 tensor is the accuracy reference.
    rng = torch.Generator(device="cpu").manual_seed(seed)
    values = torch.randn(count, generator=rng) * spread + offset
    if alternating:
        block_id = torch.arange(count) // 1024
        values += torch.where(block_id % 2 == 0, 0.4, -0.4)
    source = values.to(dtype)
    gold = source.double().requires_grad_()
    ref_var, ref_mean = torch.var_mean(gold, dim=None, correction=0)
    (ref_grad,) = torch.autograd.grad(
        (ref_var, ref_mean), gold, (torch.ones_like(ref_var), torch.ones_like(ref_mean))
    )

    # Native CPU typed autograd provides an independently measured rounding
    # envelope. The actual gradient is also compared to the FP64 gold.
    native_x = source.detach().clone().requires_grad_()
    native_var, native_mean = torch.var_mean(native_x, correction=0)
    (native_grad,) = torch.autograd.grad(
        (native_var, native_mean),
        native_x,
        (torch.ones_like(native_var), torch.ones_like(native_mean)),
    )
    x = source.to(flag_gems.device)
    direct_var, direct_mean = flag_gems.var_mean(x, dim=None, correction=0)
    repeat_var, repeat_mean = flag_gems.var_mean(x, dim=None, correction=0)
    utils.gems_assert_equal(direct_var.cpu(), repeat_var.cpu())
    utils.gems_assert_equal(direct_mean.cpu(), repeat_mean.cpu())
    direct_grad = flag_gems.var_mean_backward(
        torch.ones_like(direct_var), torch.ones_like(direct_mean), x, None, 0, False
    )
    x = x.detach().requires_grad_()
    with dispatch_through_gems("var_mean", "var_mean.correction"):
        var, mean = torch.ops.aten.var_mean.correction(x, dim=None, correction=0)
        if flag_gems.vendor_name == "kunlunxin":
            assert type(var.grad_fn).__name__ == "VarMeanFunctionBackward"
            assert var.grad_fn is mean.grad_fn
        (grad,) = torch.autograd.grad(
            (var, mean), x, (torch.ones_like(var), torch.ones_like(mean))
        )
    for got, ref in (
        (direct_var, ref_var),
        (direct_mean, ref_mean),
        (var, ref_var),
        (mean, ref_mean),
    ):
        utils.gems_assert_close(got.cpu(), ref, dtype, atol=1e-8)
    # A gradient's scale is 1/N. Default absolute tolerance would hide an
    # incorrect whole gradient. Bound both FP64 errors by the independently
    # measured typed-CPU errors, plus at most one result-dtype rounding unit.
    native_error = (native_grad.double() - ref_grad).abs()
    rounded = ref_grad.to(dtype)
    one_ulp = (
        torch.nextafter(rounded, torch.full_like(rounded, float("inf"))).double()
        - rounded.double()
    ).abs()
    for actual in (grad.cpu(), direct_grad.cpu()):
        error = (actual.double() - ref_grad).abs()
        utils.gems_assert_close(
            actual, ref_grad, dtype, atol=float(native_error.max() + one_ulp.max())
        )
        assert error.norm() <= native_error.norm() + one_ulp.norm()
        assert error.max() <= native_error.max() + one_ulp.max()


def _check_var_mean_backward_centered_partial_coordinates(count, layout, offset):
    # Real stored FP32 values around either a common offset or zero.
    # Retain their centered residual for exact/tail and strided paths.
    rng = torch.Generator().manual_seed(910302)
    source = offset + 0.25 * torch.randn((2, count), generator=rng)
    dim = 1
    if layout == "transposed":
        source = source.T
        dim = 0
    gold = source.double().requires_grad_()
    variance, mean = torch.var_mean(gold, dim=dim, correction=0)
    (expected,) = torch.autograd.grad(
        (variance, mean), gold, (torch.ones_like(variance), torch.ones_like(mean))
    )
    x = (
        source.T.contiguous().to(flag_gems.device).T
        if layout == "transposed"
        else source.to(flag_gems.device)
    )
    assert x.stride() == source.stride()
    upstream = torch.ones((2,), dtype=source.dtype, device=x.device)
    actual = flag_gems.var_mean_backward(upstream, upstream, x, dim, 0, False)
    repeat = flag_gems.var_mean_backward(upstream, upstream, x, dim, 0, False)
    # Complete both submitted calls before reading back their outputs. There is
    # deliberately no synchronization between the two backward invocations.
    torch_device_fn.synchronize()
    utils.gems_assert_equal(x.cpu(), source)
    utils.gems_assert_equal(upstream.cpu(), torch.ones(2, dtype=source.dtype))
    actual_cpu = actual.cpu()
    repeat_cpu = repeat.cpu()
    utils.gems_assert_equal(actual_cpu, repeat_cpu)
    rounded = expected.float()
    one_ulp = (
        (torch.nextafter(rounded, torch.full_like(rounded, float("inf"))) - rounded)
        .abs()
        .double()
    )
    error = (actual_cpu.double() - expected).abs()
    assert error.max() <= 2.0 * one_ulp.max()
    utils.gems_assert_close(
        actual_cpu, expected, source.dtype, atol=float(2.0 * one_ulp.max())
    )


@pytest.mark.var_mean_backward
@pytest.mark.parametrize("count", [32, 33, 4097, 63, 64, 65])
@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
def test_var_mean_backward_centered_partial_coordinates(count, layout):
    _check_var_mean_backward_centered_partial_coordinates(count, layout, 4096.0)


@pytest.mark.var_mean_backward
@pytest.mark.parametrize("count", [32, 33, 63, 64, 65])
@pytest.mark.parametrize("layout", ["contiguous", "transposed"])
def test_var_mean_backward_short_center_zero_offset(count, layout):
    _check_var_mean_backward_centered_partial_coordinates(count, layout, 0.0)


@pytest.mark.var_mean
@pytest.mark.skipif(not utils.fp64_is_supported, reason="Backend has no FP64")
@pytest.mark.parametrize("dim", [None, 0, 1, [0, 1], []])
def test_operator_contract_var_mean_strided_fp64(dim):
    x_ref = (torch.arange(34, dtype=torch.float64).reshape(2, 17) % 3 + 1e10).T
    x = x_ref.T.to(flag_gems.device).T
    expected = torch.var_mean(x_ref, dim=dim, keepdim=True)
    actual = flag_gems.var_mean(x, dim=dim, keepdim=True)
    for got, ref in zip(actual, expected):
        assert got.shape == ref.shape
        assert got.dtype == ref.dtype == torch.float64
        utils.gems_assert_close(
            got.cpu(),
            ref,
            torch.float64,
            equal_nan=True,
            rtol=1e-5,
            atol=1e-5,
        )


@pytest.mark.var_mean
@pytest.mark.parametrize("size", [1, 1025, 4097])
def test_var_mean_welford_empty_partial_identity(size, dispatch_through_gems):
    # The square of this finite value overflows FP32. The variance
    # of a constant input is still zero, including a padded final partial.
    source = torch.full((size,), float(2**70), dtype=torch.float32)
    expected = torch.ops.aten.var_mean.correction(source, correction=0)
    x = source.to(flag_gems.device)
    with dispatch_through_gems("var_mean", "var_mean.correction"):
        actual = torch.ops.aten.var_mean.correction(x, correction=0)
    for got, ref in zip(actual, expected):
        utils.gems_assert_equal(got, ref)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "shape,dim", [((2, 0, 3), [1]), ((0, 2, 3), [1]), ((0,), None), ((), None)]
)
def test_operator_contract_var_mean_empty_and_scalar(shape, dim):
    x_ref = torch.ones(shape)
    expected = torch.var_mean(x_ref, dim=dim, keepdim=True)
    actual = flag_gems.var_mean(x_ref.to(flag_gems.device), dim=dim, keepdim=True)
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got.cpu(), ref, x_ref.dtype, equal_nan=True, atol=1e-5)


@pytest.mark.var_mean
@pytest.mark.parametrize("dim", [-1, [-1, 0], []])
def test_var_mean_normalizes_dims(dim):
    source = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5).transpose(0, 1)
    expected = torch.var_mean(source, dim=dim, correction=0, keepdim=True)
    actual = flag_gems.var_mean(
        source.to(flag_gems.device), dim=dim, correction=0, keepdim=True
    )
    for got, ref in zip(actual, expected):
        utils.gems_assert_close(got, ref, torch.float32, atol=1e-5)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "dim,error,message",
    [
        (3, IndexError, "Dimension out of range"),
        (-4, IndexError, "Dimension out of range"),
        ([-1, 2], RuntimeError, "appears multiple times"),
    ],
)
def test_var_mean_host_rejects_invalid_dims(dim, error, message):
    with pytest.raises(error, match=message):
        flag_gems.var_mean(torch.ones((2, 3, 4), device="cpu"), dim=dim)


@pytest.mark.var_mean
@pytest.mark.parametrize(
    "dtype,error,message",
    [
        (torch.bool, RuntimeError, "support floating point and complex dtypes"),
        (torch.int32, RuntimeError, "support floating point and complex dtypes"),
        (torch.float8_e4m3fn, RuntimeError, "Unsupported dtype"),
        (torch.float8_e5m2, RuntimeError, "Unsupported dtype"),
        (torch.complex64, NotImplementedError, "complex input is not supported"),
    ],
)
def test_var_mean_host_rejects_unsupported_dtype(dtype, error, message):
    source = torch.empty((2, 3), dtype=dtype, device="cpu")
    with pytest.raises(error, match=message) as caught:
        flag_gems.var_mean(source)
    if dtype in (torch.bool, torch.int32):
        with pytest.raises(RuntimeError) as native:
            torch.var_mean(source)
        assert str(caught.value) == str(native.value)


@pytest.mark.var_mean
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="NVIDIA split-row var_mean dispatch"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("correction", [0, 1])
def test_var_mean_wide_rows(dtype, correction, monkeypatch):
    op = import_module("flag_gems.ops.var_mean")
    partial = op._var_mean_partial
    grids = []

    class RecordPartial:
        def __getitem__(self, grid):
            grids.append(grid)
            return partial[grid]

    monkeypatch.setattr(op, "_var_mean_partial", RecordPartial())
    x = torch.randn((2, 3, 65537), dtype=dtype, device=flag_gems.device)
    if dtype == torch.float32:
        x[0, 1] += 1e6
    x[0, 0].fill_(17)
    x[1, 2, -1] = 42
    ref = torch.var_mean(x.cpu().double(), -1, correction=correction, keepdim=True)
    result = flag_gems.var_mean(x, [-1], correction=correction, keepdim=True)
    assert len(grids) == 1 and grids[0][0] > 1 and grids[0][1] == 6
    for actual, expected in zip(result, ref):
        torch.testing.assert_close(actual.cpu(), expected.to(dtype))
