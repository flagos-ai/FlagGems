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

import math
import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

# Vendor backends can override ``var`` with their own kernel, so the generic
# degrees-of-freedom fix for #11899 does not apply there. These regressions
# target the generic implementation only; vendor overrides are out of scope.
_GENERIC_VAR = flag_gems.var.__module__ == "flag_gems.ops.var"
_generic_only = pytest.mark.skipif(
    not _GENERIC_VAR,
    reason="covers the generic var degrees-of-freedom fix; vendor var overrides are out of scope for #11899",
)
_tsingmicro_skip = pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)


def _assert_close(res, ref, dtype):
    if IS_KUNLUNXIN:
        res, ref = res.cpu(), ref.cpu()
    utils.gems_assert_close(res, ref, dtype)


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

# Make sure every thread has same seed.
random.seed(time.time() // 100)


@pytest.mark.var
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_var(shape, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if correction == 1 and inp.numel() < 2:
        # Skip the test: correction=1 requires numel >= 2 for global reduction.
        return

    ref_inp = utils.to_reference(inp)
    if IS_KUNLUNXIN:
        ref_inp = ref_inp.cpu()

    res_out = flag_gems.var(inp, correction=correction, keepdim=keepdim)

    ref_out = torch.var(ref_inp, correction=correction, keepdim=keepdim)

    _assert_close(res_out, ref_out, dtype)


@pytest.mark.var_dim
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST)
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_var_dim(shape, dim, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    dims_to_check = [dim] if isinstance(dim, int) else list(dim)

    if any(d >= len(shape) or d < -len(shape) for d in dims_to_check):
        # Invalid input: Dimension out of range for the given shape.
        return

    if correction == 1:
        positive_dims = [d % len(shape) for d in dims_to_check]
        reduction_size = 1
        for d in positive_dims:
            reduction_size *= shape[d]
        if reduction_size < 2:
            # Skip the test: correction=1 requires reduction size of at least 2.
            return

    ref_inp = utils.to_reference(inp)
    if IS_KUNLUNXIN:
        ref_inp = ref_inp.cpu()

    # Direct GEMS call: the dispatcher lifts an int dim to IntList.
    dims = dim if isinstance(dim, (list, tuple)) or dim is None else [dim]
    res_out = flag_gems.var(inp, dim=dims, correction=correction, keepdim=keepdim)

    ref_out = torch.var(ref_inp, dim=dim, correction=correction, keepdim=keepdim)

    _assert_close(res_out, ref_out, dtype)


@pytest.mark.var_correction
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST + [None])
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_var_correction(shape, dim, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    dims_to_check = []
    if isinstance(dim, int):
        dims_to_check = [dim]
    elif isinstance(dim, (list, tuple)):
        dims_to_check = dim

    if any(d >= len(shape) or d < -len(shape) for d in dims_to_check):
        return

    if correction == 1:
        if dim is not None:
            positive_dims = [d % len(shape) for d in dims_to_check]
            reduction_size = 1
            for d in positive_dims:
                reduction_size *= shape[d]
            if reduction_size < 2:
                return
        elif inp.numel() < 2:
            return

    ref_inp = utils.to_reference(inp)
    if IS_KUNLUNXIN:
        ref_inp = ref_inp.cpu()

    # Direct GEMS call: the dispatcher lifts an int dim to IntList.
    dims = dim if isinstance(dim, (list, tuple)) or dim is None else [dim]
    res_out = flag_gems.var(inp, dim=dims, correction=correction, keepdim=keepdim)

    ref_out = torch.var(ref_inp, dim=dim, correction=correction, keepdim=keepdim)

    _assert_close(res_out, ref_out, dtype)


def _make_correction_input(shape, values, dtype):
    if values == "periodic":
        idx = torch.arange(
            math.prod(shape), dtype=torch.float32, device=flag_gems.device
        )
        return ((idx % 7) + 1).to(dtype).reshape(shape)
    fill = 0.3 if values == "const_frac" else 1.0
    return torch.full(shape, fill, dtype=dtype, device=flag_gems.device)


# Non-dyadic constant inputs are limited to small reductions: at zero degrees
# of freedom CPU and CUDA ATen disagree on large fp32 constant reductions
# (inf vs NaN), so those shapes are not asserted against a single reference.
@pytest.mark.var
@pytest.mark.var_correction
@_generic_only
@_tsingmicro_skip
@pytest.mark.parametrize(
    "shape, values",
    [
        ((2,), "periodic"),
        ((2,), "ones"),
        ((2,), "const_frac"),
        ((2, 2), "periodic"),
        ((2, 2), "ones"),
        ((2, 2), "const_frac"),
        ((1500,), "periodic"),
        ((1500,), "ones"),
        ((2048,), "periodic"),
        ((2048,), "ones"),
    ],
)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_correction_ge_n_full(shape, values, keepdim, dtype, caplog):
    numel = math.prod(shape)
    inp = _make_correction_input(shape, values, dtype)
    # torch_npu's torch.var returns inf instead of nan for constant inputs at
    # non-positive DoF (0/0); use CPU as the independent reference on Ascend.
    use_cpu_ref = flag_gems.vendor_name == "ascend"
    ref_inp = inp.cpu() if use_cpu_ref else utils.to_reference(inp)

    for correction in (-1.0, numel, numel + 0.5, numel + 1):
        ref_out = torch.var(ref_inp, correction=correction, keepdim=keepdim)
        caplog.clear()
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.var)):
            res_out = flag_gems.var(inp, correction=correction, keepdim=keepdim)

        assert f"{utils.gems_log_prefix(flag_gems.var)} VAR" in caplog.text
        assert res_out.shape == ref_out.shape
        assert res_out.dtype == ref_out.dtype
        utils.gems_assert_close(
            res_out.cpu() if use_cpu_ref else res_out,
            ref_out,
            dtype,
            equal_nan=True,
        )


@pytest.mark.var
@pytest.mark.var_dim
@_generic_only
@_tsingmicro_skip
@pytest.mark.parametrize(
    "shape, dim, values",
    [
        ((2, 2), [0], "periodic"),
        ((2, 2), [0], "ones"),
        ((2, 2), [0], "const_frac"),
        ((2, 2), [-1], "periodic"),
        ((2, 2), [-1], "ones"),
        ((2, 2), [-1], "const_frac"),
        ((2, 2), [0, 1], "periodic"),
        ((2, 2), [0, 1], "ones"),
        ((2, 2), [0, 1], "const_frac"),
        ((2, 1500), [1], "periodic"),
        ((2, 1500), [1], "ones"),
        ((2, 2048), [0], "periodic"),
        ((2, 2048), [0], "ones"),
        ((2, 2048), [0], "const_frac"),
        ((2, 2048), [1], "periodic"),
        ((2, 2048), [1], "ones"),
        ((2, 2048), [0, 1], "periodic"),
        ((2, 2048), [0, 1], "ones"),
    ],
)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_correction_ge_n_dim(shape, dim, values, keepdim, dtype, caplog):
    inp = _make_correction_input(shape, values, dtype)
    use_cpu_ref = flag_gems.vendor_name == "ascend"
    ref_inp = inp.cpu() if use_cpu_ref else utils.to_reference(inp)
    reduction_size = math.prod(shape[d] for d in dim)

    for correction in (-1.0, reduction_size, reduction_size + 0.5, reduction_size + 1):
        ref_out = torch.var(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
        caplog.clear()
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.var)):
            res_out = flag_gems.var(
                inp, dim=dim, correction=correction, keepdim=keepdim
            )

        assert f"{utils.gems_log_prefix(flag_gems.var)} VAR" in caplog.text
        assert res_out.shape == ref_out.shape
        assert res_out.dtype == ref_out.dtype
        utils.gems_assert_close(
            res_out.cpu() if use_cpu_ref else res_out,
            ref_out,
            dtype,
            equal_nan=True,
        )


@pytest.mark.var
@pytest.mark.var_dim
@_generic_only
@_tsingmicro_skip
@pytest.mark.parametrize("dim", [[0], [-1]])
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_correction_ge_n_noncontiguous(dim, keepdim, dtype, caplog):
    base = (
        torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device)
        .to(dtype)
        .reshape(4, 4)
    )
    inp = base.t()
    assert not inp.is_contiguous()
    use_cpu_ref = flag_gems.vendor_name == "ascend"
    ref_inp = inp.cpu() if use_cpu_ref else utils.to_reference(inp)
    reduction_size = inp.shape[dim[0]]

    for correction in (-1.0, reduction_size, reduction_size + 0.5, reduction_size + 1):
        ref_out = torch.var(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
        caplog.clear()
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.var)):
            res_out = flag_gems.var(
                inp, dim=dim, correction=correction, keepdim=keepdim
            )

        assert f"{utils.gems_log_prefix(flag_gems.var)} VAR" in caplog.text
        assert res_out.shape == ref_out.shape
        assert res_out.dtype == ref_out.dtype
        utils.gems_assert_close(
            res_out.cpu() if use_cpu_ref else res_out,
            ref_out,
            dtype,
            equal_nan=True,
        )


@pytest.mark.var
@pytest.mark.var_correction
@_generic_only
@_tsingmicro_skip
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_var_correction_ge_n_0d(dtype, caplog):
    inp = torch.tensor(3.0, dtype=dtype, device=flag_gems.device)
    use_cpu_ref = flag_gems.vendor_name == "ascend"
    ref_inp = inp.cpu() if use_cpu_ref else utils.to_reference(inp)

    for correction in (-1.0, 1, 1.5, 2):
        ref_out = torch.var(ref_inp, correction=correction)
        caplog.clear()
        with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.var)):
            res_out = flag_gems.var(inp, correction=correction)

        assert f"{utils.gems_log_prefix(flag_gems.var)} VAR" in caplog.text
        assert res_out.shape == ref_out.shape
        assert res_out.dtype == ref_out.dtype
        utils.gems_assert_close(
            res_out.cpu() if use_cpu_ref else res_out,
            ref_out,
            dtype,
            equal_nan=True,
        )
