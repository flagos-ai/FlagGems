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

# Vendor backends can override ``std`` with their own kernel, so the generic
# degrees-of-freedom fix for #11899 does not apply there. These regressions
# target the generic implementation only; vendor overrides are out of scope.
_GENERIC_STD = flag_gems.std.__module__ == "flag_gems.ops.std"
_generic_only = pytest.mark.skipif(
    not _GENERIC_STD,
    reason="covers the generic std degrees-of-freedom fix; vendor std overrides are out of scope for #11899",
)
_tsingmicro_skip = pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)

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


@pytest.mark.std
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dim", DIMS_LIST + [None])
@pytest.mark.parametrize("correction", CORRECTION)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_std(shape, dim, correction, keepdim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    dims_to_check = []
    if isinstance(dim, int):
        dims_to_check = [dim]
    elif isinstance(dim, (list, tuple)):
        dims_to_check = dim

    if any(d >= len(shape) or d < -len(shape) for d in dims_to_check):
        # skip the test if dimension is out of range for the given shape.
        return

    if correction == 1:
        if dim is not None:
            positive_dims = [d % len(shape) for d in dims_to_check]
            reduction_size = 1
            for d in positive_dims:
                reduction_size *= shape[d]
            if reduction_size < 2:
                # Invalid case: correction=1 requires reduction size of at least 2
                return
        elif inp.numel() < 2:
            # Invalid case: correction=1 requires numel >= 2 for global reduction.
            return

    ref_inp = utils.to_reference(inp)

    res_out = flag_gems.std(inp, dim=dim, correction=correction, keepdim=keepdim)

    ref_out = torch.std(ref_inp, dim=dim, correction=correction, keepdim=keepdim)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.std
@_generic_only
@_tsingmicro_skip
@pytest.mark.parametrize(
    "shape, correction",
    [
        ((2,), 1.5),
        ((4,), 3.5),
        ((2, 2), 3.5),
        ((2, 3), 5.5),
    ],
)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_std_fractional_dof(shape, correction, keepdim, dtype, caplog):
    numel = math.prod(shape)
    assert 0 < numel - correction < 1
    inp = (
        torch.arange(1, numel + 1, dtype=torch.float32, device=flag_gems.device)
        .to(dtype)
        .reshape(shape)
    )
    ref_inp = utils.to_reference(inp)
    ref_out = torch.std(ref_inp, correction=correction, keepdim=keepdim)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.std)):
        res_out = flag_gems.std(inp, correction=correction, keepdim=keepdim)

    assert f"{utils.gems_log_prefix(flag_gems.std)} STD" in caplog.text
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.std
@_generic_only
@_tsingmicro_skip
@pytest.mark.parametrize("layout", ["transpose", "step_slice"])
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_std_fractional_dof_noncontiguous(layout, keepdim, dtype, caplog):
    base = (
        torch.arange(1, 17, dtype=torch.float32, device=flag_gems.device)
        .to(dtype)
        .reshape(4, 4)
    )
    inp = base.t() if layout == "transpose" else base[:, ::2]
    assert not inp.is_contiguous()
    correction = inp.numel() - 0.5
    ref_inp = utils.to_reference(inp)
    ref_out = torch.std(ref_inp, correction=correction, keepdim=keepdim)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.std)):
        res_out = flag_gems.std(inp, correction=correction, keepdim=keepdim)

    assert f"{utils.gems_log_prefix(flag_gems.std)} STD" in caplog.text
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(res_out, ref_out, dtype)
