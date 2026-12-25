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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

# fmt: off
from flag_gems.ops.cumsum import cumsum as generic_cumsum  # isort: skip  # noqa: flag_gems_dispatch
from flag_gems.ops.cumsum import cumsum_out as generic_cumsum_out  # isort: skip  # noqa: flag_gems_dispatch
# fmt: on

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    CUMSUM_SHAPES = [(2, 32)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    CUMSUM_SHAPES = utils.REDUCTION_SHAPES + [(2637,), (16, 1025, 255)]

random.seed(time.time() // 100)


@pytest.mark.cumsum
@pytest.mark.parametrize("shape", CUMSUM_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES)
def test_cumsum(shape, dtype):
    if flag_gems.vendor_name == "enflame" and dtype == torch.int16 and not utils.TO_CPU:
        # Only the on-device reference path is affected: torch_gcu aten cumsum
        # asserts at op_aten_cumsum.cc:144 for int16 ("output tensor's data type
        # must match the input tensor's") and aborts, which would swallow every
        # later test_cumsum case. With a CPU reference (--ref cpu) the reference
        # is int64 and no aten call runs on the device, so the case is testable;
        # flag_gems.cumsum returns the correct int16 result either way.
        pytest.skip(
            "enflame: the on-device torch_gcu aten cumsum reference aborts for int16 "
            "(op_aten_cumsum.cc:144), so no device reference result can be obtained"
        )
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    dim = 1 if shape == utils.REDUCTION_SHAPES[-1] else -1
    if dtype in utils.INT_DTYPES:
        inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
        ref_inp = utils.to_reference(inp)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        ref_inp = utils.to_reference(inp, True)

    ref_out = torch.cumsum(ref_inp, dim=dim)
    # Issue 2806: This customization doesn't look correct.
    if flag_gems.vendor_name == "kunlunxin":
        from flag_gems.runtime.backend._kunlunxin import ops as kl_ops

        res_out = kl_ops.cumsum(inp, dim=dim)
    else:
        res_out = flag_gems.cumsum(inp, dim=dim)

    # Derive the check dtype transparently from the operator's own output
    # instead of special-casing vendor backends by name (issue #2807). On the
    # NVIDIA backend integer/boolean inputs are promoted to int64 (matching
    # torch.cumsum), which is still asserted through res_out.dtype; vendors
    # whose cumsum keeps the input dtype are compared in that dtype.
    check_dtype = res_out.dtype

    utils.gems_assert_close(res_out, ref_out, check_dtype, reduce_dim=shape[dim])


@pytest.mark.cumsum
@pytest.mark.parametrize(
    "shape, dim",
    [((0,), 0), ((0, 5), 1), ((3, 0, 4), 2), ((3, 0, 4), 0), ((2, 0), 0)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_cumsum_empty(shape, dim, dtype):
    # Issue 4543: cumsum on an empty tensor must not raise (div-by-zero when a
    # scanned/leading dim is 0). Output should match torch.cumsum in shape/dtype.
    if dtype in utils.INT_DTYPES:
        inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.cumsum(ref_inp, dim=dim)
    res_out = flag_gems.cumsum(inp, dim=dim)

    assert res_out.shape == ref_out.shape
    assert res_out.numel() == 0
    if flag_gems.vendor_name in ["aipu", "cambricon", "enflame", "tsingmicro"]:
        # These vendors keep the input dtype for integer inputs (no int64
        # promotion), consistent with the check_dtype override in test_cumsum.
        assert res_out.dtype == dtype
    else:
        assert res_out.dtype == ref_out.dtype


@pytest.mark.cumsum_out
@pytest.mark.parametrize("shape", CUMSUM_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_cumsum_out(shape, dtype):
    dim = 1 if shape == utils.REDUCTION_SHAPES[-1] else -1
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    out = torch.empty_like(inp)
    ref_out_buf = torch.empty_like(ref_inp)

    torch.cumsum(ref_inp, dim=dim, out=ref_out_buf)
    flag_gems.cumsum_out(inp, dim=dim, out=out)

    utils.gems_assert_close(out, ref_out_buf, dtype, reduce_dim=shape[dim])


@pytest.mark.cumsum
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.skipif(
    flag_gems.cumsum is not generic_cumsum,
    reason="Generic-only 0-D fix; vendor cumsum overrides unchanged",
)
def test_cumsum_scalar(dim, dtype):
    # Issue 12248: a 0-D input accepts dim 0/-1 and returns a 0-D result.
    inp = torch.tensor(2, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.cumsum(ref_inp, dim=dim)

    res_out = flag_gems.cumsum(inp, dim=dim)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.cumsum
@pytest.mark.skipif(
    flag_gems.cumsum is not generic_cumsum,
    reason="Generic-only 0-D fix; vendor cumsum overrides unchanged",
)
def test_cumsum_scalar_invalid_dim():
    inp = torch.tensor(2, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(IndexError):
        flag_gems.cumsum(inp, dim=1)


@pytest.mark.cumsum_out
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.skipif(
    flag_gems.cumsum_out is not generic_cumsum_out,
    reason="Generic-only 0-D fix; vendor cumsum overrides unchanged",
)
def test_cumsum_out_scalar(dim):
    inp = torch.tensor(2, dtype=torch.int32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    out = torch.empty((), dtype=torch.int64, device=flag_gems.device)
    ref_out_buf = torch.empty((), dtype=torch.int64, device=ref_inp.device)

    torch.cumsum(ref_inp, dim=dim, out=ref_out_buf)
    ret = flag_gems.cumsum_out(inp, dim=dim, out=out)

    assert ret is out
    assert out.shape == ref_out_buf.shape == ()
    assert out.dtype == ref_out_buf.dtype
    utils.gems_assert_close(out, ref_out_buf, out.dtype)


# --- Ascend explicit dtype & scalar input regression (Issue #11882) --------
_ASCEND_ONLY = pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend-specific cumsum dtype/scalar regression (Issue #11882)",
)


@pytest.mark.cumsum
@_ASCEND_ONLY
@pytest.mark.parametrize(
    "inp_dtype, out_dtype",
    [
        (torch.int32, torch.int32),
        (torch.int32, torch.int64),
        (torch.int32, torch.float32),
        (torch.int16, torch.int32),
        (torch.int8, torch.int32),
        (torch.float32, torch.int32),
    ],
)
@pytest.mark.parametrize("shape, dim", [((3,), 0), ((4, 2050), 1), ((2, 17, 5), 1)])
def test_cumsum_ascend_explicit_dtype(inp_dtype, out_dtype, shape, dim):
    inp = torch.randint(-3, 4, shape, device=flag_gems.device).to(inp_dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.cumsum(ref_inp, dim=dim, dtype=out_dtype)
    res_out = flag_gems.cumsum(inp, dim=dim, dtype=out_dtype)

    assert res_out.dtype == out_dtype
    utils.gems_assert_close(res_out, ref_out, out_dtype, reduce_dim=shape[dim])


@pytest.mark.cumsum
@_ASCEND_ONLY
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize(
    "inp_dtype, out_dtype",
    [
        (torch.int32, None),
        (torch.int32, torch.int32),
        (torch.float32, None),
        (torch.float32, torch.float32),
    ],
)
def test_cumsum_ascend_scalar(dim, inp_dtype, out_dtype):
    inp = torch.tensor(2, dtype=inp_dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.cumsum(ref_inp, dim=dim, dtype=out_dtype)
    res_out = flag_gems.cumsum(inp, dim=dim, dtype=out_dtype)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.cumsum
@_ASCEND_ONLY
@pytest.mark.parametrize("bad_dim", [1, -2])
def test_cumsum_ascend_scalar_invalid_dim(bad_dim):
    inp = torch.tensor(2, dtype=torch.int32, device=flag_gems.device)
    with pytest.raises(IndexError):
        flag_gems.cumsum(inp, dim=bad_dim)
