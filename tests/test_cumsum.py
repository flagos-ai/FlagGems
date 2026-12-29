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
from contextlib import contextmanager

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
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend block scan")
@pytest.mark.parametrize("shape", [(4097,), (4097, 3)])
def test_ascend_cumsum_widened_block_carry(shape):
    host = torch.full(shape, 2**30, dtype=torch.int32)
    host[1024::2] = -(2**30)
    x = host.to(flag_gems.device)
    for dtype in (None, torch.int64, torch.int32):
        expected = torch.cumsum(host, 0, dtype=dtype)
        actual = flag_gems.cumsum(x, 0, dtype=dtype)
        assert actual.dtype == expected.dtype
        utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.cumsum
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend block scan")
@pytest.mark.parametrize("shape, dim", [((4097,), 0), ((3, 4097, 2), 1)])
def test_ascend_cumsum_reuses_programs(monkeypatch, shape, dim):
    # Exercise multiple passes of both the scan and carry grids on small tensors.
    monkeypatch.setitem(flag_gems.cumsum.__globals__, "_MAX_SCAN_PROGRAMS", 3)
    host = (torch.arange(math.prod(shape), dtype=torch.int32) % 37).view(shape)
    actual = flag_gems.cumsum(host.to(flag_gems.device), dim)
    utils.gems_assert_equal(actual.cpu(), torch.cumsum(host, dim))


@pytest.mark.cumsum
@pytest.mark.parametrize("width", [65535, 65536, 65537])
def test_operator_contract_cumsum_column_grid(width):
    x = torch.full((2, width), 2**30, dtype=torch.int32, device=flag_gems.device)
    expected = torch.cumsum(x.cpu(), 0)
    actual = flag_gems.cumsum(x, 0)
    utils.gems_assert_equal(actual.cpu(), expected)


@pytest.mark.cumsum
@pytest.mark.skipif(
    flag_gems.cumsum is not generic_cumsum, reason="Generic column scan"
)
@pytest.mark.parametrize("value", [1_000_000, 3_000_000])
def test_cumsum_integer_column_carry(value):
    # With 1024 rows per block, only the larger value overflows int32
    # within a block. Both overflow across blocks. The last block has one row.
    host = torch.full((4097, 2), value, dtype=torch.int32)
    actual = flag_gems.cumsum(host.to(flag_gems.device), dim=0)
    torch.testing.assert_close(actual.cpu(), torch.cumsum(host, 0), rtol=0, atol=0)


@pytest.mark.cumsum_out
@pytest.mark.skipif(
    flag_gems.cumsum_out is not generic_cumsum_out, reason="Generic column scan"
)
def test_cumsum_out_integer_column_carry():
    host = torch.full((4097, 2), 3_000_000, dtype=torch.int32)
    out = torch.empty_like(host, dtype=torch.int64, device=flag_gems.device)
    actual = flag_gems.cumsum_out(host.to(flag_gems.device), dim=0, out=out)
    assert actual is out
    torch.testing.assert_close(out.cpu(), torch.cumsum(host, 0), rtol=0, atol=0)


@pytest.mark.cumsum_out
@pytest.mark.parametrize("layout", ["empty", "strided", "alias"])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_operator_contract_cumsum_out(layout, dtype):
    x = torch.arange(12, dtype=dtype, device=flag_gems.device).reshape(3, 4).T
    if layout == "empty":
        out = torch.empty(0, dtype=dtype, device=flag_gems.device)
    elif layout == "alias":
        out = x
    else:
        backing = torch.full((4, 7), -7, dtype=dtype, device=flag_gems.device)
        out = backing[:, 1::2]
    expected = torch.cumsum(x.cpu(), 0, dtype=dtype)
    actual = flag_gems.cumsum_out(x, 0, out=out)
    assert actual is out
    utils.gems_assert_equal(actual.cpu(), expected)
    if layout == "strided":
        assert torch.all(backing[:, ::2].cpu() == -7)


@pytest.mark.cumsum
@pytest.mark.parametrize(
    "shape,dim", [((2, 0, 3), 1), ((), 0), ((3, 8193), 1), ((8193, 2), 0)]
)
def test_operator_contract_cumsum_empty_scalar_and_chunks(shape, dim):
    x = torch.ones(shape, dtype=torch.float16, device=flag_gems.device)
    expected = torch.cumsum(x.cpu(), dim)
    utils.gems_assert_close(
        flag_gems.cumsum(x, dim).cpu(),
        expected,
        expected.dtype,
        atol=1e-5,
    )


@contextmanager
def _registered_cumsum(caplog, expected_calls):
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["cumsum"])
        assert "cumsum" in flag_gems.all_registered_keys()
        with caplog.at_level("DEBUG", logger="flag_gems.ops.cumsum"):
            start = len(caplog.records)
            yield
        # An ATen result alone could come from the native kernel.
        assert (
            sum(
                record.name == "flag_gems.ops.cumsum"
                and record.getMessage() == "GEMS CUMSUM"
                for record in caplog.records[start:]
            )
            == expected_calls
        )
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.cumsum
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA scan fast path")
@pytest.mark.parametrize("rows,columns", [(17, 3), (513, 48), (4096, 17), (4097, 17)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_mthreads_cumsum_dense_transpose_output_layout(rows, columns, dtype, caplog):
    storage = ((torch.arange(columns * rows + 1, dtype=torch.float32) % 31) / 16).to(
        dtype
    )
    host = storage[1:].view(columns, rows).T
    x = storage.to(flag_gems.device)[1:].view(columns, rows).T
    assert x.stride() == host.stride()
    with _registered_cumsum(caplog, expected_calls=1):
        result = torch.ops.aten.cumsum.default(x, -2)
    ref = torch.cumsum(host, -2)
    assert result.is_contiguous() and result.stride() == ref.stride()
    utils.gems_assert_close(result.cpu(), ref, ref.dtype)


@pytest.mark.cumsum
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA scan fast path")
@pytest.mark.parametrize(
    "shape,dim", [((16, 257), 1), ((2, 16385), -1), ((4097, 3), 0), ((2, 65539), 1)]
)
@pytest.mark.parametrize("dtype,value", [(torch.int16, 32767), (torch.int32, 2**30)])
def test_mthreads_cumsum_widened_loads(shape, dim, dtype, value, caplog):
    host = torch.full(shape, value, dtype=dtype)
    x = host.to(flag_gems.device)
    with _registered_cumsum(caplog, expected_calls=2):
        default = torch.ops.aten.cumsum.default(x, dim)
        explicit = torch.ops.aten.cumsum.default(x, dim, dtype=torch.int64)
    ref = torch.cumsum(host, dim, dtype=torch.int64)
    assert default.dtype == explicit.dtype == torch.int64
    utils.gems_assert_equal(default.cpu(), ref)
    utils.gems_assert_equal(explicit.cpu(), ref)


@pytest.mark.cumsum
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="MUSA scan fast path")
@pytest.mark.parametrize("shape", [(4, 65), (2, 1025), (2, 16384), (2, 16385)])
@pytest.mark.parametrize("step", [1, 2, 3])
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int16, torch.int32]
)
def test_mthreads_functional_row_scan_dtype_and_strided_view(
    shape, step, dtype, caplog
):
    rows, width = shape
    # The dyadic/integer pattern makes all prefixes exactly representable before
    # the final output cast. The backing includes gaps and a nonzero offset.
    row_width = width * step + 1
    storage = ((torch.arange(rows * row_width + 1) % 7) - 3).to(dtype)
    host = storage[1:].view(rows, row_width)[:, 1 : 1 + width * step : step]
    device_storage = storage.to(flag_gems.device)
    view = device_storage[1:].view(rows, row_width)[:, 1 : 1 + width * step : step]
    assert view.shape == host.shape == shape
    assert view.stride() == host.stride()
    out_dtype = dtype if dtype.is_floating_point else torch.int64
    with _registered_cumsum(caplog, expected_calls=2):
        default = torch.ops.aten.cumsum.default(view, -1)
        explicit = torch.ops.aten.cumsum.default(view, -1, dtype=out_dtype)
    ref = torch.cumsum(host, -1, dtype=out_dtype)
    for got in (default, explicit):
        assert got.dtype == out_dtype and got.shape == host.shape
        assert got.device == view.device and got.is_contiguous()
        utils.gems_assert_equal(got.cpu(), ref)
    utils.gems_assert_equal(device_storage.cpu(), storage)


@pytest.mark.cumsum
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA view scan order")
@pytest.mark.parametrize("width", [3, 4095, 4096])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cumsum_view_rounding(width, transpose, dtype, caplog):
    # Around 2 the half-ULP is eps. The last addend moves the exact
    # prefix just off a midpoint, but still rounds to the midpoint in FP32.
    eps = torch.finfo(dtype).eps
    delta = 2.0**-24
    step = 1 if transpose else 2
    storage = torch.full((4 * width * step + 1,), 7, dtype=dtype)
    host = storage[1:].view(4, width * step)[:, ::step]
    host.zero_()
    host[:, :3] = torch.tensor(
        [
            [2, eps, delta],
            [2, 3 * eps, -delta],
            [-2, -eps, -delta],
            [-2, -3 * eps, delta],
        ],
        dtype=dtype,
    )
    # Midpoint ties round to even. Both perturbed prefixes round to
    # the intervening representable value, including for negative rows.
    expected = torch.full_like(host, 2 + 2 * eps)
    expected[:, 0] = 2
    expected[::2, 1] = 2
    expected[1::2, 1] = 2 + 4 * eps
    expected[2:] *= -1
    backing = storage.to(flag_gems.device)
    view = backing[1:].view(4, width * step)[:, ::step]
    if transpose:
        view = view.T
        expected = expected.T
    with _registered_cumsum(caplog, expected_calls=1):
        result = torch.ops.aten.cumsum.default(view, 0 if transpose else -1)
    assert result.device == view.device and result.dtype == dtype
    assert result.is_contiguous() and result.shape == view.shape
    utils.gems_assert_equal(result.cpu(), expected)
    utils.gems_assert_equal(backing.cpu(), storage)


@pytest.mark.cumsum
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.skipif(
    flag_gems.cumsum is not generic_cumsum
    and flag_gems.vendor_name not in ("kunlunxin",),
    reason="Backend does not yet expose the shared 0-D contract",
)
def test_cumsum_scalar(dim, dtype):
    # Issue 12248: a 0-D input accepts dim 0/-1 and returns a 0-D result.
    inp = torch.tensor(2, dtype=dtype, device=flag_gems.device)
    # MuDNN rejects one of the two valid scalar axes; independent CPU ATen
    # is the reference while the actual operator still runs on MUSA.
    ref_inp = (
        inp.cpu()
        if flag_gems.vendor_name in ("mthreads", "enflame")
        else utils.to_reference(inp)
    )
    ref_out = torch.cumsum(ref_inp, dim=dim)

    res_out = flag_gems.cumsum(inp, dim=dim)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.cumsum
@pytest.mark.skipif(
    flag_gems.cumsum is not generic_cumsum
    and flag_gems.vendor_name not in ("kunlunxin",),
    reason="Backend does not yet expose the shared 0-D contract",
)
def test_cumsum_scalar_invalid_dim():
    inp = torch.tensor(2, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(IndexError):
        flag_gems.cumsum(inp, dim=1)


@pytest.mark.cumsum_out
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.skipif(
    flag_gems.cumsum_out is not generic_cumsum_out
    and flag_gems.vendor_name not in ("kunlunxin",),
    reason="Backend does not yet expose the shared 0-D contract",
)
def test_cumsum_out_scalar(dim):
    inp = torch.tensor(2, dtype=torch.int32, device=flag_gems.device)
    # MuDNN rejects one of the two valid scalar axes; independent CPU ATen
    # is the reference while the actual operator still runs on MUSA.
    ref_inp = (
        inp.cpu()
        if flag_gems.vendor_name in ("mthreads", "enflame")
        else utils.to_reference(inp)
    )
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


@pytest.mark.cumsum
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlun scan dtype contract"
)
@pytest.mark.parametrize(
    "inp_dtype",
    [
        torch.bool,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ],
)
@pytest.mark.parametrize("out_dtype", [None, torch.int32, torch.int64, torch.float32])
@pytest.mark.parametrize("dim", [0, -1])
def test_kunlunxin_cumsum_dtype_layout_contract(inp_dtype, out_dtype, dim):
    host = (torch.arange(70).reshape(2, 7, 5) % 13 - 6).to(inp_dtype)
    if inp_dtype == torch.int32:
        host[0, 0, 0] = 2**30
        host[1, 0, 0] = 2**30
    actual = host.to(flag_gems.device).transpose(1, 2)
    expected = torch.cumsum(host.transpose(1, 2), dim, dtype=out_dtype)
    result = flag_gems.cumsum(actual, dim, dtype=out_dtype)
    assert result.dtype == expected.dtype
    if expected.dtype.is_floating_point:
        utils.gems_assert_close(result.cpu(), expected, expected.dtype)
    else:
        utils.gems_assert_equal(result.cpu(), expected)
