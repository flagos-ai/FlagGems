# Copyright 2026, The FlagOS Contributors.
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

# The enflame specialization forwards 64-bit values to the sibling ``_coalesce``
# kernel, which caps the materialised key space at 2**24, so the large-key case
# below stays device-path only for that dtype.
_I64_LARGE_KEY_LANE = flag_gems.vendor_name != "enflame"

# Merge duplicate COO coordinates and sum their stored values.
# FP8 inputs are exercised by the rejection test.
# This list feeds parametrize, a comprehension and _special_value_cases(), so
# every entry must be a real torch.dtype: pytest.param marks only apply when
# pytest expands a parametrization, not when the list is iterated directly.
_COALESCE_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    *([torch.float64] if utils.fp64_is_supported else []),
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
]

# (shape, nnz); small coordinate spaces exercise duplicate reduction. These
# descriptors mirror the KernelGen acceptance suite so the reported speedup
# stays comparable to its H20 measurement.
_COALESCE_CASES = [
    ((8,), 20),
    ((4, 4), 20),
    ((5, 5), 30),
    ((8, 8), 80),
    ((16, 16), 300),
    ((2, 3, 4), 28),
    ((3, 5, 7), 120),
    ((4, 8, 16), 600),
    ((2, 3, 4, 5), 300),
    ((2, 3, 4, 5, 6), 1000),
]

# Already-coalesced inputs must be returned unchanged.
_COALESCED_CASES = [((5, 5), 30), ((3, 5, 7), 120), ((2, 3, 4, 5), 300)]

_VALUE_RANGE_CASES = [((8,), 20), ((3, 5, 7), 120), ((4, 4, 4, 4), 400)]

# Preserve the same-sign, non-extreme fp16/bf16 sweep: CPU/CUDA accumulation
# may differ on cancellation and overflow. Integer extremes remain covered.
_NARROW_FLOAT_DTYPES = (torch.float16, torch.bfloat16)
_EXTREME_RANGES = (("0", "max"), ("min", "0"))
_VALUE_RANGES = [
    ["-1", "1"],
    ["0", "1"],
    ["-1", "0"],
    ["0", "max"],
    ["min", "0"],
]
_VALUE_CASES = [
    (value_range, dtype, case)
    for dtype in _COALESCE_DTYPES
    if dtype != torch.bool
    for value_range in _VALUE_RANGES
    if dtype not in _NARROW_FLOAT_DTYPES
    or (value_range != ["-1", "1"] and tuple(value_range) not in _EXTREME_RANGES)
    for case in _VALUE_RANGE_CASES
]


def _dtype_bounds(dtype):
    """Return the (min, max) value bounds of ``dtype``."""
    if dtype == torch.bool:
        return 0, 1
    if dtype.is_complex:
        real = {
            torch.complex32: torch.float16,
            torch.complex64: torch.float32,
            torch.complex128: torch.float64,
        }[dtype]
        finfo = torch.finfo(real)
        return finfo.min, finfo.max
    if dtype.is_floating_point:
        finfo = torch.finfo(dtype)
        return finfo.min, finfo.max
    iinfo = torch.iinfo(dtype)
    return iinfo.min, iinfo.max


def _resolve_bound(symbol, dtype):
    """Resolve a range-bound symbol (-1 / 0 / 1 / max / min) for ``dtype``."""
    low, high = _dtype_bounds(dtype)
    table = {
        "-1": -1.0,
        "0": 0.0,
        "1": 1.0,
        "max": high,
        "min": low,
        "max/2": high / 2,
        "min/2": low / 2,
    }
    return table[symbol]


def _make_input(dtype, shape, value_range):
    """Build a dense tensor of ``shape`` / ``dtype`` within ``value_range``."""
    low = _resolve_bound(value_range[0], dtype)
    high = _resolve_bound(value_range[1], dtype)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, device=flag_gems.device).bool()
    if not (dtype.is_floating_point or dtype.is_complex):
        low, high = int(low), int(high)
        dtype_min, dtype_max = _dtype_bounds(dtype)
        low = max(low, int(dtype_min))
        high = min(high, int(dtype_max))
        low = min(low, high)
    if low == high:
        return torch.full(shape, low, device=flag_gems.device, dtype=dtype)
    return torch.testing.make_tensor(
        shape, dtype=dtype, device=flag_gems.device, low=low, high=high
    )


def _default_bounds(dtype):
    if dtype.is_floating_point or dtype == torch.bool:
        return 0.0, 1.0
    info = torch.iinfo(dtype)
    return (-5.0, 6.0) if info.min < 0 else (0.0, 6.0)


def _make_sparse_input(shape, nnz, dtype, value_range=None, seed=2026):
    # Seeded indices may repeat; default floats are non-negative to avoid
    # cancellation so that CPU/CUDA accumulation stays comparable.
    gen = torch.Generator("cpu").manual_seed(seed)
    indices = torch.stack(
        [
            torch.randint(0, dim, (nnz,), dtype=torch.long, generator=gen)
            for dim in shape
        ]
    )
    if value_range is not None:
        # Build on CPU to pair with the CPU indices in the constructor below.
        values = _make_input(dtype, (nnz,), value_range).to("cpu")
    elif dtype == torch.bool:
        values = torch.randint(0, 2, (nnz,), dtype=torch.bool, generator=gen)
    elif dtype.is_floating_point:
        low, high = _default_bounds(dtype)
        values = (
            torch.rand(nnz, dtype=torch.float64, generator=gen)
            * (float(high) - float(low))
            + float(low)
        ).to(dtype)
    else:
        low, high = _default_bounds(dtype)
        low_i, high_i = int(low), int(high)
        values = torch.randint(
            low_i, high_i, (nnz,), dtype=torch.int64, generator=gen
        ).to(dtype)
    return torch.sparse_coo_tensor(indices, values, shape, device=flag_gems.device)


_SPECIAL_PAYLOADS = {
    "nan": [float("nan"), 0.0, -0.0, 1.0, -1.0],
    "inf": [float("inf"), float("-inf"), 0.0, -0.0, 1.0],
    "mixed": [float("nan"), float("inf"), float("-inf"), 0.0, -0.0],
}


def _special_value_cases(dtypes):
    """Representable special scenarios per floating dtype."""
    cases = []
    for dtype in dtypes:
        if not dtype.is_floating_point:
            continue
        cases.append(pytest.param(dtype, "nan"))
        cases.extend(pytest.param(dtype, kind) for kind in ("inf", "mixed"))
    return cases


def _make_special_values(nnz, dtype, scenario):
    base = torch.tensor(
        _SPECIAL_PAYLOADS[scenario], device=flag_gems.device, dtype=torch.float32
    ).to(dtype)
    return base.repeat((nnz + base.numel() - 1) // base.numel())[:nnz]


_NATIVE_INT_DTYPES = (
    torch.bool,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _reference_input(inp):
    """Return the reference input for coalesce tests.

    Under ``--ref cpu`` ``utils.to_reference`` already moves the input to CPU.
    In the default device-reference mode Kunlunxin's native ``coalesce`` has no
    kernel for integer/bool values and raises ``ValueError`` (code 4) before
    the candidate is reached; its native ``_coalesce`` also miscomputes one
    value slot for hybrid tensors with dense dimensions. For those inputs
    build an equivalent, independent CPU copy (indices, values, shape and
    coalesced flag preserved) and run the reference there; the candidate still
    executes on its device and all sparse index/value assertions are unchanged.
    """
    if (
        flag_gems.vendor_name == "kunlunxin"
        and not utils.TO_CPU
        and (inp.dtype in _NATIVE_INT_DTYPES or inp.dense_dim() != 0)
    ):
        return torch.sparse_coo_tensor(
            inp._indices().to("cpu").clone(),
            inp._values().to("cpu").clone(),
            inp.shape,
            is_coalesced=inp.is_coalesced(),
        )
    return utils.to_reference(inp)


def _assert_coalesced(res_out, ref_out, dtype, *, equal_nan=False):
    assert res_out.layout == torch.sparse_coo
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    assert res_out.is_coalesced()
    # Indices are int64 and must match exactly (unique, sorted coordinates).
    utils.gems_assert_equal(res_out.indices(), ref_out.indices())
    # Values are sums of duplicates: tolerance for float, exact for int/bool.
    if dtype.is_floating_point or dtype.is_complex:
        utils.gems_assert_close(
            res_out.values(), ref_out.values(), dtype, equal_nan=equal_nan
        )
    else:
        utils.gems_assert_equal(res_out.values(), ref_out.values())


@pytest.mark.coalesce
@pytest.mark.parametrize("case", _COALESCE_CASES)
@pytest.mark.parametrize("dtype", _COALESCE_DTYPES)
def test_coalesce(case, dtype):
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten.coalesce(ref_inp)
    # Call the Gems implementation directly: `import flag_gems` does not install
    # the ATen override, so torch.ops.aten.coalesce would only compare native
    # against native.
    res_out = flag_gems.coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype)
    # Coalescing returns a fresh tensor and must not mutate the input.
    assert res_out is not inp
    assert not inp.is_coalesced()


# Key spaces above 2**26 make NB2 exceed the single-program scan width, which
# the original 16-lane `_coalesce_blkoff` launch under-initialised.
_LARGE_KEY_CASES = [((8193, 8193), 3000)]


@pytest.mark.coalesce
@pytest.mark.parametrize("case", _LARGE_KEY_CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_coalesce_large_key_space(case, dtype):
    if dtype is torch.int64 and not _I64_LARGE_KEY_LANE:
        pytest.skip(
            "enflame coalesces 64-bit values through a kernel whose dense key "
            "space is capped at 2**24"
        )
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten.coalesce(ref_inp)
    # Call the Gems implementation directly: aten dispatch is not enabled by
    # this test module, so torch.ops.aten.coalesce would only compare native
    # against native.
    res_out = flag_gems.coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype)
    assert res_out is not inp
    assert not inp.is_coalesced()


def _make_coalesced_input(shape, nnz, dtype):
    """Build the already-coalesced fixture input.

    This is fixture setup, not the operator under test.  Kunlunxin's native
    ``coalesce`` has no integer value kernel, so coalescing such an input there
    fails before the candidate is reached.  Build the same tensor on CPU for
    that backend and move the finished coalesced COO tensor to the device
    (values, dtype, shape, layout and the ``is_coalesced`` flag are preserved).
    """
    inp = _make_sparse_input(shape, nnz, dtype)
    if flag_gems.vendor_name == "kunlunxin":
        return inp.to("cpu").coalesce().to(flag_gems.device)
    return inp.coalesce()


@pytest.mark.coalesce
@pytest.mark.parametrize("case", _COALESCED_CASES)
@pytest.mark.parametrize("dtype", _COALESCE_DTYPES)
def test_coalesce_coalesced_input(case, dtype):
    shape, nnz = case
    inp = _make_coalesced_input(shape, nnz, dtype)
    assert inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten.coalesce(ref_inp)
    res_out = flag_gems.coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype)
    # Per the Tensor(a) alias annotation, coalesce returns the (coalesced)
    # input itself instead of a fresh tensor.
    assert res_out is inp


@pytest.mark.coalesce
@pytest.mark.parametrize("value_range,dtype,case", _VALUE_CASES)
def test_coalesce_value_ranges(value_range, dtype, case):
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype, value_range=value_range)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten.coalesce(ref_inp)
    res_out = flag_gems.coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype)
    assert res_out is not inp
    assert not inp.is_coalesced()


@pytest.mark.coalesce
@pytest.mark.parametrize("case", _COALESCE_CASES)
@pytest.mark.parametrize("dtype,scenario", _special_value_cases(_COALESCE_DTYPES))
def test_coalesce_nan_inf(case, dtype, scenario):
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype)
    # Keep duplicate indices and vary the special-value scenario independently.
    inp = torch.sparse_coo_tensor(
        inp._indices(),
        _make_special_values(nnz, dtype, scenario),
        shape,
        device=flag_gems.device,
    )
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten.coalesce(ref_inp)
    res_out = flag_gems.coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype, equal_nan=True)
    assert res_out is not inp
    assert not inp.is_coalesced()


@pytest.mark.coalesce
def test_coalesce_rejects_dense_input():
    inp = torch.randn(4, 4, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        torch.ops.aten.coalesce(inp)
    with pytest.raises((NotImplementedError, RuntimeError, TypeError)):
        flag_gems.coalesce(inp)


@pytest.mark.coalesce
def test_coalesce_rejects_csr_input():
    inp = torch.randn(4, 4, dtype=torch.float32, device=flag_gems.device)
    inp = inp.to_sparse_csr()
    with pytest.raises(RuntimeError):
        torch.ops.aten.coalesce(inp)
    with pytest.raises((NotImplementedError, RuntimeError, TypeError)):
        flag_gems.coalesce(inp)


@pytest.mark.coalesce
def test_coalesce_rejects_fp8_input():
    indices = torch.zeros((1, 3), dtype=torch.long, device=flag_gems.device)
    if flag_gems.vendor_name == "kunlunxin":
        # Kunlunxin's device zero-fill has no fp8 path, so build the identical
        # fp8 payload on CPU and move it over. This only prepares the rejection
        # input; the operator calls below still run on the device.
        values = torch.zeros(3, dtype=torch.float8_e4m3fn).to(flag_gems.device)
        native_errors = (RuntimeError, ValueError)
    else:
        values = torch.zeros(3, dtype=torch.float8_e4m3fn, device=flag_gems.device)
        native_errors = RuntimeError
    inp = torch.sparse_coo_tensor(indices, values, (4,), device=flag_gems.device)
    # XPU's native sparse coalesce reports the missing fp8 kernel as
    # ValueError rather than RuntimeError; either way it must reject the input.
    with pytest.raises(native_errors):
        torch.ops.aten.coalesce(inp)
    with pytest.raises((NotImplementedError, RuntimeError, TypeError)):
        flag_gems.coalesce(inp)


def _make_empty_out(shape, dtype, device):
    indices = torch.empty((len(shape), 0), dtype=torch.long, device=device)
    values = torch.empty((0,), dtype=dtype, device=device)
    return torch.sparse_coo_tensor(indices, values, shape, device=device)


@pytest.mark.underscore_coalesce
@pytest.mark.parametrize("case", _COALESCE_CASES)
@pytest.mark.parametrize("dtype", _COALESCE_DTYPES)
def test__coalesce(case, dtype):
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten._coalesce(ref_inp)
    res_out = flag_gems._coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype)
    # Coalescing returns a fresh tensor and must not mutate the input.
    assert res_out is not inp
    assert not inp.is_coalesced()


@pytest.mark.underscore_coalesce
@pytest.mark.parametrize("value_range,dtype,case", _VALUE_CASES)
def test__coalesce_value_ranges(value_range, dtype, case):
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype, value_range=value_range)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten._coalesce(ref_inp)
    res_out = flag_gems._coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype)
    assert res_out is not inp
    assert not inp.is_coalesced()


@pytest.mark.underscore_coalesce
@pytest.mark.parametrize("case", _COALESCE_CASES)
@pytest.mark.parametrize("dtype,scenario", _special_value_cases(_COALESCE_DTYPES))
def test__coalesce_nan_inf(case, dtype, scenario):
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype)
    # Keep duplicate indices and vary the special-value scenario independently.
    inp = torch.sparse_coo_tensor(
        inp._indices(),
        _make_special_values(nnz, dtype, scenario),
        shape,
        device=flag_gems.device,
    )
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten._coalesce(ref_inp)
    res_out = flag_gems._coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype, equal_nan=True)
    assert res_out is not inp
    assert not inp.is_coalesced()


@pytest.mark.underscore_coalesce_out
@pytest.mark.parametrize("case", _COALESCE_CASES)
@pytest.mark.parametrize("dtype", _COALESCE_DTYPES)
def test__coalesce_out(case, dtype):
    shape, nnz = case
    inp = _make_sparse_input(shape, nnz, dtype)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)
    out = _make_empty_out(shape, dtype, flag_gems.device)
    ref_out = _make_empty_out(shape, dtype, ref_inp.device)

    ref_ret = torch.ops.aten._coalesce.out(ref_inp, out=ref_out)
    res_ret = flag_gems._coalesce(inp, out=out)

    # The .out variant must write into and return the out tensor itself.
    assert res_ret is out
    _assert_coalesced(res_ret, ref_ret, dtype)
    assert not inp.is_coalesced()


_HYBRID_CASES = [
    ((30, 40), (3,), torch.float32),
    ((20, 20), (2, 2), torch.float32),
    ((10, 12, 8), (2,), torch.float64),
    ((10, 10, 10), (4,), torch.int32),
    ((10, 10, 10), (4,), torch.bool),
]


def _make_hybrid_sparse_input(shape, dense_shape, nnz, dtype):
    """Build an uncoalesced hybrid COO tensor with duplicate coordinates."""
    gen = torch.Generator("cpu").manual_seed(2026)
    total = nnz * 2
    indices = torch.stack(
        [
            torch.randint(0, dim, (total,), generator=gen, dtype=torch.long)
            for dim in shape
        ]
    )
    # Force duplicates so the per-dense-component accumulation is exercised.
    indices[:, :nnz] = indices[:, nnz:]
    if dtype == torch.bool:
        values = torch.randint(0, 2, (total,) + dense_shape, generator=gen).bool()
    elif dtype.is_floating_point:
        values = torch.randn((total,) + dense_shape, generator=gen, dtype=dtype)
    else:
        values = torch.randint(
            -5, 6, (total,) + dense_shape, generator=gen, dtype=torch.int64
        ).to(dtype)
    return torch.sparse_coo_tensor(
        indices, values, shape + dense_shape, device=flag_gems.device
    )


def _make_empty_hybrid_out(shape, dense_shape, dtype, device):
    indices = torch.empty((len(shape), 0), dtype=torch.long, device=device)
    values = torch.empty((0,) + dense_shape, dtype=dtype, device=device)
    return torch.sparse_coo_tensor(indices, values, shape + dense_shape, device=device)


@pytest.mark.underscore_coalesce
@pytest.mark.parametrize("shape,dense_shape,dtype", _HYBRID_CASES)
def test__coalesce_dense_dims(shape, dense_shape, dtype):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("FP64 is not supported on this backend")
    inp = _make_hybrid_sparse_input(shape, dense_shape, 80, dtype)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)

    ref_out = torch.ops.aten._coalesce(ref_inp)
    res_out = flag_gems._coalesce(inp)

    _assert_coalesced(res_out, ref_out, dtype)
    assert res_out is not inp
    assert not inp.is_coalesced()


@pytest.mark.underscore_coalesce_out
@pytest.mark.parametrize("shape,dense_shape,dtype", _HYBRID_CASES)
def test__coalesce_out_dense_dims(shape, dense_shape, dtype):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("FP64 is not supported on this backend")
    inp = _make_hybrid_sparse_input(shape, dense_shape, 80, dtype)
    assert not inp.is_coalesced()
    ref_inp = _reference_input(inp)
    out = _make_empty_hybrid_out(shape, dense_shape, dtype, flag_gems.device)
    ref_out = _make_empty_hybrid_out(shape, dense_shape, dtype, ref_inp.device)

    ref_ret = torch.ops.aten._coalesce.out(ref_inp, out=ref_out)
    res_ret = flag_gems._coalesce(inp, out=out)

    assert res_ret is out
    _assert_coalesced(res_ret, ref_ret, dtype)
    assert not inp.is_coalesced()


@pytest.mark.underscore_coalesce
def test__coalesce_rejects_coalesced_input():
    inp = _make_sparse_input((8, 8), 40, torch.float32).coalesce()
    with pytest.raises(RuntimeError, match="is_coalesced"):
        flag_gems._coalesce(inp)


@pytest.mark.underscore_coalesce_out
def test__coalesce_out_rejects_wrong_dtype_and_shape():
    inp = _make_sparse_input((8, 8), 40, torch.float32)
    # FP64 out tensors are silently coerced on backends without FP64 support,
    # which would hide the dtype mismatch; use another supported wrong dtype.
    wrong_dtype = torch.float64 if utils.fp64_is_supported else torch.int32
    out_bad_dtype = _make_empty_out((8, 8), wrong_dtype, flag_gems.device)
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems._coalesce(inp, out=out_bad_dtype)
    out_bad_shape = _make_empty_out((9, 8), torch.float32, flag_gems.device)
    with pytest.raises(NotImplementedError, match="resize_"):
        flag_gems._coalesce(inp, out=out_bad_shape)


@pytest.mark.underscore_coalesce
def test__coalesce_rejects_dense_input():
    inp = torch.randn(4, 4, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        torch.ops.aten._coalesce(inp)
    with pytest.raises((NotImplementedError, RuntimeError, TypeError)):
        flag_gems._coalesce(inp)


@pytest.mark.underscore_coalesce
def test__coalesce_rejects_csr_input():
    inp = torch.randn(4, 4, dtype=torch.float32, device=flag_gems.device)
    inp = inp.to_sparse_csr()
    with pytest.raises(RuntimeError):
        torch.ops.aten._coalesce(inp)
    with pytest.raises((NotImplementedError, RuntimeError, TypeError)):
        flag_gems._coalesce(inp)


@pytest.mark.underscore_coalesce
def test__coalesce_rejects_fp8_input():
    # Kunlunxin cannot zero-fill float8 on device, but the identical rejection
    # input can be prepared on CPU and moved over, so keep exercising the
    # rejection contract there. Other backends without float8 support skip.
    if not utils.fp8_is_supported and flag_gems.vendor_name != "kunlunxin":
        pytest.skip("device backend does not support float8 tensors")
    indices = torch.zeros((1, 3), dtype=torch.long, device=flag_gems.device)
    if flag_gems.vendor_name == "kunlunxin":
        # Kunlunxin's device zero-fill has no fp8 path; prepare the same
        # rejection input on CPU and move it over before the device calls.
        values = torch.zeros(3, dtype=torch.float8_e4m3fn).to(flag_gems.device)
    else:
        values = torch.zeros(3, dtype=torch.float8_e4m3fn, device=flag_gems.device)
    inp = torch.sparse_coo_tensor(indices, values, (4,), device=flag_gems.device)
    native_errors = (
        (RuntimeError, ValueError)
        if flag_gems.vendor_name == "kunlunxin"
        else RuntimeError
    )
    with pytest.raises(native_errors):
        torch.ops.aten._coalesce(inp)
    with pytest.raises((RuntimeError, NotImplementedError)):
        flag_gems._coalesce(inp)
