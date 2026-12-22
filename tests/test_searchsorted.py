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

SEARCHSORTED_DTYPES = list(
    dict.fromkeys(
        utils.ALL_FLOAT_DTYPES + utils.ALL_INT_DTYPES + [torch.int8, torch.uint8]
    )
)
if cfg.QUICK_MODE:
    SIDE_CASES = [(False, None), (False, "right")]
else:
    SIDE_CASES = [(False, None), (True, None), (False, "left"), (False, "right")]

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend" and not utils.TO_CPU,
    reason="Ascend native torch.searchsorted reference has dtype and side/right semantic gaps; run with --ref cpu.",
)


# Kunlunxin's native torch.searchsorted rejects a zero-length sorted sequence
# (the xdnn wrapper raises INVALID PARAMETER), so the on-device reference
# cannot evaluate the empty_boundaries cases without --ref cpu. Only that case
# computes its reference on CPU for kunlunxin (matching the --ref cpu path);
# all other cases keep the normal reference so device-reference validation is
# preserved. Candidate inputs and outputs stay on the device.
def _empty_boundaries_reference(inp):
    ref = utils.to_reference(inp)
    if flag_gems.vendor_name == "kunlunxin":
        return ref.cpu()
    return ref


def _tensor(data, dtype, device):
    if dtype.is_floating_point:
        return torch.tensor(data, dtype=dtype, device=device)
    return torch.tensor(data, dtype=torch.int64, device="cpu").to(dtype).to(device)


def _make_case(case_name, dtype, device):
    if case_name == "1d":
        sorted_sequence = _tensor([0, 2, 2, 5, 9], dtype, device)
        values = _tensor([[0, 1, 2], [3, 9, 10]], dtype, device)
    elif case_name == "2d":
        sorted_sequence = _tensor([[0, 2, 2, 5, 9], [1, 3, 4, 4, 8]], dtype, device)
        values = _tensor([[0, 2, 6], [1, 4, 9]], dtype, device)
    elif case_name == "3d":
        sorted_sequence = _tensor(
            [
                [[0, 2, 2, 5], [1, 3, 4, 8]],
                [[2, 4, 6, 6], [0, 1, 7, 9]],
            ],
            dtype,
            device,
        )
        values = _tensor(
            [
                [[0, 2, 6], [2, 4, 9]],
                [[1, 5, 7], [0, 8, 10]],
            ],
            dtype,
            device,
        )
    elif case_name == "empty_values":
        sorted_sequence = _tensor([[0, 2, 4], [1, 3, 5]], dtype, device)
        values = torch.empty((2, 0), dtype=dtype, device=device)
    elif case_name == "empty_boundaries":
        sorted_sequence = torch.empty((2, 0), dtype=dtype, device=device)
        values = _tensor([[0, 2], [1, 3]], dtype, device)
    else:
        raise AssertionError(f"unknown case {case_name}")
    return sorted_sequence, values


@pytest.mark.searchsorted
@pytest.mark.parametrize(
    "case_name", ["1d", "2d", "3d", "empty_values", "empty_boundaries"]
)
@pytest.mark.parametrize("right, side", SIDE_CASES)
@pytest.mark.parametrize("out_int32", [False, True])
@pytest.mark.parametrize("dtype", SEARCHSORTED_DTYPES)
def test_searchsorted_tensor(case_name, right, side, out_int32, dtype):
    sorted_sequence, values = _make_case(case_name, dtype, flag_gems.device)
    if case_name == "empty_boundaries":
        ref_sorted_sequence = _empty_boundaries_reference(sorted_sequence)
        ref_values = _empty_boundaries_reference(values)
    else:
        ref_sorted_sequence = utils.to_reference(sorted_sequence)
        ref_values = utils.to_reference(values)
    kwargs = {"out_int32": out_int32, "right": right, "side": side}
    ref = torch.searchsorted(ref_sorted_sequence, ref_values, **kwargs)

    res = flag_gems.searchsorted(sorted_sequence, values, **kwargs)

    assert res.dtype == (torch.int32 if out_int32 else torch.int64)
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_tensor_nan_inf(dtype, right):
    sorted_sequence = _tensor([0.0, 2.0, 5.0], dtype, flag_gems.device)
    values = torch.tensor(
        [float("-inf"), 1.0, float("nan"), float("inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence), utils.to_reference(values), right=right
    )

    res = flag_gems.searchsorted(sorted_sequence, values, right=right)

    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.int8, torch.uint8])
@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_tensor_sorter(dtype, right):
    sorted_sequence = _tensor([[4, 1, 3, 2], [10, 5, 7, 6]], dtype, flag_gems.device)
    values = _tensor([[0, 2, 5], [5, 6, 8]], dtype, flag_gems.device)
    # Build the sorter on CPU: the XPU runtime does not implement argsort for
    # every integer dtype (uint8), and the sorter is fixture data independent
    # of the operator under test (same CPU-workaround pattern as test_allclose).
    sorter = sorted_sequence.cpu().argsort(dim=-1).to(flag_gems.device)
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence),
        utils.to_reference(values),
        right=right,
        sorter=utils.to_reference(sorter),
    )

    res = flag_gems.searchsorted(sorted_sequence, values, right=right, sorter=sorter)

    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64, torch.int8, torch.uint8])
@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_tensor_noncontiguous(dtype, right):
    base = _tensor([[0, 1, 2, 3, 4, 5], [1, 2, 4, 6, 8, 10]], dtype, flag_gems.device)
    sorted_sequence = base[:, ::2]
    values = _tensor([[0, 1], [2, 4], [5, 9]], dtype, flag_gems.device).t()
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence), utils.to_reference(values), right=right
    )

    res = flag_gems.searchsorted(sorted_sequence, values, right=right)

    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted_scalar
@pytest.mark.parametrize("right, side", SIDE_CASES)
@pytest.mark.parametrize("out_int32", [False, True])
@pytest.mark.parametrize("dtype", SEARCHSORTED_DTYPES)
def test_searchsorted_scalar(right, side, out_int32, dtype):
    sorted_sequence = _tensor([0, 2, 2, 5, 9], dtype, flag_gems.device)
    value = 2.0 if dtype.is_floating_point else 2
    kwargs = {"out_int32": out_int32, "right": right, "side": side}
    ref = torch.searchsorted(utils.to_reference(sorted_sequence), value, **kwargs)

    res = flag_gems.searchsorted_scalar(sorted_sequence, value, **kwargs)

    assert res.shape == torch.Size([])
    assert res.dtype == (torch.int32 if out_int32 else torch.int64)
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted_out
@pytest.mark.parametrize("out_int32", [False, True])
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.int8, torch.uint8])
def test_searchsorted_tensor_out(out_int32, right, dtype):
    sorted_sequence = _tensor([[0, 2, 2, 5], [1, 3, 4, 8]], dtype, flag_gems.device)
    values = _tensor([[0, 2, 6], [2, 4, 9]], dtype, flag_gems.device)
    out_dtype = torch.int32 if out_int32 else torch.int64
    ref_out = torch.empty_strided(
        values.shape,
        (1, values.shape[0]),
        dtype=out_dtype,
        device=utils.to_reference(values).device,
    )
    res_out = torch.empty_strided(
        values.shape, (1, values.shape[0]), dtype=out_dtype, device=flag_gems.device
    )

    ref = torch.ops.aten.searchsorted.Tensor_out(
        utils.to_reference(sorted_sequence),
        utils.to_reference(values),
        out_int32=out_int32,
        right=right,
        out=ref_out,
    )
    res = flag_gems.searchsorted_out(
        sorted_sequence,
        values,
        out_int32=out_int32,
        right=right,
        out=res_out,
    )

    assert res.data_ptr() == res_out.data_ptr()
    assert res.stride() == res_out.stride()
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted_scalar_out
@pytest.mark.parametrize("out_int32", [False, True])
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32, torch.int8, torch.uint8])
def test_searchsorted_scalar_out(out_int32, right, dtype):
    sorted_sequence = _tensor([0, 2, 2, 5], dtype, flag_gems.device)
    value = 2.0 if dtype.is_floating_point else 2
    out_dtype = torch.int32 if out_int32 else torch.int64
    ref_out = torch.empty(
        (), dtype=out_dtype, device=utils.to_reference(sorted_sequence).device
    )
    res_out = torch.empty((), dtype=out_dtype, device=flag_gems.device)

    ref = torch.ops.aten.searchsorted.Scalar_out(
        utils.to_reference(sorted_sequence),
        value,
        out_int32=out_int32,
        right=right,
        out=ref_out,
    )
    res = flag_gems.searchsorted_scalar_out(
        sorted_sequence,
        value,
        out_int32=out_int32,
        right=right,
        out=res_out,
    )

    assert res.data_ptr() == res_out.data_ptr()
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("out_int32", [False, True])
def test_searchsorted_byte_boundaries(dtype, right, out_int32):
    data = [-127, -1, -1, 0, 126] if dtype == torch.int8 else [1, 127, 128, 128, 254]
    queries = (
        [-128, -127, -1, 0, 126, 127]
        if dtype == torch.int8
        else [0, 1, 127, 128, 254, 255]
    )
    boundaries = _tensor(data, dtype, flag_gems.device)
    values = _tensor(queries, dtype, flag_gems.device)
    ref = torch.searchsorted(
        utils.to_reference(boundaries),
        utils.to_reference(values),
        right=right,
        out_int32=out_int32,
    )
    res = flag_gems.searchsorted(boundaries, values, right=right, out_int32=out_int32)
    assert res.dtype == (torch.int32 if out_int32 else torch.int64)
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted_scalar
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
@pytest.mark.parametrize("right", [False, True])
@pytest.mark.parametrize("out_int32", [False, True])
@pytest.mark.parametrize("position", ["below", "duplicate", "above"])
def test_searchsorted_scalar_byte_boundaries(dtype, right, out_int32, position):
    data = [-127, -1, -1, 0, 126] if dtype == torch.int8 else [1, 127, 128, 128, 254]
    queries = [-128, -1, 127] if dtype == torch.int8 else [0, 128, 255]
    value = queries[["below", "duplicate", "above"].index(position)]
    boundaries = _tensor(data, dtype, flag_gems.device)
    ref = torch.searchsorted(
        utils.to_reference(boundaries), value, right=right, out_int32=out_int32
    )
    res = flag_gems.searchsorted_scalar(
        boundaries, value, right=right, out_int32=out_int32
    )
    assert res.dtype == (torch.int32 if out_int32 else torch.int64)
    utils.gems_assert_equal(res, ref)


def _klx_searchsorted_module():
    import importlib

    return importlib.import_module(
        "flag_gems.runtime.backend._kunlunxin.ops.searchsorted"
    )


def _staged_case(dtype, seq_len, n_rows=4, q_per_row=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    sorted_sequence = (
        torch.randint(-100, 101, (n_rows, seq_len), generator=generator)
        .sort(dim=-1)
        .values.to(dtype)
        .to(flag_gems.device)
    )
    values = (
        torch.randint(-120, 121, (n_rows, q_per_row), generator=generator)
        .to(dtype)
        .to(flag_gems.device)
    )
    return sorted_sequence, values


@pytest.mark.searchsorted
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin staged kernel regression"
)
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64],
)
@pytest.mark.parametrize("right, side", SIDE_CASES)
@pytest.mark.parametrize("out_int32", [False, True])
def test_searchsorted_kunlunxin_staged_2d(dtype, right, side, out_int32):
    sorted_sequence, values = _staged_case(dtype, 64)
    out_dtype = torch.int32 if out_int32 else torch.int64
    out = torch.empty(values.shape, dtype=out_dtype, device=flag_gems.device)
    assert (
        _klx_searchsorted_module()._sm_staged_supported(sorted_sequence, values, out)
        is not None
    )
    kwargs = {"out_int32": out_int32, "right": right, "side": side}
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence), utils.to_reference(values), **kwargs
    )
    res = flag_gems.searchsorted(sorted_sequence, values, **kwargs)
    assert res.dtype == out_dtype
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin staged kernel regression"
)
@pytest.mark.parametrize("seq_len", [64, 128, 1024])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_kunlunxin_staged_lengths(seq_len, dtype, right):
    sorted_sequence, values = _staged_case(dtype, seq_len)
    out = torch.empty(values.shape, dtype=torch.int64, device=flag_gems.device)
    assert (
        _klx_searchsorted_module()._sm_staged_supported(sorted_sequence, values, out)
        is not None
    )
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence), utils.to_reference(values), right=right
    )
    res = flag_gems.searchsorted(sorted_sequence, values, right=right)
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin staged kernel regression"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_kunlunxin_staged_1d(dtype, right):
    generator = torch.Generator().manual_seed(3)
    sorted_sequence = (
        torch.randint(-100, 101, (256,), generator=generator)
        .sort()
        .values.to(dtype)
        .to(flag_gems.device)
    )
    values = (
        torch.randint(-120, 121, (128,), generator=generator)
        .to(dtype)
        .to(flag_gems.device)
    )
    out = torch.empty(values.shape, dtype=torch.int64, device=flag_gems.device)
    assert (
        _klx_searchsorted_module()._sm_staged_supported(sorted_sequence, values, out)
        is not None
    )
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence), utils.to_reference(values), right=right
    )
    res = flag_gems.searchsorted(sorted_sequence, values, right=right)
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin staged kernel regression"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int32])
@pytest.mark.parametrize("out_int32", [False, True])
def test_searchsorted_kunlunxin_staged_out(dtype, out_int32):
    sorted_sequence, values = _staged_case(dtype, 64)
    out_dtype = torch.int32 if out_int32 else torch.int64
    ref_sorted_sequence = utils.to_reference(sorted_sequence)
    ref_values = utils.to_reference(values)
    ref_out = torch.empty(values.shape, dtype=out_dtype, device=ref_values.device)
    res_out = torch.empty(values.shape, dtype=out_dtype, device=flag_gems.device)
    assert (
        _klx_searchsorted_module()._sm_staged_supported(
            sorted_sequence, values, res_out
        )
        is not None
    )
    ref = torch.ops.aten.searchsorted.Tensor_out(
        ref_sorted_sequence,
        ref_values,
        out_int32=out_int32,
        out=ref_out,
    )
    res = flag_gems.searchsorted_out(
        sorted_sequence, values, out_int32=out_int32, out=res_out
    )
    assert res.data_ptr() == res_out.data_ptr()
    assert res.stride() == res_out.stride()
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted_out
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin staged kernel regression"
)
def test_searchsorted_kunlunxin_staged_noncontiguous_out():
    sorted_sequence, values = _staged_case(torch.float32, 64)
    out = torch.empty_strided(
        values.shape,
        (1, values.shape[0]),
        dtype=torch.int64,
        device=flag_gems.device,
    )
    kernel_out = torch.empty(values.shape, dtype=torch.int64, device=flag_gems.device)
    assert (
        _klx_searchsorted_module()._sm_staged_supported(
            sorted_sequence, values, kernel_out
        )
        is not None
    )
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence), utils.to_reference(values)
    )
    res = flag_gems.searchsorted_out(sorted_sequence, values, out=out)
    assert res.data_ptr() == out.data_ptr()
    assert res.stride() == out.stride()
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin staged kernel regression"
)
@pytest.mark.parametrize(
    "case, dtype, n_rows, seq_len, q_per_row, out_int32",
    [
        ("unaligned_values", torch.float32, 4, 64, 2, False),
        ("unaligned_values", torch.bfloat16, 4, 64, 2, False),
        ("unaligned_seq", torch.float32, 4, 2, 64, False),
        ("unaligned_out", torch.int64, 4, 64, 2, True),
        ("noncontiguous_values", torch.float32, 4, 64, 2, False),
        ("padded_rows", torch.float32, 3, 64, 64, False),
        ("padded_rows", torch.bfloat16, 3, 64, 64, False),
        ("small_tile", torch.float32, 4, 64, 16, False),
        ("small_tile", torch.bfloat16, 4, 64, 16, False),
    ],
)
@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_kunlunxin_staged_fallback(
    case, dtype, n_rows, seq_len, q_per_row, out_int32, right
):
    generator = torch.Generator().manual_seed(4)
    sorted_sequence = (
        torch.randint(-100, 101, (n_rows, seq_len), generator=generator)
        .sort(dim=-1)
        .values.to(dtype)
        .to(flag_gems.device)
    )
    values = (
        torch.randint(-120, 121, (n_rows, q_per_row), generator=generator)
        .to(dtype)
        .to(flag_gems.device)
    )
    if case == "noncontiguous_values":
        values = values.t().contiguous().t()
        assert not values.is_contiguous()
    out_dtype = torch.int32 if out_int32 else torch.int64
    out = torch.empty(values.shape, dtype=out_dtype, device=flag_gems.device)
    assert (
        _klx_searchsorted_module()._sm_staged_supported(
            sorted_sequence, values.contiguous(), out
        )
        is None
    )
    ref = torch.searchsorted(
        utils.to_reference(sorted_sequence),
        utils.to_reference(values),
        right=right,
        out_int32=out_int32,
    )
    res = flag_gems.searchsorted(
        sorted_sequence, values, right=right, out_int32=out_int32
    )
    assert res.dtype == out_dtype
    utils.gems_assert_equal(res, ref)


@pytest.mark.searchsorted
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin staged kernel regression"
)
@pytest.mark.parametrize(
    "seq_dtype, val_dtype",
    [
        (torch.float32, torch.float16),
        (torch.float16, torch.float32),
        (torch.int32, torch.int64),
        (torch.int64, torch.int32),
    ],
)
@pytest.mark.parametrize("right", [False, True])
def test_searchsorted_kunlunxin_mixed_dtype(seq_dtype, val_dtype, right):
    generator = torch.Generator().manual_seed(5)
    sorted_sequence_cpu = (
        torch.randint(-100, 101, (4, 64), generator=generator)
        .sort(dim=-1)
        .values.to(seq_dtype)
    )
    values_cpu = torch.randint(-120, 121, (4, 64), generator=generator).to(val_dtype)
    sorted_sequence = sorted_sequence_cpu.to(flag_gems.device)
    values = values_cpu.to(flag_gems.device)
    out = torch.empty(values.shape, dtype=torch.int64, device=flag_gems.device)
    # Mixed dtypes must take the bitwalk fallback: the staged value tile shares
    # the sequence element type.
    assert (
        _klx_searchsorted_module()._sm_staged_supported(sorted_sequence, values, out)
        is None
    )
    ref = torch.searchsorted(sorted_sequence_cpu, values_cpu, right=right)
    res = flag_gems.searchsorted(sorted_sequence, values, right=right)
    assert res.dtype == torch.int64
    utils.gems_assert_equal(res, ref)
