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
from flag_gems.utils.device_info import get_device_capability

from . import accuracy_utils as utils

_HAS_SHARED_SORT = flag_gems.vendor_name in ("hygon", "metax", "mthreads", "thead") or (
    flag_gems.vendor_name == "nvidia" and get_device_capability() == (9, 0)
)
_shared_sort_only = pytest.mark.skipif(
    not _HAS_SHARED_SORT,
    reason="edge-case coverage requires the shared sort implementation",
)
_HAS_EXTENDED_SORT = _HAS_SHARED_SORT or flag_gems.vendor_name == "kunlunxin"
_extended_sort_only = pytest.mark.skipif(
    not _HAS_EXTENDED_SORT,
    reason="edge-case coverage requires the shared or Kunlunxin sort implementation",
)


def _sort_stable(inp, dim=-1, descending=False):
    return flag_gems.sort_stable(inp, stable=True, dim=dim, descending=descending)


@pytest.mark.sort
@pytest.mark.sort_stable
@pytest.mark.skipif(
    flag_gems.vendor_name != "hygon", reason="Hygon empty radix sort regression"
)
@pytest.mark.parametrize("stable", [False, True], ids=["default", "stable"])
@pytest.mark.parametrize(
    "shape,dim",
    [
        pytest.param((0,), -1, id="empty-vector"),
        pytest.param((3, 0, 2), -2, id="empty-sort-axis"),
        pytest.param((0, 3), -1, id="empty-batch"),
    ],
)
def test_sort_hygon_empty(shape, dim, stable):
    inp_cpu = torch.empty(shape, dtype=torch.int64, device="cpu")
    inp = inp_cpu.to(flag_gems.device)
    if stable:
        expected = torch.sort(inp_cpu, dim=dim, stable=True)
        actual = flag_gems.sort_stable(inp, dim=dim, stable=True)
    else:
        expected = torch.sort(inp_cpu, dim=dim)
        actual = flag_gems.sort(inp, dim=dim)

    for result, reference in zip(actual, expected):
        assert result.device == inp.device
        torch.testing.assert_close(result.cpu(), reference, rtol=0, atol=0)


@pytest.mark.sort
@pytest.mark.parametrize("batch_size", [4, 8])
@pytest.mark.parametrize(
    "hiddensize", [1, 256, 2048, 9333, 65536, 32768, 128 * 1024, 256 * 1024]
)
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("dim", [0, -1])
def test_sort(batch_size, hiddensize, descending, dtype, dim):
    if dtype in utils.BOOL_TYPES:
        y = torch.randint(
            0, 2, (batch_size, hiddensize), dtype=dtype, device=flag_gems.device
        )
    elif dtype in utils.ALL_INT_DTYPES:
        min_v, max_v = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        y = torch.randint(
            min_v, max_v, (batch_size, hiddensize), dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    else:
        y = torch.randn((batch_size, hiddensize), dtype=dtype, device=flag_gems.device)

    ref_y = utils.to_reference(y)
    # we only implement stable sort, non-stable sort is undefined
    ref_value, ref_index = torch.sort(
        ref_y, dim=dim, stable=True, descending=descending
    )

    res_value, res_index = flag_gems.sort(y, dim=dim, descending=descending)

    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)


@_extended_sort_only
@pytest.mark.sort
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
def test_sort_scalar(op):
    inp = torch.tensor(3.0, device=flag_gems.device)
    ref_value, ref_index = torch.sort(inp)

    res_value, res_index = op(inp)

    assert torch.equal(res_value, ref_value)
    assert torch.equal(res_index, ref_index)


@_extended_sort_only
@pytest.mark.sort
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("shape,dim", [((4, 0), -1), ((4, 0), 0), ((0, 4), 0)])
def test_sort_empty(op, shape, dim):
    inp = torch.empty(shape, device=flag_gems.device)
    ref_value, ref_index = torch.sort(inp, dim=dim)

    res_value, res_index = op(inp, dim=dim)

    assert torch.equal(res_value, ref_value)
    assert torch.equal(res_index, ref_index)


@pytest.mark.sort
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin early-return path"
)
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("shape,dim", [((4, 0), -1), ((4, 0), 0), ((0, 4), 0)])
def test_kunlunxin_empty_sort_returns_fresh_contiguous_outputs(op, shape, dim):
    inp = torch.empty(shape, device=flag_gems.device)

    res_value, res_index = op(inp, dim=dim)

    assert res_value is not inp
    assert res_value.shape == inp.shape
    assert res_index.shape == inp.shape
    assert res_index.dtype == torch.int64
    assert res_index.is_contiguous()


@_extended_sort_only
@pytest.mark.sort
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("dim", [2, -3])
def test_sort_invalid_dim(op, dim):
    inp = torch.empty((2, 2), device=flag_gems.device)

    with pytest.raises(IndexError, match="Dimension out of range"):
        op(inp, dim=dim)


@_extended_sort_only
@pytest.mark.sort_stable
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("shape,dim", [((), -1), ((1,), 0), ((4, 1), -1), ((1, 4), 0)])
def test_sort_singleton_does_not_alias_input(op, shape, dim):
    inp = torch.empty(shape, device=flag_gems.device).fill_(7)
    original = inp.clone()

    res_value, res_index = op(inp, dim=dim)

    assert res_value.data_ptr() != inp.data_ptr()
    assert torch.equal(res_index, torch.zeros_like(res_index))
    res_value.fill_(99)
    assert torch.equal(inp, original)


@_extended_sort_only
@pytest.mark.sort_stable
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
def test_sort_singleton_noncontiguous_input(op):
    base = torch.arange(6, device=flag_gems.device, dtype=torch.float32).reshape(
        2, 1, 3
    )
    inp = base.transpose(0, 2)
    ref_value, ref_index = torch.sort(inp, dim=1, stable=True)

    res_value, res_index = op(inp, dim=1)

    assert torch.equal(res_value, ref_value)
    assert torch.equal(res_index, ref_index)
    assert res_value.data_ptr() != inp.data_ptr()


@_shared_sort_only
@pytest.mark.sort
@pytest.mark.parametrize(
    "shape,dim", [((2**31,), -1), ((2**31, 2), 1), ((2**16, 2**15), 1)]
)
def test_sort_rejects_oversized_logical_extent(shape, dim):
    base = torch.empty(1, dtype=torch.float32, device=flag_gems.device)
    inp = torch.as_strided(base, shape, (0,) * len(shape))

    with pytest.raises(NotImplementedError, match=r"2\*\*31"):
        flag_gems.sort(inp, dim=dim)


@pytest.mark.sort
def test_packed_merge_reuses_int64_index_buffer():
    from flag_gems.utils.sort_utils import packed_merge_buffers

    indices = torch.empty((2, 4096), dtype=torch.int64, device=flag_gems.device)
    keys, next_keys = packed_merge_buffers(2, 4096, torch.int64, indices, 512)

    assert (keys is indices) != (next_keys is indices)


@_extended_sort_only
@pytest.mark.sort
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("descending", [False, True])
def test_sort_preserves_signed_zero_bits(dtype, descending):
    bit_dtype = torch.int16 if dtype == torch.float16 else torch.int32
    sign_bit = -32768 if dtype == torch.float16 else -(2**31)
    finite = torch.tensor([-2.0, 2.0], dtype=dtype, device=flag_gems.device)
    zeros = torch.tensor([0, sign_bit, sign_bit, 0], dtype=bit_dtype).view(dtype)
    inp = torch.cat([finite, zeros.to(flag_gems.device)])
    ref_value, ref_index = torch.sort(inp, stable=True, descending=descending)

    res_value, res_index = flag_gems.sort(inp, descending=descending)

    assert torch.equal(res_index, ref_index)
    res_value_cpu = res_value.cpu()
    ref_value_cpu = ref_value.cpu()
    assert torch.equal(
        res_value_cpu.view(bit_dtype)[res_value_cpu == 0],
        ref_value_cpu.view(bit_dtype)[ref_value_cpu == 0],
    )


@pytest.mark.sort
@pytest.mark.skipif(flag_gems.vendor_name != "mthreads", reason="Mthreads merge path")
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("descending", [False, True])
def test_mthreads_fp32_merge_matches_native_nan_and_signed_zero(op, descending):
    n = 2049
    bits = torch.linspace(-100.0, 100.0, n).view(torch.int32).clone()
    positions = torch.tensor([0, 1, 2, 3, 511, 1023, 1024, 1535, n - 5, n - 2, n - 1])
    special = torch.tensor(
        [
            0,
            -(2**31),
            0x7FC00001,
            -4194302,
            0x7F800000,
            -(2**31),
            0x7FC00003,
            0,
            -4194300,
            0x7FC00005,
            -4194298,
        ],
        dtype=torch.int32,
    )
    bits[positions] = special
    inp = bits.view(torch.float32).to(flag_gems.device)
    ref_value, ref_index = torch.sort(inp, stable=True, descending=descending)

    res_value, res_index = op(inp, descending=descending)

    assert torch.equal(res_value.view(torch.int32), ref_value.view(torch.int32))
    assert torch.equal(res_index, ref_index)


def _make_nan_payload_input(n, dtype):
    if dtype == torch.float32:
        bit_dtype = torch.int32
        nan_bits = [0x7FC00001, -4194302, 0x7FC00003, -4194300]
    else:
        bit_dtype = torch.int16
        nan_bits = [0x7E01, -510, 0x7E03, -508]
    finite = torch.arange(1, n - 3, dtype=torch.float32, device=flag_gems.device)
    nans = torch.tensor(nan_bits, dtype=bit_dtype, device=flag_gems.device).view(dtype)
    return torch.cat([finite.to(dtype), nans])


@_extended_sort_only
@pytest.mark.sort
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize(
    "dtype,n",
    [
        (torch.float32, 32),
        (torch.float32, 33),
        (torch.float32, 2048),
        (torch.float32, 2049),
        (torch.float32, 8192),
        (torch.float16, 32),
        (torch.float16, 33),
        (torch.float16, 8192),
    ],
)
@pytest.mark.parametrize("descending", [False, True])
def test_sort_nan_ordering_is_path_independent(op, dtype, n, descending):
    inp = _make_nan_payload_input(n, dtype)
    ref_inp = inp.cpu()
    ref_value, ref_index = torch.sort(ref_inp, stable=True, descending=descending)

    res_value, res_index = op(inp, descending=descending)

    bit_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    assert torch.equal(res_value.cpu().view(bit_dtype), ref_value.view(bit_dtype))
    assert torch.equal(res_index.cpu(), ref_index)


@pytest.mark.sort
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin", reason="Kunlunxin packed radix path"
)
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize(
    "dtype,bit_dtype,special_bits",
    [
        (
            torch.float16,
            torch.int16,
            [0, -32768, 0x7E01, -510, 0x7E03, -508, 0x7C01, -1023],
        ),
        (
            torch.bfloat16,
            torch.int16,
            [0, -32768, 0x7FC1, -63, 0x7FC3, -61, 0x7F81, -127],
        ),
        (
            torch.float32,
            torch.int32,
            [
                0,
                -(2**31),
                0x7FC00001,
                -4194302,
                0x7FC00003,
                -4194300,
                0x7F800005,
                -8388603,
            ],
        ),
    ],
)
@pytest.mark.parametrize("n", [64, 4097])
@pytest.mark.parametrize("descending", [False, True])
def test_kunlunxin_packed_sort_preserves_signed_zero_and_nan_bits(
    op, dtype, bit_dtype, special_bits, n, descending
):
    """Packed radix keys collapse ±0 and all NaNs; unpack must restore exact bits."""
    rows = 2
    finite = torch.linspace(-100.0, 100.0, n, dtype=torch.float32).to(dtype)
    base_bits = finite.view(bit_dtype).clone()
    specials = torch.tensor(special_bits, dtype=bit_dtype)
    positions = (
        [0, 1, 63, 2048, 4093, 4094, 4095, 4096]
        if n > 64
        else [0, 1, 16, 31, 32, 60, 62, 63]
    )
    row_bits = []
    for row in range(rows):
        bits = base_bits.clone()
        for pos, value in zip(positions, torch.roll(specials, row * 3)):
            bits[pos] = value
        row_bits.append(bits)
    inp = torch.stack(row_bits).view(dtype).to(flag_gems.device)

    input_bits = inp.cpu().view(bit_dtype)
    sign_bit = -(2 ** (input_bits.element_size() * 8 - 1))
    assert torch.isnan(inp.cpu()).any()
    assert (input_bits == 0).any()
    assert (input_bits == sign_bit).any()

    ref_value, ref_index = torch.sort(inp.cpu(), stable=True, descending=descending)
    res_value, res_index = op(inp, descending=descending)

    assert torch.equal(res_value.cpu().view(bit_dtype), ref_value.view(bit_dtype))
    assert torch.equal(res_index.cpu(), ref_index)


def _make_hygon_radix32_input():
    n = 128 * 1024
    special_bits = torch.tensor(
        [
            0,
            -(2**31),
            0x7FC00001,
            -4194302,
            0x7FC00003,
            -4194300,
            0,
            -(2**31),
            0x7FC00005,
            -4194298,
            0,
            -(2**31),
        ],
        dtype=torch.int32,
    )
    positions = torch.tensor(
        [0, 1, 511, 512, 513, 1023, n // 2, n // 2 + 1, n - 4, n - 3, n - 2, n - 1]
    )
    rows = []
    for row_idx in range(2):
        finite = torch.linspace(
            -1000.0 - row_idx, 1000.0 + row_idx, n, dtype=torch.float32
        )
        bits = finite.view(torch.int32).clone()
        bits[positions] = torch.roll(special_bits, row_idx * 3)
        rows.append(bits.view(torch.float32))
    return torch.stack(rows).to(flag_gems.device)


@pytest.mark.sort
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon Radix32 path")
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("descending", [False, True])
def test_hygon_radix32_preserves_nan_and_signed_zero(op, descending):
    from flag_gems.runtime.backend._hygon.ops.sort import HYGON_SORT_TUNING

    inp = _make_hygon_radix32_input()
    n = inp.shape[-1]
    rows = inp.numel() // n
    tuning = HYGON_SORT_TUNING
    assert tuning.radix32_min_n <= n < tuning.radix32_max_n
    assert rows <= tuning.radix32_max_rows
    input_bits = inp.view(torch.int32)
    assert torch.isnan(inp).any()
    assert (input_bits == 0).any()
    assert (input_bits == -(2**31)).any()

    ref_value, ref_index = torch.sort(inp.cpu(), stable=True, descending=descending)
    res_value, res_index = op(inp, descending=descending)

    assert torch.equal(res_value.cpu().view(torch.int32), ref_value.view(torch.int32))
    assert torch.equal(res_index.cpu(), ref_index)


def _make_metax_radix_input():
    n = 128 * 1024
    special_bits = torch.tensor(
        [
            0,
            -32768,
            0x7E01,
            -510,
            0x7E03,
            -508,
            0,
            -32768,
            0x7E05,
            -506,
            0,
            -32768,
        ],
        dtype=torch.int16,
    )
    positions = torch.tensor(
        [0, 1, 511, 512, 513, 1023, n // 2, n // 2 + 1, n - 4, n - 3, n - 2, n - 1]
    )
    rows = []
    for row_idx in range(2):
        finite = torch.linspace(
            -1000.0 - row_idx, 1000.0 + row_idx, n, dtype=torch.float16
        )
        bits = finite.view(torch.int16).clone()
        bits[positions] = torch.roll(special_bits, row_idx * 3)
        rows.append(bits.view(torch.float16))
    return torch.stack(rows).to(flag_gems.device)


@pytest.mark.sort
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="Metax Radix path")
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("descending", [False, True])
def test_metax_radix_preserves_nan_and_signed_zero(op, descending):
    inp = _make_metax_radix_input()
    input_bits = inp.view(torch.int16)
    assert torch.isnan(inp).any()
    assert (input_bits == 0).any()
    assert (input_bits == -32768).any()

    ref_value, ref_index = torch.sort(inp.cpu(), stable=True, descending=descending)
    res_value, res_index = op(inp, descending=descending)

    assert torch.equal(res_value.cpu().view(torch.int16), ref_value.view(torch.int16))
    assert torch.equal(res_index.cpu(), ref_index)


@pytest.mark.sort
@pytest.mark.skipif(flag_gems.vendor_name != "metax", reason="Metax dense int64 merge")
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("descending", [False, True])
def test_metax_dense_int64_merge_large_row_ties(op, descending):
    n = 8192
    rows = 1024
    base = (torch.arange(n, dtype=torch.int32) % 257) - 128
    inp = base.to(torch.float32).repeat(rows, 1).to(flag_gems.device)

    ref_value, ref_index = torch.sort(inp, stable=True, descending=descending)
    res_value, res_index = op(inp, descending=descending)

    assert torch.equal(res_value, ref_value)
    assert torch.equal(res_index, ref_index)


@pytest.mark.sort
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon long-wide path")
@pytest.mark.parametrize("op", [flag_gems.sort, _sort_stable])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
@pytest.mark.parametrize("descending", [False, True])
def test_hygon_long_wide_int64_key_path(op, dtype, descending):
    from flag_gems.runtime.backend._hygon.ops.sort import HYGON_SORT_TUNING
    from flag_gems.utils.sort_utils import packed_merge_buffers

    n = 65536
    rows = 17
    base = (torch.arange(n, dtype=torch.int32) % 257) - 128
    inp = base.to(dtype).repeat(rows, 1).to(flag_gems.device)
    index_bits = (n - 1).bit_length()
    assert inp.element_size() * 8 + index_bits > 32

    tuning = HYGON_SORT_TUNING
    indices = torch.empty((rows, n), dtype=torch.int64, device=flag_gems.device)
    keys, next_keys = packed_merge_buffers(
        rows, n, torch.int64, indices, tuning.long_wide_block
    )
    assert (keys is indices) != (next_keys is indices)

    ref_value, ref_index = torch.sort(inp, stable=True, descending=descending)
    res_value, res_index = op(inp, descending=descending)

    assert torch.equal(res_value, ref_value)
    assert torch.equal(res_index, ref_index)


@pytest.mark.sort_stable
@pytest.mark.parametrize("batch_size", [4, 8])
@pytest.mark.parametrize(
    "hiddensize", [1, 256, 2048, 9333, 65536, 32768, 128 * 1024, 256 * 1024]
)
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("dim", [0, -1])
def test_sort_stable(batch_size, hiddensize, descending, dtype, dim):
    if dtype in utils.BOOL_TYPES:
        y = torch.randint(
            0, 2, (batch_size, hiddensize), dtype=dtype, device=flag_gems.device
        )
    elif dtype in utils.ALL_INT_DTYPES:
        min_v, max_v = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        y = torch.randint(
            min_v, max_v, (batch_size, hiddensize), dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    else:
        y = torch.randn((batch_size, hiddensize), dtype=dtype, device=flag_gems.device)

    ref_y = utils.to_reference(y)
    ref_value, ref_index = torch.sort(
        ref_y, dim=dim, stable=True, descending=descending
    )

    res_value, res_index = flag_gems.sort_stable(
        y, stable=True, dim=dim, descending=descending
    )

    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)


@pytest.mark.sort
@pytest.mark.parametrize("dtype", [torch.float16, torch.int32])
def test_sort_stable_odd_hiddensize(dtype):
    """Regression: radix sort must not require a host uint32 copy."""
    if dtype == torch.int32:
        y = torch.randint(-1000, 1000, (3, 257), dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        y = torch.randn((3, 257), dtype=dtype, device=flag_gems.device)
    ref_y = utils.to_reference(y)
    ref_value, ref_index = torch.sort(ref_y, dim=-1, stable=True)
    res_value, res_index = flag_gems.sort(y, dim=-1)
    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)
