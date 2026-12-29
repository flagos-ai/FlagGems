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

# A mix of parities and ranks: for an even element count ``median`` returns the
# lower of the two middle elements, and the flattened case (4, 8, 16, 8) is the
# one the fast path was sized for.
MEDIAN_OUT_SHAPES = [(1,), (7, 5), (3, 17), (2, 3, 5), (4, 8, 16, 8)]


@pytest.mark.median_out
@pytest.mark.parametrize("shape", MEDIAN_OUT_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES
)
def test_median_out(shape, dtype):
    if (
        flag_gems.vendor_name == "ascend"
        and not utils.TO_CPU
        and dtype == torch.bfloat16
        and shape == (1,)
    ):
        pytest.skip("Ascend native median.out does not support BF16 singleton input")
    if dtype in utils.ALL_INT_DTYPES:
        # Narrow range on purpose: integer inputs collide often, which is where
        # a wrong lower-middle rule shows up.
        inp = torch.randint(-8, 9, shape).to(dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randn(shape, device=flag_gems.device).to(dtype)
    ref_inp = utils.to_reference(inp)

    out = torch.empty((), dtype=dtype, device=flag_gems.device)
    ref_out = torch.empty((), dtype=dtype, device=ref_inp.device)

    ref_result = torch.ops.aten.median.out(ref_inp, out=ref_out)
    result = flag_gems.median_out(inp, out=out)

    assert result is out
    utils.gems_assert_equal(result, ref_result)
    utils.gems_assert_equal(out, ref_out)


# The value-range sweep over flat and multi-rank shapes. The Triton selection
# path caps the flattened width at 16384 for every dtype, so the sweep shapes
# stay under that limit while still covering 1-3 D layouts; the rank-4 fast
# path keeps its dedicated case above. The scalar (()) shape is excluded: a
# 0-dim tensor has no elements to flatten beyond itself, which the
# even-count/odd-count cases already pin.
MEDIAN_OUT_SWEEP_SHAPES = [
    (),
    (1,),
    (256,),
    (64, 128),
    (20, 320, 2),
    (16, 16, 32),
]


@pytest.mark.median_out
@pytest.mark.parametrize("shape", MEDIAN_OUT_SWEEP_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.ALL_INT_DTYPES + utils.BYTE_DTYPES
)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
def test_median_out_range_sweep(shape, dtype, value_range):
    torch.manual_seed(0)
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_inp = utils.to_reference(inp)

    out = torch.empty((), dtype=dtype, device=flag_gems.device)
    ref_out = torch.empty((), dtype=dtype, device=ref_inp.device)

    ref_result = torch.ops.aten.median.out(ref_inp, out=ref_out)
    result = flag_gems.median_out(inp, out=out)

    assert result is out
    utils.gems_assert_equal(result, ref_result)
    utils.gems_assert_equal(out, ref_out)


@pytest.mark.median_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_median_out_noncontiguous(dtype):
    """A transposed, strided view must produce the same median as its copy."""
    torch.manual_seed(0)
    base = torch.rand((32, 64, 3), dtype=dtype, device=flag_gems.device)
    inp = base.permute(2, 0, 1)[::2]
    ref_inp = utils.to_reference(inp)

    out = torch.empty((), dtype=dtype, device=flag_gems.device)
    ref_out = torch.empty((), dtype=dtype, device=ref_inp.device)

    ref_result = torch.ops.aten.median.out(ref_inp, out=ref_out)
    result = flag_gems.median_out(inp, out=out)

    assert result is out
    utils.gems_assert_equal(result, ref_result)


@pytest.mark.median_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_median_out_flat_width_limit(dtype):
    """The 16384-element fast-path boundary returns the ATen median."""
    torch.manual_seed(0)
    width = 16384
    inp = torch.randn((width,), dtype=dtype, device=flag_gems.device)
    out = torch.empty((), dtype=dtype, device=flag_gems.device)
    ref_out = torch.empty((), dtype=dtype, device=utils.to_reference(inp).device)

    ref_result = torch.ops.aten.median.out(utils.to_reference(inp), out=ref_out)
    result = flag_gems.median_out(inp, out=out)

    assert result is out
    utils.gems_assert_equal(result, ref_result)


# Widths beyond the single-block selection limit run the chunked radix select:
# one histogram pass per key byte (256 bins, per-element atomics) narrowing the
# rank element's key, then a decode. Every integer and float dtype is exact,
# including int64 extremes and NaN propagation (first NaN wins, like ATen).
MEDIAN_OUT_RADIX_DTYPES = (
    utils.FLOAT_DTYPES
    + utils.ALL_INT_DTYPES
    + utils.BYTE_DTYPES
    + ([torch.float64] if utils.fp64_is_supported else [])
)
MEDIAN_OUT_RADIX_WIDTHS = [16385, 20000, 65537]


@pytest.mark.median_out
@pytest.mark.parametrize("width", MEDIAN_OUT_RADIX_WIDTHS)
@pytest.mark.parametrize("dtype", MEDIAN_OUT_RADIX_DTYPES)
def test_median_out_oversized_flat(dtype, width):
    torch.manual_seed(0)
    if dtype in utils.BYTE_DTYPES:
        inp = torch.randint(0, 200, (width,), dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    elif dtype is torch.float64:
        inp = torch.randn((width,), dtype=torch.float64, device=flag_gems.device)
    elif dtype.is_floating_point:
        inp = torch.randn((width,), dtype=torch.float64, device=flag_gems.device).to(
            dtype
        )
    else:
        inp = torch.randint(-30000, 30000, (width,), device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )

    out = torch.empty((), dtype=dtype, device=flag_gems.device)
    result = flag_gems.median_out(inp, out=out)

    assert result is out
    ref = torch.median(utils.to_reference(inp))
    utils.gems_assert_equal(result, ref)


@pytest.mark.median_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_median_out_oversized_flat_nan(dtype):
    """Any NaN makes the whole median NaN (the first NaN's value), like ATen."""
    torch.manual_seed(0)
    inp = torch.randn((20000,), dtype=dtype, device=flag_gems.device)
    inp[100] = float("nan")

    out = torch.empty((), dtype=dtype, device=flag_gems.device)
    result = flag_gems.median_out(inp, out=out)

    ref = torch.median(utils.to_reference(inp))
    utils.gems_assert_equal(result, ref, equal_nan=True)


@pytest.mark.median_out
def test_median_out_oversized_flat_int64_extremes():
    x = torch.tensor(
        [2**63 - 1, -(2**63), 0, 2**63 - 1, -(2**63)] * 5000,
        dtype=torch.int64,
        device=flag_gems.device,
    )
    out = torch.empty((), dtype=torch.int64, device=flag_gems.device)
    result = flag_gems.median_out(x, out=out)

    ref = torch.median(utils.to_reference(x))
    utils.gems_assert_equal(result, ref)


@pytest.mark.median_out
@pytest.mark.parametrize(
    "values, expected",
    [
        ([1.0, 2.0, 3.0, 4.0], 2.0),
        ([4.0, 3.0, 2.0, 1.0], 2.0),
        ([2.0, 2.0, 3.0, 4.0], 2.0),
        ([1.0, 2.0, 2.0, 2.0], 2.0),
        ([5.0, 5.0, 5.0, 5.0], 5.0),
    ],
)
def test_median_out_even_count_picks_lower_middle(values, expected):
    inp = torch.tensor(values, dtype=torch.float32, device=flag_gems.device)
    out = torch.empty((), dtype=inp.dtype, device=flag_gems.device)

    result = flag_gems.median_out(inp, out=out)

    assert result is out
    # Build the expectation on the reference device: gems_assert_equal expects
    # `ref` to live there when running with --ref=cpu.
    ref = torch.full_like(utils.to_reference(out), expected)
    utils.gems_assert_equal(out, ref)


@pytest.mark.median_out
def test_median_out_rejects_bad_out_dtype():
    inp = torch.randn((7,), dtype=torch.float32, device=flag_gems.device)
    bad_out = torch.empty((), dtype=torch.int32, device=flag_gems.device)

    with pytest.raises(RuntimeError):
        flag_gems.median_out(inp, out=bad_out)


@pytest.mark.median_out
def test_median_out_rejects_cpu_out():
    if torch.device(flag_gems.device).type != "cuda":
        pytest.skip("mixed-device out= only applies when the accelerator is not cpu")

    inp = torch.randn((7,), dtype=torch.float32, device=flag_gems.device)
    cpu_out = torch.empty((), dtype=inp.dtype, device="cpu")

    with pytest.raises(RuntimeError):
        flag_gems.median_out(inp, out=cpu_out)
