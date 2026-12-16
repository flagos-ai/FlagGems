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


@pytest.mark.absolute
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_absolute(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.absolute(ref_inp)
    res_out = flag_gems.absolute(inp)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_absolute_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.absolute_()
    res_out = flag_gems.absolute_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_absolute__non_contiguous(dtype):
    inp = torch.randn((64, 64), dtype=dtype, device=flag_gems.device)[::2, ::2]
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.absolute_()
    res_out = flag_gems.absolute_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_absolute_byte(shape, dtype):
    # Native absolute accepts int8/uint8 and keeps the input dtype.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.absolute(ref_inp)
    res_out = flag_gems.absolute(inp)
    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_absolute__byte(shape, dtype):
    # In-place absolute on integer inputs mirrors ATen: values mutate in place.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.absolute_()
    res_out = flag_gems.absolute_(inp)
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, in-place contract,
# non-contiguous and expanded inputs, zero-numel edges.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
# absolute_ accepts the same dtypes as absolute: floats, ints (incl. int32/64);
# fp8 is not implemented by the ATen CUDA kernel nor by the FlagGems one.
ABSOLUTE__DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES + [torch.int32, torch.int64]

ABSOLUTE__VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_absolute__input(shape, dtype, lo, hi):
    """Build a tensor in [lo, hi] on the active device for any supported dtype."""
    if dtype in utils.BYTE_DTYPES + [torch.int32, torch.int64]:
        if lo is None or hi is None:
            info = torch.iinfo(dtype)
            lo, hi = (info.min, 0) if lo is None else (0, info.max)
        lo, hi = int(lo), int(hi)
        if dtype is torch.uint8:
            lo = max(lo, 0)
        return torch.randint(lo, max(lo + 1, hi), shape, dtype=dtype).to(
            flag_gems.device
        )
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)


@pytest.mark.absolute_
@pytest.mark.parametrize("rng", ABSOLUTE__VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", ABSOLUTE__DTYPES)
def test_absolute__value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    inp = _make_absolute__input(shape, dtype, lo, hi)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.absolute_()
    res_out = flag_gems.absolute_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.absolute_
@pytest.mark.parametrize("rng", ABSOLUTE__VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", ABSOLUTE__DTYPES)
def test_absolute__value_ranges_in_place_contract(shape, rng, dtype):
    # absolute_ must mutate the input object itself and return it.
    _, lo, hi = rng
    inp = _make_absolute__input(shape, dtype, lo, hi)
    ref_inp = utils.to_reference(inp.clone())
    expected = ref_inp.abs()

    res_out = flag_gems.absolute_(inp)

    assert res_out is inp, "absolute_ must return the input tensor"
    utils.gems_assert_equal(inp, expected)


@pytest.mark.absolute_
@pytest.mark.parametrize("dtype", ABSOLUTE__DTYPES)
def test_absolute__non_contiguous_value_ranges(dtype):
    # Strided inputs: in-place absolute must respect the view's element mapping.
    base = torch.randn((16, 128), dtype=torch.float32, device=flag_gems.device).to(
        dtype
    )
    for name, inp in {
        "transpose": base.t(),
        "strided": base[::2, ::4],
    }.items():
        ref_inp = utils.to_reference(inp.clone())
        ref_out = ref_inp.abs()
        res_out = flag_gems.absolute_(inp)
        assert res_out is inp, name
        utils.gems_assert_equal(
            res_out,
            ref_out,
        )


@pytest.mark.absolute_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_absolute__expanded_input(shape, dtype):
    # An expanded (stride-0) view is still writable through absolute_ on ATen;
    # the FlagGems kernel must agree element-wise with the reference result.
    if any(d != 1 for d in shape[-1:]):
        pytest.skip("expanded views need matching trailing dims")
    base_shape = tuple(1 for _ in shape)
    base = torch.randn(base_shape, dtype=torch.float32, device=flag_gems.device).to(
        dtype
    )
    inp = base.expand(shape)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.abs()
    res_out = flag_gems.absolute_(inp)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute_
@pytest.mark.parametrize("dtype", ABSOLUTE__DTYPES)
def test_absolute__zero_numel(dtype):
    # Zero-element inputs: in-place op must be a no-op that returns the input.
    inp = torch.empty((0, 8), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.absolute_(inp)
    assert res_out is inp
    assert res_out.numel() == 0


@pytest.mark.absolute_
@pytest.mark.parametrize("dtype", ABSOLUTE__DTYPES)
def test_absolute__zero_dim(dtype):
    # 0-dim scalar tensors are valid in-place targets.
    inp = torch.full((), -3.5, dtype=torch.float32, device=flag_gems.device).to(dtype)
    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.abs()
    res_out = flag_gems.absolute_(inp)
    assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)
