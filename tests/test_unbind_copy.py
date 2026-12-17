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

# unbind_copy test shapes
UNBIND_COPY_SHAPES = [
    (2, 3),
    (3, 4),
    (4, 8),
    (2, 3, 4),
    (4, 8, 16),
    (2, 4, 8, 16),
]

# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, negative dims,
# non-contiguous layouts and zero/empty-size edge cases.
# ---------------------------------------------------------------------------

# All six POINTWISE_SHAPES entries are unbind-able: every ndim 0-5 except ()
# which has no dim to unbind and is exercised by the dedicated error test.
UNBIND_COPY_EXT_SHAPES = [s for s in utils.POINTWISE_SHAPES if len(s) > 0]

# Every supported dtype: unbind_copy is copy semantics, so all ATen-accepted
# dtypes must round-trip byte-identically.
UNBIND_COPY_DTYPES = (
    utils.FLOAT_DTYPES
    + utils.BYTE_DTYPES
    + [torch.int32, torch.int64]
    + utils.FP8_DTYPES
)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("rng", utils.VALUE_RANGES, ids=lambda r: "-".join(map(str, r)))
@pytest.mark.parametrize("shape", UNBIND_COPY_EXT_SHAPES)
@pytest.mark.parametrize("dtype", UNBIND_COPY_DTYPES)
def test_unbind_copy_value_ranges(shape, rng, dtype):
    # dim=0 keeps the grid finite; the dim sweep lives in its own test.
    dim = 0
    if dtype in utils.BYTE_DTYPES + [torch.int32, torch.int64]:
        inp = utils.make_range_input(shape, dtype, rng).to(flag_gems.device)
    elif dtype in utils.FP8_DTYPES:
        # fp8 has no direct GPU random init; sample in fp32 and cast. The fp32
        # dtype_max window overflows fp8 on cast, so clamp to the fp8 range and
        # keep nan/inf out of a pure copy-semantics check.
        info = torch.finfo(dtype)
        fp32 = utils.make_range_input(shape, torch.float32, rng).clamp(
            info.min, info.max
        )
        inp = fp32.to(dtype)
    else:
        inp = utils.make_range_input(shape, dtype, rng)

    ref_inp = utils.to_reference(inp)
    ref_out = torch.unbind_copy(ref_inp, dim)
    res_out = flag_gems.unbind_copy(inp, dim)

    assert len(res_out) == len(ref_out)
    for res, ref in zip(res_out, ref_out):
        utils.gems_assert_equal(res, ref)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("dim", [-1, -2, -3])
@pytest.mark.parametrize("shape", UNBIND_COPY_EXT_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_unbind_copy_negative_dim(shape, dim, dtype):
    if -dim > len(shape):
        pytest.skip(f"dim {dim} out of range for shape {shape}")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.unbind_copy(ref_inp, dim)
    res_out = flag_gems.unbind_copy(inp, dim)

    assert len(res_out) == len(ref_out)
    for res, ref in zip(res_out, ref_out):
        utils.gems_assert_equal(res, ref)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("dim", [0, -1])
def test_unbind_copy_non_contiguous(dtype, dim):
    # Strided inputs must be gathered by logical index, not raw memory order.
    base = torch.randn((16, 128, 64), dtype=torch.float32, device=flag_gems.device).to(
        dtype
    )
    layouts = {
        "transpose": base.transpose(0, 2),
        "strided": base[::2, ::4, ::8],
        "swapped": base.permute(2, 0, 1),
    }
    for name, inp in layouts.items():
        ref_inp = utils.to_reference(inp)
        ref_out = torch.unbind_copy(ref_inp, dim)
        res_out = flag_gems.unbind_copy(inp, dim)
        assert len(res_out) == len(ref_out), name
        for res, ref in zip(res_out, ref_out):
            utils.gems_assert_equal(res, ref)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("dtype", UNBIND_COPY_DTYPES)
def test_unbind_copy_zero_numel_dim(dtype):
    # Unbinding along a size-0 dim returns an empty list.
    inp = torch.randn((0, 8), dtype=torch.float32, device=flag_gems.device).to(dtype)
    res_out = flag_gems.unbind_copy(inp, 0)
    assert res_out == []

    # ATen short-circuits every zero-numel input to an empty result list,
    # regardless of whether the unbound dim itself has size 0.
    inp2 = torch.randn((3, 0, 5), dtype=torch.float32, device=flag_gems.device).to(
        dtype
    )
    ref_out2 = torch.unbind_copy(utils.to_reference(inp2), 1)
    res_out2 = flag_gems.unbind_copy(inp2, 1)
    assert len(res_out2) == len(ref_out2) == 0


@pytest.mark.unbind_copy
@pytest.mark.parametrize("dtype", UNBIND_COPY_DTYPES)
def test_unbind_copy_one_dim_to_zero_dim(dtype):
    # Unbinding a 1-D tensor yields 0-dim scalar copies.
    inp = torch.randn((8,), dtype=torch.float32, device=flag_gems.device).to(dtype)
    ref_inp = utils.to_reference(inp)

    for dim in (0, -1):
        ref_out = torch.unbind_copy(ref_inp, dim)
        res_out = flag_gems.unbind_copy(inp, dim)
        assert len(res_out) == len(ref_out) == 8
        for res, ref in zip(res_out, ref_out):
            assert res.ndim == 0
            utils.gems_assert_equal(res, ref)


@pytest.mark.unbind_copy
def test_unbind_copy_zero_dim_raises():
    # A 0-dim tensor has no dim 0 to unbind; match the ATen IndexError.
    inp = torch.randn((), device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    with pytest.raises(IndexError):
        torch.unbind_copy(ref_inp, 0)
    with pytest.raises(IndexError):
        flag_gems.unbind_copy(inp, 0)


@pytest.mark.unbind_copy
def test_unbind_copy_out_of_range_dim_raises():
    # dim=5 on a 4-D tensor (and its negative counterpart) must raise.
    inp = torch.randn((2, 3, 4, 5), device=flag_gems.device)
    with pytest.raises(IndexError):
        flag_gems.unbind_copy(inp, 4)
    with pytest.raises(IndexError):
        flag_gems.unbind_copy(inp, -5)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int64])
def test_unbind_copy_result_independence(dtype):
    # unbind_copy returns copies: mutating one slice must not leak into the
    # input or the sibling slices.
    inp = torch.randn((4, 8), dtype=torch.float32, device=flag_gems.device).to(dtype)
    snapshot = inp.clone()
    outs = flag_gems.unbind_copy(inp, 0)
    outs[0].view(-1)[0] += 1
    outs[1].view(-1)[-1] += 1
    # Direct comparison: under --ref cpu the assert helper relocates operands,
    # which would mask a genuine device mismatch here.
    assert torch.equal(inp, snapshot)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("shape", UNBIND_COPY_EXT_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.int8])
def test_unbind_copy_dim_meaningful_shape(shape, dtype):
    # Sweep every valid positive dim once per shape so each dim position is
    # covered on top of the dim=0 grid.
    if dtype is torch.int8:
        inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    for dim in range(len(shape)):
        ref_out = torch.unbind_copy(ref_inp, dim)
        res_out = flag_gems.unbind_copy(inp, dim)
        assert len(res_out) == len(ref_out)
        for res, ref in zip(res_out, ref_out):
            assert tuple(res.shape) == tuple(ref.shape)
            utils.gems_assert_equal(res, ref)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("shape", UNBIND_COPY_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_unbind_copy(shape, dim, dtype):
    if dim >= len(shape):
        pytest.skip(f"dim {dim} >= len(shape) {len(shape)}")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.unbind_copy(ref_inp, dim)
    res_out = flag_gems.unbind_copy(inp, dim)

    assert len(res_out) == len(
        ref_out
    ), f"Length mismatch: {len(res_out)} vs {len(ref_out)}"

    for i, (res, ref) in enumerate(zip(res_out, ref_out)):
        utils.gems_assert_equal(res, ref)


def _make_low_precision_input(shape, dtype):
    """fp8/integer inputs have no direct GPU random init; sample in fp32 and cast."""
    if dtype in utils.BYTE_DTYPES:
        return utils.randint_in_range(shape, dtype).to(flag_gems.device)
    # FP8_DTYPES is arch-gated in accuracy_utils.py; the copy kernels accept
    # fp8 like native alias_copy/unbind_copy do.
    return torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)


LOW_PRECISION_DTYPES = utils.BYTE_DTYPES + utils.FP8_DTYPES


@pytest.mark.unbind_copy
@pytest.mark.parametrize("shape", UNBIND_COPY_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_unbind_copy_low_precision(shape, dim, dtype):
    # Native unbind_copy accepts int8/uint8/fp8 (copy semantics); reuse the
    # float case with low-precision inputs.
    if dim >= len(shape):
        pytest.skip(f"dim {dim} >= len(shape) {len(shape)}")

    inp = _make_low_precision_input(shape, dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.unbind_copy(ref_inp, dim)
    res_out = flag_gems.unbind_copy(inp, dim)

    assert len(res_out) == len(ref_out)
    for res, ref in zip(res_out, ref_out):
        utils.gems_assert_equal(res, ref)


@pytest.mark.unbind_copy
@pytest.mark.parametrize("shape", UNBIND_COPY_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_unbind_copy_default_dim(shape, dtype):
    # Test with default dim=0
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.unbind_copy(ref_inp)
    res_out = flag_gems.unbind_copy(inp)

    assert len(res_out) == len(
        ref_out
    ), f"Length mismatch: {len(res_out)} vs {len(ref_out)}"

    for i, (res, ref) in enumerate(zip(res_out, ref_out)):
        utils.gems_assert_equal(res, ref)
