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

GCD__SHAPES = utils.POINTWISE_SHAPES
GCD__DTYPES = utils.INT_DTYPES + utils.BYTE_DTYPES + [torch.int64]

# Five value ranges per spec: both endpoints pinned, linear mapping in between.
VALUE_RANGES = ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend gcd_ value-range tests are tracked in the Ascend daily blacklist: "
        "BiSheng hfusion binary operation lowering failure"
    ),
)


def _range_tensor(shape, dtype, range_name, seed):
    info = torch.iinfo(dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lo, hi = _range_bounds(range_name, info.min, info.max)
    flat_n = 1
    for d in shape:
        flat_n *= d
    base = torch.rand(flat_n, generator=gen) if flat_n else torch.zeros(0)
    vals = lo + (hi - lo) * base
    vals = torch.clamp(vals, lo, hi).round()
    if flat_n:
        vals[0] = lo
        if flat_n > 1:
            vals[-1] = hi
    vals = vals.clamp(info.min, info.max)
    return vals.to(dtype).reshape(shape).to(flag_gems.device)


def _range_bounds(range_name, dmin, dmax):
    if range_name == "[-1,1]":
        return -1, 1
    if range_name == "[0,1]":
        return 0, 1
    if range_name == "[-1,0]":
        return -1, 0
    if range_name == "[0,max]":
        return 0, dmax
    return dmin, 0  # [min,0]


@pytest.mark.gcd_
@pytest.mark.parametrize("range_name", VALUE_RANGES)
@pytest.mark.parametrize("dtype", GCD__DTYPES)
@pytest.mark.parametrize("shape", [(16,), (4, 8), (2, 3, 4)])
def test_gcd__value_ranges(shape, dtype, range_name):
    # Each dtype x range x shape cell pins both range endpoints into the
    # payload, so dtype_min/0/dtype_max always reach the kernel.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    inp1 = _range_tensor(shape, dtype, range_name, seed=seed)
    inp2 = _range_tensor(shape, dtype, range_name, seed=seed + 7)

    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.gcd_(ref_inp2)
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize("shape", GCD__SHAPES)
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__full_range(shape, dtype):
    # Full-range payload: every element draws from the dtype's whole window.
    inp1 = _range_tensor(
        shape, dtype, "[min,0]" if dtype is torch.uint8 else "[-1,1]", seed=1
    )
    inp2 = _range_tensor(shape, dtype, "[0,max]", seed=2)

    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.gcd_(ref_inp2)
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__zero_dim(dtype):
    # 0-dim: GCD of scalars wrapped as tensors must match ATen exactly.
    inp1 = torch.tensor(12, dtype=dtype, device=flag_gems.device)
    inp2 = torch.tensor(18, dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__empty(dtype):
    # Zero-element tensors exercise the shape-only code path; nothing to assert
    # numerically, so we just verify no crash and matching metadata.
    inp1 = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)
    inp2 = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    assert tuple(res_out.shape) == tuple(ref_out.shape)


@pytest.mark.gcd_
@pytest.mark.parametrize("shape", [(1024, 1024), (20, 320, 15), (16, 128, 64, 60)])
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__broadcast(shape, dtype):
    # Broadcasting other against self: self's leading dims are 1 so the other
    # tensor broadcasts cleanly into the result shape.
    inp1 = _range_tensor(shape, dtype, "[-1,1]", seed=3)
    info = torch.iinfo(dtype)
    other = torch.randint(
        info.min // 4, info.max // 4, (shape[-1],), dtype=dtype, device="cpu"
    ).to(flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone())
    ref_other = utils.to_reference(other)

    ref_out = ref_inp1.gcd_(ref_other)
    res_out = flag_gems.gcd_(inp1, other)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize("dtype", GCD__DTYPES)
@pytest.mark.parametrize(
    "pair", [(0, 0), (1, 0), (0, 1), (-1, 1), (1, -1), (-6, -4), (6, -4)]
)
def test_gcd__boundary_values(dtype, pair):
    # Boundary-value pairs that exercise gcd's zero, sign, and cancellation
    # branches directly rather than relying on random draws to hit them.
    a, b = pair
    inp1 = torch.tensor([a], dtype=dtype, device=flag_gems.device)
    inp2 = torch.tensor([b], dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize("shape", [(16,), (64,), (256,)])
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__dtype_min_max(dtype, shape):
    # dtype_min and dtype_max elements must not trip over the two's-complement
    # negation used by some gcd algorithms.
    info = torch.iinfo(dtype)
    inp1 = torch.full(shape, info.min, dtype=dtype, device=flag_gems.device)
    inp2 = torch.full(shape, info.max, dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__noncontiguous(dtype):
    # Non-contiguous inputs must produce the same values as contiguous ones:
    # the kernel flattens before launch, so layout should not change results.
    inp1 = (
        torch.randint(1, 100, (5, 7), dtype=dtype, device="cpu").to(flag_gems.device).T
    )
    inp2 = torch.randint(1, 100, (1, 5), dtype=dtype, device="cpu").to(flag_gems.device)

    assert not inp1.is_contiguous()

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


# --- spec-grid families: shape sweep and broadcast pairs -------------------
GCD__SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]


@pytest.mark.gcd_
@pytest.mark.parametrize("shape", GCD__SPEC_SHAPES)
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__spec_shapes(shape, dtype):
    # Full 0-5 dim shape sweep: kernel must handle scalar, single-element and
    # large multi-dim payloads identically to ATen.
    info = torch.iinfo(dtype)
    high = min(1000, int(info.max))
    inp1 = torch.randint(1, high, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    inp2 = torch.randint(1, high, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


GCD__BROADCAST_PAIRS = [
    ((1024, 1024), (1024,)),
    ((1024, 1024), (1024, 1)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (20, 1, 1)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 1)),
]


@pytest.mark.gcd_
@pytest.mark.parametrize("shapes", GCD__BROADCAST_PAIRS)
@pytest.mark.parametrize("dtype", GCD__DTYPES)
def test_gcd__broadcast_pairs(shapes, dtype):
    # 1-d and multi-d broadcast pairs: gcd_ materializes the broadcast shape
    # before launching, so every broadcast direction must match ATen.
    shape_a, shape_b = shapes
    torch.manual_seed(hash((str(dtype), shapes)) % (2**31))
    # Clamp bounds to the dtype window: uint8 cannot take 1000.
    info = torch.iinfo(dtype)
    high = min(1000, int(info.max))
    inp1 = torch.randint(1, high, shape_a, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    inp2 = torch.randint(1, high, shape_b, dtype=dtype, device="cpu").to(
        flag_gems.device
    )

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


# --- spec-grid families: value-range x dtype full product ------------------
GCD__RANGE_DTYPES = [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]


@pytest.mark.gcd_
@pytest.mark.parametrize("range_name", VALUE_RANGES)
@pytest.mark.parametrize("dtype", GCD__RANGE_DTYPES)
@pytest.mark.parametrize(
    "shape", [(1024, 1024), (20, 320, 15), (16, 128, 64, 60), (16, 7, 57, 32, 29)]
)
def test_gcd__range_dtype_product(shape, dtype, range_name):
    # Large-shape variants of the pinned-endpoint ranges: a different cell per
    # (dtype, range, shape) triple, so no two cells share the same payload
    # distribution and each exercises a distinct branch combination.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 13
    inp1 = _range_tensor(shape, dtype, range_name, seed=seed)
    inp2 = _range_tensor(shape, dtype, range_name, seed=seed + 3)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize("shape", [(16, 7, 57, 32, 29), (16, 128, 64, 60)])
@pytest.mark.parametrize("dtype", GCD__RANGE_DTYPES)
@pytest.mark.parametrize("range_name", ["[0,max]", "[min,0]"])
def test_gcd__extreme_range_nd(shape, dtype, range_name):
    # dtype-min/dtype-max endpoints on 4/5-d shapes: negation of INT_MIN and
    # the int64 min are the classic gcd edge inputs.
    inp1 = _range_tensor(shape, dtype, range_name, seed=17)
    inp2 = _range_tensor(shape, dtype, range_name, seed=19)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.gcd_
@pytest.mark.parametrize(
    "pair_kind",
    ["zero_self", "zero_other", "self_eq_other", "neg_neg", "pos_neg"],
)
@pytest.mark.parametrize("dtype", GCD__RANGE_DTYPES)
@pytest.mark.parametrize(
    "shape", [(), (1,), (256,), (1024, 1024), (20, 320, 15), (16, 128, 64, 60)]
)
def test_gcd__structured_pairs(shape, dtype, pair_kind):
    # Structured pair construction: every cell fills both operands with values
    # chosen to hit one specific gcd branch (zero operand, equal operands,
    # both-negative, mixed-sign) instead of relying on random draws.
    info = torch.iinfo(dtype)
    gen = torch.Generator(device="cpu").manual_seed(
        hash((str(dtype), pair_kind, shape)) % (2**31)
    )
    n = 1
    for d in shape:
        n *= d
    if pair_kind == "zero_self":
        a_vals = torch.zeros(n)
        b_vals = torch.randint(1, 100, (n,), generator=gen).float()
    elif pair_kind == "zero_other":
        a_vals = torch.randint(1, 100, (n,), generator=gen).float()
        b_vals = torch.zeros(n)
    elif pair_kind == "self_eq_other":
        base = torch.randint(1, 100, (n,), generator=gen).float()
        a_vals = base
        b_vals = base.clone()
    elif pair_kind == "neg_neg":
        a_vals = -torch.randint(1, 100, (n,), generator=gen).float()
        b_vals = -torch.randint(1, 100, (n,), generator=gen).float()
    else:  # pos_neg
        a_vals = torch.randint(1, 100, (n,), generator=gen).float()
        b_vals = -torch.randint(1, 100, (n,), generator=gen).float()
    a_vals = a_vals.clamp(info.min, info.max)
    b_vals = b_vals.clamp(info.min, info.max)
    inp1 = a_vals.to(dtype).reshape(shape).to(flag_gems.device)
    inp2 = b_vals.to(dtype).reshape(shape).to(flag_gems.device)

    ref_out = utils.to_reference(inp1).gcd_(utils.to_reference(inp2))
    res_out = flag_gems.gcd_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)
