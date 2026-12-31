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

# fp8 is not implemented by either ATen or the gems kernel (the kernel gate
# raises RuntimeError), so it never enters the positive parametrization; byte
# dtypes are supported by both and follow the float path with integer inputs.
HEAVISIDE__DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES


@pytest.mark.heaviside_
@pytest.mark.parametrize("shape", [(2, 3), (128, 256), (512, 512)])
@pytest.mark.parametrize("dtype", HEAVISIDE__DTYPES)
@pytest.mark.parametrize("values_kind", ["same", "scalar", "row", "col"])
@pytest.mark.parametrize("zero_fraction", [0.0, 0.2])
def test_heaviside_(shape, dtype, values_kind, zero_fraction):
    if dtype in utils.BYTE_DTYPES:
        # torch.randint rejects negative bounds for uint8.
        low = 0 if dtype is torch.uint8 else -2
        self_input = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        rand = lambda *s: torch.randint(1, 9, s, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        self_input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        rand = lambda *s: torch.randn(s, dtype=dtype, device=flag_gems.device)
    if zero_fraction > 0.0:
        zmask = torch.rand(shape, device=flag_gems.device) < zero_fraction
        self_input = self_input.masked_fill(zmask, 0)

    if values_kind == "same":
        values = rand(*shape)
    elif values_kind == "scalar":
        values = rand()
    elif values_kind == "row":
        values = rand(1, shape[1])
    else:  # col
        values = rand(shape[0], 1)

    ref_self = utils.to_reference(self_input, True)
    ref_values = utils.to_reference(values, True)
    ref_out = torch.ops.aten.heaviside_(ref_self, ref_values)

    act_self = self_input.clone()
    res_out = flag_gems.heaviside_(act_self, values)

    # In-place: result and mutated self both match the reference.
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(act_self, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_heaviside__unsupported_dtype(dtype):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU aborts while constructing fp8 device tensors "
            "(torch.zeros with dtype=fp8), before heaviside_ is called"
        )
    # The gems entrypoint rejects fp8 with RuntimeError, mirroring ATen's
    # NotImplementedError, instead of crashing inside Triton compilation.
    inp = torch.zeros(8, dtype=dtype, device=flag_gems.device)
    values = torch.ones(8, dtype=dtype, device=flag_gems.device)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.heaviside_(inp, values)


# --- spec-grid families -----------------------------------------------------
HEAVISIDE__SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]
HEAVISIDE__FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

HEAVISIDE__RANGES = ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]


def _heaviside__range_tensor(shape, dtype, range_name, seed):
    if dtype.is_floating_point:
        dmin, dmax = torch.finfo(dtype).min, torch.finfo(dtype).max
    else:
        dmin, dmax = torch.iinfo(dtype).min, torch.iinfo(dtype).max
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if range_name == "[-1,1]":
        lo, hi = -1.0, 1.0
    elif range_name == "[0,1]":
        lo, hi = 0.0, 1.0
    elif range_name == "[-1,0]":
        lo, hi = -1.0, 0.0
    elif range_name == "[0,max]":
        lo, hi = 0.0, dmax
    else:
        lo, hi = dmin, 0.0
    n = 1
    for d in shape:
        n *= d
    base = torch.rand(n, generator=gen) if n else torch.zeros(0)
    vals = lo + (hi - lo) * base
    if n:
        vals[0] = lo
        if n > 1:
            vals[-1] = hi
    if dtype.is_floating_point:
        finfo = torch.finfo(dtype)
        vals = vals.clamp(finfo.min, finfo.max)
    return vals.to(dtype).reshape(shape).to(flag_gems.device)


@pytest.mark.heaviside_
@pytest.mark.parametrize("range_name", HEAVISIDE__RANGES)
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (4, 8)])
def test_heaviside__value_ranges(shape, dtype, range_name):
    # Pinned-endpoint in-place ranges: 0.0, +/-1.0 and finite extremes reach
    # the kernel, and the in-place result must equal ATen's heaviside_.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    self_tensor = _heaviside__range_tensor(shape, dtype, range_name, seed)
    values = _heaviside__range_tensor(shape, dtype, "[0,1]", seed + 1)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("shape", HEAVISIDE__SPEC_SHAPES)
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_heaviside__spec_shapes(shape, dtype):
    # 0-5 dim in-place sweep incl. byte dtypes: scalar, single-element and
    # large multi-dim payloads must all match ATen.
    if dtype in utils.BYTE_DTYPES:
        low = 0 if dtype is torch.uint8 else -2
        self_tensor = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        values = torch.randint(1, 9, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        values = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        if self_tensor.numel():
            self_tensor = self_tensor.masked_fill(
                torch.rand(shape, device=flag_gems.device) < 0.2, 0.0
            )

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


HEAVISIDE__BROADCAST_PAIRS = [
    ((1024, 1024), (1024,)),
    ((1024, 1024), (1024, 1)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (20, 1, 1)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 1)),
]


@pytest.mark.heaviside_
@pytest.mark.parametrize("shapes", HEAVISIDE__BROADCAST_PAIRS)
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
def test_heaviside__broadcast(shapes, dtype):
    # values broadcasting into the in-place self: self keeps its shape while
    # values expands; every direction must match ATen.
    shape_a, shape_b = shapes
    torch.manual_seed(hash((str(dtype), shapes)) % (2**31))
    self_tensor = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
    self_tensor = self_tensor.masked_fill(
        torch.rand(shape_a, device=flag_gems.device) < 0.2, 0.0
    )
    values = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


HEAVISIDE__SCALAR_VALUES = [0.0, 1.0, -1.0, 0.5, -0.5, 2.0]


@pytest.mark.heaviside_
@pytest.mark.parametrize("scalar", HEAVISIDE__SCALAR_VALUES)
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES + utils.BYTE_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (20, 320, 15)])
def test_heaviside__zero_dim_values(shape, dtype, scalar):
    # values as a 0-dim tensor expanded in place: each element sign branch must
    # take its ATen-matching value.
    if dtype in utils.BYTE_DTYPES:
        low = 0 if dtype is torch.uint8 else -2
        self_tensor = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        values = torch.tensor(int(scalar), dtype=dtype, device=flag_gems.device)
    else:
        self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        self_tensor = self_tensor.masked_fill(
            torch.rand(shape, device=flag_gems.device) < 0.3, 0.0
        )
        values = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES + utils.BYTE_DTYPES)
@pytest.mark.parametrize("shape", [(1024, 1024), (16, 128, 64, 60)])
def test_heaviside__inplace_identity(shape, dtype):
    # In-place identity contract: the returned tensor IS the input, with the
    # original data_ptr, shape and stride; the values operand is unmodified.
    if dtype in utils.BYTE_DTYPES:
        low = 0 if dtype is torch.uint8 else -2
        self_tensor = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        values = torch.randint(1, 9, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        values = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ptr_before = self_tensor.data_ptr()
    stride_before = tuple(self_tensor.stride())
    values_bytes = values.clone()

    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    assert res_out.data_ptr() == ptr_before
    assert tuple(res_out.stride()) == stride_before
    assert torch.equal(values, values_bytes)


@pytest.mark.heaviside_
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
def test_heaviside__empty_and_zero_dim(dtype):
    # Zero-element and 0-dim in-place: shape-only path must not crash and must
    # leave metadata matching ATen.
    for shape in [(0,), (2, 0, 3), ()]:
        self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        values = torch.randn(shape, dtype=dtype, device=flag_gems.device)

        ref_out = torch.ops.aten.heaviside_(
            utils.to_reference(self_tensor.clone(), True),
            utils.to_reference(values, True),
        )
        res_out = flag_gems.heaviside_(self_tensor, values)

        assert res_out is self_tensor
        assert tuple(res_out.shape) == tuple(ref_out.shape)


@pytest.mark.heaviside_
@pytest.mark.parametrize("range_name", ["[0,max]", "[-1,0]", "[-1,1]"])
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape", [(1024, 1024), (16, 128, 64, 60), (16, 7, 57, 32, 29)]
)
def test_heaviside__range_big_shape(shape, dtype, range_name):
    # Pinned-endpoint in-place ranges on the largest spec shapes: branch
    # coverage per (dtype, range) pair must hold at scale.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 11
    self_tensor = _heaviside__range_tensor(shape, dtype, range_name, seed)
    values = _heaviside__range_tensor(shape, dtype, "[0,1]", seed + 2)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("scalar", [0.0, 1.0, -1.0, 0.5])
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(1024, 1024), (16, 7, 57, 32, 29)])
def test_heaviside__scalar_big_shape(shape, dtype, scalar):
    # 0-dim values on the largest in-place shapes: broadcast-scalar path must
    # agree per element sign branch at scale.
    self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    self_tensor = self_tensor.masked_fill(
        torch.rand(shape, device=flag_gems.device) < 0.3, 0.0
    )
    values = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("shape", HEAVISIDE__SPEC_SHAPES)
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
def test_heaviside__shape_dtype_product(shape, dtype):
    # Full (shape, dtype) in-place product with mixed-sign payloads and ~20%
    # zeros: every remaining ndim x precision pair carries its own distribution.
    self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    values = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if self_tensor.numel():
        self_tensor = self_tensor.masked_fill(
            torch.rand(shape, device=flag_gems.device) < 0.2, 0.0
        )

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("values_kind", ["same", "row", "col", "zero_dim"])
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("shape", [(1024, 1024), (20, 320, 15), (16, 7, 57, 32, 29)])
def test_heaviside__byte_broadcast_big(shape, dtype, values_kind):
    # Byte dtypes in place on large shapes with values broadcast along
    # rows/columns/0-dim: ATen preserves the byte output dtype (no opmath), so
    # every direction must match exactly.
    low = 0 if dtype is torch.uint8 else -2
    self_tensor = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    if values_kind == "same":
        values = torch.randint(1, 9, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    elif values_kind == "row":
        row_shape = (1,) * (len(shape) - 1) + (shape[-1],)
        values = torch.randint(1, 9, row_shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    elif values_kind == "col":
        col_shape = (shape[0],) + (1,) * (len(shape) - 1)
        values = torch.randint(1, 9, col_shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        values = torch.randint(1, 9, (), dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("range_name", HEAVISIDE__RANGES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (256,), (20, 320, 15)])
def test_heaviside__byte_value_ranges(shape, dtype, range_name):
    # Pinned-endpoint integer ranges on byte dtypes in place: int8 covers the
    # negative branch, uint8 the non-negative one; endpoints reach the branch
    # checks through the expand_as/contiguous path.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    if dtype is torch.uint8:
        info = torch.iinfo(dtype)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        n = 1
        for d in shape:
            n *= d
        vals = torch.randint(0, 256, (n,), generator=gen)
        if n:
            vals[0] = 0
            if n > 1:
                vals[-1] = info.max
        self_tensor = vals.to(dtype).reshape(shape).to(flag_gems.device)
    else:
        self_tensor = _heaviside__range_tensor(shape, dtype, range_name, seed)
    values = torch.randint(1, 9, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


HEAVISIDE__SELF_VALUES = [0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5]
HEAVISIDE__VALUES = [0.0, 1.0, -1.0, 2.0]


@pytest.mark.heaviside_
@pytest.mark.parametrize("value", HEAVISIDE__VALUES)
@pytest.mark.parametrize("self_val", HEAVISIDE__SELF_VALUES)
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
def test_heaviside__special_grid(dtype, self_val, value):
    # Finite (self, values) product in place: zero branch passes values through
    # with ATen sign semantics; positive/negative branches yield 1/0.
    self_tensor = torch.tensor([self_val], dtype=dtype, device=flag_gems.device)
    values = torch.tensor([value], dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("shape", [(1,), (256,), (20, 320, 15), (16, 128, 64, 60)])
@pytest.mark.parametrize("dtype", HEAVISIDE__FLOAT_DTYPES)
def test_heaviside__noncontiguous_self(dtype, shape):
    # In-place on a non-contiguous self view: the kernel materializes,
    # computes, and copies back, so the caller's view must match ATen.
    if shape[0] < 2:
        pytest.skip("need at least 2 rows to make a non-contiguous view")
    base = torch.randn(
        (shape[0] * 2,) + shape[1:], dtype=dtype, device=flag_gems.device
    )
    self_tensor = base[::2]
    assert not self_tensor.is_contiguous()
    values = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside_(
        utils.to_reference(self_tensor.clone(), True),
        utils.to_reference(values, True),
    )
    res_out = flag_gems.heaviside_(self_tensor, values)

    assert res_out is self_tensor
    utils.gems_assert_close(res_out, ref_out, dtype)
