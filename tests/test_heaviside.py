import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# ATen's heaviside preserves the input dtype (TensorIterator, no opmath), so
# byte dtypes get byte outputs; the float generator below only feeds float
# dtypes, integer dtypes take the randint branch.
HEAVISIDE_INT_DTYPES = utils.BYTE_DTYPES


def _heaviside_inputs(shape, dtype):
    """Build (self, values) with ~10% zeros in self, per dtype family."""
    if dtype in HEAVISIDE_INT_DTYPES:
        # torch.randint rejects negative bounds for uint8, so unsigned inputs
        # draw from [0, 3); the negative branch is covered by int8.
        low = 0 if dtype is torch.uint8 else -2
        self_tensor = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        values_tensor = torch.randint(1, 9, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        mask = torch.rand(shape, device=flag_gems.device) < 0.1
        self_tensor[mask] = 0
    else:
        self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        values_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        mask = torch.rand(shape, device=flag_gems.device) < 0.1
        self_tensor[mask] = 0.0
    return self_tensor, values_tensor


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", [(2, 3), (128, 256), (512, 512)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + HEAVISIDE_INT_DTYPES)
def test_heaviside_tensor(shape, dtype):
    self_tensor, values_tensor = _heaviside_inputs(shape, dtype)

    ref_self = utils.to_reference(self_tensor)
    ref_values = utils.to_reference(values_tensor)

    ref_out = torch.ops.aten.heaviside(ref_self, ref_values)

    act_out = flag_gems.heaviside(self_tensor, values_tensor)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", [(2, 3), (128, 256), (512, 512)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + HEAVISIDE_INT_DTYPES)
def test_heaviside_out(shape, dtype):
    self_tensor, values_tensor = _heaviside_inputs(shape, dtype)

    ref_self = utils.to_reference(self_tensor)
    ref_values = utils.to_reference(values_tensor)
    ref_out_buf = torch.empty_like(ref_self)

    ref_out = torch.ops.aten.heaviside.out(ref_self, ref_values, out=ref_out_buf)

    act_out_buf = torch.empty_like(self_tensor)
    act_out = flag_gems.heaviside_out(self_tensor, values_tensor, out=act_out_buf)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)


# --- spec-grid families -----------------------------------------------------
HEAVISIDE_SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]
HEAVISIDE_FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

# Five value ranges per spec; endpoints pinned, linear mapping in between.
HEAVISIDE_RANGES = ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]


def _heaviside_range_tensor(shape, dtype, range_name, seed):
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


@pytest.mark.heaviside
@pytest.mark.parametrize("range_name", HEAVISIDE_RANGES)
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (4, 8)])
def test_heaviside_value_ranges(shape, dtype, range_name):
    # Each (dtype, range) cell pins the range endpoints into self so the
    # zero/negative/positive branches all see boundary values.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    self_tensor = _heaviside_range_tensor(shape, dtype, range_name, seed)
    values = _heaviside_range_tensor(shape, dtype, "[0,1]", seed + 1)

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", HEAVISIDE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_heaviside_spec_shapes(shape, dtype):
    # 0-5 dim sweep incl. byte dtypes: scalar, single-element and large
    # multi-dim payloads must all match ATen.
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

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


HEAVISIDE_BROADCAST_PAIRS = [
    ((1024, 1024), (1024,)),
    ((1024, 1024), (1024, 1)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (20, 1, 1)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 1)),
]


@pytest.mark.heaviside
@pytest.mark.parametrize("shapes", HEAVISIDE_BROADCAST_PAIRS)
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES)
def test_heaviside_broadcast(shapes, dtype):
    # 1-d and multi-d broadcast of values against self: the out-of-place op
    # materializes the broadcast shape, so every direction must match ATen.
    shape_a, shape_b = shapes
    torch.manual_seed(hash((str(dtype), shapes)) % (2**31))
    self_tensor = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
    self_tensor = self_tensor.masked_fill(
        torch.rand(shape_a, device=flag_gems.device) < 0.2, 0.0
    )
    values = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


HEAVISIDE_SCALAR_VALUES = [0.0, 1.0, -1.0, 0.5, -0.5, 2.0]


@pytest.mark.heaviside
@pytest.mark.parametrize("scalar", HEAVISIDE_SCALAR_VALUES)
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES + utils.BYTE_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (20, 320, 15)])
def test_heaviside_zero_dim_values(shape, dtype, scalar):
    # values as a 0-dim tensor: broadcasting a scalar-valued tensor into self
    # must agree with ATen for every element sign branch.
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

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


# NaN/±inf self now match ATen (kernel fixed to use a literal-zero else branch,
# so NaN falls through to 0, +inf to 1, -inf to 0) and stay in the grid.
HEAVISIDE_SPECIAL_SELF = [
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    1.0,
    -1.0,
    2.0,
    -2.0,
]
HEAVISIDE_SPECIAL_VALUES = [0.0, 1.0, -1.0, 2.0]


@pytest.mark.heaviside
@pytest.mark.parametrize("value", HEAVISIDE_SPECIAL_VALUES)
@pytest.mark.parametrize("self_val", HEAVISIDE_SPECIAL_SELF)
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES)
def test_heaviside_special_grid(dtype, self_val, value):
    # Full (self, values) special-value product: NaN self must yield 0 like
    # ATen (comparison false on both sides), +/-inf self yields 0/1, and the
    # zero branch passes values through with sign preserved.
    self_tensor = torch.tensor([self_val], dtype=dtype, device=flag_gems.device)
    values = torch.tensor([value], dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype, equal_nan=True)


@pytest.mark.heaviside
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_heaviside_empty_and_zero_dim(dtype):
    # Zero-element and 0-dim tensors: shape-only paths must not crash and must
    # agree with ATen on metadata.
    for shape in [(0,), (2, 0, 3), ()]:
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

        ref_out = torch.ops.aten.heaviside(
            utils.to_reference(self_tensor), utils.to_reference(values)
        )
        res_out = flag_gems.heaviside(self_tensor, values)

        assert tuple(res_out.shape) == tuple(ref_out.shape)


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", [(1024, 1024), (16, 128, 64, 60)])
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_heaviside_out_value_ranges(shape, dtype):
    # heaviside_out variant on large shapes: caller-side out must match the
    # ATen .out overload value-for-value.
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
        self_tensor = self_tensor.masked_fill(
            torch.rand(shape, device=flag_gems.device) < 0.2, 0.0
        )

    ref_self = utils.to_reference(self_tensor)
    ref_values = utils.to_reference(values)
    ref_out_buf = torch.empty_like(ref_self)
    ref_out = torch.ops.aten.heaviside.out(ref_self, ref_values, out=ref_out_buf)

    act_out_buf = torch.empty_like(self_tensor)
    act_out = flag_gems.heaviside_out(self_tensor, values, out=act_out_buf)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)
    utils.gems_assert_close(act_out_buf, ref_out_buf, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("range_name", ["[0,max]", "[-1,0]"])
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
def test_heaviside_range_big_shape(shape, dtype, range_name):
    # Pinned-endpoint ranges on the two largest spec shapes: per-cell branch
    # coverage (zero/negative/positive) must hold at 4/5-d scale.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 11
    self_tensor = _heaviside_range_tensor(shape, dtype, range_name, seed)
    values = _heaviside_range_tensor(shape, dtype, "[0,1]", seed + 2)

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("scalar", [0.0, 1.0, -1.0])
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29), (1024, 1024)]
)
def test_heaviside_scalar_big_shape(shape, dtype, scalar):
    # 0-dim values tensor on the largest shapes: the broadcast-scalar path must
    # agree with ATen per element sign branch at scale.
    self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    self_tensor = self_tensor.masked_fill(
        torch.rand(shape, device=flag_gems.device) < 0.3, 0.0
    )
    values = torch.tensor(scalar, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", HEAVISIDE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES)
def test_heaviside_shape_dtype_product(shape, dtype):
    # Full (shape, dtype) product with mixed-sign payloads and ~20% zeros:
    # complements the range families by covering every remaining ndim x
    # precision pair with its own seeded distribution.
    self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    values = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if self_tensor.numel():
        self_tensor = self_tensor.masked_fill(
            torch.rand(shape, device=flag_gems.device) < 0.2, 0.0
        )

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("value", HEAVISIDE_SPECIAL_VALUES)
@pytest.mark.parametrize("self_val", HEAVISIDE_SPECIAL_SELF)
@pytest.mark.parametrize("shape", [(256,), (20, 320, 15)])
@pytest.mark.parametrize("dtype", HEAVISIDE_FLOAT_DTYPES)
def test_heaviside_special_grid_shapes(shape, dtype, self_val, value):
    # The finite special-value grid on multi-element shapes: sign/zero branch
    # behavior per element must not depend on tensor size.
    self_tensor = (
        torch.tensor(
            [self_val, -self_val], dtype=dtype, device=flag_gems.device
        ).repeat(shape[0] // 2 + 1)[: shape[0]]
        if len(shape) == 1
        else torch.randn(shape, dtype=dtype, device=flag_gems.device)
    )
    if len(shape) > 1:
        flat = self_tensor.reshape(-1)
        flat[0] = self_val
        flat[-1] = -self_val
    values = torch.full(shape, value, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", [(1024, 1024), (20, 320, 15)])
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("values_kind", ["same", "row", "col", "zero_dim"])
def test_heaviside_byte_broadcast_big(shape, dtype, values_kind):
    # Byte dtypes on large shapes with values broadcast along rows/columns:
    # ATen preserves the byte output dtype (no opmath), so every broadcast
    # direction must match it exactly, including 0-dim values.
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

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("range_name", HEAVISIDE_RANGES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (256,), (20, 320, 15)])
def test_heaviside_byte_value_ranges(shape, dtype, range_name):
    # Pinned-endpoint integer ranges on byte dtypes: int8 covers the negative
    # branch, uint8 the non-negative one; endpoints reach the branch checks.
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
        self_tensor = _heaviside_range_tensor(shape, dtype, range_name, seed)
    values = torch.randint(1, 9, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = torch.ops.aten.heaviside(
        utils.to_reference(self_tensor), utils.to_reference(values)
    )
    res_out = flag_gems.heaviside(self_tensor, values)

    utils.gems_assert_close(res_out, ref_out, dtype=dtype)
