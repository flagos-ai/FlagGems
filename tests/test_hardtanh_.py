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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

HARDTANH_MIN_MAX = [(-1.0, 1.0), (0.0, 1.0), (-0.5, 0.5), (-2.0, 0.5)]

# Byte dtypes are supported natively and by the gems kernel; uint8 cannot take
# negative limits (ATen: "cannot do hardtanh on an unsigned type with negative
# limits") and int8 cannot take limits outside [-128, 127], so byte dtypes only
# see the in-range non-negative limits below. fp8 is rejected by the kernel
# entrypoint (and by ATen) and is covered by the rejection test.
HARDTANH_DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES
HARDTANH_UNSIGNED_MIN_MAX = [(0.0, 1.0), (0.0, 0.5)]


def _hardtanh_input(shape, dtype):
    if dtype is torch.uint8:
        return torch.randint(0, 256, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    if dtype is torch.int8:
        return torch.randint(-128, 128, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    return torch.randn(shape, dtype=dtype, device=flag_gems.device) * 3.0


@pytest.mark.hardtanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", HARDTANH_DTYPES)
def test_hardtanh_(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in (torch.int8, torch.uint8)
        and not utils.TO_CPU
    ):
        pytest.skip(
            "device-side aten::hardtanh_ on byte dtypes returns TOPSATEN_STATUS_NOT_SUPPORT "
            "on GCU; --ref cpu covers it"
        )
    inp = _hardtanh_input(shape, dtype)
    # Default limits [-1, 1] would be rejected for uint8; use a non-negative
    # range there and the default elsewhere.
    min_val, max_val = (0.0, 100.0) if dtype is torch.uint8 else (-1.0, 1.0)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", HARDTANH_DTYPES)
@pytest.mark.parametrize("min_max", HARDTANH_MIN_MAX + HARDTANH_UNSIGNED_MIN_MAX)
def test_hardtanh__explicit(shape, dtype, min_max):
    min_val, max_val = min_max
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in (torch.int8, torch.uint8)
        and not utils.TO_CPU
    ):
        pytest.skip(
            "device-side aten::hardtanh_ on byte dtypes returns TOPSATEN_STATUS_NOT_SUPPORT "
            "on GCU; --ref cpu covers it"
        )
    if dtype is torch.uint8 and min_val < 0:
        pytest.skip("ATen rejects hardtanh on unsigned types with negative limits")
    inp = _hardtanh_input(shape, dtype)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardtanh__special_values(dtype):
    # Cover boundary values: +/-inf, +/-0, nan. hardtanh_ must propagate NaN
    # like PyTorch and clamp the infinities to [min_val, max_val].
    values = [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.0,
        -1.0,
        1.0,
        2.0,
        -2.0,
    ]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp)
    res_out = flag_gems.hardtanh_(inp)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardtanh__non_contiguous_view_inplace(dtype):
    # Regression for the kunlunxin in-place override: a strided view such as
    # base[::2] must only update its own elements. A flat-offset kernel would
    # write consecutive storage slots and clobber the rest of base.
    if IS_KUNLUNXIN:
        n = 257
        base = torch.randn(2 * n, dtype=dtype, device=flag_gems.device) * 3.0
        ref_base = base.cpu().clone()
        odd_before = base[1::2].clone()
        ref_view = ref_base[::2]
        torch.ops.aten.hardtanh_(ref_view, -1.0, 1.0)

        view = base[::2]
        res_out = flag_gems.hardtanh_(view, -1.0, 1.0)

        assert res_out is view
        assert res_out.stride() == (2,)
        utils.gems_assert_close(res_out, ref_view, dtype)
        # Elements outside the view must remain untouched.
        utils.gems_assert_close(base[1::2].cpu(), odd_before.cpu(), dtype)
        utils.gems_assert_close(base.cpu(), ref_base, dtype)
    else:
        pytest.skip("stride-aware in-place hardtanh_ is a kunlunxin path")


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_hardtanh__unsupported_dtype(dtype):
    # The gems entrypoint rejects fp8 with RuntimeError, mirroring ATen's
    # NotImplementedError, instead of crashing inside Triton compilation.
    inp = torch.zeros(8, dtype=dtype, device=flag_gems.device)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.hardtanh_(inp)


# --- spec-grid families -----------------------------------------------------
HARDTANH__SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]

# Five value ranges per spec; linear mapping avoids fp32 intermediate overflow,
# endpoints are pinned so dtype_min/0/dtype_max always reach the kernel.
HARDTANH__RANGES = ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]
HARDTANH__RANGE_DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _hardtanh_range_tensor(shape, dtype, range_name, seed):
    if dtype.is_floating_point:
        info = None
        dmin, dmax = torch.finfo(dtype).min, torch.finfo(dtype).max
    else:
        info = torch.iinfo(dtype)
        dmin, dmax = info.min, info.max
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if range_name == "[-1,1]":
        lo, hi = -1.0, 1.0
    elif range_name == "[0,1]":
        lo, hi = 0.0, 1.0
    elif range_name == "[-1,0]":
        lo, hi = -1.0, 0.0
    elif range_name == "[0,max]":
        lo, hi = 0.0, dmax
    else:  # [min,0]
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
    # [0,max] and [min,0] at fp16/bf16 endpoints would saturate to inf; clamp
    # to the largest finite value the dtype can hold.
    if dtype.is_floating_point:
        finfo = torch.finfo(dtype)
        vals = vals.clamp(finfo.min, finfo.max)
    return vals.to(dtype).reshape(shape).to(flag_gems.device)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("range_name", HARDTANH__RANGES)
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (4, 8), (2, 3, 4)])
def test_hardtanh__value_ranges(shape, dtype, range_name):
    # Every (dtype, range, shape) cell pins both endpoints into the payload so
    # 0.0, +/-1.0 and the dtype's finite extreme all reach the clamp.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    inp = _hardtanh_range_tensor(shape, dtype, range_name, seed)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, -1.0, 1.0)
    res_out = flag_gems.hardtanh_(inp, -1.0, 1.0)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("shape", HARDTANH__SPEC_SHAPES)
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES + utils.BYTE_DTYPES)
def test_hardtanh__spec_shapes(shape, dtype):
    # 0-5 dim sweep incl. byte dtypes: scalar, single-element and large
    # multi-dim in-place payloads must all match ATen.
    if dtype is torch.uint8:
        inp = torch.randint(0, 256, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        min_val, max_val = 0.0, 100.0
    elif dtype is torch.int8:
        inp = torch.randint(-128, 128, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        min_val, max_val = -1.0, 1.0
    else:
        inp = _hardtanh_range_tensor(shape, dtype, "[-1,1]", seed=23)
        min_val, max_val = -1.0, 1.0
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.float32])
@pytest.mark.parametrize("shape", [(16,), (20, 320, 15)])
def test_hardtanh__int_dtype_sweep(shape, dtype):
    # ATen accepts int32/int64 hardtanh_; the gems kernel gate allows them too,
    # so the sweep pins that agreement beyond the byte dtypes.
    if dtype.is_floating_point:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 3.0
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, -1.0, 1.0)
    res_out = flag_gems.hardtanh_(inp, -1.0, 1.0)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


# Param grid for min/max: bool-style (0/1), int edges (positive/negative/zero
# at the clamp boundary) and float edges (0.0, +/-inf, +/-0.0, finite extreme).
HARDTANH__PARAM_GRID = [
    (0.0, 1.0),
    (-1.0, 0.0),
    (0.0, 0.0),
    (1.0, 1.0),
    (-1.0, 1.0),
    (-2.0, 2.0),
    (0.5, float("inf")),
    (float("-inf"), -0.5),
    (float("-inf"), float("inf")),
    (float("-inf"), float("inf")),
    (-1e30, 1e30),
    (-0.0, 0.0),
]


@pytest.mark.hardtanh_
@pytest.mark.parametrize("min_max", HARDTANH__PARAM_GRID)
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (20, 320, 15)])
def test_hardtanh__param_grid(shape, dtype, min_max):
    # Each (min, max) cell pins one clamp boundary behavior: zero-width range,
    # one-sided infinities, both infinities, and extreme finite limits.
    min_val, max_val = min_max
    # ATen casts the limits to scalar_t; +/-1e30 overflows Half, so the
    # extreme-finite-limit cell only runs for dtypes that can hold it.
    finfo = torch.finfo(dtype)
    if min_val < finfo.min or max_val > finfo.max:
        pytest.skip("limit overflows this dtype")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 2.0
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("nan_side", ["min_nan", "max_nan", "both_nan"])
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
def test_hardtanh__nan_limit_regression(dtype, nan_side):
    # Regression for the NaN-limit fix: ATen's clamp propagates a NaN *limit*
    # to every output element, while tl.minimum/tl.maximum would silently
    # ignore it. min/max stay NaN, inputs stay finite.
    min_val = float("nan") if nan_side in ("min_nan", "both_nan") else -1.0
    max_val = float("nan") if nan_side in ("max_nan", "both_nan") else 1.0
    inp = torch.randn((16,), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
def test_hardtanh__noncontiguous_regression(dtype):
    # Regression for the non-contiguous in-place fix: ATen mutates a strided
    # view in place; gems now materializes, computes and copies back, so the
    # caller's view must observe the same values.
    base = torch.randn(8, 4, dtype=dtype, device=flag_gems.device)
    inp = base.t()  # non-contiguous view
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, -1.0, 1.0)
    res_out = flag_gems.hardtanh_(inp, -1.0, 1.0)

    assert res_out is inp
    assert not inp.is_contiguous()
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
def test_hardtanh__special_value_grid(dtype):
    # Special-value payload grid: NaN must propagate, +/-inf must clamp into
    # the range, +/-0 must stay zero-signed like ATen.
    payloads = [
        [float("nan"), float("inf"), float("-inf"), 0.0, -0.0],
        [1.5, -1.5, 0.5, -0.5],
        [float("inf"), 1.0, 0.0],
        [float("-inf"), -1.0, -0.0],
    ]
    for i, payload in enumerate(payloads):
        inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device)
        ref_inp = utils.to_reference(inp.clone())

        ref_out = torch.ops.aten.hardtanh_(ref_inp, -1.0, 1.0)
        res_out = flag_gems.hardtanh_(inp, -1.0, 1.0)

        assert res_out is inp
        utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("shape", HARDTANH__SPEC_SHAPES)
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
def test_hardtanh__shape_dtype_product(shape, dtype):
    # Full (shape, dtype) product with in-range payloads: complements the
    # value-range families by covering every remaining ndim x precision pair,
    # each cell carrying its own seeded payload distribution.
    inp = _hardtanh_range_tensor(
        shape, dtype, "[-1,1]", seed=hash(("prod", str(dtype), shape)) % (2**31)
    )
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, -1.0, 1.0)
    res_out = flag_gems.hardtanh_(inp, -1.0, 1.0)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("range_name", HARDTANH__RANGES)
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
@pytest.mark.parametrize("shape", [(1024, 1024), (16, 7, 57, 32, 29)])
def test_hardtanh__range_big_shape(shape, dtype, range_name):
    # Pinned-endpoint ranges on the two largest spec shapes: endpoint values
    # (0.0, +/-1.0, finite extreme) land in the first/last element, so the
    # clamp boundary path is exercised at scale per (dtype, range) pair.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 5
    inp = _hardtanh_range_tensor(shape, dtype, range_name, seed)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, -1.0, 1.0)
    res_out = flag_gems.hardtanh_(inp, -1.0, 1.0)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardtanh_
@pytest.mark.parametrize("min_max", HARDTANH__PARAM_GRID)
@pytest.mark.parametrize("dtype", HARDTANH__RANGE_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
def test_hardtanh__param_grid_big(shape, dtype, min_max):
    # The same boundary grid on 4/5-d payloads: per-cell clamp semantics must
    # not depend on tensor size or ndim.
    min_val, max_val = min_max
    # ATen casts the limits to scalar_t; +/-1e30 overflows Half, so the
    # extreme-finite-limit cell only runs for dtypes that can hold it.
    finfo = torch.finfo(dtype)
    if min_val < finfo.min or max_val > finfo.max:
        pytest.skip("limit overflows this dtype")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 2.0
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardtanh_(ref_inp, min_val, max_val)
    res_out = flag_gems.hardtanh_(inp, min_val, max_val)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
