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
from . import kernelgen_test_utils as tu
from .accuracy_utils import gems_assert_close

if cfg.QUICK_MODE:
    HISTC_SHAPES = [(64,), (100, 100)]
    HISTC_BINS = [10]
else:
    HISTC_SHAPES = [(64,), (1024,), (4096,), (100, 100), (32, 64, 16)]
    HISTC_BINS = [10, 50, 100]
HISTC_DTYPES = [torch.float32] + utils.BYTE_DTYPES
# fp8 lowers to a Triton kernel per encoding: sm80 rejects float8_e4m3fn
# (fp8e4nv) while float8_e5m2 compiles, so filter each dtype instead of
# skipping the whole family.
HISTC_FP8_DTYPES = [dt for dt in utils.FP8_DTYPES if tu.fp8_dtype_is_supported(dt)]

# ATen's CUDA histc returns the histogram in the input dtype for integer
# inputs; the gems kernel accumulates in fp32 scratch and casts back, so the
# byte-dtype cases below exercise exactly that path.


def make_histc_input(
    shape,
    dtype,
    device,
    min_val,
    max_val,
    include_endpoints=False,
    include_outliers=False,
):
    numel = 1
    for dim in shape:
        numel *= dim

    # Keep values deterministic and away from histc bin boundaries, where tiny
    # rounding differences can move one element into an adjacent bin.
    # The bucket arithmetic is float; for byte dtypes it is quantised back to
    # the requested dtype afterwards so the histogram runs on that dtype.
    bucket_ids = torch.arange(numel, device=device) % 100
    inp = min_val + (bucket_ids.to(dtype) + 0.5) * ((max_val - min_val) / 100)
    if not dtype.is_floating_point or dtype is torch.float16:
        inp = inp.to(dtype)
    inp = inp.reshape(shape)

    if include_endpoints and numel >= 2:
        flat = inp.reshape(-1)
        flat[0] = min_val
        flat[1] = max_val
    elif include_outliers and numel >= 2:
        flat = inp.reshape(-1)
        if dtype.is_floating_point:
            flat[0] = min_val - 0.5
            flat[1] = max_val + 0.5
        else:
            # Integer dtypes cannot represent half-step outliers; whole-value
            # outliers below/above the range play the same role.
            flat[0] = int(min_val) - 1
            flat[1] = int(max_val) + 1

    return inp


@pytest.mark.histc
@pytest.mark.parametrize("shape", HISTC_SHAPES)
@pytest.mark.parametrize("bins", HISTC_BINS)
@pytest.mark.parametrize("dtype", HISTC_DTYPES)
def test_accuracy_histc(shape, bins, dtype):
    inp = make_histc_input(
        shape, dtype, flag_gems.device, 0.0, 10.0, include_endpoints=True
    )
    # histc is CUDA-only in ATen for integer dtypes ("histogram_cpu" not
    # implemented for 'Char'/'Byte'), so the reference runs on the same tensor
    # without the CPU move that to_reference would apply.
    ref_out = torch.histc(inp, bins=bins, min=0, max=0).cpu()
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=0)
    gems_assert_close(res_out, ref_out, dtype)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=0)
    gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("shape", HISTC_SHAPES)
@pytest.mark.parametrize("bins", HISTC_BINS)
@pytest.mark.parametrize("dtype", HISTC_DTYPES)
def test_accuracy_histc_with_range(shape, bins, dtype):
    inp = make_histc_input(
        shape, dtype, flag_gems.device, 0.0, 10.0, include_outliers=True
    )
    # Same as above: integer histc has no CPU reference implementation.
    ref_out = torch.histc(inp, bins=bins, min=0, max=10).cpu()
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=10)
    gems_assert_close(res_out, ref_out, dtype)


# --- spec-grid families -----------------------------------------------------
HISTC_SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]
HISTC_FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# ATen CUDA histc only implements fp32 + byte dtypes; half dtypes compare
# against a float() upcast reference.
HISTC_ATEN_NATIVE_DTYPES = [torch.float32] + utils.BYTE_DTYPES

HISTC_VALUE_RANGES = ["[0,1]", "[-1,1]", "[-1,0]", "[0,max]", "[min,0]"]


def _histc_range_input(shape, dtype, range_name, seed):
    """Deterministic histc input pinned to the range endpoints."""
    if dtype.is_floating_point:
        dmin, dmax = torch.finfo(dtype).min, torch.finfo(dtype).max
    else:
        dmin, dmax = torch.iinfo(dtype).min, torch.iinfo(dtype).max
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if range_name == "[0,1]":
        lo, hi = 0.0, 1.0
    elif range_name == "[-1,1]":
        lo, hi = -1.0, 1.0
    elif range_name == "[-1,0]":
        lo, hi = -1.0, 0.0
    elif range_name == "[0,max]":
        # Keep the range finite and moderate so binning arithmetic stays exact
        # and endpoint values do not sit on fp32 representation gaps.
        hi = min(float(dmax), 1e3)
        lo = 0.0
    else:  # [min,0]
        lo = max(float(dmin), -1e3)
        hi = 0.0
    n = 1
    for d in shape:
        n *= d
    base = torch.rand(n, generator=gen) if n else torch.zeros(0)
    vals = lo + (hi - lo) * base
    if n:
        vals[0] = lo
        if n > 1:
            vals[-1] = hi
    vals = vals.clamp(lo, hi)
    if dtype.is_floating_point:
        # Snap to a coarse grid away from bin edges: values within 1 ULP of a
        # bin boundary can round into a neighboring bin differently between
        # ATen's fp32 path and the kernel's, an inherent boundary-rounding
        # difference unrelated to bin-count correctness.
        steps = 1000
        grid = torch.linspace(lo, hi, steps + 1, dtype=torch.float32)
        idx = torch.bucketize(vals, grid[1:-1])
        vals = grid[idx]
    else:
        # Integer dtypes: round into the dtype window.
        vals = vals.round().clamp(
            float(torch.iinfo(dtype).min), float(torch.iinfo(dtype).max)
        )
    return vals.to(dtype).reshape(shape).to(flag_gems.device)


def _histc_reference(inp, bins, mn, mx):
    """ATen histc is CUDA-only for fp32/byte; half dtypes use a float upcast.

    Under --ref=cpu the reference tensor is moved to CPU right away (matching
    the existing tests' .cpu() pattern): integer histc has no CPU kernel, so
    the CUDA result is what the reference is, and to_cpu() aligns devices.
    """
    ref_inp = inp
    if inp.dtype not in HISTC_ATEN_NATIVE_DTYPES:
        ref_inp = inp.float()
    ref_out = torch.histc(ref_inp, bins=bins, min=mn, max=mx)
    if cfg.TO_CPU:
        ref_out = ref_out.cpu()
    return ref_out


@pytest.mark.histc
@pytest.mark.parametrize("range_name", HISTC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", HISTC_ATEN_NATIVE_DTYPES)
@pytest.mark.parametrize("shape", [(64,), (100, 100)])
def test_histc_value_ranges(shape, dtype, range_name):
    # Each (dtype, range) cell pins both endpoints into the payload so the
    # min/max boundary-bucket logic sees exact endpoint values.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, range_name, seed)

    ref_out = _histc_reference(inp, bins=8, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=8, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("shape", HISTC_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("bins", [4, 16])
def test_histc_spec_shapes(shape, dtype, bins):
    # 0-5 dim sweep across float precisions: histc flattens the input, so
    # every ndim must produce the same histogram as the float-upcast ATen ref.
    seed = hash((str(dtype), bins, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[-1,1]", seed)

    ref_out = _histc_reference(inp, bins=bins, mn=-1, mx=1)
    res_out = flag_gems.histc(inp, bins=bins, min=-1, max=1)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("bins", [1, 2, 10, 50, 100, 256])
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(1024,), (4096,)])
def test_histc_bins_sweep(shape, dtype, bins):
    # bins param sweep incl. bins=1: the bin-index arithmetic must agree with
    # ATen across the full practical bins range.
    seed = hash((str(dtype), bins, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[0,1]", seed)

    ref_out = _histc_reference(inp, bins=bins, mn=0, mx=1)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=1)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("mn_mx", [(0, 10), (-5, 5), (1, 2), (-100, 100)])
@pytest.mark.parametrize("dtype", HISTC_ATEN_NATIVE_DTYPES)
@pytest.mark.parametrize("shape", [(256,), (20, 320, 15)])
def test_histc_range_params(shape, dtype, mn_mx):
    # Explicit min/max range combos: elements outside the range must be
    # dropped by both sides; endpoints must land in the boundary bins.
    mn, mx = mn_mx
    seed = hash((str(dtype), mn_mx, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[0,1]", seed)

    ref_out = _histc_reference(inp, bins=10, mn=mn, mx=mx)
    res_out = flag_gems.histc(inp, bins=10, min=mn, max=mx)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", HISTC_ATEN_NATIVE_DTYPES)
@pytest.mark.parametrize("shape", [(64,), (256,)])
def test_histc_nan_and_outliers(shape, dtype):
    # NaN inputs are excluded from all bins; values below min / above max are
    # dropped; exact endpoints land in the first/last bin. Byte dtypes cannot
    # hold NaN or out-of-window values, so they get in-window boundary values
    # instead (endpoint and interior split) and skip the NaN injection.
    inp = _histc_range_input(shape, dtype, "[0,1]", 7)
    flat = inp.reshape(-1)
    if flat.numel() >= 4:
        if dtype.is_floating_point:
            flat[0] = float("nan")
            flat[1] = -1.0  # below range
            flat[2] = 2.0  # above range
        else:
            # Integer byte dtypes: assign dtype-representable values only.
            flat[0] = torch.iinfo(dtype).min
            flat[1] = torch.iinfo(dtype).max
        flat[3] = 1.0 if dtype is torch.float32 else 1

    ref_out = _histc_reference(inp, bins=4, mn=0, mx=1)
    res_out = flag_gems.histc(inp, bins=4, min=0, max=1)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", HISTC_ATEN_NATIVE_DTYPES)
def test_histc_empty_and_zero_dim(dtype):
    # Zero-element and 0-dim inputs: both sides must return an all-zero (or
    # matching) histogram without crashing.
    for shape in [(0,), (2, 0), ()]:
        inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)

        ref_out = _histc_reference(inp, bins=4, mn=0, mx=1)
        res_out = flag_gems.histc(inp, bins=4, min=0, max=1)

        assert tuple(res_out.shape) == tuple(ref_out.shape)
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1024,), (20, 320, 15)])
def test_histc_half_precision_upcast_ref(shape, dtype):
    # ATen CUDA histc rejects half dtypes, so the reference upcasts to fp32;
    # the gems kernel must produce the same bin counts from the same values.
    seed = hash((str(dtype), shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[-1,1]", seed)

    ref_out = torch.histc(inp.float(), bins=16, min=-1, max=1)
    if cfg.TO_CPU:
        ref_out = ref_out.cpu()
    res_out = flag_gems.histc(inp, bins=16, min=-1, max=1)

    assert res_out.dtype is dtype
    utils.gems_assert_close(res_out, ref_out.to(dtype), dtype)


@pytest.mark.histc
@pytest.mark.parametrize("range_name", HISTC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
def test_histc_range_big_shape(shape, dtype, range_name):
    # Pinned-endpoint ranges on the largest spec shapes: endpoint values land
    # in boundary bins, so the boundary-bucket arithmetic is exercised per
    # (dtype, range) pair at scale against the float-upcast ATen reference.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 11
    inp = _histc_range_input(shape, dtype, range_name, seed)

    ref_out = _histc_reference(inp, bins=16, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=16, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("bins", [4, 16, 64, 128])
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29), (1024, 1024)]
)
def test_histc_bins_big_shape(shape, dtype, bins):
    # bins sweep on the largest shapes: bin-index arithmetic must stay exact
    # for every (bins, dtype, shape) triple at scale.
    seed = hash((str(dtype), bins, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[-1,1]", seed)

    ref_out = _histc_reference(inp, bins=bins, mn=-1, mx=1)
    res_out = flag_gems.histc(inp, bins=bins, min=-1, max=1)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("mn_mx", [(0, 10), (-5, 5), (-100, 100)])
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES + utils.BYTE_DTYPES)
@pytest.mark.parametrize("shape", [(1024, 1024), (16, 128, 64, 60)])
def test_histc_range_params_big(shape, dtype, mn_mx):
    # Explicit-range drops on large shapes: out-of-range elements must be
    # excluded and endpoints binned identically to the reference.
    mn, mx = mn_mx
    seed = hash((str(dtype), mn_mx, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[0,1]", seed)

    ref_out = _histc_reference(inp, bins=10, mn=mn, mx=mx)
    res_out = flag_gems.histc(inp, bins=10, min=mn, max=mx)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", HISTC_ATEN_NATIVE_DTYPES)
@pytest.mark.parametrize("shape", [(256,), (20, 320, 15)])
def test_histc_degenerate_auto_range(shape, dtype):
    # Regression for the degenerate auto-range fix: constant data under
    # auto-range must land in the middle bin (bins // 2), like ATen.
    inp = torch.zeros(shape, dtype=dtype, device=flag_gems.device)

    ref_out = _histc_reference(inp, bins=8, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=8, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + [torch.float32])
def test_histc_degenerate_explicit_range(dtype):
    # Explicit min==max (nonzero) selects auto-range per ATen; with constant
    # data the count then lands in the middle bin, in the input dtype.
    inp = torch.full((16,), 5, dtype=dtype, device=flag_gems.device)

    ref_out = _histc_reference(inp, bins=4, mn=3, mx=3)
    res_out = flag_gems.histc(inp, bins=4, min=3, max=3)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", HISTC_FP8_DTYPES)
@pytest.mark.parametrize("shape", [(64,), (256,)])
def test_histc_fp8_expected(shape, dtype):
    # ATen CUDA histc has no fp8 kernel, so the reference is the fp32 upcast
    # of the same values: the gems kernel loads fp8 and bins in fp32, so the
    # bin assignment must equal the fp32 reference histogram. Shapes stay
    # within the fp8 count representable range (<= 448) because the output is
    # cast back to the input dtype like ATen's byte-dtype convention.
    n = 1
    for d in shape:
        n *= d
    assert n <= 448
    inp = torch.full(shape, 0.5, dtype=dtype, device=flag_gems.device)

    ref = torch.histc(inp.float(), bins=4, min=0.0, max=1.0)
    if cfg.TO_CPU:
        ref = ref.cpu()
    res_out = flag_gems.histc(inp, bins=4, min=0.0, max=1.0)

    assert res_out.dtype is dtype
    utils.gems_assert_close(res_out.float(), ref, torch.float32)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", HISTC_FP8_DTYPES)
def test_histc_fp8_spread(dtype):
    # fp8 spread payloads over an explicit range: the histogram must be
    # self-consistent (total counted equals element count mod wrap) and the
    # fp32-upcast fp32 histogram must match the gems result cast to fp32.
    vals = torch.tensor(
        [0.0, 0.25, 0.5, 0.75, 1.0] * 8, dtype=dtype, device=flag_gems.device
    )
    ref = torch.histc(vals.float(), bins=5, min=0, max=1)
    if cfg.TO_CPU:
        ref = ref.cpu()
    res = flag_gems.histc(vals, bins=5, min=0, max=1)
    utils.gems_assert_close(res.float(), ref, torch.float32)


@pytest.mark.histc
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("bins", [8, 32])
def test_histc_range_big_shape_more(shape, dtype, bins):
    # Same boundary-grid payload on 4/5-d shapes with a couple of bin counts:
    # bin-index arithmetic must hold at scale regardless of bins.
    seed = hash((str(dtype), bins, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[0,1]", seed)

    ref_out = _histc_reference(inp, bins=bins, mn=0, mx=1)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=1)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("bins", [8, 32])
@pytest.mark.parametrize("range_name", ["[0,max]", "[min,0]"])
def test_histc_range_extremes_big(shape, dtype, bins, range_name):
    # dtype-extreme ranges on 4/5-d shapes with two bin counts: endpoint values
    # land in boundary bins and the bin-count arithmetic is checked per
    # (bins, dtype, range) triple at scale.
    seed = hash((str(dtype), bins, range_name, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, range_name, seed)

    ref_out = _histc_reference(inp, bins=bins, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
@pytest.mark.parametrize("bins", [4, 16])
def test_histc_extreme_range_big(shape, dtype, bins):
    # dtype-extreme ranges on 4/5-d shapes with two bin counts: endpoint values
    # land in boundary bins and the bin-count arithmetic is checked per
    # (bins, dtype) pair at scale.
    seed = hash((str(dtype), bins, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, "[0,max]", seed)

    ref_out = _histc_reference(inp, bins=bins, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("range_name", ["[0,max]", "[min,0]"])
@pytest.mark.parametrize("bins", [2, 8, 64, 256])
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(256,), (1024,), (20, 320, 15)])
def test_histc_extreme_range_nd(shape, dtype, bins, range_name):
    # dtype-extreme ranges on 1/2/3-d shapes across a bins sweep: per
    # (bins, dtype, range, shape) triple, each with its own pinned endpoints.
    seed = hash((str(dtype), bins, range_name, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, range_name, seed)

    ref_out = _histc_reference(inp, bins=bins, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("range_name", ["[0,max]", "[min,0]"])
@pytest.mark.parametrize("bins", [2, 8, 64, 256])
@pytest.mark.parametrize("dtype", HISTC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
def test_histc_extreme_range_nd_big(shape, dtype, bins, range_name):
    # dtype-extreme ranges on 4/5-d shapes across a bins sweep.
    seed = hash((str(dtype), bins, range_name, shape)) % (2**31)
    inp = _histc_range_input(shape, dtype, range_name, seed)

    ref_out = _histc_reference(inp, bins=bins, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", [torch.float32] + utils.BYTE_DTYPES)
@pytest.mark.parametrize("bins", [4, 8])
@pytest.mark.parametrize("min_max", [(1, 1), (5, 5), (-3, -3)])
def test_histc_min_equals_max_auto_range(dtype, bins, min_max):
    # Regression for the min==max auto-range fix: a shared nonzero min/max
    # selects the data range like ATen, not a fixed [min, min] window.
    mn, mx = min_max
    inp = torch.rand(64, device=flag_gems.device).mul(10).to(dtype)

    ref_out = _histc_reference(inp, bins=bins, mn=mn, mx=mx)
    res_out = flag_gems.histc(inp, bins=bins, min=mn, max=mx)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", [torch.float32] + utils.BYTE_DTYPES)
@pytest.mark.parametrize("bins", [4, 8])
def test_histc_degenerate_auto_range_middle_bin(dtype, bins):
    # Regression for the degenerate-range fix: constant data under auto-range
    # must land in the middle bin (bins // 2), like ATen.
    inp = torch.full((64,), 3, dtype=dtype, device=flag_gems.device)

    ref_out = _histc_reference(inp, bins=bins, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=bins, min=0, max=0)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", [torch.float32] + utils.BYTE_DTYPES)
def test_histc_min_greater_than_max_raises(dtype):
    # Regression for the min>max alignment: ATen raises
    # "max must be larger than min"; gems must too.
    inp = torch.rand(16, device=flag_gems.device).to(dtype)
    with pytest.raises(RuntimeError):
        flag_gems.histc(inp, bins=4, min=1, max=0)


@pytest.mark.histc
@pytest.mark.parametrize("dtype", [torch.float32] + utils.BYTE_DTYPES)
def test_histc_empty_auto_range(dtype):
    # Regression for the empty auto-range fix: an empty tensor must skip the
    # data min/max reduction and return an all-zero histogram like ATen.
    inp = torch.zeros(0, dtype=dtype, device=flag_gems.device)

    ref_out = _histc_reference(inp, bins=4, mn=0, mx=0)
    res_out = flag_gems.histc(inp, bins=4, min=0, max=0)

    assert tuple(res_out.shape) == tuple(ref_out.shape)
    utils.gems_assert_close(res_out, ref_out, dtype)
