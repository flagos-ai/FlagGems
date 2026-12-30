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

import importlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from ._op_spec_utils import (
    SPEC_BROADCAST_SHAPE_PAIRS,
    SPEC_SCALAR_PARAMS,
    SPEC_SHAPES,
    SPEC_VALUE_RANGES,
    spec_float_input,
    spec_int_input,
)

# Spec-grid dtype sweeps. The not_equal kernel compares per operand class
# (_DTYPE_CODE): int64/int32 in their own dtype, fp16/bf16/fp32 in fp32,
# fp8 upcast to fp32 — all matching ATen promotion.
SPEC_FLOAT_DTYPES = [torch.float16, torch.bfloat16, torch.float32]
SPEC_INT_DTYPES = [torch.int8, torch.uint8, torch.int32, torch.int64]
SPEC_BROADCAST_DTYPES = [
    torch.bfloat16,
    torch.float16,
    torch.int32,
    torch.int64,
    torch.int8,
    torch.uint8,
]


def _make_input(shape, dtype):
    if dtype in utils.BYTE_DTYPES + utils.FP8_DTYPES:
        return torch.randint(0, 10, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    return torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)


@pytest.mark.not_equal
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES
)
def test_accuracy_not_equal(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype in utils.FP8_DTYPES
    ):
        pytest.skip(
            "enflame device ATen ne has no fp8 kernel (TOPSATEN_STATUS_NOT_SUPPORT); "
            "--ref cpu covers the fp8 reference"
        )
    inp1 = _make_input(shape, dtype)
    inp2 = _make_input(shape, dtype)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.not_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.not_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal_scalar
def test_not_equal_scalar_noncontiguous():
    ref = torch.arange(35, dtype=torch.int32).reshape(5, 7).t()
    inp = ref.to(flag_gems.device)

    res = flag_gems.not_equal(inp, 8)

    utils.gems_assert_equal(res.cpu(), torch.not_equal(ref, 8))


@pytest.mark.not_equal_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES
)
def test_accuracy_not_equal_scalar(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and not utils.TO_CPU
        and dtype in utils.FP8_DTYPES
    ):
        pytest.skip(
            "enflame device ATen ne has no fp8 kernel (TOPSATEN_STATUS_NOT_SUPPORT); "
            "--ref cpu covers the fp8 reference"
        )
    inp1 = _make_input(shape, dtype)
    inp2 = 0
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.not_equal(ref_inp1, inp2)
    res_out = flag_gems.not_equal_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


# ---------------------------------------------------------------------------
# Spec-grid expansion: five value ranges x 0-5 dim shapes x dtype sweeps,
# broadcast pairs, bool inputs, and scalar params (spec types 1-5).
# ---------------------------------------------------------------------------


@pytest.mark.not_equal
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_not_equal_spec_float(shape, dtype, value_range):
    _, low, high = value_range
    inp1 = spec_float_input(dtype, shape, low, high)
    inp2 = spec_float_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.not_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.not_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_not_equal_spec_int(shape, dtype, value_range):
    # Integer compares run in the operand's own dtype (int64/int32 kernels),
    # so the full representable window including dtype extremes is exact.
    _, low, high = value_range
    inp1 = spec_int_input(dtype, shape, low, high)
    inp2 = spec_int_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.not_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.not_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_not_equal_spec_fp8(shape, dtype, value_range):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device ATen ne has no fp8 kernel (TOPSATEN_STATUS_NOT_SUPPORT); "
            "--ref cpu covers the fp8 reference"
        )
    # fp8 operands compare through an fp32 upcast inside the kernel, so the
    # equal/unequal decision matches ATen's fp8 comparison exactly.
    _, low, high = value_range
    inp1 = spec_float_input(dtype, shape, low, high)
    inp2 = spec_float_input(dtype, shape, low, high)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.not_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.not_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal
@pytest.mark.parametrize("pair", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_not_equal_spec_bool(shape, pair):
    # bool operands compare in their own dtype through promote_types(bool, bool).
    val1, val2 = pair
    inp1 = torch.full(shape, val1, dtype=torch.bool, device="cpu").to(flag_gems.device)
    inp2 = torch.full(shape, val2, dtype=torch.bool, device="cpu").to(flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.not_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.not_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal
@pytest.mark.parametrize("dtype", SPEC_BROADCAST_DTYPES)
@pytest.mark.parametrize("shape_pair", SPEC_BROADCAST_SHAPE_PAIRS)
def test_not_equal_spec_broadcast(shape_pair, dtype):
    # Spec type-4 broadcast: the right operand expands against the left; the
    # result is a bool tensor of the broadcasted shape.
    shape_a, shape_b = shape_pair
    if dtype is torch.uint8:
        inp1 = torch.randint(0, 100, shape_a, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(0, 100, shape_b, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    elif dtype is torch.int8:
        inp1 = torch.randint(-50, 50, shape_a, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(-50, 50, shape_b, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    elif dtype in (torch.int32, torch.int64):
        inp1 = torch.randint(-1000, 1000, shape_a, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(-1000, 1000, shape_b, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randn(shape_a, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randn(shape_b, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.not_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.not_equal(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal
def test_not_equal_strided_tensor_and_scalar():
    inp = (
        torch.tensor([[0, 1, 0], [1, 0, 1]], dtype=torch.int32).to(flag_gems.device).t()
    )
    other = torch.zeros((1, inp.shape[1]), dtype=inp.dtype, device=inp.device)
    expected = inp.cpu() != 0
    utils.gems_assert_equal(flag_gems.not_equal(inp, other), expected)
    utils.gems_assert_equal(flag_gems.not_equal(inp, 0), expected)


@pytest.mark.not_equal
@pytest.mark.not_equal_scalar
@pytest.mark.parametrize(
    "view",
    ["transpose", "permute", "slice", "expand", "negative_scalar", "bool_transpose"],
)
def test_not_equal_scalar_strided_views(view):
    if not _generic_scalar_entry():
        pytest.skip("the backend serves the scalar entry with a kernel of its own")
    if view == "transpose":
        inp = torch.randn(8, 5, device=flag_gems.device).t()
        scalar = 0.5
    elif view == "permute":
        inp = torch.randint(
            -2, 3, (2, 3, 8), dtype=torch.int64, device=flag_gems.device
        ).permute(2, 0, 1)
        scalar = 0
    elif view == "slice":
        inp = torch.arange(60, dtype=torch.int32, device=flag_gems.device).reshape(
            6, 10
        )[:, ::2]
        scalar = 3
    elif view == "expand":
        wide = torch.randint(0, 2, (3, 4), device=flag_gems.device)
        inp = wide.unsqueeze(0).expand(5, -1, -1)
        scalar = 1
    elif view == "negative_scalar":
        inp = torch.randint(
            -2, 3, (4, 6), dtype=torch.int32, device=flag_gems.device
        ).t()
        scalar = -1
    else:
        inp = torch.tensor([[True, False], [False, True]], device=flag_gems.device).t()
        scalar = True
    expected = inp.cpu() != scalar
    utils.gems_assert_equal(flag_gems.not_equal_scalar(inp, scalar), expected)


def _generic_scalar_namespace():
    """The globals of the generic scalar entry, or None behind a copy of a backend."""
    namespace = getattr(flag_gems.not_equal_scalar, "__globals__", {})
    if (
        "_ne_strided_scalar_kernel" in namespace
        and "_ne_tiled_scalar_kernel" in namespace
    ):
        return namespace
    return None


def _generic_scalar_entry():
    """Whether the scalar entry FlagGems serves is the one of this module, not the copy of a backend.

    The negative flag is a property of the entry and not of a kernel: the cases of
    a negative view run on the generic entry of any revision and skip only behind
    the copy of a backend, which is not held to it.
    """
    module = importlib.import_module("flag_gems.ops.not_equal")
    return flag_gems.not_equal_scalar is module.not_equal_scalar


DTYPES_OF_KERNEL = {
    "f32": torch.float32,
    "f16": torch.float16,
    "i8": torch.int8,
    "i64": torch.int64,
}


class _LaunchCounter:
    """Stands in for a kernel and counts its launches."""

    def __init__(self, kernel, launches):
        self._kernel = kernel
        self._launches = launches

    def __getitem__(self, grid):
        launch = self._kernel[grid]

        def counted(*args, **kwargs):
            self._launches.append(1)
            return launch(*args, **kwargs)

        return counted


@pytest.mark.not_equal
@pytest.mark.not_equal_scalar
@pytest.mark.parametrize(
    "layout",
    ["contiguous", "transpose", "slice", "expand", "transposition", "rank_nine"],
)
def test_not_equal_scalar_kernel_per_input(monkeypatch, layout):
    # Launches of the flat kernel, of the tiled kernel and of the strided
    # kernel, in that order. On NVIDIA a view is read through its strides by
    # the kernel of its layout. Every other view, and every view on the other
    # backends, is read from a dense copy first: the flat kernel, which reads
    # storage offsets alone, then serves a view.
    namespace = _generic_scalar_namespace()
    if namespace is None:
        pytest.skip("the backend serves the scalar entry with a kernel of its own")
    if layout == "transpose":
        inp = torch.randint(0, 3, (8, 5), device=flag_gems.device).t()
    elif layout == "transposition":
        inp = torch.randint(0, 3, (256, 256), device=flag_gems.device).t()
    elif layout == "rank_nine":
        # The random kernels of torch_npu take eight dimensions at the most.
        inp = (
            torch.randint(0, 3, (2, 2, 1, 1, 2, 1, 2, 1, 2))
            .to(flag_gems.device)
            .transpose(0, 1)
        )
    elif layout == "slice":
        inp = torch.randint(0, 3, (6, 10), device=flag_gems.device)[:, ::2]
    elif layout == "expand":
        inp = torch.randint(0, 3, (3, 4), device=flag_gems.device)
        inp = inp.unsqueeze(0).expand(5, -1, -1)
    else:
        inp = torch.randint(0, 3, (8, 5), device=flag_gems.device)
    assert inp.is_contiguous() == (layout == "contiguous")
    flat, tiled, strided = [], [], []
    for name, launches in (
        ("_ne_scalar_kernel", flat),
        ("_ne_tiled_scalar_kernel", tiled),
        ("_ne_strided_scalar_kernel", strided),
    ):
        monkeypatch.setitem(
            namespace,
            name,
            _LaunchCounter(namespace[name], launches),
        )
    utils.gems_assert_equal(flag_gems.not_equal_scalar(inp, 1), inp.cpu() != 1)
    expected = {"contiguous": (1, 0, 0), "transpose": (1, 0, 0), "rank_nine": (1, 0, 0)}
    if flag_gems.vendor_name == "nvidia":
        expected.update(slice=(0, 0, 1), expand=(0, 0, 1), transposition=(0, 1, 0))
    else:
        expected.update(slice=(1, 0, 0), expand=(1, 0, 0), transposition=(1, 0, 0))
    assert (len(flat), len(tiled), len(strided)) == expected[layout]


@pytest.mark.not_equal
@pytest.mark.not_equal_scalar
@pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "slice", "rank_nine"])
def test_not_equal_scalar_negative_view(dtype, layout):
    if not _generic_scalar_entry():
        pytest.skip("the backend serves the scalar entry with a kernel of its own")
    # A kernel reads the storage without the negative flag of a view. The values
    # cover -2 and 2: the first is equal to the scalar once negated, the second
    # only in the storage. The view is taken on the device: a copy of the host
    # tensor would give the sliced one contiguous strides.
    if layout == "rank_nine":
        inp = torch.arange(-16, 16, dtype=dtype).reshape(2, 2, 1, 1, 2, 1, 2, 1, 2)
    elif layout == "contiguous":
        inp = torch.arange(-16, 16, dtype=dtype)
    else:
        inp = torch.arange(-16, 16, dtype=dtype).reshape(8, 4)
    inp = torch._neg_view(inp.to(flag_gems.device))
    if layout == "transpose":
        inp = inp.t()
    elif layout == "slice":
        inp = inp[::2]
    elif layout == "rank_nine":
        inp = inp.transpose(0, 1)
    assert inp.is_neg() and inp.is_contiguous() == (layout == "contiguous")
    scalar = 2
    expected = inp.cpu() != scalar
    utils.gems_assert_equal(flag_gems.not_equal_scalar(inp, scalar), expected)


@pytest.mark.not_equal
@pytest.mark.not_equal_scalar
@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]
)
@pytest.mark.parametrize("which", ["min", "max"])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "slice"])
def test_not_equal_scalar_negative_view_integer_with_float(dtype, which, layout):
    if not _generic_scalar_entry():
        pytest.skip("the backend serves the scalar entry with a kernel of its own")
    # An integer tensor compared with a float is negated in its own dtype, the
    # minimum included, before the comparison. Negated, the minimum equals the
    # float of it and the negative of the maximum equals the float of the
    # maximum; with the scalar negated instead, each comparison comes out the
    # other way where the storage holds that value. The values cover the
    # minimum, the negative of the maximum and the maximum, and every second
    # one of them keeps the first two.
    info = torch.iinfo(dtype)
    picks = (
        [0, 1, info.max] if info.min == 0 else [info.min, 0, -info.max, -1, 1, info.max]
    )
    values = torch.tensor(picks, dtype=torch.int64)
    values = values.repeat(-(-4096 // len(picks)))[:4096].to(dtype)
    inp = torch._neg_view(values.to(flag_gems.device))
    if layout == "transpose":
        inp = inp.reshape(64, 64).t()
    elif layout == "slice":
        inp = inp[::2]
    assert inp.is_neg()
    scalar = float(info.min if which == "min" else info.max)
    expected = inp.cpu() != scalar
    assert expected.any() and not expected.all()
    utils.gems_assert_equal(flag_gems.not_equal_scalar(inp, scalar), expected)


@pytest.mark.not_equal
@pytest.mark.not_equal_scalar
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="measured on NVIDIA alone"
)
@pytest.mark.parametrize(
    "shape, strides, dtype, kernel",
    [
        ((32, 64), (1, 64), "f32", "tiled"),
        ((16, 64), (1, 64), "f32", "tiled"),
        ((64, 64), (1, 64), "f32", "tiled"),
        ((4096, 64), (1, 4096), "f32", "tiled"),
        ((64, 4096), (1, 64), "f32", "tiled"),
        ((2048, 4096), (2, 8192), "f32", "tiled"),
        ((64, 64), (2, 128), "f32", "tiled"),
        ((64, 64), (4, 256), "f32", "tiled"),
        ((64, 64), (1, 64), "i64", "tiled"),
        ((64, 64), (2, 128), "i64", "tiled"),
        ((1024, 16, 256), (1, 262144, 1024), "f32", "tiled"),
        ((1024, 256, 16), (1, 16384, 64), "f32", "tiled"),
        ((64, 1, 64), (1, 4096, 64), "f32", "tiled"),
        ((64, 2, 2, 64), (1, 8192, 4096, 64), "f32", "tiled"),
        ((64, 64), (1, 64), "f16", "tiled"),
        ((64, 64), (4, 256), "f16", "tiled"),
        ((64, 64), (8, 512), "f16", "tiled"),
        ((64, 64), (128, 2), "f32", "strided"),
        ((64, 64), (0, 1), "f32", "strided"),
        ((6, 1024, 128), (0, 128, 1), "f32", "strided"),
        ((8, 5), (1, 8), "f32", "flat"),
        ((15, 64), (1, 64), "f32", "flat"),
        ((64, 63), (1, 64), "f32", "flat"),
        ((15, 64, 64), (1, 1024, 64), "f32", "flat"),
        ((64, 64), (8, 512), "f32", "flat"),
        ((64, 64), (16, 1024), "f16", "flat"),
        ((64, 64), (4, 256), "i64", "flat"),
        ((1024, 16, 256), (16, 1, 16384), "f32", "flat"),
        ((64, 2, 2, 2, 64), (1, 16384, 8192, 4096, 2048), "f32", "flat"),
        ((1024, 16, 256), (1, 262144, 1024), "f16", "flat"),
        ((64, 64), (1, 64), "i8", "flat"),
    ],
)
def test_not_equal_scalar_transposition_kernel(
    monkeypatch, shape, strides, dtype, kernel
):
    namespace = _generic_scalar_namespace()
    if namespace is None:
        pytest.skip("the backend serves the scalar entry with a kernel of its own")
    # A view of two to four dimensions whose elements lie closer along its first
    # dimension than along any other takes the tiled kernel, from half a tile of
    # elements in that dimension on, unless the element is one byte, or is two
    # bytes in a view of more dimensions than two; two elements next to each
    # other along that dimension lie within sixteen bytes. A view whose last
    # dimension that moves is its densest one takes the strided kernel, which
    # writes along the output. Every other view is copied first and takes the
    # flat kernel: a transposition below the tile of the tiled kernel included.
    count = 1
    for size, stride in zip(shape, strides):
        count += (size - 1) * stride
    base = torch.randint(
        -2, 3, (count,), device=flag_gems.device, dtype=DTYPES_OF_KERNEL[dtype]
    )
    inp = torch.as_strided(base, shape, strides)
    assert not inp.is_contiguous()
    launches = {"flat": [], "tiled": [], "strided": []}
    for name, key in (
        ("_ne_scalar_kernel", "flat"),
        ("_ne_tiled_scalar_kernel", "tiled"),
        ("_ne_strided_scalar_kernel", "strided"),
    ):
        monkeypatch.setitem(
            namespace,
            name,
            _LaunchCounter(namespace[name], launches[key]),
        )
    utils.gems_assert_equal(flag_gems.not_equal_scalar(inp, 1.0), inp.cpu() != 1.0)
    assert {name for name, seen in launches.items() if seen} == {kernel}


@pytest.mark.not_equal
@pytest.mark.not_equal_scalar
@pytest.mark.parametrize("contiguous", [True, False])
def test_not_equal_scalar_rank_above_eight(contiguous):
    if _generic_scalar_namespace() is None:
        pytest.skip("the backend serves the scalar entry with a kernel of its own")
    # The strided kernel takes eight dimensions. A contiguous input needs none
    # of them, and any other is read from a dense buffer.
    inp = torch.randint(0, 3, (2, 2, 1, 1, 2, 1, 2, 1, 2)).to(flag_gems.device)
    if not contiguous:
        inp = inp.transpose(0, 1)
    expected = inp.cpu() != 1
    utils.gems_assert_equal(flag_gems.not_equal_scalar(inp, 1), expected)


@pytest.mark.not_equal
@pytest.mark.not_equal_scalar
@pytest.mark.skipif(utils.QUICK_MODE, reason="2 GiB of output")
def test_not_equal_scalar_strided_beyond_int32():
    if _generic_scalar_namespace() is None:
        pytest.skip("the backend serves the scalar entry with a kernel of its own")
    # The strided kernel addresses the input in int32: with more elements than
    # that, or with offsets from the first element that pass it, the input is
    # read from a dense buffer. The values alternate between 0 and 7, so a
    # read from a neighbouring element shows.
    device_api = flag_gems.runtime.torch_device_fn
    if not hasattr(device_api, "mem_get_info"):
        pytest.skip("Large-index test requires a device free-memory query")
    free, _ = device_api.mem_get_info()
    # 1 GiB of values, 2 GiB of output and a 2 GiB dense buffer, at the most.
    if free < 6 * 2**30:
        pytest.skip("not enough free device memory for the int32-offset cases")
    scalar = 7

    # A (2, m) view with strides (0, 1) over 1 GiB: 2**31 + 4098 elements. From
    # (1, m - 4098) on, the flat index passes 2**31.
    m = 2**30 + 2049
    base = torch.arange(m, dtype=torch.uint8, device=flag_gems.device)
    inp = base.bitwise_and_(1).mul_(scalar).expand(2, -1)
    out = flag_gems.not_equal_scalar(inp, scalar)
    edge = m - 4098
    utils.gems_assert_equal(out[1, :4], inp[1, :4].cpu() != scalar)
    utils.gems_assert_equal(out[1, edge:], inp[1, edge:].cpu() != scalar)
    del out, inp, base

    # Every other element of a 2 GiB tensor: from element 2**30 on, the offset
    # from the first element passes 2**31.
    base = torch.arange(2**31 + 2**20, dtype=torch.uint8, device=flag_gems.device)
    inp = base.bitwise_and_(1).mul_(scalar)[::2]
    out = flag_gems.not_equal_scalar(inp, scalar)
    edge = 2**30
    utils.gems_assert_equal(out[:4], inp[:4].cpu() != scalar)
    utils.gems_assert_equal(out[edge:], inp[edge:].cpu() != scalar)


@pytest.mark.not_equal
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES + SPEC_INT_DTYPES)
def test_not_equal_spec_identical(dtype, value_range):
    # Both sides identical: != must be all-False for every element, pinning
    # the equality boundary with the range's extreme values present.
    _, low, high = value_range
    if dtype.is_floating_point:
        inp1 = spec_float_input(dtype, (256,), low, high)
    else:
        inp1 = spec_int_input(dtype, (256,), low, high)
    inp2 = inp1.clone()
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.not_equal(ref_inp1, ref_inp2)
    res_out = flag_gems.not_equal(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal_scalar
@pytest.mark.parametrize("param", SPEC_SCALAR_PARAMS, ids=lambda p: p[0])
@pytest.mark.parametrize("dtype", SPEC_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_not_equal_scalar_spec_float(shape, dtype, param):
    # Spec type-5 params through the scalar entry point: nan != nan is True
    # on both sides, so equal_nan must be set for the nan scalar.
    _, scalar = param
    # The native torch_npu scalar path aborts (SIGABRT, no Python traceback)
    # for a float16 tensor compared against exactly INT32_MIN, in torch_npu's
    # own scalar promotion and before FlagGems is called.  bf16/fp32, every
    # integer dtype and float16 vs INT32_MIN+1 all work, and the same call on
    # CPU returns normally.  Skip it rather than take the module down.
    if (
        flag_gems.vendor_name == "ascend"
        and dtype == torch.float16
        and (scalar == -(2**31))
    ):
        pytest.skip("torch_npu aborts on float16 vs INT32_MIN (upstream bug)")
    inp1 = spec_float_input(dtype, shape, -1.0, 1.0)
    # torch-npu aborts comparing FP16 to INT32_MIN at the ATen entry point.
    ref_inp1 = (
        inp1.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(inp1)
    )

    ref_out = torch.not_equal(ref_inp1, scalar)
    res_out = flag_gems.not_equal_scalar(inp1, scalar)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.not_equal_scalar
@pytest.mark.parametrize("param", SPEC_SCALAR_PARAMS, ids=lambda p: p[0])
@pytest.mark.parametrize("dtype", SPEC_INT_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_not_equal_scalar_spec_int(shape, dtype, param):
    # Integer tensors with float scalars (nan/inf) promote to float in ATen,
    # so every element is not-equal; int/bool scalars compare in the tensor
    # dtype's window. The kernel handles both through the fp32 cast.
    _, scalar = param
    inp1 = spec_int_input(dtype, shape, -128, 128)
    # CPU reference for the same INT32_MIN abort as the float case above.
    ref_inp1 = utils.to_reference(inp1).to("cpu")

    ref_out = torch.not_equal(ref_inp1, scalar)
    res_out = flag_gems.not_equal_scalar(inp1, scalar)

    utils.gems_assert_equal(res_out, ref_out)
