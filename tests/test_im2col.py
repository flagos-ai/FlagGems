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
from flag_gems.utils.libentry import clear_libentry_dispatch_cache

from . import accuracy_utils as utils

# Cover 3D input, small/large 4D inputs for representative im2col testing
IM2COL_SHAPES = [(3, 8, 8), (1, 3, 16, 16), (16, 64, 64), (32, 128, 128)]
IM2COL_CONFIGS = [
    ((3, 3), (1, 1), (1, 1), (1, 1)),
    ((3, 3), (1, 1), (0, 0), (2, 2)),
    ((5, 4), (2, 2), (2, 1), (1, 2)),
    ((1, 1), (1, 1), (0, 0), (1, 1)),
]
# A vision encoder hands im2col channels-last inputs of a few shapes, over and over.
CHANNELS_LAST_SHAPES = [
    (1, 36, 36, 32),
    (1, 72, 78, 1024),
    (1, 72, 78, 1024),
    (1, 36, 36, 32),
]
needs_bf16 = pytest.mark.skipif(not utils.bf16_is_supported, reason="No bfloat16")
generic_kernel = pytest.mark.skipif(
    flag_gems.runtime.device.device_count == 0
    or flag_gems.im2col is not importlib.import_module("flag_gems.ops.im2col").im2col,
    reason="No device, or the backend replaces the generic kernel",
)


def _input(layout, n, h, w, c, dtype):
    """An input of (batch, channels, height, width), stored in the layout named."""
    if layout == "channels_last":
        return torch.randn((n, h, w, c), dtype=dtype, device=flag_gems.device).permute(
            0, 3, 1, 2
        )
    return torch.randn((n, c, h, w), dtype=dtype, device=flag_gems.device)


@pytest.mark.im2col
@pytest.mark.skipif(flag_gems.vendor_name != "spacemit", reason="SpacemiT grid limit")
@pytest.mark.parametrize("shape", [(1, 3, 241, 272), (3, 2, 144, 152)])
def test_im2col_spacemit_grid_stride(shape):
    # The generic 64x128 grid has 1x513 and 3x171 programs respectively.
    n, c, h, w = shape
    x = torch.arange(n * c * h * w * 2, dtype=torch.float32, device=flag_gems.device)
    x = x.view(n, c, h, w * 2)[..., 1::2]
    actual = flag_gems.ops.im2col(x, 3, padding=1)
    utils.gems_assert_equal(actual, torch.nn.functional.unfold(x, 3, padding=1))


@pytest.mark.skipif(
    flag_gems.runtime.device.device_count == 0,
    reason="No accelerator device is available",
)
@pytest.mark.im2col
@pytest.mark.parametrize("shape", IM2COL_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("kernel_size, dilation, padding, stride", IM2COL_CONFIGS)
def test_im2col(shape, dtype, kernel_size, dilation, padding, stride):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)

    ref_out = torch.ops.aten.im2col(ref_x, kernel_size, dilation, padding, stride)
    act_out = flag_gems.im2col(x, kernel_size, dilation, padding, stride)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)


@pytest.mark.skipif(
    flag_gems.runtime.device.device_count == 0,
    reason="No accelerator device is available",
)
@needs_bf16
@pytest.mark.im2col
@pytest.mark.parametrize("n, h, w, c", CHANNELS_LAST_SHAPES)
def test_im2col_channels_last_bfloat16(n, h, w, c):
    x = _input("channels_last", n, h, w, c, torch.bfloat16)
    ref_out = torch.ops.aten.im2col(utils.to_reference(x), 3, 1, 0, 3)

    act_out = flag_gems.im2col(x, 3, stride=3)

    utils.gems_assert_equal(act_out, ref_out)


@generic_kernel
@pytest.mark.im2col
def test_im2col_many_images():
    """A batch of more images than grid.z takes programs is launched in slices."""
    n = 65536
    x = torch.randn((n, 1, 2, 2), device=flag_gems.device)

    act_out = flag_gems.im2col(x, 1)

    utils.gems_assert_equal(act_out, utils.to_reference(x).reshape(n, 1, 4))


@generic_kernel
@pytest.mark.im2col
def test_im2col_many_rows():
    """More row tiles than grid.y takes programs is launched in slices."""
    c = 65536 * 32 + 1
    x = torch.randn((1, c, 1, 1), dtype=torch.float16, device=flag_gems.device)

    act_out = flag_gems.im2col(x, 1)

    utils.gems_assert_equal(act_out, utils.to_reference(x).reshape(1, c, 1))


@generic_kernel
@pytest.mark.im2col
def test_im2col_row_beyond_int32():
    """The columns are indexed with int32: more than 2**31 - 1 of them are refused."""
    module = importlib.import_module("flag_gems.ops.im2col")
    x = torch.zeros((1, 1, 1, 1), device=flag_gems.device)
    out = torch.empty((1, 1, 1), device=flag_gems.device)

    # A padding of 2**30 gives 2**31 + 1 output rows and as many columns.
    with pytest.raises(ValueError, match="output columns"):
        module._launch_im2col_kernel(x, out, 1, 1, 1, 1, 2**30, 2**30, 1, 1)


@generic_kernel
@pytest.mark.im2col
@pytest.mark.parametrize(
    "layout, n, h, w, c, dtype, kernel_size",
    [
        pytest.param(
            "channels_last", 1, 36, 36, 32, torch.bfloat16, 3, marks=needs_bf16
        ),
        pytest.param(
            "channels_last", 1, 72, 78, 1024, torch.bfloat16, 3, marks=needs_bf16
        ),
        ("contiguous", 2, 17, 19, 64, torch.float32, 3),
        ("contiguous", 2, 9, 3, 7, torch.float16, 3),
        # A long row: many column tiles at every block size.
        ("contiguous", 1, 256, 256, 3, torch.float16, 1),
    ],
)
def test_im2col_each_candidate(layout, n, h, w, c, dtype, kernel_size):
    """Every candidate of the autotuner tiles the whole output.

    The destination is filled with NaN first, so that a tile that is left out is seen even
    when the allocator hands back the output of an earlier call.
    """
    module = importlib.import_module("flag_gems.ops.im2col")
    entry = module.im2col_kernel
    kernel = entry.fn
    candidates = list(getattr(kernel, "configs", []))
    if not candidates:
        pytest.skip("The kernel has no autotune candidates on this backend")
    x = _input(layout, n, h, w, c, dtype)
    ref_out = torch.ops.aten.im2col(
        utils.to_reference(x), kernel_size, 1, 0, kernel_size
    )
    saved = kernel.configs, kernel.cache
    try:
        for index, config in enumerate(candidates):
            kernel.configs = [config]
            if isinstance(kernel.cache, dict):
                kernel.cache = {}
            # The entry keeps the kernel of its first launch, with the block sizes of that one.
            clear_libentry_dispatch_cache(entry)
            act_out = torch.full(
                tuple(ref_out.shape), float("nan"), dtype=ref_out.dtype, device=x.device
            )
            module._launch_im2col_kernel(
                x,
                act_out,
                kernel_size,
                kernel_size,
                1,
                1,
                0,
                0,
                kernel_size,
                kernel_size,
            )
            assert kernel.best_config is config, "the pinned candidate was not used"
            try:
                utils.gems_assert_equal(act_out, ref_out)
            except AssertionError as exc:
                raise AssertionError(
                    f"candidate {index} {config.kwargs} leaves the output unwritten or wrong"
                ) from exc
    finally:
        kernel.configs, kernel.cache = saved
        clear_libentry_dispatch_cache(entry)


@pytest.mark.im2col
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend dynamic im2col")
@pytest.mark.parametrize(
    "shape, layout, kernel, dilation, padding, stride",
    [
        ((1, 3, 58, 55), "contiguous", (3, 3), (1, 1), (3, 3), (1, 1)),
        ((1, 3, 64, 60), "contiguous", (3, 3), (1, 1), (3, 3), (1, 1)),
        ((1, 3, 127, 128), "contiguous", (3, 3), (1, 1), (3, 3), (1, 1)),
        # Aligned and unaligned rows at the padded tile boundary.
        ((1, 2, 30, 16), "contiguous", (3, 3), (1, 1), (1, 1), (2, 2)),
        ((1, 2, 30, 15), "contiguous", (3, 3), (1, 1), (1, 1), (2, 2)),
        # Partial final waves, including a plane smaller than a DMA unit.
        ((1, 235, 17, 16), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 203, 16, 17), "contiguous", (5, 4), (2, 2), (2, 1), (1, 2)),
        ((1, 161, 1, 1), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        # A plane spans more than one vector, with and without spare workers.
        ((1, 351, 22, 23), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 277, 24, 24), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 67, 25, 33), "contiguous", (3, 3), (1, 1), (0, 0), (1, 1)),
        ((1, 83, 17, 19), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 3, 6, 8196), "offset", (3, 3), (1, 1), (2, 2), (1, 1)),
        ((3, 3, 12, 17), "contiguous", (3, 3), (1, 1), (0, 0), (2, 2)),
        ((1, 5, 14, 17), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((2, 9, 104, 106), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 2041, 18, 17), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 181, 17, 17), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((2, 5, 19, 37), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((3, 17, 33), "transpose", (3, 2), (2, 1), (0, 2), (1, 3)),
        ((3, 5, 23, 37), "channels_last", (5, 2), (1, 2), (2, 1), (2, 2)),
        ((1, 4, 11, 21), "slice", (3, 3), (2, 2), (4, 3), (1, 2)),
        ((2, 3, 11, 32), "offset", (3, 2), (1, 1), (1, 1), (1, 2)),
        ((3, 21, 553), "contiguous", (3, 2), (2, 1), (1, 1), (1, 2)),
        ((2, 7, 1, 9), "broadcast", (3, 3), (1, 1), (4, 4), (2, 2)),
        ((1, 1, 2, 3), "contiguous", (1, 1), (3, 2), (4, 6), (1, 3)),
        ((2, 3, 19, 30), "contiguous", (3, 3), (1, 1), (0, 0), (2, 2)),
        ((1, 1, 1, 129), "contiguous", (1, 1), (1, 1), (0, 0), (1, 1)),
        ((3, 1, 1, 17), "contiguous", (1, 1), (1, 1), (0, 0), (1, 1)),
        ((2, 3, 17, 31), "channels_last", (1, 1), (1, 1), (0, 0), (1, 1)),
        ((0, 3, 13, 17), "contiguous", (3, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 2, 6, 8196), "contiguous", (3, 3), (1, 1), (0, 0), (1, 2)),
        ((3, 2, 9, 8201), "contiguous", (3, 3), (1, 1), (0, 0), (1, 2)),
        ((1, 2, 5, 8201), "contiguous", (3, 3), (1, 1), (0, 0), (2, 2)),
        ((1, 2, 6, 8195), "contiguous", (3, 3), (1, 1), (0, 0), (1, 2)),
        ((1, 2, 5, 4101), "slice", (2, 3), (1, 1), (1, 1), (1, 1)),
        ((1, 32, 193, 337), "transpose", (3, 3), (1, 1), (1, 1), (1, 1)),
    ],
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_im2col_ascend_dynamic(
    shape, layout, kernel, dilation, padding, stride, dtype, caplog
):
    if layout == "slice":
        x = torch.randn(
            (*shape[:-1], shape[-1] * 2 + 1), dtype=dtype, device=flag_gems.device
        )
        x = x[..., 1::2]
    elif layout == "offset":
        x = torch.randn(
            (*shape[:-1], shape[-1] + 2), dtype=dtype, device=flag_gems.device
        )[..., 1:-1]
    elif layout == "broadcast":
        x = torch.randn((shape[0], 1, *shape[2:]), dtype=dtype, device=flag_gems.device)
        # Expand after inserting special values in the backing tensor.
    elif layout == "channels_last":
        n, c, h, w = shape
        x = torch.randn((n, h, w, c), dtype=dtype, device=flag_gems.device)
        x = x.permute(0, 3, 1, 2)
    else:
        x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        if layout == "transpose":
            x = x.transpose(-2, -1)

    if x.numel():
        x[..., 0, 0] = -0.0
        x[..., 0, -1] = float("inf")
        x[..., -1, -1] = float("nan")
    if layout == "broadcast":
        x = x.expand(shape)

    attrs = (kernel, dilation, padding, stride)
    # CPU preserves the bit patterns of special values even on devices that
    # canonicalize NaNs in their reference implementation.
    expected = torch.ops.aten.im2col(utils.to_reference(x).cpu(), *attrs)
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.im2col)):
        actual = flag_gems.im2col(x, *attrs)
    assert f"{utils.gems_log_prefix(flag_gems.im2col)} IM2COL" in caplog.text
    assert actual.device == x.device
    assert actual.is_contiguous()
    if x.numel():
        assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    assert actual.dtype == expected.dtype
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    utils.gems_assert_equal(actual.cpu().view(bits), expected.view(bits))


@pytest.mark.im2col
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend im2col validation"
)
@pytest.mark.parametrize(
    "shape, attrs",
    [
        ((3, 6), ((1, 1), (1, 1), (0, 0), (1, 1))),
        ((1, 0, 6, 7), ((1, 1), (1, 1), (0, 0), (1, 1))),
        ((1, 3, 0, 7), ((1, 1), (1, 1), (0, 0), (1, 1))),
        ((1, 3, 6, 7), ((9, 11), (1, 1), (0, 0), (1, 1))),
        ((1, 3, 6, 7), ((0, 1), (1, 1), (0, 0), (1, 1))),
        ((1, 3, 6, 7), ((1, 1), (1, 0), (0, 0), (1, 1))),
        ((1, 3, 6, 7), ((1, 1), (1, 1), (-1, 0), (1, 1))),
        ((1, 3, 6, 7), ((1, 1), (1, 1), (0, 0), (0, 1))),
    ],
)
def test_im2col_ascend_invalid_geometry(shape, attrs):
    x = torch.empty(shape, device=flag_gems.device)
    error_type = IndexError if len(shape) < 3 else RuntimeError
    with pytest.raises(error_type):
        torch.ops.aten.im2col(x.cpu(), *attrs)
    with pytest.raises(ValueError):
        flag_gems.im2col(x, *attrs)


@pytest.mark.im2col
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend im2col defaults")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,kernel",
    [
        ((3, 15, 29), 1),
        ((2, 7, 21, 33), (3, 2)),
        ((1, 8193, 17, 17), 3),
        ((4, 32, 384, 385), 1),
    ],
)
def test_im2col_ascend_defaults(shape, kernel, dtype):
    x = torch.randn(shape, device=flag_gems.device, dtype=dtype)
    pair = (kernel, kernel) if isinstance(kernel, int) else kernel
    expected = torch.ops.aten.im2col(
        utils.to_reference(x), pair, (1, 1), (0, 0), (1, 1)
    )
    actual = flag_gems.im2col(x, kernel)
    utils.gems_assert_equal(actual, expected)
    assert actual.is_contiguous() and actual.device == x.device
    assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()


@pytest.mark.im2col
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend im2col bit copies"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_im2col_ascend_payloads(dtype):
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    patterns = [0, -1, -32768, 1, 0x7FC1, 0x7E11, 0x7F80, 0x7C00]
    if dtype == torch.float32:
        patterns = [0, -1, -(2**31), 1, 0x7FC00001, 0x7FC00111, 0x7F800000, -8388608]
    x = torch.tensor(patterns, dtype=bits).repeat(2, 3, 13, 2).view(dtype)
    x = x.to(flag_gems.device)[..., 1:].transpose(-1, -2)
    attrs = ((3, 3), (1, 2), (1, 1), (2, 2))
    expected = torch.ops.aten.im2col(x.cpu(), *attrs)
    actual = flag_gems.im2col(x, *attrs)
    utils.gems_assert_equal(actual.cpu().view(bits), expected.view(bits))


@pytest.mark.im2col
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend im2col gradients")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape, stride, strided_grad",
    [
        ((2, 3, 55, 61), (4, 2), False),
        ((1, 5, 17, 31), (2, 3), False),
        ((3, 21, 29), (1, 1), True),
    ],
)
def test_im2col_ascend_gradient(shape, stride, strided_grad, dtype):
    attrs = ((3, 2), (2, 1), (2, 1), stride)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_x = utils.to_reference(x, True)
    y = flag_gems.im2col(x, *attrs)
    ref_y = torch.ops.aten.im2col(ref_x, *attrs)
    if strided_grad:
        dy = torch.randn(
            (*y.shape[:-1], y.size(-1) * 2), dtype=dtype, device=flag_gems.device
        )[..., 1::2]
    else:
        dy = torch.randn_like(y)
    (expected,) = torch.autograd.grad(ref_y, ref_x, utils.to_reference(dy, True))
    (actual,) = torch.autograd.grad(y, x, dy)
    utils.gems_assert_close(actual, expected, dtype)
    direct = flag_gems.im2col_backward(dy, shape[-2:], *attrs)
    utils.gems_assert_close(direct, expected, dtype)


@pytest.mark.im2col
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend negative views")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape,kernel,padding,stride",
    [
        ((3, 17, 19), 1, 0, 1),
        ((1, 3, 17, 19), 3, 1, 2),
        ((2, 3, 16, 17), 3, 1, 1),
    ],
)
def test_im2col_ascend_negative_views(shape, kernel, padding, stride, dtype):
    attrs = ((kernel, kernel), (1, 1), (padding, padding), (stride, stride))
    storage = torch.randn((*shape[:-1], 2 * shape[-1]), dtype=dtype)
    storage[..., 1] = 0.0
    storage[..., 3] = -0.0
    x = torch._neg_view(storage.to(flag_gems.device)[..., 1::2]).requires_grad_()
    assert x.is_neg()
    ref_x = (-storage[..., 1::2]).requires_grad_()
    expected = torch.ops.aten.im2col(ref_x, *attrs)
    actual = flag_gems.im2col(x, *attrs)
    assert actual.device == x.device and actual.is_contiguous()
    assert actual.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
    bits = torch.int32 if dtype == torch.float32 else torch.int16
    # Compare logical signed zeros and the positive zeros introduced by padding.
    utils.gems_assert_equal(actual.cpu().view(bits), expected.view(bits))

    raw = torch.randint(-2, 3, (*expected.shape[:-1], 2 * expected.size(-1))).to(dtype)
    dy = torch._neg_view(raw.to(x.device)[..., 1::2])
    assert dy.is_neg()
    ref = torch.autograd.grad(expected, ref_x, -raw[..., 1::2])[0]
    grad = torch.autograd.grad(actual, x, dy)[0]
    direct = flag_gems.im2col_backward(dy, shape[-2:], *attrs)
    for result in (grad, direct):
        assert result.device == x.device
        assert result.untyped_storage().data_ptr() != dy.untyped_storage().data_ptr()
        utils.gems_assert_close(result.cpu(), ref, dtype)
