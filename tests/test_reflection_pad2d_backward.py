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

# 4D shapes covering small to medium spatial sizes; pad2d operates on last two dims
if cfg.QUICK_MODE:
    # Quick-mode subset: one minimal shape + one small shape to smoke-test the kernel.
    REFLECTION_PAD2D_BACKWARD_SHAPES = [(1, 1, 3, 3), (2, 4, 16, 16)]
    # Two paddings covering symmetric and asymmetric cases in quick mode.
    REFLECTION_PAD2D_BACKWARD_PADDINGS = [[1, 1, 1, 1], [1, 2, 3, 4]]
else:
    # Full set: covers 1×1 spatial to 128×128 spatial sizes, batch sizes 1-4,
    # and channel counts 1-32, matching the shapes used by reflection_pad2d.
    REFLECTION_PAD2D_BACKWARD_SHAPES = [
        (1, 1, 3, 3),
        (1, 3, 8, 8),
        (2, 4, 16, 16),
        (4, 8, 32, 32),
        (2, 16, 64, 64),
        (1, 32, 128, 128),
    ]
    # Paddings chosen to cover: all-ones, symmetric, asymmetric, large uniform,
    # and asymmetric-with-large-bottom cases; all < min(H, W) of the smallest shape.
    REFLECTION_PAD2D_BACKWARD_PADDINGS = [
        [1, 1, 1, 1],
        [2, 2, 2, 2],
        [1, 2, 3, 4],
        [5, 5, 5, 5],
        [3, 4, 2, 5],
    ]


@pytest.mark.reflection_pad2d_backward
@pytest.mark.parametrize("shape", REFLECTION_PAD2D_BACKWARD_SHAPES)
@pytest.mark.parametrize("padding", REFLECTION_PAD2D_BACKWARD_PADDINGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reflection_pad2d_backward(shape, padding, dtype):
    # Ensure padding doesn't exceed input dimensions
    _, _, h, w = shape
    pad_left, pad_right, pad_top, pad_bottom = padding
    if pad_left >= w or pad_right >= w or pad_top >= h or pad_bottom >= h:
        pytest.skip("Padding exceeds input dimensions")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, upcast=True)

    # Create padded output and gradient
    padded = torch.nn.functional.pad(inp, padding, mode="reflect")
    grad_output = torch.randn_like(padded)
    ref_grad_output = utils.to_reference(grad_output, upcast=True)

    # Reference backward (computed in float64 for higher precision)
    ref_out = torch.ops.aten.reflection_pad2d_backward(
        ref_grad_output, ref_inp, padding
    )

    # FlagGems backward
    res_out = flag_gems.reflection_pad2d_backward(grad_output, inp, padding)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.reflection_pad2d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_reflection_pad2d_backward_3d(dtype):
    """Test with 3D input (C, H, W) instead of 4D (N, C, H, W)"""
    # 3D input shape (C, H, W) - no batch dimension; padding is moderate
    shape = (3, 8, 8)
    padding = [2, 2, 2, 2]

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, upcast=True)

    padded = torch.nn.functional.pad(inp, padding, mode="reflect")
    grad_output = torch.randn_like(padded)
    ref_grad_output = utils.to_reference(grad_output, upcast=True)

    # Reference backward (computed in float64 for higher precision)
    ref_out = torch.ops.aten.reflection_pad2d_backward(
        ref_grad_output, ref_inp, padding
    )

    res_out = flag_gems.reflection_pad2d_backward(grad_output, inp, padding)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.reflection_pad2d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize(
    ("shape", "padding", "layout"),
    [
        ((3, 5, 7), (-2, 3, 2, -1), "transposed"),
        ((2, 3, 5, 7), (4, 5, 3, 4), "channels_last"),
        ((2, 3, 7, 1), (0, 0, 2, 1), "broadcast"),
        ((1, 2, 5, 7), (0, 0, 0, 0), "transposed"),
        ((0, 2, 5, 7), (1, 1, 1, 1), "contiguous"),
        ((1, 97, 11, 13), (1, 2, 2, 1), "contiguous"),
        ((2, 3, 61, 233), (1, 2, 2, 2), "contiguous"),
        ((4, 64, 7, 7), (2, 2, 2, 2), "contiguous"),
        ((2, 5, 23, 37), (1, 2, 2, 1), "channels_last"),
        ((1, 3, 53, 521), (1, 2, 2, 0), "contiguous"),
        ((2, 3, 17, 1), (0, 0, 0, 0), "singleton"),
        ((1, 3, 7, 4121), (1, 2, 1, 2), "contiguous"),
    ],
)
def test_reflection_pad2d_backward_ascend_edge(shape, padding, layout, caplog):
    inp = torch.zeros(shape, dtype=torch.float32, device=flag_gems.device)
    left, right, top, bottom = padding
    shape_out = (*shape[:-2], shape[-2] + top + bottom, shape[-1] + left + right)
    generator = torch.Generator().manual_seed(1729)
    if layout == "channels_last":
        n, c, h, w = shape_out
        grad = (
            torch.randn((n, h, w, c), dtype=inp.dtype, generator=generator)
            .to(inp.device)
            .permute(0, 3, 1, 2)
        )
    else:
        grad = torch.randn(shape_out, dtype=inp.dtype, generator=generator).to(
            inp.device
        )
    if layout == "transposed":
        grad = grad.transpose(-1, -2).contiguous().transpose(-1, -2)
    elif layout == "singleton":
        grad = grad.as_strided(shape_out, (*grad.stride()[:-1], 0))
    elif layout == "broadcast":
        grad = grad[..., :1, :1].expand(shape_out)
    ref_inp = inp.cpu().double()
    ref_grad = grad.cpu().double()
    expected = torch.ops.aten.reflection_pad2d_backward(ref_grad, ref_inp, padding)

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.reflection_pad2d_backward)
    ):
        result = flag_gems.reflection_pad2d_backward(grad, inp, padding)

    assert "GEMS_ASCEND REFLECTION_PAD2D_BACKWARD" in caplog.text
    assert result.is_contiguous()
    assert result.shape == inp.shape
    assert result.device == inp.device
    if result.numel():
        assert result.data_ptr() != grad.data_ptr()
        assert result.data_ptr() != inp.data_ptr()
    utils.gems_assert_close(result, expected, inp.dtype)


@pytest.mark.reflection_pad2d_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend dynamic kernel coverage"
)
@pytest.mark.parametrize(
    ("shape", "padding"),
    [
        ((1, 2, 17, 95), (0, 2, 1, 0)),
        ((3, 4, 19, 127), (2, 1, 0, 2)),
        ((1, 3, 31, 129), (1, 0, 2, 1)),
        ((5, 53, 11, 13), (3, 5, 5, 4)),
        ((7, 41, 13, 15), (5, 3, 0, 5)),
        ((3, 6, 9), (-2, 3, 2, -1)),
        ((2, 3, 5, 7), (-2, -5, 2, 1)),
    ],
)
def test_reflection_pad2d_backward_ascend_dynamic(shape, padding):
    left, right, top, bottom = padding
    grad_shape = (*shape[:-2], shape[-2] + top + bottom, shape[-1] + left + right)
    inp_cpu = torch.zeros(shape, dtype=torch.float32)
    grad_cpu = torch.randn(grad_shape, dtype=torch.float32)
    golden = torch.ops.aten.reflection_pad2d_backward(
        grad_cpu.double(), inp_cpu.double(), padding
    )
    result = flag_gems.reflection_pad2d_backward(
        grad_cpu.to(flag_gems.device), inp_cpu.to(flag_gems.device), padding
    )
    utils.gems_assert_close(result, golden, torch.float32)


@pytest.mark.reflection_pad2d_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend large grid coverage"
)
@pytest.mark.parametrize("width", [32765, 32769])
def test_reflection_pad2d_backward_ascend_large_grid(width):
    shape = (1, 1, 1024, width)
    value = torch.full((), 3, dtype=torch.float16, device=flag_gems.device)
    grad = value.expand(shape)
    result = flag_gems.reflection_pad2d_backward(grad, grad, (0, 0, 0, 0))
    expected = torch.full((), 3, dtype=torch.float16).expand(shape)
    utils.gems_assert_equal(result.cpu(), expected)


@pytest.mark.reflection_pad2d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend input validation")
@pytest.mark.parametrize("invalid", [0.0, 1.5, "1", None])
def test_reflection_pad2d_backward_ascend_invalid_padding(invalid):
    """Reject non-integer padding before computing the padded shape."""
    inp = torch.zeros((1, 2, 5, 7), device=flag_gems.device)
    with pytest.raises(TypeError):
        flag_gems.reflection_pad2d_backward(inp, inp, (0, invalid, 0, 0))


@pytest.mark.reflection_pad2d_backward
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend accumulation")
@pytest.mark.parametrize(
    ("shape", "padding"),
    [
        ((1, 1, 31, 8), (1, 2, 1, 2)),
        ((2, 13, 23, 33), (1, 2, 1, 2)),
        ((2, 3, 7, 4111), (1, 2, 1, 2)),
        ((1, 1, 5, 5), (3, 3, 3, 3)),
        ((1, 1, 31, 8), (1, -1, 1, 2)),
    ],
)
def test_reflection_pad2d_backward_ascend_cancellation(shape, padding):
    # Opposite finite extremes cancel at a reflected corner. The remaining
    # small gradients would be rounded away in separate FP32 partial sums.
    left, right, top, bottom = padding
    h, w = shape[-2:]
    inp = torch.zeros(shape, dtype=torch.float16)
    grad = torch.full(
        (*shape[:-2], h + top + bottom, w + left + right),
        0.001,
        dtype=inp.dtype,
    )
    grad[..., 0, 0] = torch.finfo(inp.dtype).max
    last_y = 2 * (h - 1) if top + bottom >= h - 1 else 2 * top
    last_x = 2 * (w - 1) if left + right >= w - 1 else 2 * left
    grad[..., last_y, last_x] = -torch.finfo(inp.dtype).max
    expected = torch.ops.aten.reflection_pad2d_backward(
        grad.double(), inp.double(), padding
    )
    result = flag_gems.reflection_pad2d_backward(
        grad.to(flag_gems.device), inp.to(flag_gems.device), padding
    )
    utils.gems_assert_close(result, expected, inp.dtype)
