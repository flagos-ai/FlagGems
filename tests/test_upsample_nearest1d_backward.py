import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import _SKIP_FP64
from .conftest import QUICK_MODE, TO_CPU

# QUICK_MODE limits to float32 for fast smoke runs; full runs cover
# utils.FLOAT_DTYPES plus float64 since the native reference supports double.
DTYPES = (
    [torch.float32]
    if QUICK_MODE
    else utils.FLOAT_DTYPES + [pytest.param(torch.float64, marks=_SKIP_FP64)]
)
IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


def _ref_upsample_nearest1d_backward_uint8(grad_output, output_size, input_size):
    ref_grad_output = utils.to_reference(grad_output).cpu().to(torch.float32)
    return torch.ops.aten.upsample_nearest1d_backward.default(
        ref_grad_output, output_size, input_size
    ).to(torch.uint8)


# Core shapes exercised by SHAPES (mirrors worktree CI branch).
SHAPES = (
    [(1, 2, 7, 13)]
    if QUICK_MODE
    else [
        (1, 1, 1, 9),
        (1, 2, 7, 13),
        (2, 3, 17, 8),
        (4, 8, 64, 127),
    ]
)


def _make_grad_output(shape, dtype, noncontiguous=False):
    batch, channels, _, output_w = shape
    if noncontiguous:
        storage = torch.randn(
            (batch, channels, output_w * 2),
            dtype=dtype,
            device=flag_gems.device,
        )
        return storage[..., ::2]
    return torch.randn(
        (batch, channels, output_w),
        dtype=dtype,
        device=flag_gems.device,
    )


def _assert_result_abi(result, expected):
    assert isinstance(result, torch.Tensor)
    device, dtype, shape = expected
    assert result.device == device
    assert result.dtype == dtype
    assert tuple(result.shape) == shape


@pytest.mark.upsample_nearest1d_backward
@pytest.mark.parametrize("noncontiguous", [False, True])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_upsample_nearest1d_backward(shape, dtype, noncontiguous):
    batch, channels, input_w, output_w = shape
    grad_output = _make_grad_output(shape, dtype, noncontiguous)
    ref_grad_output = utils.to_reference(grad_output)
    output_size = (output_w,)
    input_size = (batch, channels, input_w)
    expected_abi = (grad_output.device, grad_output.dtype, input_size)

    reference = torch.ops.aten.upsample_nearest1d_backward.default(
        ref_grad_output, output_size, input_size
    )
    result = flag_gems.upsample_nearest1d_backward(grad_output, output_size, input_size)

    _assert_result_abi(result, expected_abi)
    utils.gems_assert_close(result, reference, dtype)


SCALE_CASES = [(3, 5, 1.6), (4, 7, 2.0), (9, 4, 0.5)]
if IS_KUNLUNXIN:
    SCALE_CASES += [(8, 4, 0.5), (1376, 688, 0.5)]


@pytest.mark.upsample_nearest1d_backward
@pytest.mark.parametrize("input_w,output_w,scale", SCALE_CASES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_upsample_nearest1d_backward_with_scale(input_w, output_w, scale, dtype):
    if (
        flag_gems.vendor_name == "ascend"
        and not TO_CPU
        and dtype in (torch.float16, torch.float64)
        and (input_w, output_w, scale) in ((3, 5, 1.6), (4, 7, 2.0))
    ):
        pytest.skip(
            "Ascend native explicit-scale upsampling lacks this dtype/shape kernel"
        )
    grad_output = torch.randn((2, 3, output_w), dtype=dtype, device=flag_gems.device)
    ref_grad_output = utils.to_reference(grad_output)
    output_size = (output_w,)
    input_size = (2, 3, input_w)
    expected_abi = (grad_output.device, grad_output.dtype, input_size)

    reference = torch.ops.aten.upsample_nearest1d_backward.default(
        ref_grad_output, output_size, input_size, scale
    )
    result = flag_gems.upsample_nearest1d_backward(
        grad_output, output_size, input_size, scale
    )

    _assert_result_abi(result, expected_abi)
    utils.gems_assert_close(result, reference, dtype)


@pytest.mark.upsample_nearest1d_backward
@pytest.mark.parametrize("shape", [(16, 16, 64, 96), (17, 16, 64, 96)])
@pytest.mark.parametrize("dtype", DTYPES)
def test_upsample_nearest1d_backward_half_scale(shape, dtype):
    batch, channels, input_w, output_w = shape
    scale = 1.5
    grad_output = torch.randn(
        (batch, channels, output_w), dtype=dtype, device=flag_gems.device
    )
    ref_grad_output = utils.to_reference(grad_output)
    output_size = (output_w,)
    input_size = (batch, channels, input_w)
    expected_abi = (grad_output.device, grad_output.dtype, input_size)

    reference = torch.ops.aten.upsample_nearest1d_backward.default(
        ref_grad_output, output_size, input_size, scale
    )
    result = flag_gems.upsample_nearest1d_backward(
        grad_output, output_size, input_size, scale
    )

    _assert_result_abi(result, expected_abi)
    utils.gems_assert_close(result, reference, dtype)


@pytest.mark.upsample_nearest1d_backward
@pytest.mark.skipif(
    not IS_KUNLUNXIN, reason="wide-window runtime loop is vendor specific"
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_upsample_nearest1d_backward_wide_window(dtype):
    grad_output = torch.randn((2, 3, 1000), dtype=dtype, device=flag_gems.device)
    ref_grad_output = utils.to_reference(grad_output)
    output_size = (1000,)
    input_size = (2, 3, 1)

    reference = torch.ops.aten.upsample_nearest1d_backward.default(
        ref_grad_output.cpu(), output_size, input_size
    )
    result = flag_gems.upsample_nearest1d_backward(grad_output, output_size, input_size)

    utils.gems_assert_close(result, reference, dtype)


# Outputs past input_w * scale clamp onto the last input index in the forward
# pass. (4, 9) leaves one such output, which still fits in ceil(scale) + 1
# contributors; the other cases need a longer loop for the last input index.
# Batch 33 takes the kernel path that does not loop over the batch.
@pytest.mark.upsample_nearest1d_backward
@pytest.mark.parametrize("batch", [2, 33])
@pytest.mark.parametrize(
    "input_w,output_w,scale",
    [
        (4, 9, 2.0),
        (4, 12, 2.0),
        (3, 40, 1.5),
        (1, 9, 2.0),
        (4, 7, 0.5),
        (300, 700, 2.0),
        (1025, 3, 1 / 1024),
    ],
)
@pytest.mark.parametrize("dtype", DTYPES)
def test_upsample_nearest1d_backward_scale_gap(
    input_w, output_w, scale, batch, dtype, caplog
):
    grad_output = torch.randn(
        (batch, 3, output_w), dtype=dtype, device=flag_gems.device
    )
    output_size = (output_w,)
    input_size = (batch, 3, input_w)

    # Native CUDA drops the trailing outputs, so only the CPU kernel is a valid
    # reference here.
    reference = torch.ops.aten.upsample_nearest1d_backward.default(
        grad_output.cpu(), output_size, input_size, scale
    )
    op = flag_gems.upsample_nearest1d_backward
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(grad_output, output_size, input_size, scale)

    assert f"{utils.gems_log_prefix(op)} UPSAMPLE_NEAREST1D_BACKWARD" in caplog.text
    utils.gems_assert_close(result, reference, dtype)


@pytest.mark.upsample_nearest1d_backward
@pytest.mark.parametrize("shape", [(0, 3, 7, 13), (2, 0, 7, 13)])
def test_upsample_nearest1d_backward_empty(shape):
    batch, channels, input_w, output_w = shape
    grad_output = torch.empty(shape[:2] + (output_w,), device=flag_gems.device)
    ref_grad_output = utils.to_reference(grad_output)
    input_size = (batch, channels, input_w)
    expected_abi = (grad_output.device, grad_output.dtype, input_size)
    reference = torch.ops.aten.upsample_nearest1d_backward.default(
        ref_grad_output, (output_w,), input_size
    )
    result = flag_gems.upsample_nearest1d_backward(grad_output, (output_w,), input_size)
    _assert_result_abi(result, expected_abi)
    utils.gems_assert_equal(result, reference)


@pytest.mark.upsample_nearest1d_backward
@pytest.mark.skipif(TO_CPU, reason="native CPU backward does not support uint8")
def test_upsample_nearest1d_backward_uint8():
    if flag_gems.vendor_name == "ascend":
        pytest.skip("Ascend native nearest1d backward does not support uint8")
    if flag_gems.vendor_name == "enflame":
        pytest.skip("gcu native aten upsample_nearest1d_backward has no uint8 kernel")
    grad_output = torch.randint(
        0, 256, (2, 3, 17), dtype=torch.uint8, device=flag_gems.device
    )
    expected_abi = (grad_output.device, grad_output.dtype, (2, 3, 5))
    if IS_KUNLUNXIN:
        reference = _ref_upsample_nearest1d_backward_uint8(
            grad_output, (17,), (2, 3, 5)
        )
    else:
        reference = torch.ops.aten.upsample_nearest1d_backward.default(
            grad_output, (17,), (2, 3, 5)
        )
    result = flag_gems.upsample_nearest1d_backward(grad_output, (17,), (2, 3, 5))
    _assert_result_abi(result, expected_abi)
    utils.gems_assert_equal(result, reference)


@pytest.mark.upsample_nearest1d_backward
@pytest.mark.parametrize(
    "output_size,input_size",
    [((0,), (1, 1, 3)), ((6,), (1, 1, 0)), ((6, 7), (1, 1, 3))],
)
def test_upsample_nearest1d_backward_invalid_size(output_size, input_size):
    grad_output = torch.randn((1, 1, max(output_size[0], 1)), device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.upsample_nearest1d_backward(grad_output, output_size, input_size)


@pytest.mark.upsample_nearest1d_backward_grad_input
@pytest.mark.parametrize("noncontiguous", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
def test_upsample_nearest1d_backward_grad_input(dtype, noncontiguous):
    grad_output = torch.randn((2, 3, 13), dtype=dtype, device=flag_gems.device)
    ref_grad_output = utils.to_reference(grad_output)
    input_size = (2, 3, 7)

    if noncontiguous:
        grad_input = torch.empty((2, 3, 14), dtype=dtype, device=flag_gems.device)[
            ..., ::2
        ]
        ref_grad_input = None
    else:
        grad_input = torch.empty(0, dtype=dtype, device=flag_gems.device)
        ref_grad_input = torch.empty(0, dtype=dtype, device=ref_grad_output.device)

    if ref_grad_input is None:
        # The native out kernel assumes contiguous storage. Compare the logical
        # values with the default overload while still exercising the GEMS
        # grad_input overload and its stride-aware writes.
        reference = torch.ops.aten.upsample_nearest1d_backward.default(
            ref_grad_output, (13,), input_size
        )
    else:
        reference = torch.ops.aten.upsample_nearest1d_backward.grad_input(
            ref_grad_output, (13,), input_size, grad_input=ref_grad_input
        )

    result = flag_gems.upsample_nearest1d_backward_grad_input(
        grad_output, (13,), input_size, grad_input=grad_input
    )

    assert result is grad_input
    if ref_grad_input is not None:
        assert reference is ref_grad_input
    utils.gems_assert_close(result, reference, dtype)
