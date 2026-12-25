import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


@pytest.mark.upsample_trilinear3d_backward
@pytest.mark.parametrize("align_corners", [False, True])
@pytest.mark.parametrize(
    "scale", [(2, 2, 2), (1.5, 2.1, 3.7), (0.5, 0.5, 0.5), (0.3, 1.3, 0.7)]
)
@pytest.mark.parametrize("shape", utils.UPSAMPLE_SHAPES_3D)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_upsample_trilinear3d_backward(dtype, shape, scale, align_corners):
    input_size = list(shape)
    output_size = [max(1, int(shape[i + 2] * scale[i])) for i in range(3)]

    grad_output = torch.randn(
        [shape[0], shape[1], *output_size], dtype=dtype, device=flag_gems.device
    )
    ref_grad = utils.to_reference(grad_output).to(torch.float32)

    ref_out = torch.ops.aten.upsample_trilinear3d_backward.default(
        ref_grad, output_size, input_size, align_corners, None, None, None
    ).to(dtype)
    res_out = flag_gems.upsample_trilinear3d_backward(
        grad_output, output_size, input_size, align_corners, None, None, None
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.upsample_trilinear3d_backward
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="kunlunxin packed-path alignment guard")
def test_upsample_trilinear3d_backward_odd_storage_offset():
    base = torch.ones(65, dtype=torch.float32, device=flag_gems.device)
    grad_output = base[1:].view(1, 1, 4, 4, 4)
    assert grad_output.is_contiguous()
    assert grad_output.storage_offset() == 1
    input_size = [1, 1, 2, 2, 2]
    output_size = [4, 4, 4]
    ref_out = torch.ops.aten.upsample_trilinear3d_backward.default(
        utils.to_reference(grad_output),
        output_size,
        input_size,
        False,
        None,
        None,
        None,
    )
    res_out = flag_gems.upsample_trilinear3d_backward(
        grad_output, output_size, input_size, False, None, None, None
    )
    utils.gems_assert_close(res_out, ref_out, torch.float32)
    assert (res_out == 8.0).all().item()

    base = torch.randn(151, dtype=torch.float32, device=flag_gems.device)
    grad_output = base[1:].view(1, 1, 5, 5, 6)
    assert grad_output.is_contiguous()
    assert grad_output.storage_offset() == 1
    input_size = [1, 1, 3, 3, 4]
    output_size = [5, 5, 6]
    ref_out = torch.ops.aten.upsample_trilinear3d_backward.default(
        utils.to_reference(grad_output),
        output_size,
        input_size,
        False,
        None,
        None,
        None,
    )
    res_out = flag_gems.upsample_trilinear3d_backward(
        grad_output, output_size, input_size, False, None, None, None
    )
    utils.gems_assert_close(res_out, ref_out, torch.float32)
