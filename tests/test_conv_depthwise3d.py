import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

SHAPE_DEPTHWISE = [
    ((2, 4, 8, 8, 8), (4, 1, 2, 2, 2), (2, 2, 2)),
    ((3, 16, 6, 6, 6), (16, 1, 2, 2, 2), (2, 2, 2)),
    ((2, 8, 5, 7, 9), (8, 1, 3, 3, 3), (3, 3, 3)),
]

# torch_gcu has no aten::conv_depthwise3d kernel and the op has no CPU
# implementation, so on enflame the golden is the equivalent CPU grouped conv3d
# (groups == in_channels) accumulated in float64. Other vendors keep the aten op.
ATEN_REFERENCE_UNSUPPORTED = flag_gems.vendor_name == "enflame"


def _reference_out(inp, weight, kernel, bias, stride, padding, dilation):
    """Golden value for ``aten::conv_depthwise3d`` on the current backend."""
    if not ATEN_REFERENCE_UNSUPPORTED:
        return torch.ops.aten.conv_depthwise3d(
            inp, weight, kernel, bias, stride, padding, dilation
        ).cpu()
    ref_out = torch.nn.functional.conv3d(
        inp.detach().cpu().double(),
        weight.detach().cpu().double(),
        None if bias is None else bias.detach().cpu().double(),
        stride=list(stride),
        padding=list(padding),
        dilation=list(dilation),
        groups=inp.shape[1],
    )
    return ref_out.to(inp.dtype)


@pytest.mark.conv_depthwise3d
@pytest.mark.parametrize("shape_input, shape_weight, kernel", SHAPE_DEPTHWISE)
@pytest.mark.parametrize("stride", [[1, 1, 1], [2, 2, 2]])
@pytest.mark.parametrize("padding", [[0, 0, 0], [1, 1, 1]])
@pytest.mark.parametrize("dilation", [[1, 1, 1]])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("bias", [True, False])
def test_conv_depthwise3d(
    shape_input, shape_weight, kernel, stride, padding, dilation, dtype, bias
):
    inp = torch.randn(shape_input, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(shape_weight, dtype=dtype, device=flag_gems.device)

    if bias:
        bias_tensor = torch.randn(shape_weight[0], dtype=dtype, device=flag_gems.device)
    else:
        bias_tensor = None

    torch.backends.cudnn.allow_tf32 = False
    ref_out = _reference_out(
        inp, weight, kernel, bias_tensor, stride, padding, dilation
    )

    res_out = flag_gems.conv_depthwise3d(
        inp, weight, kernel, bias_tensor, stride, padding, dilation
    )
    utils.gems_assert_close(res_out, ref_out, dtype)
