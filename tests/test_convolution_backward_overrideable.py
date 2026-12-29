import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Restricted dtype list: the generator limits the tested precisions for numerical-stability reasons (see worktree).
FLOAT_DTYPES = [torch.float16, torch.float32]


PADDINGS = [0, 1]


# shape = (input_shape, weight_shape, groups)
SHAPE_CONV = [
    ((1, 2, 5, 5), (1, 2, 3, 3), 1),
    ((2, 3, 9, 9), (4, 3, 3, 3), 1),
    ((32, 8, 8, 8), (32, 8, 2, 2), 1),
    ((2, 4, 7, 7), (6, 2, 3, 3), 2),
]


STRIDES = [1, 2]


# output_mask selects which of (grad_input, grad_weight, grad_bias) are computed.
# Include partial masks so the False branches (a skipped gradient returns None) are
# exercised, not just the all-True case.
OUTPUT_MASKS = [
    [True, True, True],
    [True, False, False],
    [False, True, False],
    [False, False, True],
    [True, True, False],
]


def _make_inputs(shape, kernel, groups, stride, padding, dtype):
    torch.backends.cudnn.allow_tf32 = False
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    weight = torch.randn(kernel, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    # Forward to determine grad_output shape.
    ref_out = torch.nn.functional.conv2d(
        ref_inp, ref_weight, bias=None, stride=stride, padding=padding, groups=groups
    )
    grad_out = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    ref_grad_out = utils.to_reference(grad_out, True)
    return inp, weight, grad_out, ref_inp, ref_weight, ref_grad_out


@pytest.mark.convolution_backward_overrideable
@pytest.mark.parametrize("shape, kernel, groups", SHAPE_CONV)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("output_mask", OUTPUT_MASKS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_convolution_backward_overrideable(
    shape, kernel, groups, stride, padding, output_mask, dtype
):
    inp, weight, grad_out, ref_inp, ref_weight, ref_grad_out = _make_inputs(
        shape, kernel, groups, stride, padding, dtype
    )

    stride_t = [stride, stride]
    padding_t = [padding, padding]
    dilation_t = [1, 1]
    output_padding = [0, 0]

    # Reference via the well-defined aten::convolution_backward.
    ref_gi, ref_gw, ref_gb = torch.ops.aten.convolution_backward(
        ref_grad_out,
        ref_inp,
        ref_weight,
        [weight.shape[0]],
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
    )

    res_gi, res_gw, res_gb = flag_gems.convolution_backward_overrideable(
        grad_out,
        inp,
        weight,
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
    )

    # A False entry in output_mask means that gradient is skipped and returned as None.
    if output_mask[0]:
        utils.gems_assert_close(res_gi, ref_gi, dtype, reduce_dim=weight.shape[2])
    else:
        assert res_gi is None
    if output_mask[1]:
        utils.gems_assert_close(res_gw, ref_gw, dtype, reduce_dim=weight.shape[0])
    else:
        assert res_gw is None
    if output_mask[2]:
        utils.gems_assert_close(res_gb, ref_gb, dtype, reduce_dim=grad_out.shape[0])
    else:
        assert res_gb is None


@pytest.mark.convolution_backward_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend convolution_backward_overrideable non-contiguous & zero-size regressions",
)
@pytest.mark.parametrize("layout", ["channels_last", "sliced"])
@pytest.mark.parametrize("groups", [1, 2])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_convolution_backward_overrideable_noncontiguous_input(layout, groups, dtype):
    if layout == "channels_last":
        inp = torch.randn((2, 8, 8, 4), dtype=dtype, device=flag_gems.device).permute(
            0, 3, 1, 2
        )
    else:
        inp = torch.randn((2, 4, 16, 16), dtype=dtype, device=flag_gems.device)[
            :, :, ::2, ::2
        ]
    assert not inp.is_contiguous()
    if layout == "channels_last":
        assert inp.is_contiguous(memory_format=torch.channels_last)
    weight = torch.randn((6, 4 // groups, 3, 3), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_weight = utils.to_reference(weight, True)
    ref_out = torch.nn.functional.conv2d(ref_inp, ref_weight, groups=groups)
    grad_out = torch.randn(ref_out.shape, dtype=dtype, device=flag_gems.device)
    ref_grad_out = utils.to_reference(grad_out, True)

    ref_gi, ref_gw, ref_gb = torch.ops.aten.convolution_backward(
        ref_grad_out,
        ref_inp,
        ref_weight,
        [weight.shape[0]],
        [1, 1],
        [0, 0],
        [1, 1],
        False,
        [0, 0],
        groups,
        [True, True, True],
    )
    res_gi, res_gw, res_gb = flag_gems.convolution_backward_overrideable(
        grad_out,
        inp,
        weight,
        [1, 1],
        [0, 0],
        [1, 1],
        False,
        [0, 0],
        groups,
        [True, True, True],
    )
    utils.gems_assert_close(res_gi, ref_gi, dtype, reduce_dim=weight.shape[2])
    utils.gems_assert_close(res_gw, ref_gw, dtype, reduce_dim=weight.shape[0])
    utils.gems_assert_close(res_gb, ref_gb, dtype, reduce_dim=grad_out.shape[0])


@pytest.mark.convolution_backward_overrideable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend convolution_backward_overrideable empty-size guard",
)
@pytest.mark.parametrize(
    "inp_shape, weight_shape, go_shape",
    [
        ((2, 0, 8, 8), (6, 0, 3, 3), (2, 6, 6, 6)),
        ((0, 4, 8, 8), (6, 4, 3, 3), (0, 6, 6, 6)),
        ((2, 4, 8, 8), (6, 4, 3, 3), (2, 6, 0, 6)),
    ],
)
def test_convolution_backward_overrideable_empty_sizes(
    inp_shape, weight_shape, go_shape
):
    dtype = torch.float32
    inp = (
        torch.empty(inp_shape, dtype=dtype, device=flag_gems.device)
        if 0 in inp_shape
        else torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)
    )
    weight = (
        torch.empty(weight_shape, dtype=dtype, device=flag_gems.device)
        if 0 in weight_shape
        else torch.randn(weight_shape, dtype=dtype, device=flag_gems.device)
    )
    grad_out = (
        torch.empty(go_shape, dtype=dtype, device=flag_gems.device)
        if 0 in go_shape
        else torch.randn(go_shape, dtype=dtype, device=flag_gems.device)
    )
    res_gi, res_gw, res_gb = flag_gems.convolution_backward_overrideable(
        grad_out,
        inp,
        weight,
        [1, 1],
        [0, 0],
        [1, 1],
        False,
        [0, 0],
        1,
        [True, True, True],
    )
    assert tuple(res_gi.shape) == inp_shape
    assert tuple(res_gw.shape) == weight_shape
    assert tuple(res_gb.shape) == (weight_shape[0],)
    if res_gi.numel() > 0:
        assert torch.equal(res_gi, torch.zeros_like(res_gi))
    if res_gw.numel() > 0:
        assert torch.equal(res_gw, torch.zeros_like(res_gw))
    if res_gb.numel() > 0:
        if grad_out.numel() == 0:
            assert torch.equal(res_gb, torch.zeros_like(res_gb))
        else:
            ref_gb = utils.to_reference(grad_out, True).sum(dim=(0, 2, 3))
            utils.gems_assert_close(res_gb, ref_gb, dtype)


@pytest.mark.convolution_backward_overrideable_out
@pytest.mark.parametrize("shape, kernel, groups", SHAPE_CONV)
@pytest.mark.parametrize("stride", STRIDES)
@pytest.mark.parametrize("padding", PADDINGS)
@pytest.mark.parametrize("output_mask", OUTPUT_MASKS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_convolution_backward_overrideable_out(
    shape, kernel, groups, stride, padding, output_mask, dtype
):
    inp, weight, grad_out, ref_inp, ref_weight, ref_grad_out = _make_inputs(
        shape, kernel, groups, stride, padding, dtype
    )

    stride_t = [stride, stride]
    padding_t = [padding, padding]
    dilation_t = [1, 1]
    output_padding = [0, 0]

    ref_gi, ref_gw, ref_gb = torch.ops.aten.convolution_backward(
        ref_grad_out,
        ref_inp,
        ref_weight,
        [weight.shape[0]],
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
    )

    out0 = torch.empty_like(inp)
    out1 = torch.empty_like(weight)
    out2 = torch.empty(weight.shape[0], dtype=dtype, device=flag_gems.device)

    res_gi, res_gw, res_gb = flag_gems.convolution_backward_overrideable_out(
        grad_out,
        inp,
        weight,
        stride_t,
        padding_t,
        dilation_t,
        False,
        output_padding,
        groups,
        output_mask,
        out0=out0,
        out1=out1,
        out2=out2,
    )

    # The .out variant always returns the provided out tensors; only the gradients
    # selected by output_mask are written, so compare just those.
    if output_mask[0]:
        utils.gems_assert_close(res_gi, ref_gi, dtype, reduce_dim=weight.shape[2])
    if output_mask[1]:
        utils.gems_assert_close(res_gw, ref_gw, dtype, reduce_dim=weight.shape[0])
    if output_mask[2]:
        utils.gems_assert_close(res_gb, ref_gb, dtype, reduce_dim=grad_out.shape[0])
