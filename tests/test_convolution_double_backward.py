import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

CONV_CASES = [
    # non-transposed
    ((1, 2, 5, 5), (1, 2, 3, 3), 1, 1, 1, 1, False, (0, 0)),
    ((1, 2, 5, 5), (1, 2, 3, 3), 1, 2, 1, 1, False, (0, 0)),
    ((2, 3, 9, 9), (4, 3, 3, 3), 1, 2, 1, 1, False, (0, 0)),
    ((2, 3, 9, 9), (4, 3, 3, 3), 1, 1, 0, 1, False, (0, 0)),
    ((2, 4, 8, 8), (4, 2, 3, 3), 2, 2, 1, 1, False, (0, 0)),
    ((1, 3, 7, 7), (2, 3, 3, 3), 1, 1, 1, 2, False, (0, 0)),
    # transposed (weight shape is (in_channels, out_channels, kH, kW))
    ((1, 2, 5, 5), (2, 3, 3, 3), 1, 1, 1, 1, True, (0, 0)),
    ((2, 4, 5, 5), (4, 3, 3, 3), 1, 2, 1, 1, True, (0, 0)),
    ((2, 4, 5, 5), (4, 3, 3, 3), 1, 2, 1, 1, True, (1, 1)),
    ((2, 4, 8, 8), (4, 2, 3, 3), 2, 2, 1, 1, True, (0, 0)),
    ((1, 3, 7, 7), (3, 2, 3, 3), 1, 3, 1, 1, True, (2, 2)),
]

# 1D convolution cases: shapes are (N, C, L); weights are
# (out_channels, in_channels/groups, kL) for non-transposed and
# (in_channels, out_channels/groups, kL) for transposed. Stride / padding /
# dilation / output_padding are scalars (length-1 spatial).
CONV1D_CASES = [
    # non-transposed
    ((1, 2, 9), (4, 2, 3), 1, 2, 1, 1, False, 0),
    ((1, 2, 9), (4, 2, 3), 1, 1, 1, 1, False, 0),
    ((2, 3, 9), (4, 3, 3), 1, 2, 1, 1, False, 0),
    ((2, 4, 8), (4, 2, 3), 2, 2, 1, 1, False, 0),
    ((1, 3, 7), (2, 3, 3), 1, 1, 1, 2, False, 0),
    # transposed (weight shape is (in_channels, out_channels, kL))
    ((1, 2, 5), (2, 3, 3), 1, 1, 1, 1, True, 0),
    ((2, 4, 5), (4, 3, 3), 1, 2, 1, 1, True, 0),
    ((2, 4, 5), (4, 3, 3), 1, 2, 1, 1, True, 1),
    ((2, 4, 8), (4, 2, 3), 2, 2, 1, 1, True, 0),
    ((1, 3, 7), (3, 2, 3), 1, 3, 1, 1, True, 2),
]


# Fast-path cases: the 1D/2D fast path requires Cin/groups and Cout/groups to
# be multiples of 16 and the spatial dims to be large enough (L >= 128 for 1D,
# H/W >= 16 for 2D). These exercise _cdb_1d_fast / _cdb_2d_fast, the parity
# kernels, _run_tr*_s2 and _run_gw*, including output_padding on the stride-2
# transposed branch. Kept small (N=1, 16 channels, minimal spatial size) so
# the extra coverage stays quick.
CONV_FAST_CASES = [
    # 1D non-transposed
    ((1, 16, 128), (16, 16, 3), 1, 1, 1, 1, False, 0),
    ((1, 16, 256), (16, 16, 3), 1, 2, 1, 1, False, 0),
    # 1D transposed
    ((1, 16, 128), (16, 16, 3), 1, 1, 1, 1, True, 0),
    ((1, 16, 128), (16, 16, 3), 1, 2, 1, 1, True, 1),
    # 2D non-transposed
    ((1, 16, 16, 16), (16, 16, 3, 3), 1, 1, 1, 1, False, (0, 0)),
    ((1, 16, 32, 32), (16, 16, 3, 3), 1, 2, 1, 1, False, (0, 0)),
    # 2D transposed
    ((1, 16, 16, 16), (16, 16, 3, 3), 1, 1, 1, 1, True, (0, 0)),
    ((1, 16, 16, 16), (16, 16, 3, 3), 1, 2, 1, 1, True, (1, 1)),
]

# K=1 with padding > (K-1)*dilation is legal in PyTorch. The fast path's
# weight-gradient padding p_t = (K-1)*dilation - padding turns negative and
# would write out of bounds, so these must take the generic path and match
# aten without corrupting memory. Built from CPU inputs because the device
# conv kernel rejects this padding combination for 1D.
CONV_NEG_PAD_CASES = [
    ((1, 4, 32), (4, 4, 1), 1, 1, 1, 1, False, 0),
    ((1, 4, 32), (4, 4, 1), 1, 1, 1, 1, True, 0),
    ((1, 4, 16, 16), (4, 4, 1, 1), 1, 1, 1, 1, False, (0, 0)),
    ((1, 4, 16, 16), (4, 4, 1, 1), 1, 1, 1, 1, True, (0, 0)),
    # fast-sized channels must also fall back (guard in _can_fast_*)
    ((1, 16, 128), (16, 16, 1), 1, 1, 1, 1, False, 0),
    ((1, 16, 16, 16), (16, 16, 1, 1), 1, 1, 1, 1, False, (0, 0)),
    ((1, 16, 16, 16), (16, 16, 1, 1), 1, 1, 1, 1, True, (0, 0)),
]

# Restricted dtype list: the generator limits the tested precisions for numerical-stability reasons (see worktree).
FLOAT_DTYPES = [torch.float16, torch.float32]


# (has_ggI, has_ggW, has_ggb): controls which grad-output inputs are passed.
# Note ``has_ggb`` is only meaningful when the forward convolution has a bias.
GRAD_INPUT_PRESENCE = [
    (True, True, True),
    (True, False, False),
    (False, True, False),
    (False, False, True),
]


def _forward(x, w, bias, stride, padding, dilation, transposed, output_padding, groups):
    if x.ndim == 3:
        if not transposed:
            return torch.nn.functional.conv1d(
                x,
                w,
                bias=bias,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
        return torch.nn.functional.conv_transpose1d(
            x,
            w,
            bias=bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            output_padding=output_padding,
            groups=groups,
        )
    if not transposed:
        return torch.nn.functional.conv2d(
            x,
            w,
            bias=bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
    return torch.nn.functional.conv_transpose2d(
        x,
        w,
        bias=bias,
        stride=stride,
        padding=padding,
        dilation=dilation,
        output_padding=output_padding,
        groups=groups,
    )


@pytest.mark.convolution_double_backward
@pytest.mark.parametrize(
    "shape, weight_shape, groups, stride, padding, dilation, transposed, output_padding",
    CONV_CASES + CONV1D_CASES,
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("has_bias", [True, False])
@pytest.mark.parametrize(
    "has_ggI, has_ggW, has_ggb",
    GRAD_INPUT_PRESENCE,
)
def test_convolution_double_backward(
    shape,
    weight_shape,
    groups,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    dtype,
    has_bias,
    has_ggI,
    has_ggW,
    has_ggb,
):
    # Single-int params are broadcast to per-axis lists by the operator; build the
    # per-axis lists here for the forward / reference calls, sized to the spatial
    # arity (1D -> length-1, 2D -> length-2).
    spatial_ndim = len(shape) - 2
    if isinstance(stride, int):
        stride = (stride,) * spatial_ndim
    if isinstance(padding, int):
        padding = (padding,) * spatial_ndim
    if isinstance(dilation, int):
        dilation = (dilation,) * spatial_ndim
    if isinstance(output_padding, int):
        output_padding = (output_padding,) * spatial_ndim

    torch.backends.cudnn.allow_tf32 = False

    # ggb is only meaningful for a biased convolution.
    if not has_bias and has_ggb:
        pytest.skip("ggb requires a forward bias")

    if flag_gems.vendor_name == "enflame" and any(output_padding):
        # The GCU aten backend rejects a transposed convolution with a non-zero
        # output_padding ("output_padding must be zero now" in topsop
        # op_aten_conv_libra_common.h) and aborts the process instead of
        # raising, so the plain forward used here to build the inputs cannot
        # run.  The operator under test (_convolution_double_backward) is
        # still covered by the zero-output_padding cases.
        pytest.skip("conv_transpose with output_padding != 0 unsupported by GCU aten")

    torch.manual_seed(42)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    w = torch.randn(weight_shape, dtype=dtype, device=flag_gems.device)
    if has_bias:
        # Bias has one entry per total output channel: for a non-transposed
        # conv the weight is (out_c, in_c/groups, kH, kW); for a transposed conv
        # it is (in_c, out_c/groups, kH, kW), so out_c = w.shape[1] * groups.
        out_channels = weight_shape[0] if not transposed else weight_shape[1] * groups
        bias = torch.randn(out_channels, dtype=dtype, device=flag_gems.device)
    else:
        bias = None

    y = _forward(
        x, w, bias, stride, padding, dilation, transposed, output_padding, groups
    )
    gO = torch.randn_like(y)
    ggI = torch.randn_like(x) if has_ggI else None
    ggW = torch.randn_like(w) if has_ggW else None
    ggb = torch.randn_like(bias) if (has_bias and has_ggb) else None

    # fp64 CPU reference (upcasted), computed through aten. output_mask is
    # ignored by aten for its outputs, so pass all-True.
    output_mask = (True, True, True)
    ref_x = utils.to_reference(x, True)
    ref_w = utils.to_reference(w, True)
    ref_gO = utils.to_reference(gO, True)
    ref_ggI = utils.to_reference(ggI, True)
    ref_ggW = utils.to_reference(ggW, True)
    ref_ggb = utils.to_reference(ggb, True)

    ref = torch.ops.aten._convolution_double_backward(
        ref_ggI,
        ref_ggW,
        ref_ggb,
        ref_gO,
        ref_w,
        ref_x,
        list(stride),
        list(padding),
        list(dilation),
        transposed,
        list(output_padding),
        groups,
        output_mask,
    )

    # GEMS computation on GPU.
    res = flag_gems._convolution_double_backward(
        ggI,
        ggW,
        ggb,
        gO,
        w,
        x,
        list(stride),
        list(padding),
        list(dilation),
        transposed,
        list(output_padding),
        groups,
        output_mask,
    )

    # fp32 keeps the default 1e-4 atol; fp16 accumulates across several summed
    # convolution contributions in grad_ggO, so loosen the absolute tolerance.
    atol = 2e-2 if dtype == torch.float16 else 1e-4

    names = ["grad_ggO", "grad_self", "grad_weight"]
    assert isinstance(res, tuple) and len(res) == len(ref) == len(names)
    for r, ref_r, name in zip(res, ref, names):
        # A None grad-output input makes the corresponding dependency output
        # None on both sides (ggI=None -> grad_weight None; ggW=None -> grad_self
        # None); otherwise compare values.
        if ref_r is None:
            assert (
                r is None
            ), f"{name} should be None when its grad-output input is missing"
            continue
        assert r is not None, f"{name} should not be None"
        assert r.device == x.device
        assert r.dtype == dtype
        assert r.shape == ref_r.shape
        utils.gems_assert_close(r, ref_r, dtype, atol=atol)


FAST_DTYPES = [torch.float16, torch.float32, torch.bfloat16]


def _build_inputs(
    shape,
    weight_shape,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    dtype,
    has_bias,
    has_ggI,
    has_ggW,
    has_ggb,
    forward_on_cpu=False,
):
    spatial_ndim = len(shape) - 2
    if isinstance(stride, int):
        stride = (stride,) * spatial_ndim
    if isinstance(padding, int):
        padding = (padding,) * spatial_ndim
    if isinstance(dilation, int):
        dilation = (dilation,) * spatial_ndim
    if isinstance(output_padding, int):
        output_padding = (output_padding,) * spatial_ndim

    torch.manual_seed(42)
    dev = torch.device("cpu") if forward_on_cpu else torch.device(flag_gems.device)
    x = torch.randn(shape, dtype=dtype, device=dev)
    w = torch.randn(weight_shape, dtype=dtype, device=dev)
    if has_bias:
        out_channels = weight_shape[0] if not transposed else weight_shape[1] * groups
        bias = torch.randn(out_channels, dtype=dtype, device=dev)
    else:
        bias = None

    y = _forward(
        x, w, bias, stride, padding, dilation, transposed, output_padding, groups
    )
    gO = torch.randn_like(y)
    ggI = torch.randn_like(x) if has_ggI else None
    ggW = torch.randn_like(w) if has_ggW else None
    ggb = torch.randn_like(bias) if (has_bias and has_ggb) else None

    if forward_on_cpu:
        to_dev = lambda t: t.to(flag_gems.device) if t is not None else None
        x, w, bias, gO, ggI, ggW, ggb = (
            to_dev(t) for t in (x, w, bias, gO, ggI, ggW, ggb)
        )
    return x, w, bias, gO, ggI, ggW, ggb, stride, padding, dilation, output_padding


def _check_case(
    x,
    w,
    gO,
    ggI,
    ggW,
    ggb,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    dtype,
    reference_on_cpu=False,
):
    output_mask = (True, True, True)
    ref_x = utils.to_reference(x, True)
    ref_w = utils.to_reference(w, True)
    ref_gO = utils.to_reference(gO, True)
    ref_ggI = utils.to_reference(ggI, True)
    ref_ggW = utils.to_reference(ggW, True)
    ref_ggb = utils.to_reference(ggb, True)
    if reference_on_cpu:
        # The device conv kernel rejects K=1 with padding on 1D, so the
        # aten reference has to run on CPU for these cases.
        to_cpu = lambda t: t.cpu() if t is not None else None
        ref_x, ref_w, ref_gO, ref_ggI, ref_ggW, ref_ggb = (
            to_cpu(t) for t in (ref_x, ref_w, ref_gO, ref_ggI, ref_ggW, ref_ggb)
        )
    ref = torch.ops.aten._convolution_double_backward(
        ref_ggI,
        ref_ggW,
        ref_ggb,
        ref_gO,
        ref_w,
        ref_x,
        list(stride),
        list(padding),
        list(dilation),
        transposed,
        list(output_padding),
        groups,
        output_mask,
    )
    res = flag_gems._convolution_double_backward(
        ggI,
        ggW,
        ggb,
        gO,
        w,
        x,
        list(stride),
        list(padding),
        list(dilation),
        transposed,
        list(output_padding),
        groups,
        output_mask,
    )
    if dtype == torch.float16:
        atol = 2e-2
    elif dtype == torch.bfloat16:
        atol = 8e-2
    else:
        atol = 1e-4
    names = ["grad_ggO", "grad_self", "grad_weight"]
    assert isinstance(res, tuple) and len(res) == len(ref) == len(names)
    for r, ref_r, name in zip(res, ref, names):
        if ref_r is None:
            assert r is None, f"{name} should be None"
            continue
        assert r is not None, f"{name} should not be None"
        assert r.device == x.device
        assert r.dtype == dtype
        assert r.shape == ref_r.shape, f"{name}: {r.shape} vs {ref_r.shape}"
        utils.gems_assert_close(r, ref_r, dtype, atol=atol)


@pytest.mark.convolution_double_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="fast-path coverage for the kunlunxin _convolution_double_backward override",
)
@pytest.mark.parametrize(
    "shape, weight_shape, groups, stride, padding, dilation, transposed, output_padding",
    CONV_FAST_CASES,
)
@pytest.mark.parametrize("dtype", FAST_DTYPES)
@pytest.mark.parametrize("has_bias", [True, False])
def test_convolution_double_backward_fast_path(
    shape,
    weight_shape,
    groups,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    dtype,
    has_bias,
):
    """Cover the fast path (large enough channels and spatial dims)."""
    torch.backends.cudnn.allow_tf32 = False
    x, w, bias, gO, ggI, ggW, ggb, stride, padding, dilation, output_padding = (
        _build_inputs(
            shape,
            weight_shape,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            dtype,
            has_bias,
            True,
            True,
            has_bias,
        )
    )
    _check_case(
        x,
        w,
        gO,
        ggI,
        ggW,
        ggb,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        dtype,
    )


@pytest.mark.convolution_double_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="fast-path coverage for the kunlunxin _convolution_double_backward override",
)
@pytest.mark.parametrize(
    "shape, weight_shape, groups, stride, padding, dilation, transposed, output_padding",
    CONV_FAST_CASES,
)
@pytest.mark.parametrize(
    "has_ggI, has_ggW, has_ggb",
    GRAD_INPUT_PRESENCE[:3],
)
def test_convolution_double_backward_fast_path_presence(
    shape,
    weight_shape,
    groups,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    has_ggI,
    has_ggW,
    has_ggb,
):
    """Grad-output input presence variants on the fast path (fp32)."""
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float32
    x, w, bias, gO, ggI, ggW, ggb, stride, padding, dilation, output_padding = (
        _build_inputs(
            shape,
            weight_shape,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            dtype,
            True,
            has_ggI,
            has_ggW,
            has_ggb,
        )
    )
    _check_case(
        x,
        w,
        gO,
        ggI,
        ggW,
        ggb,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        dtype,
    )


@pytest.mark.convolution_double_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="negative-padding guard of the kunlunxin _convolution_double_backward override",
)
@pytest.mark.parametrize(
    "shape, weight_shape, groups, stride, padding, dilation, transposed, output_padding",
    CONV_NEG_PAD_CASES,
)
@pytest.mark.parametrize("has_bias", [True, False])
def test_convolution_double_backward_negative_padding(
    shape,
    weight_shape,
    groups,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    has_bias,
):
    """K=1 with padding > 0: fast-path padding would be negative, must fall
    back to the generic path (no out-of-bounds write) and match aten."""
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float32
    # Forward on CPU: the device conv kernel rejects 1D K=1 with padding.
    x, w, bias, gO, ggI, ggW, ggb, stride, padding, dilation, output_padding = (
        _build_inputs(
            shape,
            weight_shape,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            dtype,
            has_bias,
            True,
            True,
            has_bias,
            forward_on_cpu=True,
        )
    )
    # The fast-path predicate must reject these shapes.
    if len(shape) == 3:
        assert not flag_gems.runtime.backend._kunlunxin.ops.convolution_double_backward._can_fast_1d(
            x, w, gO, stride[0], padding[0], dilation[0], transposed, groups
        )
    else:
        assert not flag_gems.runtime.backend._kunlunxin.ops.convolution_double_backward._can_fast_2d(
            x,
            w,
            gO,
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            transposed,
            groups,
        )
    _check_case(
        x,
        w,
        gO,
        ggI,
        ggW,
        ggb,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        dtype,
        reference_on_cpu=True,
    )
