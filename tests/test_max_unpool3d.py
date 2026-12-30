import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Test shapes for max_unpool3d (similar to pool3d output shapes)
MAX_UNPOOL3D_SHAPES = [
    (1, 1, 4, 4, 4),
    (2, 3, 8, 8, 8),
    (1, 1, 8, 8, 8),
    (1, 2, 16, 16, 16),
    (4, 4, 8, 8, 8),
    # Many short planes (765 planes, rows=16 > 14) to exercise Ascend's packed kernel.
    (17, 45, 4, 4, 4),
]


@pytest.mark.max_unpool3d
@pytest.mark.parametrize("shape", MAX_UNPOOL3D_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool3d(shape, dtype):
    # Generate input for max_pool3d first, then unpool
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin":
        # XPU (torch_xmlir) native MaxPool3d(return_indices=True) returns an
        # all-zero index stub; pool on the CPU to obtain correct indices and
        # let test and reference share the same pooled result (KernelGen test
        # vendor-gated pattern).
        pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)
        output, indices = pool(input.cpu())
        ref_out = torch.nn.functional.max_unpool3d(
            output, indices, kernel_size=2, stride=2, output_size=shape
        )
        if not utils.TO_CPU:
            ref_out = ref_out.to(flag_gems.device)
        output = output.to(flag_gems.device)
        indices = indices.to(flag_gems.device)
    elif flag_gems.vendor_name == "ascend":
        pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)
        output, indices = pool(input)
        # Keep the exact pooling decisions on ties. CPU unpool requires Long
        # indices, and aclnnMaxUnpool3d does not accept BF16 on 910B.
        if utils.TO_CPU or dtype == torch.bfloat16:
            ref_output, ref_indices = output.cpu().double(), indices.cpu().long()
        else:
            ref_output, ref_indices = output, indices
        ref_out = torch.nn.functional.max_unpool3d(
            ref_output, ref_indices, kernel_size=2, stride=2, output_size=shape
        )
    else:
        pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)
        output, indices = pool(input)

        ref_input = utils.to_reference(input)
        ref_pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)
        ref_output, ref_indices = ref_pool(ref_input)
        ref_out = torch.nn.functional.max_unpool3d(
            ref_output, ref_indices, kernel_size=2, stride=2, output_size=shape
        )

    # Use flag_gems.max_unpool3d directly with output_size
    res_out = flag_gems.max_unpool3d(
        output,
        indices,
        kernel_size=2,
        stride=2,
        output_size=shape[2:],  # Only D, H, W
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


# Backward cases: (input_shape, kernel_size, stride, padding).
# The input shape is the *unpooled* (pre-pool) shape, so the saved indices are
# produced by a real max_pool3d over that volume and the unpooled target
# output_size is exactly input_shape[2:]. Covers NCDHW, non-cubic volumes,
# per-dimension D/H/W strides, overlapping windows (duplicate indices) and
# padded pooling.
MAX_UNPOOL3D_BACKWARD_CASES = [
    ((1, 1, 4, 4, 4), 2, 2, 0),
    ((2, 3, 8, 8, 8), 2, 2, 0),
    ((1, 1, 16, 16, 16), 2, 2, 0),
    ((4, 4, 8, 8, 8), 2, 2, 0),
    ((2, 3, 13, 11, 9), (3, 2, 3), (3, 2, 3), 0),
    ((1, 2, 7, 7, 7), 3, 2, 0),
    ((2, 2, 7, 7, 7), 3, 2, 1),
    ((2, 1, 9, 11, 13), (2, 3, 2), (2, 2, 3), 0),
]


@pytest.mark.max_unpool3d_backward
@pytest.mark.parametrize(
    "shape, kernel_size, stride, padding", MAX_UNPOOL3D_BACKWARD_CASES
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool3d_backward(shape, kernel_size, stride, padding, dtype):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if flag_gems.vendor_name == "kunlunxin":
        # XPU (torch_xmlir) native MaxPool3d(return_indices=True) returns an
        # all-zero index stub; pool on the CPU to obtain correct indices
        # (KernelGen test vendor-gated pattern).
        pool = torch.nn.MaxPool3d(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            return_indices=True,
        )
        pooled_ref, indices = pool(input.cpu())
        pooled_ref = pooled_ref.to(flag_gems.device)
        indices = indices.to(flag_gems.device)
    else:
        pool = torch.nn.MaxPool3d(
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            return_indices=True,
        )
        pooled_ref, indices = pool(input)
    if flag_gems.vendor_name == "ascend":
        assert indices.dtype in (torch.int32, torch.int64)
    else:
        assert indices.dtype == torch.int64
    assert not indices.requires_grad

    # Independent pooled input: the gradient under test is the one of
    # max_unpool3d, not the enclosing pooling backward.
    pooled = torch.randn_like(pooled_ref).requires_grad_(True)
    grad_out = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if flag_gems.vendor_name == "ascend":
        ref_pooled = pooled.detach().cpu().double().requires_grad_(True)
        ref_indices = indices.cpu().long()
        ref_grad_out = grad_out.cpu().double()
    else:
        ref_pooled = utils.to_reference(pooled.detach(), True).requires_grad_(True)
        ref_indices = utils.to_reference(indices)
        ref_grad_out = utils.to_reference(grad_out, True)

    ref_out = torch.nn.functional.max_unpool3d(
        ref_pooled,
        ref_indices,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        output_size=shape[2:],
    )
    (ref_grad,) = torch.autograd.grad(ref_out, ref_pooled, ref_grad_out)

    res_out = flag_gems.max_unpool3d(
        pooled,
        indices,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        output_size=shape[2:],
    )
    # Overlapping pooling windows can produce duplicate indices, for which the
    # unpool forward itself is documented as nondeterministic (last write wins)
    # in both ATen and Triton; only the scatter target shape is asserted here.
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    assert res_out.grad_fn is not None
    (res_grad,) = torch.autograd.grad(res_out, pooled, grad_out, retain_graph=True)
    utils.gems_assert_close(res_grad, ref_grad, dtype)

    # The standalone backward helper must reproduce the autograd result: it is
    # the same public ABI the KernelGen seed and catalog use.
    direct_grad = flag_gems.max_unpool3d_backward(grad_out, indices)
    utils.gems_assert_close(direct_grad, ref_grad, dtype)


@pytest.mark.max_unpool3d
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend index dtypes")
@pytest.mark.parametrize("dtype", [torch.int16, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_max_unpool3d_ascend(dtype, index_dtype):
    values = torch.tensor([-32768, -1, 0, 32767], dtype=dtype).reshape(1, 1, 1, 2, 2)
    indices = torch.tensor([0, 3, 12, 15]).reshape_as(values)
    kernel = (1, 2, 2)
    expected = torch.nn.functional.max_unpool3d(values.double(), indices, kernel).to(
        dtype
    )
    x = values.to(flag_gems.device)
    idx = indices.to(device=flag_gems.device, dtype=index_dtype)
    utils.gems_assert_equal(flag_gems.max_unpool3d(x, idx, kernel), expected)


def _as_non_contiguous(tensor):
    buf = torch.empty(
        (*tensor.shape[:-1], tensor.shape[-1] * 2),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    buf[..., ::2].copy_(tensor)
    out = buf[..., ::2]
    assert not out.is_contiguous()
    return out


@pytest.mark.max_unpool3d
@pytest.mark.max_unpool3d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool3d_empty(dtype):
    shape = (0, 2, 2, 2, 2)
    output_size = (4, 4, 4)
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    indices = torch.empty(shape, dtype=torch.int64, device=flag_gems.device)
    if flag_gems.vendor_name == "ascend" and (utils.TO_CPU or dtype == torch.bfloat16):
        ref_x, ref_indices = x.cpu().double(), indices.cpu().long()
    else:
        ref_x = utils.to_reference(x)
        ref_indices = utils.to_reference(indices)
    ref_out = torch.nn.functional.max_unpool3d(
        ref_x, ref_indices, kernel_size=2, stride=2, output_size=output_size
    )

    res_out = flag_gems.max_unpool3d(
        x, indices, kernel_size=2, stride=2, output_size=output_size
    )
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out.to(dtype))

    grad_out = torch.empty(ref_out.shape, dtype=dtype, device=flag_gems.device)
    res_grad = flag_gems.max_unpool3d_backward(grad_out, indices)
    assert res_grad.shape == shape
    assert res_grad.dtype == dtype
    utils.gems_assert_equal(res_grad, utils.to_reference(x))


@pytest.mark.max_unpool3d
@pytest.mark.max_unpool3d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool3d_non_contiguous(dtype):
    shape = (2, 3, 8, 8, 8)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)
    if flag_gems.vendor_name == "kunlunxin":
        pooled_ref, indices_ref = pool(x.cpu())
        pooled_ref = pooled_ref.to(flag_gems.device)
        indices_ref = indices_ref.to(flag_gems.device)
    else:
        pooled_ref, indices_ref = pool(x)

    pooled_base = _as_non_contiguous(pooled_ref)
    indices = _as_non_contiguous(indices_ref)
    grad_out = _as_non_contiguous(
        torch.randn(shape, dtype=dtype, device=flag_gems.device)
    )

    if flag_gems.vendor_name == "ascend":
        ref_pooled = pooled_base.detach().cpu().double().requires_grad_(True)
        ref_indices = indices.cpu().long()
        ref_grad_out = grad_out.cpu().double()
    else:
        ref_pooled = utils.to_reference(
            pooled_base.detach().contiguous(), True
        ).requires_grad_(True)
        ref_indices = utils.to_reference(indices.contiguous())
        ref_grad_out = utils.to_reference(grad_out.contiguous(), True)

    ref_out = torch.nn.functional.max_unpool3d(
        ref_pooled, ref_indices, kernel_size=2, stride=2, output_size=shape[2:]
    )
    (ref_grad,) = torch.autograd.grad(ref_out, ref_pooled, ref_grad_out)

    res_fwd = flag_gems.max_unpool3d(
        pooled_base, indices, kernel_size=2, stride=2, output_size=shape[2:]
    )
    utils.gems_assert_close(res_fwd, ref_out, dtype)

    pooled = pooled_base.detach().requires_grad_(True)
    assert not pooled.is_contiguous()
    res_out = flag_gems.max_unpool3d(
        pooled, indices, kernel_size=2, stride=2, output_size=shape[2:]
    )
    utils.gems_assert_close(res_out, ref_out, dtype)
    (res_grad,) = torch.autograd.grad(res_out, pooled, grad_out)
    utils.gems_assert_close(res_grad, ref_grad, dtype)

    direct_grad = flag_gems.max_unpool3d_backward(grad_out, indices)
    utils.gems_assert_close(direct_grad, ref_grad, dtype)


@pytest.mark.max_unpool3d
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend ATen max_unpool3d dispatch"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool3d_aten_dispatch(dtype):
    shape = (2, 3, 8, 8, 8)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    pool = torch.nn.MaxPool3d(kernel_size=2, stride=2, return_indices=True)
    output, indices = pool(x)
    if utils.TO_CPU or dtype == torch.bfloat16:
        ref_output, ref_indices = output.cpu().double(), indices.cpu().long()
    else:
        ref_output, ref_indices = output, indices
    ref_out = torch.nn.functional.max_unpool3d(
        ref_output, ref_indices, kernel_size=2, stride=2, output_size=shape
    )

    # Use a private Library + only_enable (same _FULL_CONFIG registrar) to
    # exercise the Ascend aten::max_unpool3d adapter cleanly without global leak.
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["max_unpool3d"])
        res_out = torch.nn.functional.max_unpool3d(
            output, indices, kernel_size=2, stride=2, output_size=shape
        )
    finally:
        lib._destroy()

    utils.gems_assert_close(res_out, ref_out, dtype)
