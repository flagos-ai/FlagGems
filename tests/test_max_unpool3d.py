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
    assert indices.dtype == torch.int64
    assert not indices.requires_grad

    # Independent pooled input: the gradient under test is the one of
    # max_unpool3d, not the enclosing pooling backward.
    pooled = torch.randn_like(pooled_ref).requires_grad_(True)
    grad_out = torch.randn(shape, dtype=dtype, device=flag_gems.device)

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


# aten::max_unpool3d(Tensor self, Tensor indices, SymInt[3] output_size,
# int[3] stride, int[3] padding) is what torch.nn.functional.max_unpool3d and
# nn.MaxUnpool3d dispatch to. Call the registered entry point with exactly that
# positional layout (output_size is always filled in by the functional API).
MAX_UNPOOL3D_ATEN_CASES = [
    ((2, 3, 8, 8, 8), 2, 2, 0),
    ((1, 2, 8, 9, 8), (2, 3, 2), (2, 3, 2), 0),
    ((1, 2, 7, 7, 7), 3, 2, 1),
    ((2, 1, 9, 11, 13), (2, 3, 2), (2, 2, 3), 0),
]


@pytest.mark.max_unpool3d
@pytest.mark.parametrize("shape, kernel_size, stride, padding", MAX_UNPOOL3D_ATEN_CASES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool3d_aten_args(shape, kernel_size, stride, padding, dtype):
    input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    pool = torch.nn.MaxPool3d(
        kernel_size=kernel_size, stride=stride, padding=padding, return_indices=True
    )
    pooled, indices = pool(input)

    ref_pooled = utils.to_reference(pooled)
    ref_indices = utils.to_reference(indices)
    ref_out = torch.nn.functional.max_unpool3d(
        ref_pooled,
        ref_indices,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        output_size=shape[2:],
    )

    def _triple(v):
        return list(v) if isinstance(v, (list, tuple)) else [v] * 3

    res_out = flag_gems.max_unpool3d_aten(
        pooled, indices, list(shape[2:]), _triple(stride), _triple(padding)
    )

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype)
