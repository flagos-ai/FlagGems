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


def _pool2d(pool, inp):
    """Run a MaxPool2d(return_indices=True) forward for a test fixture.

    Ascend's native max_pool2d_with_indices returns the indices as a packed
    int8 tensor whose shape/encoding belongs to its own kernel (e.g.
    (1, 1, 4, 64) for a 2x2 output over a 4x4 input), so neither the canonical
    int64 reference nor the FlagGems unpool kernel can consume it.  Compute
    the canonical pooled/indices pair on CPU and move both to the input device
    and dtype, the same fixture workaround tests/test_max_pool2d.py uses.
    """
    if flag_gems.vendor_name == "ascend":
        pooled, indices = pool(inp.detach().cpu().float().contiguous())
        return pooled.to(inp.device).to(inp.dtype), indices.to(inp.device)
    return pool(inp)


# Shapes for max_unpool2d: (N, C, H, W) input sizes covering even/odd dims
MAX_UNPOOL2D_SHAPES = [
    (1, 1, 4, 4),
    (1, 1, 8, 8),
    (2, 3, 8, 8),
    (1, 16, 16, 16),
    (4, 8, 16, 16),
    # Odd-dimension shapes: tests coefficient for ceil_mode=False MaxPool
    # where indices may map outside the region divisible by kernel_size
    (1, 1, 5, 5),
    (2, 3, 7, 9),
    # Single-element spatial dims
    (1, 1, 2, 2),
    # Non-square shapes
    (1, 1, 6, 10),
    (2, 4, 10, 6),
]

# Pooling configurations to test: (kernel_size, stride, padding)
POOL_CONFIGS = [
    (2, 2, 0),
    (3, 2, 0),
    (3, 3, 0),
]


@pytest.mark.max_unpool2d
@pytest.mark.parametrize("shape", MAX_UNPOOL2D_SHAPES)
@pytest.mark.parametrize("pool_cfg", POOL_CONFIGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d(shape, pool_cfg, dtype):
    kernel_size, stride, padding = pool_cfg
    H, W = shape[2], shape[3]
    out_h = (H + 2 * padding - kernel_size) // stride + 1
    out_w = (W + 2 * padding - kernel_size) // stride + 1
    if out_h <= 0 or out_w <= 0:
        pytest.skip(
            f"Output size ({out_h},{out_w}) too small for shape {shape} + cfg {pool_cfg}"
        )
    # Create input tensor
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    # Apply max_pool2d to get pooled output and indices
    pool = torch.nn.MaxPool2d(
        kernel_size, stride=stride, padding=padding, return_indices=True
    )
    ref_pooled, ref_indices = _pool2d(pool, ref_inp.float().contiguous())
    if flag_gems.vendor_name == "cambricon" and utils.TO_CPU:
        pooled = ref_pooled.to(dtype=dtype, device=flag_gems.device)
        indices = ref_indices.to(device=flag_gems.device)
    else:
        pooled, indices = _pool2d(pool, inp.contiguous())

    # Get output_size for unpooling
    output_size = [inp.shape[2], inp.shape[3]]

    # Reference unpool via aten - indices must be int64
    ref_out = torch.ops.aten.max_unpool2d(
        ref_pooled, ref_indices.to(torch.int64), output_size
    )

    res_out = flag_gems.max_unpool2d(pooled, indices.to(torch.int64), output_size)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.max_unpool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_non_contiguous(dtype):
    """Test that non-contiguous inputs are handled correctly."""
    inp = torch.randn(2, 3, 8, 8, dtype=dtype, device=flag_gems.device)
    # Transpose to create non-contiguous tensor layout
    inp_noncontig = inp.permute(0, 1, 3, 2).contiguous().permute(0, 1, 3, 2)
    assert not inp_noncontig.is_contiguous()

    pool = torch.nn.MaxPool2d(2, stride=2, return_indices=True)
    output_size = [8, 8]
    ref_inp_noncontig = utils.to_reference(inp_noncontig)
    ref_pooled, ref_indices = _pool2d(pool, ref_inp_noncontig)
    if flag_gems.vendor_name == "cambricon" and utils.TO_CPU:
        pooled_noncontig = ref_pooled.to(dtype=dtype, device=flag_gems.device)
        indices_noncontig = ref_indices.to(device=flag_gems.device)
    else:
        pooled_noncontig, indices_noncontig = _pool2d(pool, inp_noncontig)
        ref_pooled = utils.to_reference(pooled_noncontig)
        ref_indices = utils.to_reference(indices_noncontig)
    if flag_gems.vendor_name == "ascend":
        # Ascend aclnnMaxUnpool2d rejects bfloat16; run the native reference on
        # CPU (same values, canonical indices).
        ref_out = torch.ops.aten.max_unpool2d(
            ref_pooled.cpu(), ref_indices.cpu().to(torch.int64), output_size
        )
    else:
        ref_out = torch.ops.aten.max_unpool2d(
            ref_pooled, ref_indices.to(torch.int64), output_size
        )

    res_out = flag_gems.max_unpool2d(
        pooled_noncontig, indices_noncontig.to(torch.int64), output_size
    )

    utils.gems_assert_close(res_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# Backward: grad wrt the differentiable pooled input.
#
# The aten autograd derivative of max_unpool2d is a pure gather over the
# flattened unpooled plane (ATen ``max_pool_double_backward``), so every
# valid index combination must match exactly; duplicate (conflicting) indices
# only make the *forward* scatter non-deterministic, never the gradient.
# ---------------------------------------------------------------------------


def _pool_indices(shape, pool_cfg, dtype):
    kernel_size, stride, padding = pool_cfg
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    pool = torch.nn.MaxPool2d(
        kernel_size, stride=stride, padding=padding, return_indices=True
    )
    pooled, indices = _pool2d(pool, inp.contiguous())
    output_size = [inp.shape[-2], inp.shape[-1]]
    return inp, pooled, indices, output_size


@pytest.mark.max_unpool2d_backward
@pytest.mark.parametrize("shape", MAX_UNPOOL2D_SHAPES)
@pytest.mark.parametrize("pool_cfg", POOL_CONFIGS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_backward(shape, pool_cfg, dtype):
    H, W = shape[2], shape[3]
    kernel_size, stride, padding = pool_cfg
    out_h = (H + 2 * padding - kernel_size) // stride + 1
    out_w = (W + 2 * padding - kernel_size) // stride + 1
    if out_h <= 0 or out_w <= 0:
        pytest.skip(
            f"Output size ({out_h},{out_w}) too small for shape {shape} + cfg {pool_cfg}"
        )

    _, pooled, indices, output_size = _pool_indices(shape, pool_cfg, dtype)
    indices = indices.to(torch.int64)

    ref_pooled = utils.to_reference(pooled, True).detach().requires_grad_(True)
    ref_indices = utils.to_reference(indices)
    res_pooled = pooled.detach().clone().requires_grad_(True)

    ref_out = torch.ops.aten.max_unpool2d(ref_pooled, ref_indices, output_size)
    res_out = flag_gems.max_unpool2d(res_pooled, indices, output_size)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    (res_pooled_grad,) = torch.autograd.grad(res_out, res_pooled, out_grad)
    (ref_pooled_grad,) = torch.autograd.grad(ref_out, ref_pooled, ref_grad)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_pooled_grad, ref_pooled_grad, dtype)


@pytest.mark.max_unpool2d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_backward_public_entry(dtype):
    """The standalone backward entry exposes the same contract as autograd."""
    shape, pool_cfg = (2, 3, 7, 9), (3, 2, 0)
    _, pooled, indices, output_size = _pool_indices(shape, pool_cfg, dtype)
    indices = indices.to(torch.int64)

    out_grad = torch.randn(
        (shape[0], shape[1], shape[2], shape[3]),
        dtype=dtype,
        device=flag_gems.device,
    )

    res_grad = flag_gems.max_unpool2d_backward(out_grad, pooled, indices, output_size)

    ref_pooled = utils.to_reference(pooled, True).detach().requires_grad_(True)
    ref_out = torch.ops.aten.max_unpool2d(
        ref_pooled, utils.to_reference(indices), output_size
    )
    (ref_grad,) = torch.autograd.grad(
        ref_out, ref_pooled, utils.to_reference(out_grad, True)
    )

    assert res_grad.shape == pooled.shape
    assert res_grad.dtype == pooled.dtype
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.max_unpool2d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_backward_unbatched(dtype):
    """The 3D (C, H, W) form must keep the same gradient contract."""
    inp = torch.randn(4, 6, 10, dtype=dtype, device=flag_gems.device)
    pool = torch.nn.MaxPool2d(2, stride=2, return_indices=True)
    pooled, indices = _pool2d(pool, inp)
    indices = indices.to(torch.int64).contiguous()
    output_size = [6, 10]
    assert pooled.dim() == 3 and indices.dim() == 3

    ref_pooled = utils.to_reference(pooled, True).detach().requires_grad_(True)
    ref_out = torch.ops.aten.max_unpool2d(
        ref_pooled, utils.to_reference(indices), output_size
    )
    res_pooled = pooled.detach().clone().requires_grad_(True)
    res_out = flag_gems.max_unpool2d(res_pooled, indices, output_size)

    out_grad = torch.randn_like(res_out)
    (res_grad,) = torch.autograd.grad(res_out, res_pooled, out_grad)
    (ref_grad,) = torch.autograd.grad(
        ref_out, ref_pooled, utils.to_reference(out_grad, True)
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.max_unpool2d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_backward_non_contiguous_grad_output(dtype):
    """Gradients must gather correctly from a non-contiguous incoming grad."""
    shape, pool_cfg = (2, 3, 8, 10), (2, 2, 0)
    _, pooled, indices, output_size = _pool_indices(shape, pool_cfg, dtype)
    indices = indices.to(torch.int64)

    res_pooled = pooled.detach().clone().requires_grad_(True)
    res_out = flag_gems.max_unpool2d(res_pooled, indices, output_size)

    base_grad = torch.randn(
        (shape[0], shape[1], shape[3], shape[2]), dtype=dtype, device=flag_gems.device
    )
    out_grad = base_grad.permute(0, 1, 3, 2)
    assert not out_grad.is_contiguous()

    (res_grad,) = torch.autograd.grad(res_out, res_pooled, out_grad)

    ref_pooled = utils.to_reference(pooled, True).detach().requires_grad_(True)
    ref_out = torch.ops.aten.max_unpool2d(
        ref_pooled, utils.to_reference(indices), output_size
    )
    ref_grad_in = utils.to_reference(out_grad.contiguous(), True)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_pooled, ref_grad_in)

    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.max_unpool2d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_backward_conflicting_indices(dtype):
    """Duplicate indices must read the same source, not accumulate.

    The forward scatter is non-deterministic for conflicting indices, so only
    the gradient is compared: it has to stay a gather.
    """
    kernel_size, stride, padding = 2, 2, 0
    inp = torch.randn((1, 2, 6, 6), dtype=dtype, device=flag_gems.device)
    pool = torch.nn.MaxPool2d(
        kernel_size, stride=stride, padding=padding, return_indices=True
    )
    pooled, indices = _pool2d(pool, inp.contiguous())
    indices = indices.to(torch.int64)
    # Force every window of the plane to the same source position.
    indices_flat = indices.reshape(indices.shape[0], indices.shape[1], -1)
    indices_flat.zero_()
    output_size = [inp.shape[-2], inp.shape[-1]]

    res_pooled = pooled.detach().clone().requires_grad_(True)
    res_out = flag_gems.max_unpool2d(res_pooled, indices, output_size)
    out_grad = torch.randn_like(res_out)
    (res_grad,) = torch.autograd.grad(res_out, res_pooled, out_grad)

    ref_pooled = utils.to_reference(pooled, True).detach().requires_grad_(True)
    ref_out = torch.ops.aten.max_unpool2d(
        ref_pooled, utils.to_reference(indices), output_size
    )
    (ref_grad,) = torch.autograd.grad(
        ref_out, ref_pooled, utils.to_reference(out_grad, True)
    )

    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.max_unpool2d_backward
def test_max_unpool2d_backward_dispatch(monkeypatch):
    pooled = torch.randn((1, 1, 3, 5), device=flag_gems.device, requires_grad=True)
    indices = torch.arange(15, device=flag_gems.device).reshape_as(pooled)
    out = flag_gems.max_unpool2d(pooled, indices, [6, 10])
    assert "MaxUnpool2dFunction" in type(out.grad_fn).__name__
    grad_output = torch.randn_like(out)
    (grad,) = torch.autograd.grad(out, pooled, grad_output)
    expected = flag_gems.max_unpool2d_backward(
        grad_output, pooled.detach(), indices, [6, 10]
    )
    torch.testing.assert_close(grad, expected, rtol=0, atol=0)


@pytest.mark.max_unpool2d_backward
def test_max_unpool2d_rejects_indices_shape_mismatch():
    pooled = torch.randn((1, 1, 2, 2), device=flag_gems.device)
    indices = torch.zeros((1, 1, 2, 1), dtype=torch.int64, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="same shape"):
        flag_gems.max_unpool2d(pooled, indices, [4, 4])


@pytest.mark.max_unpool2d_backward
def test_max_unpool2d_kunlunxin_dispatch():
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("kunlunxin vendor dispatch only")
    assert flag_gems.max_unpool2d.__module__.endswith("_kunlunxin.ops.max_unpool2d")
    assert flag_gems.max_unpool2d_backward.__module__.endswith(
        "_kunlunxin.ops.max_unpool2d"
    )


@pytest.mark.max_unpool2d_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_backward_non_int64_indices(dtype):
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("kunlunxin non-int64 fallback only")

    shape, pool_cfg = (2, 3, 8, 8), (2, 2, 0)
    _, pooled, indices, output_size = _pool_indices(shape, pool_cfg, dtype)
    indices32 = indices.to(torch.int32)
    assert indices32.dtype == torch.int32

    res_pooled = pooled.detach().clone().requires_grad_(True)
    res_out = flag_gems.max_unpool2d(res_pooled, indices32, output_size)
    out_grad = torch.randn_like(res_out)
    (res_grad,) = torch.autograd.grad(res_out, res_pooled, out_grad)

    ref_pooled = utils.to_reference(pooled, True).detach().requires_grad_(True)
    ref_out = torch.ops.aten.max_unpool2d(
        ref_pooled, utils.to_reference(indices.to(torch.int64)), output_size
    )
    (ref_grad,) = torch.autograd.grad(
        ref_out, ref_pooled, utils.to_reference(out_grad, True)
    )

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(res_grad, ref_grad, dtype)

    res_grad_entry = flag_gems.max_unpool2d_backward(
        out_grad, pooled, indices32, output_size
    )
    assert res_grad_entry.shape == pooled.shape
    assert res_grad_entry.dtype == pooled.dtype
    utils.gems_assert_close(res_grad_entry, ref_grad, dtype)


@pytest.mark.max_unpool2d_backward
def test_max_unpool2d_backward_zero_spatial_output():
    if flag_gems.vendor_name != "kunlunxin":
        pytest.skip("kunlunxin flat-path zero-output guard")

    pooled = torch.randn((2, 3, 2, 2), device=flag_gems.device)
    indices = torch.zeros(pooled.shape, dtype=torch.int64, device=flag_gems.device)
    grad_output = torch.empty((2, 3, 0, 4), device=flag_gems.device)

    grad = flag_gems.max_unpool2d_backward(grad_output, pooled, indices)
    assert grad.shape == pooled.shape
    assert grad.dtype == pooled.dtype
    utils.gems_assert_equal(grad, torch.zeros_like(pooled).cpu())


@pytest.mark.max_unpool2d
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
def test_max_unpool2d_int16_and_int32_indices(idx_dtype):
    """Verify full int16 value range and both int32/int64 index dtypes."""
    pooled_cpu = torch.tensor(
        [
            [
                [
                    [utils.INT16_MIN, -1234, 0, 1],
                    [42, -1, 16384, utils.INT16_MAX],
                ]
            ]
        ],
        dtype=torch.int16,
    )
    indices_cpu = torch.tensor(
        [[[[0, 3, 5, 7], [8, 10, 13, 15]]]],
        dtype=idx_dtype,
    )
    output_size = [4, 4]
    ref = torch.zeros((1, 1, 16), dtype=torch.int16)
    ref.scatter_(
        2, indices_cpu.reshape(1, 1, -1).to(torch.int64), pooled_cpu.reshape(1, 1, -1)
    )
    ref = ref.reshape(1, 1, 4, 4)

    res = flag_gems.max_unpool2d(
        pooled_cpu.to(flag_gems.device),
        indices_cpu.to(flag_gems.device),
        output_size,
    )
    utils.gems_assert_equal(res, ref)


@pytest.mark.max_unpool2d
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_max_unpool2d_special_values_and_bounds(dtype, caplog):
    """Verify NaN/Inf/-0.0 preservation, out-of-bounds index masking, 3D & empty."""
    pooled_cpu = torch.tensor(
        [[[float("nan"), float("inf"), float("-inf")], [-0.0, 3.5, -7.25]]],
        dtype=dtype,
    )
    indices_cpu = torch.tensor(
        [[[0, 1, 2], [3, -1, (1 << 33)]]],
        dtype=torch.int64,
    )
    output_size = [2, 3]
    ref = torch.zeros((1, 2, 3), dtype=dtype)
    ref[0, 0, 0] = float("nan")
    ref[0, 0, 1] = float("inf")
    ref[0, 0, 2] = float("-inf")
    ref[0, 1, 0] = -0.0

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.max_unpool2d)):
        res = flag_gems.max_unpool2d(
            pooled_cpu.to(flag_gems.device),
            indices_cpu.to(flag_gems.device),
            output_size,
        )
    assert (
        f"{utils.gems_log_prefix(flag_gems.max_unpool2d)} MAX_UNPOOL2D" in caplog.text
    )
    res_cpu = res.cpu()
    assert torch.isnan(res_cpu[0, 0, 0])
    assert torch.signbit(res_cpu[0, 1, 0])
    utils.gems_assert_equal(res_cpu[0, 0, 1:], ref[0, 0, 1:])
    utils.gems_assert_equal(res_cpu[0, 1, 1:], ref[0, 1, 1:])

    empty_p = torch.empty((2, 0, 4, 4), dtype=dtype, device=flag_gems.device)
    empty_i = torch.empty((2, 0, 4, 4), dtype=torch.int64, device=flag_gems.device)
    empty_out = flag_gems.max_unpool2d(empty_p, empty_i, [8, 8])
    assert tuple(empty_out.shape) == (2, 0, 8, 8)
    assert empty_out.dtype == dtype
