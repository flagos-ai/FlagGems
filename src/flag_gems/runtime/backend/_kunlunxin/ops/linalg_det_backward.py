import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .clone import clone
from .frexp import _frexp_decompose
from .linalg_lu_factor_ex import linalg_lu_factor_ex
from .resolve_neg import resolve_neg

logger = logging.getLogger(__name__)


@triton.jit
def _power_of_two(exponent):
    return ((exponent + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _normalize(value, power=0):
    # Keep the scale and its reciprocal normal, including for zero.
    bits = tl.abs(value).to(tl.int32, bitcast=True)
    shift = tl.maximum(-126, tl.minimum((bits >> 23) - 127, 126))
    return value * _power_of_two(-shift), power + shift


@triton.jit
def _add_group(terms, powers, limit, value, exponent):
    # Only consider exponents below the previous group. The sentinels
    # bracket any product of up to 128 float32 values.
    active = (terms != 0.0) & (powers < limit)
    power = tl.max(tl.where(active, powers, -65536), 0)
    # FlagTree 0.7.1 on KL3 can return INT_MIN for a loop-local tl.min.
    lowest = -tl.max(tl.where(active, -powers, -65536), 0)
    # Leave room for a 128-lane sum in the FP32 mantissa.
    limit = power - 12
    included = active & (powers >= limit)
    diff = tl.where(included, powers - power, 0)
    subtotal = tl.sum(tl.where(included, terms * _power_of_two(diff), 0.0), 0)

    # After cancellation the next group may outweigh the running sum.
    exponent = tl.where(value == 0.0, power, exponent)
    common = tl.maximum(exponent, power)
    value *= _power_of_two(tl.maximum(exponent - common, -126))
    subtotal *= _power_of_two(tl.maximum(power - common, -126))
    value, exponent = _normalize(value + subtotal, common)
    return value, exponent, limit, lowest >= limit


@triton.jit
def _restore_product(value, exponent):
    # The input is a product of normalized factors. Restore in two steps
    # so that a negative shift cannot flush an intermediate before the last
    # multiply. Large positive shifts overflow only for nonzero results.
    shift = tl.maximum(-126, tl.minimum(exponent, 127))
    rest = tl.maximum(-126, tl.minimum(exponent - shift, 127))
    normal = value * _power_of_two(shift) * _power_of_two(rest)

    # KL3 flushes subnormal arithmetic. In units of 2**-126, adding one
    # rounds the fraction at exactly the float32 subnormal spacing.
    fraction = tl.abs(value) * _power_of_two(rest)
    bits = (1.0 + fraction).to(tl.int32, bitcast=True) - 0x3F800000
    sign = value.to(tl.int32, bitcast=True) & -2147483648
    tiny = (bits | sign).to(tl.float32, bitcast=True)
    return tl.where((exponent <= -126) & (fraction < 1.0), tiny, normal)


@triton.jit
def _det_from_lu(LU, Pivots, Det, n):
    b = tl.program_id(0).to(tl.int64)
    value = 1.0
    exponent = 0
    for k in range(n):
        pivot = tl.load(Pivots + b * n + k)
        diag = tl.load(LU + b * n * n + k.to(tl.int64) * (n + 1))
        factor, power = _frexp_decompose(diag)
        factor = tl.where(pivot == k + 1, factor, -factor)
        value, exponent = _normalize(value * factor, exponent + power)
    tl.store(Det + b, _restore_product(value, exponent))


@triton.jit
def _det_backward_from_lu(LU, Pivots, Grad, Out, n, BLOCK: tl.constexpr):
    # PA = LU. Each program computes one column of adj(U) inv(L).
    # The row permutation and sign are applied on writeback.
    pid = tl.program_id(0).to(tl.int64)
    b = pid // n
    pos = (pid % n).to(tl.int32)
    i = tl.arange(0, BLOCK)
    base = LU + b * n * n
    # Solve L x = e_pos in ascending order, skipping leading zeros.
    # Then apply adj(U) in descending order, without dividing by a pivot.
    # Both recurrences need scaled dot products, even for tiny L entries.
    rhs = (i == pos).to(tl.float32)
    powers = tl.zeros((BLOCK,), tl.int32)
    product = 1.0
    exponent = 0

    # FlagTree 0.7.1 on KL3 misses reductions inside nested loops.
    # Process one exponent group per iteration. Keep the row and its
    # coefficients fixed until all groups contribute to the dot product.
    step = pos + 1 - n
    limit = 65536
    partial = 0.0
    partial_power = 0

    # Unroll three passes so each reduction is in a single runtime loop.
    # Budget one then two iterations per remaining row for common inputs.
    # The last pass covers the worst case of n distinct groups per row.
    for phase in tl.static_range(3):
        budget = (n - step) * (n if phase == 2 else phase + 1)
        for _ in range(budget):
            # A pass may finish early. Clamp loads and freeze updates at step n.
            lower = step < 0
            k = tl.where(lower, n + step, tl.maximum(n - 1 - step, 0))
            use = tl.where(lower, i < k, i > k)
            # Mask only the fixed row bounds on load. A changing triangular
            # load mask can leave values from the previous iteration on KL3.
            row = tl.load(base + k * n + i, i < n, 0.0)
            row = tl.where(use, row, 0.0)
            # For L, rhs[k:] is still zero and the diagonal is implicitly 1.
            # For U = [[d, v], [0, C]], the head is det(C) x[k] - v adj(C) x_tail.
            diag, diag_power = _frexp_decompose(
                tl.where(lower, 1.0, tl.load(base + k * n + k))
            )
            coeff, coeff_power = _frexp_decompose(row)
            coeff = tl.where(i == k, product, -coeff)
            coeff_power = tl.where(i == k, exponent, coeff_power)
            head, head_power, cutoff, done = _add_group(
                rhs * coeff, powers + coeff_power, limit, partial, partial_power
            )
            done = done & (step < n)
            limit = tl.where(done, 65536, cutoff)
            partial = tl.where(done, 0.0, head)
            partial_power = tl.where(done, 0, head_power)

            tail, tail_power = _normalize(rhs * diag, powers + diag_power)
            write_head = done & (i == k)
            write_tail = done & (i > k)
            rhs = tl.where(write_head, head, tl.where(write_tail, tail, rhs))
            powers = tl.where(
                write_head, head_power, tl.where(write_tail, tail_power, powers)
            )
            prod, exp = _normalize(product * diag, exponent + diag_power)
            product = tl.where(done, prod, product)
            exponent = tl.where(done, exp, exponent)
            step += done.to(tl.int32)

    # Decompose the gradient before KL3 can flush a subnormal input.
    factor, power = _frexp_decompose(tl.load(Grad + b))
    # Replay every swap in reverse to recover both the destination and
    # the permutation sign without a separate integer reduction.
    dest = pos
    for k in range(n - 1, -1, -1):
        pivot = tl.load(Pivots + b * n + k) - 1
        factor = tl.where(pivot == k, factor, -factor)
        dest = tl.where(dest == k, pivot, tl.where(dest == pivot, k, dest))
    result = _restore_product(rhs * factor, powers + power)
    tl.store(Out + (b * n + dest) * n + i, result, i < n)


def _check_square(A):
    if A.dim() < 2 or A.shape[-2] != A.shape[-1]:
        raise ValueError("_linalg_det expects a batch of square matrices")


def _det_gradient(grad, A, pivots=None):
    # With saved pivots, A holds the packed LU. Otherwise factor A even
    # if the caller supplied a determinant that underflowed to zero.
    n = A.shape[-1]
    if n > 128:
        raise NotImplementedError("_linalg_det backward supports up to 128 x 128")
    if grad.shape != A.shape[:-2] or grad.device != A.device or grad.dtype != A.dtype:
        raise ValueError("Expected one gradient per matrix on the input device")
    if not A.numel():
        return torch.empty_like(A, memory_format=torch.contiguous_format)
    A, grad = resolve_neg(A), resolve_neg(grad)
    if n == 1:
        return clone(grad, memory_format=torch.contiguous_format).view(A.shape)
    if pivots is None:
        A, pivots, _ = linalg_lu_factor_ex(A)
    else:
        # Saved-tensor hooks may restore LU and pivots with new strides.
        A, pivots = A.contiguous(), resolve_neg(pivots).contiguous()
    out = torch.empty_like(A, memory_format=torch.contiguous_format)
    # Keep at least one lane per KL3 core, including for partial rows.
    block = max(64, triton.next_power_of_2(n))
    with torch_device_fn.device(A.device):
        _det_backward_from_lu[(pivots.numel(),)](
            A, pivots, grad.contiguous(), out, n, block
        )
    return out


def linalg_det_backward(grad_result, A, det):
    logger.debug("GEMS_KUNLUNXIN LINALG_DET_BACKWARD")
    if A.dtype != torch.float32:
        raise TypeError("Kunlunxin linalg_det_backward expects float32")
    if grad_result is None:
        return None
    _check_square(A)
    return _det_gradient(grad_result, A)


class _LinalgDetFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        lu, pivots, _ = linalg_lu_factor_ex(resolve_neg(A))
        result = torch.empty(A.shape[:-2], dtype=A.dtype, device=A.device)
        with torch_device_fn.device(A.device):
            _det_from_lu[(result.numel(),)](lu, pivots, result, A.shape[-1])
        ctx.mark_non_differentiable(lu, pivots)
        ctx.save_for_backward(lu, pivots)
        return result, lu, pivots

    @staticmethod
    def backward(ctx, grad_result, grad_lu, grad_pivots):
        return _det_gradient(grad_result, *ctx.saved_tensors)


def _linalg_det_impl(A):
    logger.debug("GEMS_KUNLUNXIN _LINALG_DET")
    if A.dtype != torch.float32:
        raise ValueError("Kunlunxin _linalg_det expects float32")
    _check_square(A)
    if not A.numel():
        from flag_gems.ops._linalg_det import _linalg_det as empty_det

        return empty_det(A)
    return _LinalgDetFunction.apply(A)


def _linalg_det(A):
    # ATen LinalgDetBackward0 assumes a factorization of A.T for contiguous
    # real inputs, and A otherwise. Direct flag_gems.ops calls export LU(A).
    logger.debug("GEMS_KUNLUNXIN _LINALG_DET")
    return _linalg_det_impl(A.mT if A.dim() >= 2 and A.is_contiguous() else A)
