import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def fmax_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    sel_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    WRITE_SEL: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
    else:
        x = tl.load(x_ptr + offsets)
        y = tl.load(y_ptr + offsets)
    # fmax semantics: ignore NaN when possible
    # - if one is NaN, return the other
    # - if both are NaN, return NaN
    # NaN detection via integer bit pattern (avoids fp16/bf16 unordered
    # setcc which the XPU backend fails to select for large tiles).
    if x.dtype.is_floating():
        if x.dtype == tl.float64:
            x_nan = (
                x.to(tl.int64, bitcast=True) & 0x7FFFFFFFFFFFFFFF
            ) > 0x7FF0000000000000
            y_nan = (
                y.to(tl.int64, bitcast=True) & 0x7FFFFFFFFFFFFFFF
            ) > 0x7FF0000000000000
            # self wins ties; a lone NaN on the other side also routes to self.
            choose_self = (x >= y) | y_nan
            out = tl.where(x_nan, y, tl.where(y_nan, x, tl.where(x >= y, x, y)))
        else:
            xf = x.to(tl.float32)
            yf = y.to(tl.float32)
            xi = xf.to(tl.int32, bitcast=True)
            yi = yf.to(tl.int32, bitcast=True)
            # NaN iff exp all-1 and mantissa non-zero (f16/bf16 upcast to f32)
            x_nan = ((xi & 0x7F800000) == 0x7F800000) & ((xi & 0x007FFFFF) != 0)
            y_nan = ((yi & 0x7F800000) == 0x7F800000) & ((yi & 0x007FFFFF) != 0)
            choose_self = (xf >= yf) | y_nan
            out = tl.where(x_nan, y, tl.where(y_nan, x, tl.where(xf >= yf, x, y)))
    else:
        # Integer operands compare in int64 so that values above 2**24 are
        # never rounded through a float type.
        xi = x.to(tl.int64)
        yi = y.to(tl.int64)
        choose_self = xi >= yi
        out = tl.where(choose_self, x, y)
    if NEED_MASK:
        tl.store(out_ptr + offsets, out, mask=mask)
    else:
        tl.store(out_ptr + offsets, out)
    if WRITE_SEL:
        sel = choose_self.to(tl.int8)
        if NEED_MASK:
            tl.store(sel_ptr + offsets, sel, mask=mask)
        else:
            tl.store(sel_ptr + offsets, sel)


@triton.jit
def fmax_backward_kernel(
    grad_ptr,
    sel_ptr,
    dx_ptr,
    dy_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # The forward already resolved which operand wins for every element, so the
    # backward only routes the incoming gradient and needs no re-comparison.
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_elements
        grad = tl.load(grad_ptr + offsets, mask=mask)
        sel = tl.load(sel_ptr + offsets, mask=mask)
    else:
        grad = tl.load(grad_ptr + offsets)
        sel = tl.load(sel_ptr + offsets)
    choose_self = sel != 0
    zeros = tl.zeros_like(grad)
    dx = tl.where(choose_self, grad, zeros)
    dy = tl.where(choose_self, zeros, grad)
    if NEED_MASK:
        tl.store(dx_ptr + offsets, dx, mask=mask)
        tl.store(dy_ptr + offsets, dy, mask=mask)
    else:
        tl.store(dx_ptr + offsets, dx)
        tl.store(dy_ptr + offsets, dy)


def _to_tensor(x, device=None, dtype=None):
    if isinstance(x, torch.Tensor):
        t = x
        if device is not None and t.device != device:
            t = t.to(device)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype)
        return t
    return torch.tensor(x, device=device, dtype=dtype)


def _prepare_inputs(a, b, out=None):
    dev = None
    if isinstance(out, torch.Tensor):
        dev = out.device
    else:
        if isinstance(a, torch.Tensor):
            dev = a.device
        if isinstance(b, torch.Tensor):
            dev = b.device if dev is None else dev
    if dev is None:
        dev = torch.device("cuda")
    a = _to_tensor(a, device=dev)
    b = _to_tensor(b, device=dev)
    a_b, b_b = torch.broadcast_tensors(a, b)
    out_dtype = torch.result_type(a_b, b_b)
    if out_dtype.is_complex:
        raise TypeError("fmax does not support complex dtypes.")
    compute_dtype = torch.int8 if out_dtype == torch.bool else out_dtype
    a_c = a_b.to(compute_dtype).contiguous()
    b_c = b_b.to(compute_dtype).contiguous()
    return a_c, b_c, out_dtype, compute_dtype


def _block_for(n_elements):
    # Narrow tile for small tensors (more programs), wide tile for large ones
    # (less launch overhead, better bandwidth).
    return min(16384, max(1024, triton.next_power_of_2(max(1, n_elements // 64))))


def _launch_fmax(a_c, b_c, out_c, sel_out=None):
    n_elements = out_c.numel()
    if n_elements == 0:
        return
    block_size = 4096
    need_mask = (n_elements % block_size) != 0
    grid = (triton.cdiv(n_elements, block_size),)
    write_sel = sel_out is not None
    if not write_sel:
        sel_out = out_c
    with torch_device_fn.device(out_c.device):
        fmax_kernel[grid](
            a_c,
            b_c,
            out_c,
            sel_out,
            n_elements,
            BLOCK_SIZE=block_size,
            NEED_MASK=need_mask,
            WRITE_SEL=write_sel,
        )


@triton.jit
def _sum_axis_kernel(
    inp_ptr,
    out_ptr,
    N,
    K,
    BLOCK_K: tl.constexpr,
    ACC_FP32: tl.constexpr,
):
    """Sum one axis of a contiguous (M, N, K) view (M from program_id(0)).

    The accumulation order follows ATen's CPU reduction for these sizes so the
    broadcast-gradient reduction of ``fmax_backward`` stays bit-identical to the
    CPU reference the test compares against: four lane accumulators take full
    chunks of four (lane i <- elements i, i+4, ...), the ``N % 4`` tail folds
    into lane 0 in ascending order, and the lanes are then summed pairwise as
    ``((l0 + l1) + l2) + l3``.
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    kk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    kmask = kk < K
    # Clamped column index: every load stays inside the tensor even for the
    # padding lanes, so the result never depends on how the backend lowers a
    # masked load's ``other`` value (an out-of-range tail row leaked garbage
    # into the accumulator on this backend).
    kidx = tl.minimum(kk, K - 1)
    base = pid_m * N * K
    if ACC_FP32:
        acc_dtype = tl.float32
    else:
        acc_dtype = inp_ptr.dtype.element_ty
    l0 = tl.zeros([BLOCK_K], dtype=acc_dtype)
    l1 = tl.zeros([BLOCK_K], dtype=acc_dtype)
    l2 = tl.zeros([BLOCK_K], dtype=acc_dtype)
    l3 = tl.zeros([BLOCK_K], dtype=acc_dtype)
    n_chunks = N // 4
    for q in tl.range(0, n_chunks):
        off = base + q * 4 * K + kidx
        v0 = tl.load(inp_ptr + off).to(acc_dtype)
        v1 = tl.load(inp_ptr + off + K).to(acc_dtype)
        v2 = tl.load(inp_ptr + off + 2 * K).to(acc_dtype)
        v3 = tl.load(inp_ptr + off + 3 * K).to(acc_dtype)
        l0 += v0
        l1 += v1
        l2 += v2
        l3 += v3
    tail_start = n_chunks * 4
    for t in tl.static_range(3):
        n = tail_start + t
        v = tl.load(inp_ptr + base + tl.minimum(n, N - 1) * K + kidx).to(acc_dtype)
        l0 += tl.where(n < N, v, 0.0)
    out = ((l0 + l1) + l2) + l3
    tl.store(out_ptr + pid_m * K + kk, out, mask=kmask)


def _sum_axis(inp, dim):
    """Sum ``inp`` along ``dim`` with keepdim, preserving ATen's CPU add order."""
    inp = inp.contiguous()
    shape = list(inp.shape)
    N = shape[dim]
    K = 1
    for size in shape[dim + 1 :]:
        K *= size
    out_shape = shape[:dim] + [1] + shape[dim + 1 :]
    if inp.numel() == 0 or N == 0:
        return torch.zeros(out_shape, dtype=inp.dtype, device=inp.device)
    M = inp.numel() // (N * K)
    out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
    acc_fp32 = inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
    block_k = min(triton.next_power_of_2(K), 1024)
    grid = (M, triton.cdiv(K, block_k))
    with torch_device_fn.device(inp.device):
        _sum_axis_kernel[grid](inp, out, N, K, BLOCK_K=block_k, ACC_FP32=acc_fp32)
    return out


def _sum_to_shape(grad, shape):
    if grad.shape == shape:
        return grad
    if grad.numel() == 0:
        # A size-0 broadcast may have come from a size-1 input; its gradient
        # needs zeros, not an uninitialised reduction output.
        return torch.zeros(shape, dtype=grad.dtype, device=grad.device)
    padded_shape = (1,) * (grad.ndim - len(shape)) + tuple(shape)
    dims = tuple(
        i
        for i, (size, target) in enumerate(zip(grad.shape, padded_shape))
        if target == 1 and size != 1
    )
    orig_dtype = grad.dtype
    work = grad
    if len(dims) > 1 and orig_dtype in (torch.float16, torch.bfloat16):
        # ATen keeps one float accumulator across every reduced axis and only
        # rounds back to the 16-bit dtype once, so the intermediate must stay
        # in float32 between axes.
        work = grad.to(torch.float32)
    # ATen reduces the innermost (contiguous) axis first and threads the result
    # out to the working dtype before the next axis, so a descending single-axis
    # pass reproduces its rounding exactly.
    for d in sorted(dims, reverse=True):
        work = _sum_axis(work, d)
    out = work.reshape(shape)
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out


def _fmax_forward(a, b, need_sel=False):
    a_c, b_c, out_dtype, compute_dtype = _prepare_inputs(a, b, out=None)
    out_shape = a_c.shape
    if compute_dtype == out_dtype:
        out = torch.empty(out_shape, dtype=out_dtype, device=a_c.device)
        out_c = out
    else:
        out = torch.empty(out_shape, dtype=out_dtype, device=a_c.device)
        out_c = torch.empty(out_shape, dtype=compute_dtype, device=a_c.device)
    sel = (
        torch.empty(out_shape, dtype=torch.int8, device=a_c.device)
        if need_sel
        else None
    )
    _launch_fmax(a_c, b_c, out_c, sel)
    if out_c.dtype != out.dtype:
        out.copy_(out_c.to(out_dtype))
    return out, a_c, b_c, sel


class FmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        out, _, _, sel = _fmax_forward(a, b, need_sel=True)
        ctx.save_for_backward(sel)
        ctx.a_shape = a.shape
        ctx.b_shape = b.shape
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (sel,) = ctx.saved_tensors
        grad = contiguous(grad_output)
        dx = torch.empty_like(grad)
        dy = torch.empty_like(grad)
        n_elements = grad.numel()
        if n_elements:
            block_size = _block_for(n_elements)
            grid = (triton.cdiv(n_elements, block_size),)
            need_mask = (n_elements % block_size) != 0
            with torch_device_fn.device(grad.device):
                fmax_backward_kernel[grid](
                    grad,
                    sel,
                    dx,
                    dy,
                    n_elements,
                    BLOCK_SIZE=block_size,
                    NEED_MASK=need_mask,
                )
        return _sum_to_shape(dx, ctx.a_shape), _sum_to_shape(dy, ctx.b_shape)


def fmax(a, b):
    logger.debug("GEMS_KUNLUNXIN FMAX")
    if (
        torch.is_grad_enabled()
        and isinstance(a, torch.Tensor)
        and isinstance(b, torch.Tensor)
        and (a.requires_grad or b.requires_grad)
    ):
        return FmaxFunction.apply(a, b)
    return _fmax_forward(a, b)[0]


def fmax_out(a, b, out):
    logger.debug("GEMS_KUNLUNXIN FMAX_OUT")
    if not isinstance(out, torch.Tensor):
        raise TypeError("out must be a Tensor")
    a_c, b_c, out_dtype, compute_dtype = _prepare_inputs(a, b, out=out)
    expected_shape = a_c.shape
    if out.device != a_c.device:
        raise ValueError("out tensor must be on the same device as inputs.")
    if out.dtype != out_dtype:
        raise TypeError(f"out tensor has dtype {out.dtype}, expected {out_dtype}.")
    if tuple(out.shape) != tuple(expected_shape):
        raise ValueError(
            f"out tensor has shape {tuple(out.shape)}, expected {tuple(expected_shape)} after broadcasting."
        )
    if compute_dtype == out_dtype and out.is_contiguous():
        out_c = out
    else:
        out_c = torch.empty(expected_shape, dtype=compute_dtype, device=out.device)
    _launch_fmax(a_c, b_c, out_c)
    if out_c is not out:
        out.copy_(out_c.to(out.dtype))
    return out
