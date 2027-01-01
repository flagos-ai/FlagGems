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

    Used for scalar/outer reductions (``K > 1`` or a short inner axis). The
    accumulation order follows ``row_sum`` in ATen's CPU ``SumKernel.cpp``: four
    interleaved lane accumulators (lane i <- elements i, i+4, ...), the ``N % 4``
    tail folded into lane 0 in ascending order, then the lanes summed as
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
    tl.store(
        out_ptr + pid_m * K + kk,
        out.to(out_ptr.dtype.element_ty),
        mask=kmask,
    )


@triton.jit
def _load_sum_vec_lanes(
    inp_ptr,
    base,
    q,
    lane,
    VEC_W: tl.constexpr,
    VACC: tl.constexpr,
    HALVES: tl.constexpr,
):
    """Load vector step ``q`` the way ATen's CPU cast load policies do.

    ``VEC_W`` elements are folded into ``VACC`` float accumulator lanes. For
    16-bit inputs one vector step covers two float vectors and the second half
    is added to the first (``first + second`` in ``InnerSumCastLoadPolicy``).
    """
    offs = base + q * VEC_W + lane
    v = tl.load(inp_ptr + offs).to(tl.float32)
    if HALVES:
        v = v + tl.load(inp_ptr + offs + VACC).to(tl.float32)
    return v


@triton.jit
def _sum_inner_vec_kernel(
    inp_ptr,
    out_ptr,
    N,
    VEC_W: tl.constexpr,
    VACC: tl.constexpr,
    HALVES: tl.constexpr,
    CASCADE: tl.constexpr,
    LEVEL_STEP: tl.constexpr,
):
    """Sum one contiguous row following ATen's CPU vectorized inner reduction.

    For a stride-1 reduction with ``N >= VEC_W`` ATen's ``vectorized_inner_sum``
    loads ``VEC_W`` elements per step into ``VACC`` float lanes, accumulates the
    vector steps with four interleaved lanes through ``multi_row_sum`` (which
    cascades sums across 4 levels once the group count reaches ``LEVEL_STEP``),
    adds the sub-vector scalar tail, and finally folds the ``VACC`` lanes left
    to right. Reproducing that order keeps broadcast gradients bit-identical to
    the CPU reference and avoids a fixed lane layout letting a large element
    swallow a small one (e.g. ``[1e8, -1e8, 0, 0, 1, 0, 0, 0]`` sums to 1).
    """
    pid = tl.program_id(0)
    base = pid * N
    lane = tl.arange(0, VACC)
    vec_size = N // VEC_W
    n_groups = vec_size // 4
    zeros = tl.zeros([VACC], dtype=tl.float32)
    l0 = zeros
    l1 = zeros
    l2 = zeros
    l3 = zeros
    if CASCADE:
        # Four cascade levels of four ILP lanes, matching multi_row_sum's
        # acc[num_levels][nrows] state.
        a10 = zeros
        a11 = zeros
        a12 = zeros
        a13 = zeros
        a20 = zeros
        a21 = zeros
        a22 = zeros
        a23 = zeros
        a30 = zeros
        a31 = zeros
        a32 = zeros
        a33 = zeros
        n_blocks = n_groups // LEVEL_STEP
        for b in tl.range(0, n_blocks):
            for j in tl.range(0, LEVEL_STEP):
                i = b * LEVEL_STEP + j
                q = 4 * i
                l0 = l0 + _load_sum_vec_lanes(
                    inp_ptr, base, q, lane, VEC_W, VACC, HALVES
                )
                l1 = l1 + _load_sum_vec_lanes(
                    inp_ptr, base, q + 1, lane, VEC_W, VACC, HALVES
                )
                l2 = l2 + _load_sum_vec_lanes(
                    inp_ptr, base, q + 2, lane, VEC_W, VACC, HALVES
                )
                l3 = l3 + _load_sum_vec_lanes(
                    inp_ptr, base, q + 3, lane, VEC_W, VACC, HALVES
                )
            i_after = (b + 1) * LEVEL_STEP
            a10 = a10 + l0
            a11 = a11 + l1
            a12 = a12 + l2
            a13 = a13 + l3
            l0 = zeros
            l1 = zeros
            l2 = zeros
            l3 = zeros
            # level_mask << (j * level_power), written with LEVEL_STEP.
            cond1 = (i_after & ((LEVEL_STEP - 1) * LEVEL_STEP)) == 0
            cond2 = cond1 & (
                (i_after & ((LEVEL_STEP - 1) * LEVEL_STEP * LEVEL_STEP)) == 0
            )
            n20 = a20 + a10
            n21 = a21 + a11
            n22 = a22 + a12
            n23 = a23 + a13
            n30 = a30 + n20
            n31 = a31 + n21
            n32 = a32 + n22
            n33 = a33 + n23
            a10 = tl.where(cond1, zeros, a10)
            a11 = tl.where(cond1, zeros, a11)
            a12 = tl.where(cond1, zeros, a12)
            a13 = tl.where(cond1, zeros, a13)
            a20 = tl.where(cond1, tl.where(cond2, zeros, n20), a20)
            a21 = tl.where(cond1, tl.where(cond2, zeros, n21), a21)
            a22 = tl.where(cond1, tl.where(cond2, zeros, n22), a22)
            a23 = tl.where(cond1, tl.where(cond2, zeros, n23), a23)
            a30 = tl.where(cond2, n30, a30)
            a31 = tl.where(cond2, n31, a31)
            a32 = tl.where(cond2, n32, a32)
            a33 = tl.where(cond2, n33, a33)
        tail_groups = n_blocks * LEVEL_STEP
        for i in tl.range(tail_groups, n_groups):
            q = 4 * i
            l0 = l0 + _load_sum_vec_lanes(inp_ptr, base, q, lane, VEC_W, VACC, HALVES)
            l1 = l1 + _load_sum_vec_lanes(
                inp_ptr, base, q + 1, lane, VEC_W, VACC, HALVES
            )
            l2 = l2 + _load_sum_vec_lanes(
                inp_ptr, base, q + 2, lane, VEC_W, VACC, HALVES
            )
            l3 = l3 + _load_sum_vec_lanes(
                inp_ptr, base, q + 3, lane, VEC_W, VACC, HALVES
            )
        l0 = l0 + a10
        l0 = l0 + a20
        l0 = l0 + a30
        l1 = l1 + a11
        l1 = l1 + a21
        l1 = l1 + a31
        l2 = l2 + a12
        l2 = l2 + a22
        l2 = l2 + a32
        l3 = l3 + a13
        l3 = l3 + a23
        l3 = l3 + a33
    else:
        for i in tl.range(0, n_groups):
            q = 4 * i
            l0 = l0 + _load_sum_vec_lanes(inp_ptr, base, q, lane, VEC_W, VACC, HALVES)
            l1 = l1 + _load_sum_vec_lanes(
                inp_ptr, base, q + 1, lane, VEC_W, VACC, HALVES
            )
            l2 = l2 + _load_sum_vec_lanes(
                inp_ptr, base, q + 2, lane, VEC_W, VACC, HALVES
            )
            l3 = l3 + _load_sum_vec_lanes(
                inp_ptr, base, q + 3, lane, VEC_W, VACC, HALVES
            )
    # row_sum tail: vectors that did not fill a group of four fold into lane 0.
    for q in tl.range(4 * n_groups, vec_size):
        l0 = l0 + _load_sum_vec_lanes(inp_ptr, base, q, lane, VEC_W, VACC, HALVES)
    ps = ((l0 + l1) + l2) + l3
    # vectorized_inner_sum: sub-vector scalar tail first, then the horizontal
    # fold of the vector lanes left to right.
    tail_start = vec_size * VEC_W
    tail_len = N - tail_start
    acc_tail = tl.zeros([1], dtype=tl.float32)
    one = tl.arange(0, 1)
    for t in tl.range(0, tail_len):
        v = tl.load(inp_ptr + base + tail_start + t + one).to(tl.float32)
        acc_tail = acc_tail + v
    for j in tl.static_range(0, VACC):
        lane_j = tl.sum(tl.where(lane == j, ps, 0.0), axis=0)
        acc_tail = acc_tail + lane_j
    # Scalar store: on this backend a one-element tensor pointer store can be
    # lowered unreliably across programs, while a scalar pointer/value pair is
    # exact.
    tl.store(out_ptr + pid, tl.sum(acc_tail, axis=0).to(out_ptr.dtype.element_ty))


def _inner_vec_config(dtype):
    """ATen CPU inner-reduction vector shape (elements per load, float lanes).

    The reference is ATen's CPU ``SumKernel.cpp`` dispatch for this build:
    float32 vectors hold 8 floats; 16-bit vectors hold 16 elements that are
    converted into two 8-lane float vectors and added together.
    """
    if dtype == torch.float32:
        return 8, 8
    if dtype in (torch.float16, torch.bfloat16):
        return 16, 8
    return None


def _inner_level_step(size_ilp):
    """``1 << max(4, CeilLog2(size_ilp) // 4)`` from ATen's multi_row_sum."""
    level_power = 4
    if size_ilp > 1:
        level_power = max(4, (size_ilp - 1).bit_length() // 4)
    return 1 << level_power


def _sum_axis(inp, dim, out_dtype=None):
    """Sum ``inp`` along ``dim`` with keepdim, preserving ATen's CPU add order."""
    inp = inp.contiguous()
    if out_dtype is None:
        out_dtype = inp.dtype
    shape = list(inp.shape)
    N = shape[dim]
    K = 1
    for size in shape[dim + 1 :]:
        K *= size
    out_shape = shape[:dim] + [1] + shape[dim + 1 :]
    if inp.numel() == 0 or N == 0:
        return torch.zeros(out_shape, dtype=out_dtype, device=inp.device)
    M = inp.numel() // (N * K)
    out = torch.empty(out_shape, dtype=out_dtype, device=inp.device)
    inner_cfg = _inner_vec_config(inp.dtype) if K == 1 else None
    if inner_cfg is not None and N >= inner_cfg[0]:
        vec_w, vacc = inner_cfg
        vec_size = N // vec_w
        size_ilp = vec_size // 4
        cascade = size_ilp >= 16
        level_step = _inner_level_step(size_ilp)
        with torch_device_fn.device(inp.device):
            _sum_inner_vec_kernel[(M,)](
                inp,
                out,
                N,
                VEC_W=vec_w,
                VACC=vacc,
                HALVES=vec_w != vacc,
                CASCADE=cascade,
                LEVEL_STEP=level_step,
            )
        return out
    acc_fp32 = inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
    # Wider tiles fail XPU compilation (the unroll pass runs out of uni_sram
    # once the statically unrolled 4-lane tail exceeds 64 columns); splitting
    # the columns across programs leaves the per-column add order unchanged.
    block_k = min(triton.next_power_of_2(K), 64)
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
    keep_fp32 = orig_dtype in (torch.float16, torch.bfloat16)
    work = grad
    # ATen keeps one float accumulator across every reduced axis and only
    # rounds back to the 16-bit dtype once. Reduce the innermost (contiguous)
    # axis first; intermediate axes write float32 tensors and only the final
    # axis rounds to the input dtype, all inside the reduction kernels.
    ordered_dims = sorted(dims, reverse=True)
    for idx, d in enumerate(ordered_dims):
        is_final = idx == len(ordered_dims) - 1
        target_dtype = orig_dtype if is_final or not keep_fp32 else torch.float32
        work = _sum_axis(work, d, out_dtype=target_dtype)
    return work.reshape(shape)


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
