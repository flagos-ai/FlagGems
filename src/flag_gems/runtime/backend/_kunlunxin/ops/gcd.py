import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.gcd import _materialize_inputs

logger = logging.getLogger(__name__)

_ITERS_32 = 48
_ITERS_64 = 96
_ITERS = {torch.int8: 24, torch.int16: 24, torch.int32: _ITERS_32, torch.uint8: 24}

_GCD_BLOCK = 128
# The flat BLOCK=512 loop is compiled with isCloseUnrollControl=True below:
# on this XPU Triton backend the TritonXPUUnrollControl pass fails to verify
# multi-iteration loops over tensors wider than 128 lanes (arith.cmpi type
# mismatch), so the pass is disabled for these kernels instead of shrinking
# the tile (BLOCK=128 loses memory vectorization) or adding a cross-core
# tl.max guard reduction (about 1.4 ms at this size).
_LEAN_BLOCK = 512
_INT16_PACK_BLOCK = 512


@triton.jit
def _gcd_steps(a0, b0, ITERS: tl.constexpr):
    for _ in range(ITERS):
        nz = b0 != 0
        bb = tl.where(nz, b0, 1)
        r = a0 % bb
        a0 = tl.where(nz, b0, a0)
        b0 = r
    return a0


@triton.jit
def gcd_kernel_32(
    x_ptr,
    y_ptr,
    out_ptr,
    ITERS: tl.constexpr,
    MINV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets)
    y = tl.load(y_ptr + offsets)
    xi = x.to(tl.int32)
    yi = y.to(tl.int32)
    a0 = tl.where(xi == MINV, xi, tl.abs(xi))
    b0 = tl.where(yi == MINV, yi, tl.abs(yi))
    res = _gcd_steps(a0, b0, ITERS)
    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty))


@triton.jit
def gcd_kernel_32_masked(
    x_ptr,
    y_ptr,
    out_ptr,
    start,
    n_elements,
    ITERS: tl.constexpr,
    MINV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = start + pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)
    xi = x.to(tl.int32)
    yi = y.to(tl.int32)
    a0 = tl.where(xi == MINV, xi, tl.abs(xi))
    b0 = tl.where(yi == MINV, yi, tl.abs(yi))
    res = _gcd_steps(a0, b0, ITERS)
    tl.store(out_ptr + offsets, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def gcd_kernel_16_packed(
    x_ptr,
    y_ptr,
    out_ptr,
    ITERS: tl.constexpr,
    MINV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # x_ptr/y_ptr/out_ptr are int32 views of contiguous int16 tensors, so one
    # lane covers two adjacent int16 elements (low half then high half). Narrow
    # int16 stores are ~5x slower than int32 stores on this target, so the two
    # halves are packed back into one int32 store. Both phases load their inputs
    # before the single store, keeping out aliasing x/y safe.
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    xv = tl.load(x_ptr + offsets)
    yv = tl.load(y_ptr + offsets)
    x0 = (xv << 16) >> 16
    y0 = (yv << 16) >> 16
    a0 = tl.where(x0 == MINV, x0, tl.abs(x0))
    b0 = tl.where(y0 == MINV, y0, tl.abs(y0))
    res0 = _gcd_steps(a0, b0, ITERS)
    xv = tl.load(x_ptr + offsets)
    yv = tl.load(y_ptr + offsets)
    x1 = xv >> 16
    y1 = yv >> 16
    a1 = tl.where(x1 == MINV, x1, tl.abs(x1))
    b1 = tl.where(y1 == MINV, y1, tl.abs(y1))
    res1 = _gcd_steps(a1, b1, ITERS)
    packed = (res0 & 0xFFFF) | ((res1 & 0xFFFF) << 16)
    tl.store(out_ptr + offsets, packed)


@triton.jit
def gcd_kernel_64(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    ITERS: tl.constexpr,
    MINV: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0)
    a0 = tl.where(x == MINV, x, tl.abs(x))
    b0 = tl.where(y == MINV, y, tl.abs(y))
    for _ in range(ITERS):
        nz = b0 != 0
        bb = tl.where(nz, b0, 1)
        r = a0 % bb
        a0 = tl.where(nz, b0, a0)
        b0 = tl.where(nz, r, b0)
    tl.store(out_ptr + offsets, a0.to(out_ptr.dtype.element_ty), mask=mask)


def _kernel_meta(dtype):
    if dtype in (torch.int8, torch.int16, torch.int32, torch.uint8):
        if dtype == torch.int32:
            minv = -(1 << 31)
        elif dtype == torch.uint8:
            minv = 0
        else:
            minv = torch.iinfo(dtype).min
        return _ITERS[dtype], minv
    raise TypeError(f"unsupported dtype for gcd: {dtype}")


def _can_pack_int16(lhs, rhs, out):
    if lhs.dtype != torch.int16 or rhs.dtype != torch.int16 or out.dtype != torch.int16:
        return False
    numel = out.numel()
    if numel == 0 or numel % (2 * _INT16_PACK_BLOCK) != 0:
        return False
    if not (lhs.is_contiguous() and rhs.is_contiguous() and out.is_contiguous()):
        return False
    for t in (lhs, rhs, out):
        # view(int32) on an int16 tensor needs an even element offset and a
        # 4-byte aligned base address.
        if t.storage_offset() % 2 != 0 or t.data_ptr() % 4 != 0:
            return False
    return True


def _launch_gcd(lhs, rhs, out):
    numel = out.numel()
    if numel == 0:
        return out
    if out.dtype == torch.int64:
        block = _GCD_BLOCK
        grid = (triton.cdiv(numel, block),)
        gcd_kernel_64[grid](
            lhs,
            rhs,
            out,
            numel,
            ITERS=_ITERS_64,
            MINV=-(1 << 63),
            BLOCK=block,
            num_warps=8,
        )
        return out

    iters, minv = _kernel_meta(out.dtype)
    if _can_pack_int16(lhs, rhs, out):
        pairs = numel // 2
        grid = (pairs // _INT16_PACK_BLOCK,)
        # Flatten first: view(int32) requires an even last dimension, while a
        # contiguous tensor may legitimately have an odd last dim.
        gcd_kernel_16_packed[grid](
            lhs.reshape(-1).view(torch.int32),
            rhs.reshape(-1).view(torch.int32),
            out.reshape(-1).view(torch.int32),
            ITERS=iters,
            MINV=minv,
            BLOCK=_INT16_PACK_BLOCK,
            isCloseUnrollControl=True,
        )
        return out

    full = numel // _LEAN_BLOCK
    if full:
        gcd_kernel_32[(full,)](
            lhs,
            rhs,
            out,
            ITERS=iters,
            MINV=minv,
            BLOCK=_LEAN_BLOCK,
            isCloseUnrollControl=True,
        )
    done = full * _LEAN_BLOCK
    if done != numel:
        tail = numel - done
        grid = (triton.cdiv(tail, _LEAN_BLOCK),)
        gcd_kernel_32_masked[grid](
            lhs,
            rhs,
            out,
            done,
            numel,
            ITERS=iters,
            MINV=minv,
            BLOCK=_LEAN_BLOCK,
            isCloseUnrollControl=True,
        )
    return out


def gcd(self, other, *, out=None):
    logger.debug("GEMS_KUNLUNXIN GCD")
    numel = self.numel()
    if numel == 0 or other.numel() == 0:
        promoted_dtype = torch.promote_types(self.dtype, other.dtype)
        shape = torch.broadcast_shapes(self.shape, other.shape)
        result = torch.empty(shape, dtype=promoted_dtype, device=self.device)
        if out is None:
            return result
        out.copy_(result)
        return out

    # Same-dtype, same-shape contiguous operands are the common elementwise
    # path; skip broadcast/promotion bookkeeping.
    if (
        self.dtype == other.dtype
        and self.shape == other.shape
        and self.is_contiguous()
        and other.is_contiguous()
        and self.device == other.device
    ):
        if out is None:
            result = torch.empty_like(self)
            _launch_gcd(self, other, result)
            return result
        if (
            out.dtype == self.dtype
            and out.shape == self.shape
            and out.is_contiguous()
            and out.device == self.device
        ):
            _launch_gcd(self, other, out)
            return out

    lhs, rhs, promoted_dtype = _materialize_inputs(self, other)
    if (
        out is not None
        and out.dtype == promoted_dtype
        and out.shape == lhs.shape
        and out.is_contiguous()
        and out.device == lhs.device
    ):
        _launch_gcd(lhs, rhs, out)
        return out
    result = torch.empty_like(lhs, dtype=promoted_dtype)
    _launch_gcd(lhs, rhs, result)
    if out is None:
        return result
    out.copy_(result)
    return out


def gcd_out(lhs, rhs, *, out=None):
    logger.debug("GEMS_KUNLUNXIN GCD_OUT")
    if out is None:
        return gcd(lhs, rhs)
    return gcd(lhs, rhs, out=out)


def gcd_(A, B):
    logger.debug("GEMS_KUNLUNXIN GCD_")
    lhs, rhs, promoted_dtype = _materialize_inputs(A, B)
    if A.is_contiguous() and A.dtype == promoted_dtype:
        _launch_gcd(lhs, rhs, A)
        return A
    flat_out = torch.empty(lhs.numel(), dtype=promoted_dtype, device=A.device)
    _launch_gcd(lhs, rhs, flat_out)
    torch.ops.aten._copy_from(flat_out.view(A.shape), A, False)
    return A
