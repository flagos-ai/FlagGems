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

"""XPU override for ``aten::_foreach_expm1`` / ``aten::_foreach_expm1_``.

A homogeneous list -- one device, one dtype (fp16/bf16/fp32), every tensor
dense/flat-addressable, no internal overlap, all with the same power-of-two
element count -- is processed by one unmasked 2D-grid kernel: without a mask
the loads and stores become wide contiguous accesses.  Everything else goes
through the shared ``foreach_unary``.

An integral or bool input is promoted to its ATen result dtype before the
kernel runs, so the kernel is handed a floating dtype rather than converting
inside the launch; the promoted result matches the CPU reference, which the
converting form does not on this backend.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.ops._foreach_unary import UNARY_OPS
from flag_gems.utils.foreach import (
    check_dtype_supported,
    check_tensor_list,
    foreach_unary,
    has_internal_overlap,
    int_to_float,
    is_flat_addressable,
    tl_dtype,
)

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _expm1_fast(x):
    return tl.exp(x.to(tl.float32)) - 1.0


@triton.jit
def _foreach_expm1_unmasked_kernel(
    meta_ptr,
    NT: tl.constexpr,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    ptr = tl.load(meta_ptr + t).to(tl.pointer_type(DT))
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(ptr + idx)
    tl.store(ptr + idx, _expm1_fast(x).to(DT))


def _pick_block(n_elements):
    if n_elements >= 65_536:
        return 65_536, 32
    if n_elements >= 16_384:
        return 16_384, 16
    if n_elements >= 4_096:
        return 4_096, 8
    if n_elements >= 1_024:
        return 1_024, 4
    return 128, 4


_META_CACHE_MAX = 8
_meta_cache: dict = {}


def _meta_for(tensors, device):
    """Device-side pointer table for one TensorList.

    The table is a pure function of the tensor addresses, so a repeated call on
    the same list can reuse it instead of re-staging it over PCIe every time.
    """
    key = (device, tuple(t.data_ptr() for t in tensors))
    meta = _meta_cache.get(key)
    if meta is not None:
        return meta
    meta = torch.tensor([t.data_ptr() for t in tensors], dtype=torch.int64).to(
        device, non_blocking=True
    )
    if len(_meta_cache) >= _META_CACHE_MAX:
        _meta_cache.clear()
    _meta_cache[key] = meta
    return meta


def _launch_fast(tensors, dtype, device):
    n_elements = tensors[0].numel()
    block, num_warps = _pick_block(n_elements)
    if n_elements % block != 0:
        return False
    meta = _meta_for(tensors, device)
    grid = (len(tensors), n_elements // block)
    _foreach_expm1_unmasked_kernel[grid](
        meta,
        len(tensors),
        tl_dtype(dtype),
        block,
        num_warps=num_warps,
        unroll_num=16,
        buffer_size_limit=8192,
        isCloseMemoryAsync=False,
    )
    return True


def _try_fast(tensors):
    if not tensors:
        return False
    first = tensors[0]
    dtype = first.dtype
    if dtype not in _FAST_DTYPES:
        return False
    device = first.device
    n_elements = first.numel()
    if n_elements < 128:
        return False
    for t in tensors:
        if t.dtype != dtype or t.device != device:
            return False
        if t.numel() != n_elements:
            return False
        if not is_flat_addressable(t):
            return False
        if has_internal_overlap(t):
            return False
    return _launch_fast(tensors, dtype, device)


def _promoted(tensors, allowed):
    """Inputs cast to their ATen result dtype, refusals kept on the input dtype."""
    for t in tensors:
        check_dtype_supported(t.dtype, allowed)
    return [
        t if t.dtype == int_to_float(t.dtype) else t.to(int_to_float(t.dtype))
        for t in tensors
    ]


_STRIDED_BLOCK = 512
_STRIDED_WARPS = 4

# Regime split: small tensors are launch-overhead dominated, large ones are
# per-element bound and prefer a wide block with more elements per thread.
_LARGE_MIN_N = 1 << 20
_SMALL_BLOCK = 4096
_SMALL_WARPS = 8
# The three dtypes have different block optima, measured per dtype: float32
# prefers 8192 (5.978 ms versus 6.048 at 16384) and both 16-bit dtypes prefer
# 16384 (3.463/5.907 ms versus 3.481/5.958 at 32768), consistent with the 16-bit
# payload halving the register footprint per element.
_LARGE_BLOCK = 8192
_LARGE_BLOCK_WIDE = 16384
_LARGE_WARPS = 16
_WIDE_DTYPES = (torch.float16, torch.bfloat16)

# Fixed arity of the fused small-tensor launch; longer lists are chunked.
_FUSE_WIDTH = 16

_PASSTHROUGH_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


@triton.jit
def _expm1_block(x_ptr, y_ptr, n, pid, BLOCK: tl.constexpr):
    """expm1 over one block: unmasked when full, masked for the tail block."""
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    out_ty = y_ptr.dtype.element_ty
    if (pid + 1) * BLOCK <= n:
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        x = tl.load(x_ptr + offs)
        y = libdevice.expm1(x.to(tl.float32))
        tl.store(y_ptr + offs, y.to(out_ty))
    else:
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask, other=0)
        y = libdevice.expm1(x.to(tl.float32))
        tl.store(y_ptr + offs, y.to(out_ty), mask=mask)


@triton.jit
def _expm1_flat_small(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    _expm1_block(x_ptr, y_ptr, n, tl.program_id(0), BLOCK)


@triton.jit
def _expm1_flat_large(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    _expm1_block(x_ptr, y_ptr, n, tl.program_id(0), BLOCK)


@triton.jit
def _pick16(t, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15):
    v = v0
    v = tl.where(t == 1, v1, v)
    v = tl.where(t == 2, v2, v)
    v = tl.where(t == 3, v3, v)
    v = tl.where(t == 4, v4, v)
    v = tl.where(t == 5, v5, v)
    v = tl.where(t == 6, v6, v)
    v = tl.where(t == 7, v7, v)
    v = tl.where(t == 8, v8, v)
    v = tl.where(t == 9, v9, v)
    v = tl.where(t == 10, v10, v)
    v = tl.where(t == 11, v11, v)
    v = tl.where(t == 12, v12, v)
    v = tl.where(t == 13, v13, v)
    v = tl.where(t == 14, v14, v)
    v = tl.where(t == 15, v15, v)
    return v


@triton.jit
def _expm1_fused_small(
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    x8,
    x9,
    x10,
    x11,
    x12,
    x13,
    x14,
    x15,
    y0,
    y1,
    y2,
    y3,
    y4,
    y5,
    y6,
    y7,
    y8,
    y9,
    y10,
    y11,
    y12,
    y13,
    y14,
    y15,
    n,
    BLOCK: tl.constexpr,
    DT: tl.constexpr,
):
    """One launch for a group of equal-size contiguous tensors.

    ``program_id(1)`` selects which list member this program serves, so no
    device-side pointer table is needed; unused slots are never selected.
    """
    t = tl.program_id(1)
    xa = _pick16(
        t, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15
    )
    ya = _pick16(
        t, y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10, y11, y12, y13, y14, y15
    )
    _expm1_block(
        tl.cast(xa, tl.pointer_type(DT)),
        tl.cast(ya, tl.pointer_type(DT)),
        n,
        tl.program_id(0),
        BLOCK,
    )


@triton.jit
def _expm1_strided_kernel(x_ptr, y_ptr, meta_ptr, n, rank, BLOCK: tl.constexpr):
    """meta_ptr holds [dims..., divisors..., strides...] as int64, length 3*rank."""
    pid = tl.program_id(0)
    lin = pid * BLOCK + tl.arange(0, BLOCK)
    mask = lin < n
    lin64 = lin.to(tl.int64)
    off = tl.zeros([BLOCK], dtype=tl.int64)
    for d in range(rank):
        dim = tl.load(meta_ptr + d)
        div = tl.load(meta_ptr + rank + d)
        strd = tl.load(meta_ptr + 2 * rank + d)
        off += ((lin64 // div) % dim) * strd
    x = tl.load(x_ptr + off, mask=mask, other=0)
    y = libdevice.expm1(x.to(tl.float32))
    # ``dst`` is freshly allocated and contiguous, so its element order is the
    # logical flat index ``lin``; ``off`` addresses the strided input only.
    tl.store(y_ptr + lin, y.to(y_ptr.dtype.element_ty), mask=mask)


_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
}


def _output_dtype(dtype):
    if dtype.is_complex:
        raise RuntimeError(
            "_foreach_expm1 is not implemented for complex tensors on this backend"
        )
    if dtype in _PASSTHROUGH_DTYPES:
        return dtype
    # Integral, bool and (unsupported) float64 inputs promote to float32, which
    # is what aten::_foreach_expm1 returns for them here.
    return torch.float32


def _collapse(shape, strides):
    """Drop unit dims and merge adjacent dims that form a dense inner block.

    A pair (outer stride ``sa``, inner (size ``n``, stride ``sb``)) merges only
    when ``sa == sb * n``; the merged block then keeps the inner stride ``sb``.
    """
    dims = []
    strds = []
    for size, stride in zip(shape, strides):
        if size == 1:
            continue
        if dims and strds[-1] == stride * size:
            dims[-1] *= size
            strds[-1] = stride
        else:
            dims.append(size)
            strds.append(stride)
    if not dims:
        return [1], [0]
    return dims, strds


def _launch_flat(src, dst, n):
    if n >= _LARGE_MIN_N:
        block = _LARGE_BLOCK_WIDE if src.dtype in _WIDE_DTYPES else _LARGE_BLOCK
        grid = ((n + block - 1) // block,)
        _expm1_flat_large[grid](src, dst, n, BLOCK=block, num_warps=_LARGE_WARPS)
    else:
        grid = ((n + _SMALL_BLOCK - 1) // _SMALL_BLOCK,)
        _expm1_flat_small[grid](src, dst, n, BLOCK=_SMALL_BLOCK, num_warps=_SMALL_WARPS)


def _launch_strided(src, dst, n):
    dims, strds = _collapse(src.shape, src.stride())
    divisors = []
    acc = 1
    for size in reversed(dims):
        divisors.append(acc)
        acc *= size
    divisors.reverse()
    meta = torch.tensor(dims + divisors + strds, dtype=torch.int64, device=src.device)
    grid = ((n + _STRIDED_BLOCK - 1) // _STRIDED_BLOCK,)
    _expm1_strided_kernel[grid](
        src,
        dst,
        meta,
        n,
        len(dims),
        BLOCK=_STRIDED_BLOCK,
        num_warps=_STRIDED_WARPS,
    )


def _launch_fused_small(xs, ys, n, dt_tl):
    """Serve one chunk of equal-size contiguous tensors with a single launch."""
    width = len(xs)
    pad_x = xs[0]
    pad_y = ys[0]
    gx = xs + [pad_x] * (_FUSE_WIDTH - width)
    gy = ys + [pad_y] * (_FUSE_WIDTH - width)
    grid = ((n + _SMALL_BLOCK - 1) // _SMALL_BLOCK, width)
    _expm1_fused_small[grid](
        *gx, *gy, n, BLOCK=_SMALL_BLOCK, DT=dt_tl, num_warps=_SMALL_WARPS
    )


def _foreach_expm1_candidate_run(self):
    tensors = self if type(self) is list else list(self)
    if not tensors:
        raise RuntimeError("Tensor list must have at least one tensor.")

    # Fused small-tensor path: one pass that validates the list, allocates the
    # outputs and collects both address lists; a mismatch simply falls through
    # to the general path, which re-allocates.
    if len(tensors) > 1:
        head = tensors[0]
        n = head.numel()
        dt_tl = _TL_DTYPE.get(head.dtype)
        if dt_tl is not None and 0 < n < _LARGE_MIN_N:
            xs = []
            ys = []
            outs = []
            uniform = True
            for src in tensors:
                if (
                    src.dtype is not head.dtype
                    or src.numel() != n
                    or not src.is_contiguous()
                ):
                    uniform = False
                    break
                dst = torch.empty_like(src)
                outs.append(dst)
                xs.append(src.data_ptr())
                ys.append(dst.data_ptr())
            if uniform:
                for start in range(0, len(tensors), _FUSE_WIDTH):
                    stop = start + _FUSE_WIDTH
                    _launch_fused_small(xs[start:stop], ys[start:stop], n, dt_tl)
                return outs

    # General path: per-tensor launch, or the strided kernel for views, with the
    # promoted output dtype where the reference promotes integral/bool inputs.
    outs = []
    for src in tensors:
        odtype = _output_dtype(src.dtype)
        # Outputs are always contiguous (the strided kernel writes logical
        # order); empty_like preserves layout, so only use it for contiguous
        # inputs, where it is also the cheaper allocation form.
        if odtype == src.dtype and src.is_contiguous():
            dst = torch.empty_like(src)
        else:
            dst = torch.empty(src.shape, dtype=odtype, device=src.device)
        n = src.numel()
        if n:
            if src.is_contiguous():
                _launch_flat(src, dst, n)
            else:
                _launch_strided(src, dst, n)
        outs.append(dst)
    return outs


def _foreach_expm1(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_EXPM1")
    op = UNARY_OPS["expm1"]
    tensors = check_tensor_list(self)
    # The candidate covers the floating (fp16/fp32/bf16) and promoted
    # integral/bool functional path.  Master's complex64/128 and float64
    # contract stays on the shared executor: the candidate intentionally
    # rejects complex and would promote float64 to float32.
    if any(t.dtype.is_complex or t.dtype == torch.float64 for t in tensors):
        return foreach_unary(
            _promoted(tensors, op.allowed),
            _expm1_fast,
            complex_fn=op.complex_fn,
            out_dtype_fn=op.out_dtype_fn,
            allowed_dtypes=op.allowed,
        )
    return _foreach_expm1_candidate_run(tensors)


def _foreach_expm1_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_EXPM1_")
    tensors = check_tensor_list(self)
    if _try_fast(tensors):
        return None
    op = UNARY_OPS["expm1"]
    foreach_unary(
        tensors,
        _expm1_fast,
        complex_fn=op.complex_fn,
        out_dtype_fn=op.out_dtype_fn,
        inplace=True,
        allowed_dtypes=op.allowed,
    )
    return None
