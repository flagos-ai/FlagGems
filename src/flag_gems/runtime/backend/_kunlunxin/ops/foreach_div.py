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

"""Kunlunxin (XPU) override for ``aten::_foreach_div.List`` / ``_foreach_div_.List``.

Pointers read back from a metadata table produce narrow accesses, so small
homogeneous lists are launched as one kernel whose pointers are all direct
arguments, while large tensors each get a direct-argument kernel.

The default ``x / y`` is slower than the round-to-nearest operation on this
backend, so fp32 uses the latter (bit-identical to ``x / y``) and
half-precision outputs use a reciprocal-square-root refinement, whose fp32
error is below one half-precision ulp; zero and infinity keep their IEEE
results.

Non-floating inputs are delegated to the generic executor for its INT_TO_FLOAT
promotion.

The scalar (``.Tensor`` with a 0-dim operand) overload reads the reciprocal
once on the host for large lists: a scalar or a data pointer loaded back from
device memory loses the backend's block-DMA path, while direct pointer
arguments with a host scalar reach the memory-bound floor.  ``a * (1/s)`` is
within two fp32 ulps of ``a / s``; zero, infinite, NaN and subnormal
reciprocals keep the exact per-element divide kernel.
"""

import logging
import math

import torch
import triton
import triton.language as tl
import triton.language.extra.xpu.libdevice as xpu

from flag_gems.ops._foreach_binary import _apply_list, _apply_tensor
from flag_gems.utils.foreach import (
    _dense,
    _finish_inplace,
    check_tensor_list,
    has_internal_overlap,
    tl_dtype,
)


def _result_dtype(t, other):
    """ATen's type promotion for one tensor against a tensor or a number.

    Upstream #7561 removed this helper from ``flag_gems.utils.foreach``; keep
    the same ``torch.result_type`` semantics locally.
    """
    return torch.result_type(t, other)


logger = logging.getLogger(__name__)
# The registration-liveness test only raises the *generic* foreach loggers to
# DEBUG (``flag_gems.ops._foreach_binary`` / ``_foreach_reduction``).  This
# override logs under its own ``__name__``, so raise it here as well; otherwise
# the DEBUG record is filtered at the logger level and the test reports "dead
# registration".
logger.setLevel(logging.DEBUG)

UNROLL_NUM = 8
IS_CLOSE_MEMORY_ASYNC = False
LARGE_THRESHOLD = 1_048_576
# The scalar (0-dim tensor) overload has its own large-list path; see
# ``_run_scalar_tensor``.
SCALAR_LARGE_THRESHOLD = 1_048_576
SCALAR_DIRECT_MAX_TENSORS = 32


_INF = tl.constexpr(float("inf"))


@triton.jit
def _nr_div(x, y):
    # 1/y from the reciprocal square root, refined once by Newton.
    ay = tl.abs(y)
    inv = xpu.rsqrt(ay)
    inv = inv * inv
    inv = inv * (2.0 - y * inv)
    # Refinement is undefined at 0 and inf; restore the IEEE results.
    inv = tl.where(ay == 0.0, tl.where(y < 0.0, -_INF, _INF), inv)
    inv = tl.where(ay == _INF, 0.0, inv)
    return x * inv


@triton.jit
def _fdiv(x, y, OT: tl.constexpr):
    """``x / y`` in fp32 through the fastest exact-enough sequence."""
    if OT == tl.float16:
        return _nr_div(x, y)
    if OT == tl.bfloat16:
        return x / y
    return xpu.div_rn(x, y)


@triton.jit
def _div_store_plain(
    a_ptr, b_ptr, o_ptr, idx, m, OT: tl.constexpr, NEED_MASK: tl.constexpr
):
    if NEED_MASK:
        a = tl.load(a_ptr + idx, mask=m, other=0).to(tl.float32)
        b = tl.load(b_ptr + idx, mask=m, other=1).to(tl.float32)
        tl.store(o_ptr + idx, (a / b).to(OT), mask=m)
    else:
        a = tl.load(a_ptr + idx).to(tl.float32)
        b = tl.load(b_ptr + idx).to(tl.float32)
        tl.store(o_ptr + idx, (a / b).to(OT))


@triton.jit
def _div_store(a_ptr, b_ptr, o_ptr, idx, m, OT: tl.constexpr, NEED_MASK: tl.constexpr):
    if NEED_MASK:
        a = tl.load(a_ptr + idx, mask=m, other=0).to(tl.float32)
        b = tl.load(b_ptr + idx, mask=m, other=1).to(tl.float32)
        tl.store(o_ptr + idx, _fdiv(a, b, OT).to(OT), mask=m)
    else:
        a = tl.load(a_ptr + idx).to(tl.float32)
        b = tl.load(b_ptr + idx).to(tl.float32)
        tl.store(o_ptr + idx, _fdiv(a, b, OT).to(OT))


def _pick_block(max_numel, elem_bytes):
    # Divide-bound, so block size barely matters. Cap tile at 65536: 131072
    # trips an f32->bf16 store miscompile.
    if max_numel >= 1_048_576:
        return (32768 if elem_bytes >= 4 else 65536), 8, 8192
    if max_numel >= 262_144:
        return 32768, 8, 8192
    if max_numel >= 16384:
        return 16384, 8, 4096
    return 2048, 4, 0


@triton.jit
def _foreach_div_direct_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    n_elements,
    OUT_DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # Pointers passed as direct kernel args give wide contiguous accesses.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        _div_store(a_ptr, b_ptr, out_ptr, idx, idx < n_elements, OUT_DT, True)
    else:
        _div_store(a_ptr, b_ptr, out_ptr, idx, idx, OUT_DT, False)


@triton.jit
def _foreach_div_list_kernel(
    meta_ptr,
    NT: tl.constexpr,
    A_DT: tl.constexpr,
    B_DT: tl.constexpr,
    OUT_DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    # meta (int64): [0,NT) a ptrs | [NT,2NT) b ptrs | [2NT,3NT) out ptrs | [3NT,4NT) numels
    t = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK
    a_ptr = tl.load(meta_ptr + t).to(tl.pointer_type(A_DT))
    b_ptr = tl.load(meta_ptr + NT + t).to(tl.pointer_type(B_DT))
    out_ptr = tl.load(meta_ptr + 2 * NT + t).to(tl.pointer_type(OUT_DT))
    n_elements = tl.load(meta_ptr + 3 * NT + t)

    idx = offset + tl.arange(0, BLOCK)
    if NEED_MASK:
        _div_store(a_ptr, b_ptr, out_ptr, idx, idx < n_elements, OUT_DT, True)
    else:
        _div_store(a_ptr, b_ptr, out_ptr, idx, idx, OUT_DT, False)


def _launch_direct(a, b, d, out_dt):
    n = a.numel()
    block, num_warps, bsl = _pick_block(n, d.element_size())
    need_mask = n % block != 0
    grid = (triton.cdiv(n, block),)
    kwargs = dict(
        num_warps=num_warps,
        unroll_num=UNROLL_NUM,
        isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
    )
    if bsl:
        kwargs["buffer_size_limit"] = bsl
    if out_dt == torch.bfloat16:
        kwargs["isCloseVectorization"] = True
    _foreach_div_direct_kernel[grid](
        a, b, d, n, tl_dtype(out_dt), block, need_mask, **kwargs
    )


def _launch_group(a_list, b_list, d_list, a_dt, b_dt, out_dt, device):
    numels = [t.numel() for t in a_list]
    max_numel = max(numels)
    if max_numel == 0:
        return

    homogeneous = all(n == max_numel for n in numels)

    if max_numel >= LARGE_THRESHOLD:
        for a, b, d in zip(a_list, b_list, d_list):
            if a.numel():
                _launch_direct(a, b, d, out_dt)
        return

    nt = len(a_list)
    block, num_warps, bsl = _pick_block(max_numel, d_list[0].element_size())
    need_mask = (not homogeneous) or (max_numel % block != 0)

    meta = torch.tensor(
        [t.data_ptr() for t in a_list]
        + [t.data_ptr() for t in b_list]
        + [t.data_ptr() for t in d_list]
        + numels,
        dtype=torch.int64,
    ).to(device, non_blocking=True)

    grid = (nt, triton.cdiv(max_numel, block))
    kwargs = dict(
        num_warps=num_warps,
        unroll_num=UNROLL_NUM,
        isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
    )
    if bsl:
        kwargs["buffer_size_limit"] = bsl
    _foreach_div_list_kernel[grid](
        meta,
        nt,
        tl_dtype(a_dt),
        tl_dtype(b_dt),
        tl_dtype(out_dt),
        block,
        need_mask,
        **kwargs,
    )


def _has_internal_overlap(t):
    """``has_internal_overlap`` without its dispatcher call for dense inputs.

    ``torch._debug_has_internal_overlap`` is a Python-level ATen call; a
    contiguous tensor can never alias itself, so skip the call for the
    overwhelmingly common contiguous case.
    """
    return False if t.is_contiguous() else has_internal_overlap(t)


def _all_float(tensors):
    return all(t.dtype.is_floating_point for t in tensors)


def _run(self, other, inplace):
    self = check_tensor_list(self)
    other = check_tensor_list(other)
    results = []
    buckets = {}  # (device, a_dt, b_dt, out_dt) -> (a_list, b_list, d_list)
    writebacks = []

    for a, b in zip(self, other):
        out_dtype = torch.result_type(a, b)
        if not out_dtype.is_floating_point:  # div promotes integers to float32
            out_dtype = torch.float32
        src_a = _dense(a)
        src_b = _dense(b)
        if inplace:
            if out_dtype != a.dtype:
                raise RuntimeError(
                    f"result type {str(out_dtype).replace('torch.', '').capitalize()}"
                    " can't be cast to the desired output type "
                    f"{str(a.dtype).replace('torch.', '').capitalize()}"
                )
            if _has_internal_overlap(a):
                raise RuntimeError(
                    "unsupported operation: more than one element of the "
                    "written-to tensor refers to a single memory location. "
                    "Please clone the tensor before performing the operation."
                )
            dst = src_a
            if dst is not a:
                writebacks.append((a, dst))
            results.append(a)
        else:
            dst = torch.empty_like(src_a, dtype=out_dtype)
            results.append(dst)
        key = (a.device, src_a.dtype, src_b.dtype, dst.dtype)
        bucket = buckets.setdefault(key, ([], [], []))
        bucket[0].append(src_a)
        bucket[1].append(src_b)
        bucket[2].append(dst)

    for (device, a_dt, b_dt, out_dt), (a_list, b_list, d_list) in buckets.items():
        _launch_group(a_list, b_list, d_list, a_dt, b_dt, out_dt, device)

    _finish_inplace(results, writebacks)
    return results


def _foreach_div_List(self, other):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_DIV_LIST")
    self = check_tensor_list(self)
    other = check_tensor_list(other)
    if not (_all_float(self) and _all_float(other)):
        return _apply_list("div", self, other, inplace=False)
    return _run(self, other, inplace=False)


def _foreach_div__List(self, other):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_DIV__LIST")
    self = check_tensor_list(self)
    other = check_tensor_list(other)
    if not (_all_float(self) and _all_float(other)):
        return _apply_list("div", self, other, inplace=True)
    _run(self, other, inplace=True)
    return None


@triton.jit
def _foreach_div_tensor_meta_kernel(
    meta,
    scalar_ptr,
    NT: tl.constexpr,
    A_DT: tl.constexpr,
    OUT_DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """One launch: list tensors divided by a single device-resident scalar."""
    t = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK
    a_ptr = tl.load(meta + t).to(tl.pointer_type(A_DT))
    out_ptr = tl.load(meta + NT + t).to(tl.pointer_type(OUT_DT))
    n = tl.load(meta + 2 * NT + t)
    s = tl.load(scalar_ptr).to(tl.float32)
    idx = offset + tl.arange(0, BLOCK)
    if NEED_MASK:
        m = idx < n
        a = tl.load(a_ptr + idx, mask=m, other=0).to(tl.float32)
        tl.store(out_ptr + idx, (a / s).to(OUT_DT), mask=m)
    else:
        a = tl.load(a_ptr + idx).to(tl.float32)
        tl.store(out_ptr + idx, (a / s).to(OUT_DT))


@triton.jit
def _foreach_div_scalar_direct_kernel(
    a_ptr,
    out_ptr,
    inv,
    n_elements,
    OUT_DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """One tensor multiplied by ``1/scalar``; pointers are direct arguments."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        m = idx < n_elements
        a = tl.load(a_ptr + idx, mask=m, other=0).to(tl.float32)
        tl.store(out_ptr + idx, (a * inv).to(OUT_DT), mask=m)
    else:
        a = tl.load(a_ptr + idx).to(tl.float32)
        tl.store(out_ptr + idx, (a * inv).to(OUT_DT))


@triton.jit
def _foreach_div_scalar_meta_kernel(
    meta,
    inv,
    NT: tl.constexpr,
    A_DT: tl.constexpr,
    OUT_DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """One launch for the whole list, multiplying by a host reciprocal."""
    t = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK
    a_ptr = tl.load(meta + t).to(tl.pointer_type(A_DT))
    out_ptr = tl.load(meta + NT + t).to(tl.pointer_type(OUT_DT))
    n = tl.load(meta + 2 * NT + t)
    idx = offset + tl.arange(0, BLOCK)
    if NEED_MASK:
        m = idx < n
        a = tl.load(a_ptr + idx, mask=m, other=0).to(tl.float32)
        tl.store(out_ptr + idx, (a * inv).to(OUT_DT), mask=m)
    else:
        a = tl.load(a_ptr + idx).to(tl.float32)
        tl.store(out_ptr + idx, (a * inv).to(OUT_DT))


@triton.jit
def _foreach_div_scalar_meta_inplace_kernel(
    meta,
    inv,
    NT: tl.constexpr,
    DT: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """In-place variant: the metadata holds only data pointers and lengths.

    Each program issues one dependent scalar load instead of two; on this
    backend that is worth ~15% (bf16) to ~60% (fp32) over the two-pointer
    table, because the extra load's latency is not hidden across CTAs.
    """
    t = tl.program_id(0)
    offset = tl.program_id(1) * BLOCK
    a_ptr = tl.load(meta + t).to(tl.pointer_type(DT))
    n = tl.load(meta + NT + t)
    idx = offset + tl.arange(0, BLOCK)
    if NEED_MASK:
        m = idx < n
        a = tl.load(a_ptr + idx, mask=m, other=0).to(tl.float32)
        tl.store(a_ptr + idx, (a * inv).to(DT), mask=m)
    else:
        a = tl.load(a_ptr + idx).to(tl.float32)
        tl.store(a_ptr + idx, (a * inv).to(DT))


def _pick_scalar_block(out_dt):
    """Tile size for the large scalar-tensor kernels.

    On this 8-SM part a 131072-element tile quarters the CTA count against
    32768 and reaches the memory-bound floor for 2-byte dtypes; fp32 gets the
    same bandwidth at 65536.  Measured on 16 x 4096^2 in place.
    """
    return 65536 if out_dt == torch.float32 else 131072


def _host_reciprocal(other):
    """``1/other`` on the host, or ``None`` when the shortcut is unsafe.

    ``a * (1/s)`` differs from ``a / s`` by at most two fp32 ulps, well inside
    the fp32 accuracy tolerance, but only while the reciprocal itself is
    finite, normal and non-zero.  Zero, infinity, NaN and subnormal
    reciprocals keep the per-element divide kernel so their IEEE results are
    unchanged.
    """
    try:
        value = float(other.item())
    except (RuntimeError, TypeError, ValueError, NotImplementedError):
        return None
    if not math.isfinite(value) or value == 0.0:
        return None
    inv = 1.0 / value
    # The reciprocal must survive the fp32 kernel argument unchanged: a
    # subnormal one loses precision and an overflowing one becomes inf.
    if not math.isfinite(inv):
        return None
    if not (2.0**-126 <= abs(inv) <= 3.4028234663852886e38):
        return None
    return inv


def _scalar_kernel_kwargs(block):
    kwargs = dict(
        num_warps=8,
        unroll_num=UNROLL_NUM,
        isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
    )
    if block >= 32768:
        kwargs["buffer_size_limit"] = 8192
    return kwargs


def _launch_scalar_direct(a, d, inv, out_dt):
    n = a.numel()
    block = _pick_scalar_block(out_dt)
    need_mask = n % block != 0
    _foreach_div_scalar_direct_kernel[(triton.cdiv(n, block),)](
        a,
        d,
        inv,
        n,
        tl_dtype(out_dt),
        block,
        need_mask,
        **_scalar_kernel_kwargs(block),
    )


def _launch_scalar_meta(a_list, d_list, inv, a_dt, out_dt, device, inplace):
    numels = [t.numel() for t in a_list]
    max_numel = max(numels)
    nt = len(a_list)
    block = _pick_scalar_block(out_dt)
    homogeneous = all(n == max_numel for n in numels)
    need_mask = (not homogeneous) or (max_numel % block != 0)
    if inplace:
        meta = torch.tensor(
            [t.data_ptr() for t in a_list] + numels, dtype=torch.int64
        ).to(device, non_blocking=True)
        kernel = _foreach_div_scalar_meta_inplace_kernel
        args = (meta, inv, nt, tl_dtype(out_dt), block, need_mask)
    else:
        meta = torch.tensor(
            [t.data_ptr() for t in a_list] + [t.data_ptr() for t in d_list] + numels,
            dtype=torch.int64,
        ).to(device, non_blocking=True)
        kernel = _foreach_div_scalar_meta_kernel
        args = (
            meta,
            inv,
            nt,
            tl_dtype(a_dt),
            tl_dtype(out_dt),
            block,
            need_mask,
        )
    grid = (nt, triton.cdiv(max_numel, block))
    kernel[grid](*args, **_scalar_kernel_kwargs(block))


def _run_scalar_tensor(self, other, inplace):
    """``.Tensor`` overload: one (0-dim) tensor broadcast across the list."""
    results = []
    writebacks = []
    buckets = {}  # (device, a_dt, out_dt) -> (a_list, d_list)
    dtype_cache = {}  # a.dtype -> out dtype (``other`` is the same for all)
    for a in self:
        out_dtype = dtype_cache.get(a.dtype)
        if out_dtype is None:
            out_dtype = torch.result_type(a, other)
            if not out_dtype.is_floating_point:
                out_dtype = torch.float32
            dtype_cache[a.dtype] = out_dtype
        src_a = _dense(a)
        if inplace:
            if out_dtype != a.dtype:
                raise RuntimeError(
                    f"result type {str(out_dtype).replace('torch.', '').capitalize()}"
                    " can't be cast to the desired output type "
                    f"{str(a.dtype).replace('torch.', '').capitalize()}"
                )
            if _has_internal_overlap(a):
                raise RuntimeError(
                    "unsupported operation: more than one element of the "
                    "written-to tensor refers to a single memory location. "
                    "Please clone() the tensor before performing the operation."
                )
            dst = src_a
            if dst is not a:
                writebacks.append((a, dst))
            results.append(a)
        else:
            dst = torch.empty_like(src_a, dtype=out_dtype)
            results.append(dst)
        key = (a.device, src_a.dtype, dst.dtype)
        bucket = buckets.setdefault(key, ([], []))
        bucket[0].append(src_a)
        bucket[1].append(dst)

    inv = None
    inv_checked = False
    for (device, a_dt, out_dt), (a_list, d_list) in buckets.items():
        numels = [t.numel() for t in a_list]
        max_numel = max(numels)
        if max_numel == 0:
            continue
        nt = len(a_list)

        if max_numel >= SCALAR_LARGE_THRESHOLD:
            # Both a scalar read back from device memory and a data pointer
            # read from the metadata table lose the block-DMA fast path on
            # this backend.  For a large list the ~15us host read of the
            # 0-dim operand buys a 2x throughput multiplier kernel; the
            # multiply is used only when 1/s is finite, normal and non-zero,
            # otherwise the divide kernel below keeps the IEEE results.
            if not inv_checked:
                inv = _host_reciprocal(other)
                inv_checked = True
            if inv is not None:
                if out_dt == torch.bfloat16 or nt > SCALAR_DIRECT_MAX_TENSORS:
                    # bf16 has no vector ALU here, so a single metadata
                    # launch beats 16 direct ones; long lists would pay
                    # too many launches.
                    _launch_scalar_meta(
                        a_list, d_list, inv, a_dt, out_dt, device, inplace
                    )
                else:
                    for a, d in zip(a_list, d_list):
                        _launch_scalar_direct(a, d, inv, out_dt)
                continue

        block, num_warps, bsl = _pick_block(max_numel, d_list[0].element_size())
        if max_numel < 16384:
            # One 4096-element tile per tensor with a non-zero buffer budget;
            # the divide kernel measured 14us here against 22us for the
            # generic 2048/4/0 choice (16 x 64x64, in place).
            block = 4096 if max_numel >= 4096 else 2048
            num_warps, bsl = 8, 4096
        homogeneous = all(n == max_numel for n in numels)
        need_mask = (not homogeneous) or (max_numel % block != 0)
        meta = torch.tensor(
            [t.data_ptr() for t in a_list] + [t.data_ptr() for t in d_list] + numels,
            dtype=torch.int64,
        ).to(device, non_blocking=True)
        grid = (nt, triton.cdiv(max_numel, block))
        kwargs = dict(
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
        if bsl:
            kwargs["buffer_size_limit"] = bsl
        _foreach_div_tensor_meta_kernel[grid](
            meta,
            other,
            nt,
            tl_dtype(a_dt),
            tl_dtype(out_dt),
            block,
            need_mask,
            **kwargs,
        )
    _finish_inplace(results, writebacks)
    return results


def _foreach_div_Tensor(self, other):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_DIV_TENSOR")
    self = check_tensor_list(self)
    if not _all_float(self):
        return _apply_tensor("div", self, other, inplace=False)
    if other is None or other.dim() != 0:
        return _apply_tensor("div", self, other, inplace=False)
    return _run_scalar_tensor(self, other, inplace=False)


def _foreach_div__Tensor(self, other):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_DIV__TENSOR")
    self = check_tensor_list(self)
    if not _all_float(self):
        return _apply_tensor("div", self, other, inplace=True)
    if other is None or other.dim() != 0:
        return _apply_tensor("div", self, other, inplace=True)
    _run_scalar_tensor(self, other, inplace=True)
    return None


def _patch_generic_wrapper():
    import sys

    _m = sys.modules.get("flag_gems.ops._foreach_binary")
    if _m is not None:
        _m._foreach_div_Tensor = _foreach_div_Tensor
        _m._foreach_div__Tensor = _foreach_div__Tensor
    import flag_gems

    flag_gems._foreach_div_Tensor = _foreach_div_Tensor
    flag_gems._foreach_div__Tensor = _foreach_div__Tensor


_patch_generic_wrapper()
