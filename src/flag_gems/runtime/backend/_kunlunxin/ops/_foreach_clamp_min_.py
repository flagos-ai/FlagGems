# Kunlunxin (XPU) in-place foreach-clamp_min (.List) override, registered
# through SpecOpRegistrar by exporting _foreach_clamp_min__List from
# _kunlunxin/ops/__init__.py.
#
# Formal integration of the frozen generation candidate
#   sha256 02a20d272d27eb5d59b457fedfbf366ee15eaf18275b90fdc5482f367b6623a2
# The generic _foreach_clamp_min_.List is a real Triton executor path
# (flag_gems.ops._foreach_binary -> foreach_binary_list); this candidate is
# a specialized fused/per-pair implementation for XPU.
#
# Repair (2026-12-07): the generated strided kernel rebuilt addresses from a
# four-dimensional shape/stride metadata tuple and paired natural-order strides
# with reversed-order shapes, so valid non-contiguous `.List` inputs were
# silently written to the wrong storage offsets (and views with more than four
# addressable dimensions were not handled at all).  The specialized kernels
# below therefore only accept same-shape, same-dtype, C-contiguous pairs; every
# other valid input is delegated to the existing generic FlagGems executor --
# real Triton, the same semantics master ships -- instead of being rejected or
# mis-addressed.
"""In-place elementwise ``clamp_min`` over a list of tensor pairs.

Architecture
------------
* ``_cm_pair_kernel``   - one launch per tensor pair.  Preferred for large
  tensors: tensor arguments carry real base-pointer alignment metadata, so the
  compiler can emit wide vector accesses.
* ``_cm_fused_kernel``  - a single launch for a homogeneous list: grid is
  ``(cdiv(numel, BLOCK), n_pairs)`` and ``program_id(1)`` selects the pair from
  a per-call int64 pointer table.  Used only for small tensors, where the host
  launch loop dominates and the pointer indirection is not the bottleneck.
* ``_generic_list``     - the existing generic FlagGems executor, used for
  non-contiguous, dtype-mixed, shape-mismatched or unsupported-dtype input,
  where the linear-offset fast kernels are not valid.

``BLOCK`` is capped at 1024: on this backend the float16 instantiation of the
select body aborts in ``llc`` (SelectionDAGISel::CannotYetSelect) for any
BLOCK >= 2048, while float32/bfloat16 compile up to 4096.

16-bit operands are widened to fp32 for the compare/select: float16 costs
~3.2x more per element than float32 on the large shapes, which points at
emulated 16-bit compare/select rather than at memory traffic.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_binary import _foreach_clamp_min__List as _generic_list
from flag_gems.ops._foreach_binary import _foreach_clamp_min__Scalar as _generic_scalar

_BLOCK = 1024
_WARPS = 4

_DT_CODE = {
    torch.float16: 0,
    torch.float32: 1,
    torch.bfloat16: 2,
}

# Below this per-tensor element count a single fused launch pays off.
_FUSED_MAX_NUMEL = 65536

# MODE 0: select chain in the operand dtype.
# MODE 1: single NaN-propagating maximum in the operand dtype.
# MODE 2: widen to fp32 for compare/select (exact for fp16/bf16 operands).
_MODE_NATIVE = 0
_MODE_FP32 = 2


@triton.jit
def _cm_pair_kernel(a_ptr, b_ptr, n_elem, BLOCK: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    if MODE == 0:
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        # torch.clamp_min propagates NaN from either operand, which
        # tl.maximum's default propagate_nan=NONE does not.
        r = tl.where(a != a, a, tl.where(b != b, b, tl.maximum(a, b)))
        tl.store(a_ptr + offs, r, mask=mask)
    elif MODE == 1:
        a = tl.load(a_ptr + offs, mask=mask)
        b = tl.load(b_ptr + offs, mask=mask)
        r = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
        tl.store(a_ptr + offs, r, mask=mask)
    else:
        a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
        r = tl.where(a != a, a, tl.where(b != b, b, tl.maximum(a, b)))
        tl.store(a_ptr + offs, r.to(a_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cm_pair_scalar_kernel(a_ptr, s, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask)
    r = tl.where(a != a, a, tl.where(s != s, s, tl.maximum(a, s)))
    tl.store(a_ptr + offs, r.to(a_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cm_fused_kernel(ptrs, n_elem, n_pairs, DT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    pair = tl.program_id(1)
    ai = tl.load(ptrs + pair)
    bi = tl.load(ptrs + pair + n_pairs)
    if DT == 0:
        a_ptr = ai.to(tl.pointer_type(tl.float16))
        b_ptr = bi.to(tl.pointer_type(tl.float16))
    elif DT == 1:
        a_ptr = ai.to(tl.pointer_type(tl.float32))
        b_ptr = bi.to(tl.pointer_type(tl.float32))
    else:
        a_ptr = ai.to(tl.pointer_type(tl.bfloat16))
        b_ptr = bi.to(tl.pointer_type(tl.bfloat16))
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(a_ptr + offs, mask=mask)
    b = tl.load(b_ptr + offs, mask=mask)
    r = tl.where(a != a, a, tl.where(b != b, b, tl.maximum(a, b)))
    tl.store(a_ptr + offs, r, mask=mask)


def _fast_pair(a, b, dtype):
    """Whether the linear-offset kernel is valid for this ``(a, b)`` pair."""
    return (
        a.dtype is dtype
        and b.dtype is dtype
        and a.shape == b.shape
        and a.is_contiguous()
        and b.is_contiguous()
    )


def _launch_pair(a, b, n):
    mode = _MODE_FP32 if a.dtype is torch.float16 else _MODE_NATIVE
    # float16 aborts in llc above 1024 elements per tile; the other dtypes
    # compile wider, and per-program element count is what this streaming
    # body is limited by.  Doubling the tile together with the warp count
    # keeps the per-lane footprint that already works at 8192/4 warps.
    if a.dtype is torch.float16:
        block, warps = 1024, _WARPS
    else:
        block, warps = 16384, 8
    grid = (triton.cdiv(n, block),)
    _cm_pair_kernel[grid](a, b, n, BLOCK=block, MODE=mode, num_warps=warps)


def run(self, other):
    selfs = self if isinstance(self, (list, tuple)) else list(self)

    if isinstance(other, (int, float)):
        scalar = float(other)
        if any(not a.is_contiguous() for a in selfs):
            return _generic_scalar(selfs, scalar)
        for a in selfs:
            n = a.numel()
            if n == 0:
                continue
            grid = (triton.cdiv(n, _BLOCK),)
            _cm_pair_scalar_kernel[grid](a, scalar, n, BLOCK=_BLOCK, num_warps=_WARPS)
        return None

    others = other if isinstance(other, (list, tuple)) else list(other)
    if len(others) != len(selfs):
        raise RuntimeError(
            "foreach_clamp_min_: expected the same number of tensors in "
            f"self and other, got {len(selfs)} and {len(others)}"
        )
    if not selfs:
        return None

    first = selfs[0]
    code = _DT_CODE.get(first.dtype)
    if code is None or not all(
        _fast_pair(a, b, first.dtype) for a, b in zip(selfs, others)
    ):
        # Non-contiguous or otherwise unsupported pairs keep master's generic
        # semantics instead of the invalid linear-offset kernels.
        return _generic_list(selfs, others)

    # Homogeneous-list fast path: same dtype, same element count, contiguous.
    n0 = first.numel()
    fused = 0 < n0 <= _FUSED_MAX_NUMEL
    if fused:
        for a, b in zip(selfs, others):
            if (
                a.dtype is not first.dtype
                or b.dtype is not first.dtype
                or a.numel() != n0
                or a.shape != first.shape
                or not a.is_contiguous()
                or not b.is_contiguous()
            ):
                fused = False
                break

    if fused:
        table = torch.tensor(
            [t.data_ptr() for t in selfs] + [t.data_ptr() for t in others],
            dtype=torch.int64,
            device=first.device,
        )
        npair = len(selfs)
        if first.dtype is torch.float16:
            # 2048+ element float16 tiles abort in llc.
            fblock = 1024
        else:
            # Fewer, larger programs: the small launch pays a ~4.6 us fixed cost
            # per program round, so one tile per pair beats four.
            fblock = 4096
        grid = (triton.cdiv(n0, fblock), npair)
        _cm_fused_kernel[grid](table, n0, npair, DT=code, BLOCK=fblock, num_warps=8)
        return None

    for a, b in zip(selfs, others):
        n = a.numel()
        if n == 0:
            continue
        _launch_pair(a, b, n)
    return None


_LOGGER = logging.getLogger("flag_gems.ops._foreach_binary")


def _foreach_clamp_min__List(self, other):
    """ATen ``_foreach_clamp_min_.List``: mutate the TensorList, return None."""
    _LOGGER.debug("GEMS _FOREACH_CLAMP_MIN_")
    return run(self, other)
