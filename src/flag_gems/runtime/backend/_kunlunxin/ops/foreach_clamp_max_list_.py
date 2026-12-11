# Kunlunxin (XPU) override of the in-place paired ``_foreach_clamp_max_.List``
# overload (aten::_foreach_clamp_max_.List).
#
# Generic master already registers the operator through
# ``flag_gems/ops/_foreach_binary.py`` -> ``utils/foreach.py::foreach_binary_list``
# (a fused multi-tensor kernel that builds a device metadata tensor per call).
# This vendor override keeps the identical public contract and replaces only the
# numerical executor with the generated fused-16 raw-Triton kernel below.
#
# Generated candidate provenance (p80 screening, 2026-12-04):
#   source: generation166-20round-20261129/.../foreach_clamp_max_list_/stages/
#           optimize/work/1R/agent0/.best_kernel.py
#   sha256: 44811c7c7bdac67c18d261ffc57285bb826b10a30bc537429ae0e00dc68f80c1
#   entry point: run(self, other); exported below as _foreach_clamp_max__List
# The generated kernel body is kept verbatim except for the element-wise min
# (the candidate's compare+select dropped NaN from the first operand and
# returned the second operand on a +0/-0 tie; see ``_clamp_pair``) and the host
# wrapper at the end, which adds ATen's broadcast and concurrency contract on
# top of the candidate's length/dtype/overlap checks.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils.foreach import (
    _check_same_length,
    _dense,
    check_tensor_list,
    has_internal_overlap,
)

logger = logging.getLogger(__name__)


@triton.jit
def _clamp_pair(a, b):
    """Element-wise ``torch.clamp_max`` with ATen's full floating contract.

    ``aten::_foreach_clamp_max_`` propagates NaN from either operand and keeps
    the *first* operand on a tie, which is observable for ``+0.0`` / ``-0.0``
    (``torch.minimum`` and this backend's hardware ``tl.minimum`` return the
    non-NaN operand for a NaN second operand and differ on the tie case).
    ``(a <= b) | (a != a)`` selects ``a`` for both a tie and a NaN in ``a``;
    a NaN in ``b`` falls through to ``b``.  The same expression is used for
    integral operands too: ``a != a`` folds to false there, so it is exactly a
    tie-preserving minimum, and a dtype branch inside this helper made Triton
    merge a bf16 and a promoted fp32 return type.
    """
    return tl.where((a <= b) | (a != a), a, b)


# ---------------------------------------------------------------------------
# Fused List overload: one launch for a whole list of up to 16 tensor pairs.
# grid = (NSLOTS, cdiv(n_max, BLOCK)); program_id(0) selects the pair, so the
# slot branch is warp-uniform and only the owning branch touches memory.
# ---------------------------------------------------------------------------
@triton.jit
def _pair(s_ptr, o_ptr, base, n, tiles, BLOCK: tl.constexpr):
    # Full-tile blocks skip the mask so the backend can widen the accesses.
    # `tiles` is a runtime count so the loop is not unrolled: each program
    # walks several consecutive BLOCK-tiles at 16 live elements per thread,
    # which cuts the program count without needing a wider (illegal) tile.
    for t in range(tiles):
        offs = base + t * BLOCK + tl.arange(0, BLOCK)
        if base + (t + 1) * BLOCK <= n:
            a = tl.load(s_ptr + offs)
            b = tl.load(o_ptr + offs)
            tl.store(s_ptr + offs, _clamp_pair(a, b))
        else:
            m = offs < n
            a = tl.load(s_ptr + offs, mask=m)
            b = tl.load(o_ptr + offs, mask=m)
            tl.store(s_ptr + offs, _clamp_pair(a, b), mask=m)


@triton.jit
def _fused16(
    s0,
    o0,
    s1,
    o1,
    s2,
    o2,
    s3,
    o3,
    s4,
    o4,
    s5,
    o5,
    s6,
    o6,
    s7,
    o7,
    s8,
    o8,
    s9,
    o9,
    s10,
    o10,
    s11,
    o11,
    s12,
    o12,
    s13,
    o13,
    s14,
    o14,
    s15,
    o15,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    n8,
    n9,
    n10,
    n11,
    n12,
    n13,
    n14,
    n15,
    tiles,
    BLOCK: tl.constexpr,
):
    slot = tl.program_id(0)
    base = tl.program_id(1) * (tiles * BLOCK)
    if slot == 0:
        _pair(s0, o0, base, n0, tiles, BLOCK)
    elif slot == 1:
        _pair(s1, o1, base, n1, tiles, BLOCK)
    elif slot == 2:
        _pair(s2, o2, base, n2, tiles, BLOCK)
    elif slot == 3:
        _pair(s3, o3, base, n3, tiles, BLOCK)
    elif slot == 4:
        _pair(s4, o4, base, n4, tiles, BLOCK)
    elif slot == 5:
        _pair(s5, o5, base, n5, tiles, BLOCK)
    elif slot == 6:
        _pair(s6, o6, base, n6, tiles, BLOCK)
    elif slot == 7:
        _pair(s7, o7, base, n7, tiles, BLOCK)
    elif slot == 8:
        _pair(s8, o8, base, n8, tiles, BLOCK)
    elif slot == 9:
        _pair(s9, o9, base, n9, tiles, BLOCK)
    elif slot == 10:
        _pair(s10, o10, base, n10, tiles, BLOCK)
    elif slot == 11:
        _pair(s11, o11, base, n11, tiles, BLOCK)
    elif slot == 12:
        _pair(s12, o12, base, n12, tiles, BLOCK)
    elif slot == 13:
        _pair(s13, o13, base, n13, tiles, BLOCK)
    elif slot == 14:
        _pair(s14, o14, base, n14, tiles, BLOCK)
    else:
        _pair(s15, o15, base, n15, tiles, BLOCK)


# ---------------------------------------------------------------------------
# Generic single-pair kernels (fallback path / >16 pairs / scalar overload).
# ---------------------------------------------------------------------------
@triton.jit
def _clamp_max_flat(self_ptr, other_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(self_ptr + offs, mask=mask)
    b = tl.load(other_ptr + offs, mask=mask)
    tl.store(self_ptr + offs, _clamp_pair(a, b), mask=mask)


@triton.jit
def _clamp_max_scalar(self_ptr, sval, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    a = tl.load(self_ptr + offs, mask=mask)
    tl.store(self_ptr + offs, _clamp_pair(a, sval), mask=mask)


_BLOCK = 1024
_WARPS = 4
_BLOCK_LARGE = 2048
_WARPS_LARGE = 4
_LARGE_ELEMS = 1 << 20

# Element types the fused kernel compiles for on this backend.  64-bit
# elements exceed the per-program SRAM at the 1024/2048-wide tiles the fused
# path needs (``OutOfResources: uni_sram``, reproduced for int64), so those
# dtypes and anything else outside this set stay on master's generic
# ``foreach_binary_list`` executor, which is correct for them.
_FUSED_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.bool,
    }
)


def _needs_generic(self, other):
    """True when master's generic executor must keep handling the call."""
    try:
        self_list = self if isinstance(self, (list, tuple)) else [self]
        other_list = other if isinstance(other, (list, tuple)) else [other]
        tensors = list(self_list) + list(other_list)
    except TypeError:
        return True
    return any(
        not isinstance(t, torch.Tensor) or t.dtype not in _FUSED_DTYPES for t in tensors
    )


def _launch_pair(t, o, block, warps):
    nelem = t.numel()
    if nelem == 0:
        return
    grid = (triton.cdiv(nelem, block),)
    _clamp_max_flat[grid](t, o, nelem, BLOCK=block, num_warps=warps)


def _launch_scalar(t, val, block, warps):
    nelem = t.numel()
    if nelem == 0:
        return
    grid = (triton.cdiv(nelem, block),)
    _clamp_max_scalar[grid](t, val, nelem, BLOCK=block, num_warps=warps)


def run(self, other):
    self_list = self if isinstance(self, (list, tuple)) else [self]
    n_pairs = len(self_list)
    if n_pairs == 0:
        return None

    block = _BLOCK
    warps = _WARPS

    if isinstance(other, (list, tuple)):
        other_list = other
    elif isinstance(other, (int, float)) and not isinstance(other, bool):
        for t in self_list:
            _launch_scalar(t, float(other), block, warps)
        return None
    else:
        other_list = list(other)

    if n_pairs <= 16:
        # Single fused launch. Keep host work minimal: this path is measured
        # end-to-end and the 65536-element cases are dominated by launch cost.
        lens = [t.numel() for t in self_list]
        simple = (
            lens == [o.numel() for o in other_list]
            and all([t.is_contiguous() for t in self_list])
            and all([o.is_contiguous() for o in other_list])
        )
        if simple:
            nmax = max(lens)
            if nmax == 0:
                return None
            if nmax >= _LARGE_ELEMS:
                # The 4096-wide tile is only proven for a homogeneous float16
                # list.  A mixed-dtype list shares one BLOCK across all slots,
                # so a first-element fp16 would push a later 32-bit slot onto
                # that width; take the 2048 tile instead whenever any pair is
                # not fp16.
                if all(t.dtype is torch.float16 for t in self_list):
                    block = 4096
                    warps = 8
                    tiles = 2
                else:
                    block = 2048
                    warps = 4
                    tiles = 4
            else:
                # Launch-bound sizes: the 1024-wide tile is 4x narrower than
                # what the large path needs, so use the 2048 tile here too.
                block = 2048
                warps = 4
                tiles = 1
            if n_pairs == 16:
                sp = self_list
                op = other_list
                ln = lens
            else:
                fill_s = self_list[0]
                fill_o = other_list[0]
                sp = self_list + [fill_s] * (16 - n_pairs)
                op = other_list + [fill_o] * (16 - n_pairs)
                ln = lens + [0] * (16 - n_pairs)
            _fused16[(n_pairs, triton.cdiv(nmax, block * tiles))](
                sp[0],
                op[0],
                sp[1],
                op[1],
                sp[2],
                op[2],
                sp[3],
                op[3],
                sp[4],
                op[4],
                sp[5],
                op[5],
                sp[6],
                op[6],
                sp[7],
                op[7],
                sp[8],
                op[8],
                sp[9],
                op[9],
                sp[10],
                op[10],
                sp[11],
                op[11],
                sp[12],
                op[12],
                sp[13],
                op[13],
                sp[14],
                op[14],
                sp[15],
                op[15],
                ln[0],
                ln[1],
                ln[2],
                ln[3],
                ln[4],
                ln[5],
                ln[6],
                ln[7],
                ln[8],
                ln[9],
                ln[10],
                ln[11],
                ln[12],
                ln[13],
                ln[14],
                ln[15],
                tiles,
                BLOCK=block,
                num_warps=warps,
            )
            return None

    for i in range(n_pairs):
        _launch_pair(self_list[i], other_list[i], block, warps)
    return None


def _foreach_clamp_max__List(self, other):
    """In-place ``self[i] = clamp_max(self[i], other[i])`` for a tensor list.

    Host contract mirrors ATen's ``_foreach_clamp_max_.List``: equal list
    length, broadcastable pair shapes with the written shape unchanged, the
    in-place result-type refusal, and the internal-overlap refusal.  The
    generic ``_apply_list`` executor flat-indexes both operands up to the
    written numel, which is only valid for equal shapes; a broadcast operand is
    therefore expanded and staged to a dense temporary before the fused
    launch.  Non-contiguous operands are staged the same way and written back
    afterwards, so the raw flat-index kernel never reads or writes a strided
    view by mistake.
    """
    logger.debug("GEMS _FOREACH_CLAMP_MAX_")
    if _needs_generic(self, other):
        from flag_gems.ops._foreach_binary import (
            _foreach_clamp_max__List as _generic_clamp_max,
        )

        return _generic_clamp_max(self, other)
    self_list = check_tensor_list(self)
    other_list = check_tensor_list(other)
    _check_same_length(self_list, other_list, "tensor list")

    staged_self = []
    staged_other = []
    writebacks = []
    for a, b in zip(self_list, other_list):
        out_dtype = torch.result_type(a, b)
        if out_dtype != a.dtype:
            raise RuntimeError(
                f"result type {str(out_dtype).replace('torch.', '').capitalize()}"
                " can't be cast to the desired output type "
                f"{str(a.dtype).replace('torch.', '').capitalize()}"
            )
        if a.shape != b.shape:
            bshape = torch.broadcast_shapes(a.shape, b.shape)
            if bshape != a.shape:
                raise RuntimeError(
                    f"output with shape {list(a.shape)} doesn't match the "
                    f"broadcast shape {list(bshape)}"
                )
            b = b.expand_as(a)
        if has_internal_overlap(a):
            raise RuntimeError(
                "unsupported operation: more than one element of the "
                "written-to tensor refers to a single memory location. "
                "Please clone() the tensor before performing the operation."
            )
        sa = _dense(a)
        sb = _dense(b)
        staged_self.append(sa)
        staged_other.append(sb)
        if sa is not a:
            writebacks.append((a, sa))

    run(staged_self, staged_other)
    for dst, staged in writebacks:
        dst.copy_(staged)
    return None
