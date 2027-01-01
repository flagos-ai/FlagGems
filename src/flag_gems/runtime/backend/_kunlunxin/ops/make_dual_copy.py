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
"""Kunlunxin override of ``_make_dual_copy_out``.

Candidate source (frozen): KernelGen generation166, make_dual_copy_out,
sha256 5da410a9c8aa38d73ace0cd0e5edfbf7e81ccbd4773fdbae69ba28aceb54f5f8.
The generic ``src/flag_gems/ops/make_dual_copy.py`` implementation stays the
fallback for other vendors; this module only replaces the out variant on the
Kunlunxin backend.

Semantics: write ``primal``'s values into the caller-supplied ``out`` tensor
and return that exact tensor object.  ``tangent`` and ``level`` are accepted
but do not influence the copied values.  ``primal`` must not be modified and
the result must not alias ``primal``'s storage.

Repairs applied on top of the frozen candidate: complex inputs are copied via
a same-width integer view (Triton cannot address complex pointers); the
wide-word path verifies pointer alignment; non-contiguous tensors above five
dimensions and non-contiguous complex inputs use the generic FlagGems
implementation; and the caller buffer follows the ``.out`` contract
(same dtype/device, resized to the result shape).
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 4096
_WARPS = 4
_WBLOCK = 65536
_WWARPS = 16
_INT32_LIMIT = 2**31
_MAX_STRIDED_RANK = 5


@triton.jit
def _copy_flat_kernel(
    p_ptr, o_ptr, numel, BLOCK: tl.constexpr, LARGE: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    if LARGE:
        base = pid.to(tl.int64) * BLOCK
    else:
        base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if EVEN:
        v = tl.load(p_ptr + offs)
        tl.store(o_ptr + offs, v.to(o_ptr.dtype.element_ty))
    else:
        mask = offs < numel
        v = tl.load(p_ptr + offs, mask=mask)
        tl.store(o_ptr + offs, v.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _copy_words_kernel(
    p_ptr,
    o_ptr,
    nwords,
    BLOCK: tl.constexpr,
    LARGE: tl.constexpr,
    EVEN: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    p = p_ptr.to(tl.pointer_type(WIDE))
    o = o_ptr.to(tl.pointer_type(WIDE))
    if LARGE:
        base = pid.to(tl.int64) * BLOCK
    else:
        base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    if EVEN:
        v = tl.load(p + offs, cache_modifier=".cg")
        tl.store(o + offs, v, cache_modifier=".cg")
    else:
        mask = offs < nwords
        v = tl.load(p + offs, mask=mask, cache_modifier=".cg")
        tl.store(o + offs, v, mask=mask, cache_modifier=".cg")


@triton.jit
def _copy_strided_kernel(
    p_ptr,
    o_ptr,
    numel,
    n1,
    n2,
    n3,
    n4,
    ps0,
    ps1,
    ps2,
    ps3,
    ps4,
    os0,
    os1,
    os2,
    os3,
    os4,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < numel
    i = offs
    i4 = i % n4
    i = i // n4
    i3 = i % n3
    i = i // n3
    i2 = i % n2
    i = i // n2
    i1 = i % n1
    i0 = i // n1
    p_off = i0 * ps0 + i1 * ps1 + i2 * ps2 + i3 * ps3 + i4 * ps4
    o_off = i0 * os0 + i1 * os1 + i2 * os2 + i3 * os3 + i4 * os4
    v = tl.load(p_ptr + p_off, mask=mask)
    tl.store(o_ptr + o_off, v.to(o_ptr.dtype.element_ty), mask=mask)


def _as_copyable(t):
    """Reinterpret complex tensors as same-width integer tensors.

    Triton pointers cannot carry a complex element type.  ``complex64`` and
    ``complex128`` have integer views of the same element width, so the copy
    stays bit-exact.  Only the flat contiguous path uses these views; strided
    complex inputs go through the generic FlagGems implementation.
    """
    if t.dtype == torch.complex32:
        return t.view(torch.int32)
    if t.dtype in (torch.complex64, torch.complex128):
        return t.view(torch.int64)
    return t


def _pad5(t):
    shape = list(t.shape)
    stride = list(t.stride())
    while len(shape) < _MAX_STRIDED_RANK:
        shape.insert(0, 1)
        stride.insert(0, 0)
    return shape, stride


def _bind(args, kwargs):
    names = ("primal", "tangent", "level", "out")
    if len(args) > len(names):
        raise TypeError(
            "_make_dual_copy.out takes at most %d positional arguments, got %d"
            % (len(names), len(args))
        )
    bound = dict(zip(names, args))
    for name, val in kwargs.items():
        if name not in names:
            raise TypeError("unexpected keyword argument %r" % (name,))
        if name in bound:
            raise TypeError("multiple values for argument %r" % (name,))
        bound[name] = val
    missing = [name for name in names if name not in bound]
    if missing:
        raise TypeError("missing required argument(s): %s" % ", ".join(missing))
    return bound


def _wconfig(nwords):
    """Tile/thread config: big tiles for streaming copies, exact pow2 tiles for
    small problems so masked lanes are not paid for on launch-bound shapes."""
    if nwords >= _WBLOCK:
        return _WBLOCK, _WWARPS
    block = 128
    while block < nwords:
        block <<= 1
    warps = block >> 10
    if warps < 4:
        warps = 4
    elif warps > _WWARPS:
        warps = _WWARPS
    return block, warps


def _word_plan(src, dst):
    """Wide-word plan for an aligned contiguous copy, or ``None``.

    ``_copy_words_kernel`` reinterprets both pointers as ``WIDE`` and moves
    ``k`` source elements per word.  A contiguous view can still have a
    non-aligned storage offset, so the plan is only valid when both data
    pointers are aligned to the resulting word width; otherwise the copy falls
    back to the native-element kernel.
    """
    if src.dtype != dst.dtype or src.numel() != dst.numel():
        return None
    esize = src.element_size()
    numel = src.numel()
    if esize == 1:
        if numel % 4 != 0:
            return None
        plan = (tl.int32, 4)
    elif esize == 2:
        if numel % 4 == 0:
            plan = (tl.int64, 4)
        elif numel % 2 == 0:
            plan = (tl.int32, 2)
        else:
            return None
    elif esize == 4:
        if numel % 2 != 0:
            return None
        plan = (tl.int64, 2)
    else:
        return None
    word_bytes = esize * plan[1]
    if src.data_ptr() % word_bytes or dst.data_ptr() % word_bytes:
        return None
    return plan


def _flat_copy(src, dst):
    numel = src.numel()
    plan = _word_plan(src, dst)
    if plan is not None:
        wide, k = plan
        nwords = numel // k
        block, warps = _wconfig(nwords)
        grid = (triton.cdiv(nwords, block),)
        _copy_words_kernel[grid](
            src,
            dst,
            nwords,
            BLOCK=block,
            LARGE=nwords >= _INT32_LIMIT,
            EVEN=(nwords % block) == 0,
            WIDE=wide,
            num_warps=warps,
        )
        return

    large = numel >= _INT32_LIMIT
    even = (numel % _BLOCK) == 0
    grid = (triton.cdiv(numel, _BLOCK),)
    _copy_flat_kernel[grid](
        src, dst, numel, BLOCK=_BLOCK, LARGE=large, EVEN=even, num_warps=_WARPS
    )


def _strided_copy(src, dst, numel):
    o_shape, o_stride = _pad5(dst)
    _, p_stride = _pad5(src)
    n1, n2, n3, n4 = o_shape[1], o_shape[2], o_shape[3], o_shape[4]
    grid = (triton.cdiv(numel, _BLOCK),)
    _copy_strided_kernel[grid](
        src,
        dst,
        numel,
        n1,
        n2,
        n3,
        n4,
        p_stride[0],
        p_stride[1],
        p_stride[2],
        p_stride[3],
        p_stride[4],
        o_stride[0],
        o_stride[1],
        o_stride[2],
        o_stride[3],
        o_stride[4],
        BLOCK=_BLOCK,
        num_warps=_WARPS,
    )


def _generic_out(primal, tangent, level, out):
    """Run the correct existing FlagGems implementation for skipped paths.

    Used for non-contiguous complex inputs, which cannot be reinterpreted for
    the gather kernel, and tensors above the five dimensions that the unrolled
    gather kernel addresses.
    """
    from flag_gems.ops.make_dual_copy import make_dual_copy_out as generic_out

    return generic_out(primal, tangent, level, out=out)


def run(*args, **kwargs):
    bound = _bind(args, kwargs)
    primal = bound["primal"]
    tangent = bound["tangent"]
    level = bound["level"]
    out = bound["out"]
    if not isinstance(primal, torch.Tensor) or not isinstance(out, torch.Tensor):
        raise TypeError("primal and out must be torch.Tensor instances")

    # .out contract: same dtype/device, and the caller buffer is resized to the
    # result shape when needed (mirrors the established FlagGems out-op checks).
    if out.dtype != primal.dtype:
        raise RuntimeError("_make_dual_copy.out: dtype of input and output must match.")
    if out.device != primal.device:
        raise RuntimeError(
            "_make_dual_copy.out: input and output must be on the same device."
        )
    if out.shape != primal.shape:
        out.resize_(primal.shape)

    numel = primal.numel()
    if numel == 0:
        return out

    if primal.is_complex():
        # Triton cannot address complex pointers; the integer view makes the
        # contiguous copy bit-exact.  Non-contiguous complex views cannot be
        # reinterpreted safely, so master's generic path handles them.
        if not (primal.is_contiguous() and out.is_contiguous()):
            return _generic_out(primal, tangent, level, out)
        _flat_copy(_as_copyable(primal), _as_copyable(out))
        return out

    if primal.is_contiguous() and out.is_contiguous():
        _flat_copy(primal, out)
        return out

    if out.dim() > _MAX_STRIDED_RANK:
        return _generic_out(primal, tangent, level, out)

    _strided_copy(primal, out, numel)
    return out


def make_dual_copy_out(
    primal: torch.Tensor, tangent: torch.Tensor, level: int, *, out: torch.Tensor
) -> torch.Tensor:
    """Write a copy of ``primal`` into ``out`` and return ``out``."""
    logger.debug("GEMS_KUNLUNXIN MAKE_DUAL_COPY_OUT")
    return run(primal=primal, tangent=tangent, level=level, out=out)


def _make_dual_copy_out(
    primal: torch.Tensor, tangent: torch.Tensor, level: int, *, out: torch.Tensor
):
    warnings.warn(
        "_make_dual_copy_out is deprecated "
        "and will be removed in a future release; "
        "use make_dual_copy_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return make_dual_copy_out(primal, tangent, level, out=out)
