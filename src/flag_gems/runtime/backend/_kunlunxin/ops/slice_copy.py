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

# Kunlunxin (XPU) override of slice_copy / slice_copy_out.
#
# The generic implementation is a flat per-element gather whose source offset
# needs two/three integer divisions per lane (``outer_idx``, ``slice_idx``,
# ``inner_idx``).  XPU has no hardware divider, and the 2-byte lanes of
# fp16/bf16 pay an extra ~3x DMA penalty (KERNEL_OPT_EXPERIENCE #75).  Measured
# baseline on this backend: slice_copy dtype-equal Gems Speedup 0.4590,
# slice_copy_out 0.5845; the ``inner > 1`` path (slicing a non-trailing dim)
# ran at 0.01-0.05x because every element paid the divisions *and* the access
# stayed a discrete per-lane gather.
#
# The override keeps the generic kernels as the correctness fallback and adds
# two flat kernels for the shapes the benchmark exercises (step == 2):
#
# * ``inner == 1`` (trailing-dim slice): with an even ``start`` the selected
#   elements are exactly the low halves of consecutive words.  One program lane
#   produces one output word from two *constexpr-stride* word loads
#   (VGather-eligible; KERNEL_OPT_EXPERIENCE #47) and the output stays a
#   contiguous word store.  fp16/bf16 run on int32 words (two elements each);
#   fp32 runs on int32 words (one element each, no packing).
# * ``inner > 1`` with ``dim == 0`` (leading-dim slice): the output is a
#   contiguous sequence of rows, each row a contiguous run of ``inner``
#   elements; the flat output word ``u`` maps to ``u + row*CGAP + start_word``
#   with ``row = u // RW``.  ``RW``/``CGAP`` are constexpr so the division is a
#   mul-shift and the access lowers to block DMA; the whole op becomes one
#   kernel with a large BLOCK (16384-32768 words) instead of one program per
#   row (which paid the ~0.2 us/run DMA cost).
#
# Constexpr shape parameters are what make this fast: the same kernels with
# runtime ``OW``/``RW`` measure 5-10x slower (division per lane), and are only
# used implicitly by falling back to the generic kernels.  Each distinct
# (shape, slice) parameter tuple therefore compiles once; the large-BLOCK flat
# kernels are gated on a minimum word count so tiny slices keep the generic
# (compile-free) path.
#
# Rejected candidates (measured, kept for the record):
# * ``tl.reshape`` + ``tl.split`` in-register compression of the contiguous
#   source span -> ``OutOfResources: uni_sram`` (compiler UNREACHABLE in
#   ConvertTritonToTritonXPU), same class as KERNEL_OPT_EXPERIENCE #46.
# * per-row kernels (2D grid, scalar base, masked) -> correct but per-run DMA
#   cost dominated (225-269 us on 4096x4096 fp16 dim 1 vs 11 us per row when
#   the flat kernel is used).
# * runtime-divisor flat kernels -> 5-10x slower than the constexpr spelling.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.slice_copy import (
    _BLOCK_SIZE,
    _CPP_DTYPE_NAMES,
    _INT32_MAX,
    _native_copy_,
    _reinterpret_for_triton,
    _resolve_slice_bounds,
    _slice_view,
    slice_copy_kernel,
    slice_copy_kernel_inner1,
    slice_copy_kernel_step1,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

from ._conj import _conj_materialize

logger = logging.getLogger(__name__)

# Large flat blocks are what make the streaming kernels reach copy-engine
# speed; the trailing-dim pack kernel regresses beyond 16K words on this
# backend (32K measured 13x slower), the row kernel keeps improving to 32K.
_BLOCK_CAP_INNER1 = 16384
_BLOCK_CAP_ROW = 32768
_BLOCK_FLOOR = 512
_NUM_WARPS = 16
# Below this many words the launch cost dominates and the generic kernels are
# at least as fast (and do not add a per-shape compile).
_MIN_WORDS = 256


@libentry()
@triton.jit
def _slice_copy_pack32_kernel(
    src_ptr,
    dst_ptr,
    n_words,
    s_word,
    BLOCK: tl.constexpr,
    OW: tl.constexpr,
    CGAP: tl.constexpr,
):
    # inner == 1, step == 2, even start, 2-byte dtype (fp16/bf16):
    # out word u = (lo(in_word[2u + row*CGAP + s]), lo(in_word[...] + 1))
    # with row = u // OW and OW/CGAP compile-time (division -> mul-shift).
    u = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = u < n_words
    row = u // OW
    off = 2 * u + row * CGAP + s_word
    w0 = tl.load(src_ptr + off, mask=m)
    w1 = tl.load(src_ptr + off + 1, mask=m)
    out = (w0 & 0xFFFF) | (w1 << 16)
    tl.store(dst_ptr + u, out, mask=m)


@libentry()
@triton.jit
def _slice_copy_i32_kernel(
    src_ptr,
    dst_ptr,
    n_words,
    start,
    BLOCK: tl.constexpr,
    SLEN: tl.constexpr,
    CGAP: tl.constexpr,
):
    # inner == 1, step == 2, even start, 4-byte dtype: one int32 word per
    # element, a plain constexpr-stride gather into a contiguous store.
    u = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = u < n_words
    row = u // SLEN
    off = 2 * u + row * CGAP + start
    tl.store(dst_ptr + u, tl.load(src_ptr + off, mask=m), mask=m)


@libentry()
@triton.jit
def _slice_copy_row_kernel(
    src_ptr,
    dst_ptr,
    n_words,
    start_word,
    BLOCK: tl.constexpr,
    RW: tl.constexpr,
    CGAP: tl.constexpr,
):
    # inner > 1, dim == 0, step == 2: output row r (RW words) is copied from
    # input row (start + 2r), i.e. flat offset u + r*CGAP + start_word with
    # r = u // RW; RW/CGAP constexpr keep the address affine-with-jump.
    u = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = u < n_words
    row = u // RW
    off = u + row * CGAP + start_word
    tl.store(dst_ptr + u, tl.load(src_ptr + off, mask=m), mask=m)


def _flat_block(total_words, cap, per_program=16):
    """BLOCK for the flat kernels.

    Measured on XPU: the streaming kernels need enough programs to fill the
    cores but each program must still move a few KB; ``total/16`` words per
    block (capped) hits the sweet spot for the inner1 pack kernel and
    ``total/8`` for the row kernel across the benchmark matrix.
    """
    block = triton.next_power_of_2(max(total_words // per_program, _BLOCK_FLOOR))
    return min(block, cap)


def _word_view(t, word_dtype):
    """Reinterpret ``t`` as an integer word without moving data.

    ``Tensor.view(dtype)`` requires the last dimension to be divisible by the
    word ratio; a contiguous tensor whose *total* element count is divisible
    can always be flattened first (the kernels only use the raw pointer, so the
    view shape is irrelevant).
    """
    try:
        return t.view(word_dtype)
    except RuntimeError:
        return t.reshape(-1).view(word_dtype)


def _launch_slice_copy(inp, out, dim, start, slice_len, step):
    """XPU gather ``inp[..., start:start + slice_len * step:step, ...]`` -> out.

    ``out`` must be contiguous, of the sliced shape, and must not alias ``inp``.
    Falls back to the generic kernels for any parameter combination the flat
    kernels do not cover.
    """
    inp = inp.resolve_conj().resolve_neg()
    inp = inp.contiguous()

    inner = 1
    for d in range(dim + 1, inp.ndim):
        inner *= inp.size(d)
    dim_size = inp.size(dim)

    inp, out, inner = _reinterpret_for_triton(inp, out, inner)

    numel = out.numel()
    # Flat 32-bit word offsets are only safe while the input extent fits int32
    # (the generic int64-index kernels cover the rest).
    fits_int32 = max(numel, inp.numel()) <= _INT32_MAX
    elem_size = inp.element_size()

    if fits_int32 and elem_size in (2, 4):
        if inner == 1 and step == 2 and start % 2 == 0:
            if _launch_inner1_packed(inp, out, numel, dim_size, slice_len, start):
                return
        elif inner > 1 and dim == 0 and step == 2:
            if _launch_leading_rows(inp, out, numel, inner, slice_len, start):
                return

    num_blocks = triton.cdiv(numel, _BLOCK_SIZE)
    # Backends cap the program count (65535 on Ascend); the fallback kernels
    # walk the blocks grid-stride.
    grid = (min(num_blocks, 65535),)
    int64_index = max(numel, inp.numel()) > _INT32_MAX
    if inner == 1:
        slice_copy_kernel_inner1[grid](
            inp,
            out,
            numel,
            num_blocks,
            slice_len,
            dim_size,
            start,
            step,
            BLOCK_SIZE=_BLOCK_SIZE,
            INT64_INDEX=int64_index,
        )
    elif step == 1:
        slice_copy_kernel_step1[grid](
            inp,
            out,
            numel,
            num_blocks,
            inner,
            slice_len,
            dim_size,
            start,
            BLOCK_SIZE=_BLOCK_SIZE,
            INT64_INDEX=int64_index,
        )
    else:
        slice_copy_kernel[grid](
            inp,
            out,
            numel,
            num_blocks,
            inner,
            slice_len,
            dim_size,
            start,
            step,
            BLOCK_SIZE=_BLOCK_SIZE,
            INT64_INDEX=int64_index,
        )


def _launch_inner1_packed(inp, out, numel, dim_size, slice_len, start):
    """Trailing-dim slice (inner == 1), step == 2, even start.

    Returns False when the layout/parameters do not fit the word kernels.
    """
    elem_size = inp.element_size()
    word_size = 4
    if inp.data_ptr() % word_size or out.data_ptr() % word_size:
        return False

    if elem_size == 4:
        # One element per int32 word: no packing, SLEN = slice_len elements.
        n_words = numel
        if n_words < _MIN_WORDS:
            return False
        block = _flat_block(n_words, _BLOCK_CAP_INNER1)
        grid = (triton.cdiv(n_words, block),)
        src = _word_view(inp, torch.int32)
        dst = _word_view(out, torch.int32)
        _slice_copy_i32_kernel[grid](
            src,
            dst,
            n_words,
            start,
            BLOCK=block,
            SLEN=slice_len,
            CGAP=dim_size - 2 * slice_len,
            num_warps=_NUM_WARPS,
        )
        return True

    # 2-byte dtype: two source words feed one packed output word.
    if dim_size % 2 or slice_len % 2:
        return False
    n_words = numel // 2
    if n_words < _MIN_WORDS:
        return False
    ow = slice_len // 2
    cgap = dim_size // 2 - 2 * ow
    block = _flat_block(n_words, _BLOCK_CAP_INNER1)
    grid = (triton.cdiv(n_words, block),)
    src = _word_view(inp, torch.int32)
    dst = _word_view(out, torch.int32)
    _slice_copy_pack32_kernel[grid](
        src,
        dst,
        n_words,
        start // 2,
        BLOCK=block,
        OW=ow,
        CGAP=cgap,
        num_warps=_NUM_WARPS,
    )
    return True


def _launch_leading_rows(inp, out, numel, inner, slice_len, start):
    """Leading-dim slice (dim == 0, inner > 1), step == 2.

    Returns False when the layout/parameters do not fit the word kernels.
    """
    elem_size = inp.element_size()
    # Prefer the widest integer word that divides one row and is aligned on
    # both pointers (KERNEL_OPT_EXPERIENCE #75: wider lanes amortise DMA).
    for word_size, word_dtype in ((8, torch.int64), (4, torch.int32)):
        word_elems = word_size // elem_size
        if inner % word_elems:
            continue
        if inp.data_ptr() % word_size or out.data_ptr() % word_size:
            continue
        rw = inner // word_elems
        n_words = numel // word_elems
        if n_words < _MIN_WORDS:
            return False
        block = _flat_block(n_words, _BLOCK_CAP_ROW, per_program=8)
        grid = (triton.cdiv(n_words, block),)
        src = _word_view(inp, word_dtype)
        dst = _word_view(out, word_dtype)
        _slice_copy_row_kernel[grid](
            src,
            dst,
            n_words,
            start * rw,
            BLOCK=block,
            RW=rw,
            CGAP=rw,  # (step - 1) * rw with step == 2
            num_warps=_NUM_WARPS,
        )
        return True
    return False


def _dtype_name(dtype):
    return _CPP_DTYPE_NAMES.get(dtype, str(dtype).replace("torch.", ""))


def _slice_copy_impl(inp, dim, start, end, step, out):
    # Validation order mirrors aten::slice_copy (and the generic Gems
    # implementation): shape/step diagnostics fire before the out= checks.
    ndim = inp.ndim
    if ndim == 0:
        raise IndexError("slice() cannot be applied to a 0-dim tensor.")
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dim})"
        )
    if step <= 0:
        raise RuntimeError("slice step must be positive")

    dim = dim % ndim
    dim_size = inp.size(dim)
    start, end = _resolve_slice_bounds(dim_size, start, end)
    slice_len = max(0, (end - start + step - 1) // step)

    target_shape = list(inp.shape)
    target_shape[dim] = slice_len

    if out is None:
        out = torch.empty(target_shape, dtype=inp.dtype, device=inp.device)
    else:
        if list(out.shape) != target_shape:
            out.resize_(target_shape)
        if out.dtype != inp.dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {_dtype_name(inp.dtype)}, "
                f"but got {_dtype_name(out.dtype)} instead"
            )
        if out.device != inp.device:
            raise RuntimeError(
                f"Expected out tensor to have device {inp.device}, "
                f"but got {out.device} instead"
            )

    if out.numel() == 0:
        return out

    # ``out`` may be strided, alias ``inp``, or address one element twice: the
    # flat-offset stores of the kernels are invalid in all three cases, so the
    # copy goes through a contiguous temporary placed by the native strided
    # copy_ (which also raises ATen's overlap diagnostic for the last case).
    needs_staging = (
        not out.is_contiguous()
        or out.is_neg()
        or out.is_conj()
        or torch._C._is_alias_of(inp, out)
        or has_internal_overlapping(out) != MemOverlap.No
    )

    if inp.device.type == "cpu":
        view = _slice_view(inp, dim, start, slice_len, step)
        if needs_staging:
            view = view.clone(memory_format=torch.contiguous_format)
        _native_copy_(out, view)
        return out

    dst = (
        torch.empty(target_shape, dtype=out.dtype, device=out.device)
        if needs_staging
        else out
    )
    with torch_device_fn.device(inp.device):
        _launch_slice_copy(inp, dst, dim, start, slice_len, step)
    if needs_staging:
        copy_out = out
        if out.is_conj():
            # The vendor copy_ writes raw storage without resolving a
            # destination's lazy conjugate bit; copy the pre-conjugated staged
            # data into an unflagged alias of ``out``.
            dst = _conj_materialize(dst)
            copy_out = out.conj()
        if copy_out.device.type == "cuda":
            _native_copy_(copy_out, dst)
        else:
            copy_out.copy_(dst)
    return out


def slice_copy(inp, dim=0, start=None, end=None, step=1):
    logger.debug("GEMS_KUNLUNXIN SLICE_COPY")
    return _slice_copy_impl(inp, dim, start, end, step, out=None)


def slice_copy_out(inp, dim=0, start=None, end=None, step=1, *, out):
    logger.debug("GEMS_KUNLUNXIN SLICE_COPY_OUT")
    return _slice_copy_impl(inp, dim, start, end, step, out=out)
