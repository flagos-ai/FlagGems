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

"""Kunlunxin (XPU3) override for ``aten::transpose_copy.int``.

Why the generic implementation cannot be used here
--------------------------------------------------
``src/flag_gems/ops/transpose_copy.py`` builds its tiled kernel on 2-D index
expressions over ``program_id`` (``input_offsets = input_base + offsets_dim0[:,
None] * stride0 + ...``).  On XPU3 that kernel does not lower: ``TritonXPULegalize``
fails with ``'arith.muli' op requires the same type for all operands and
results`` on the index expression (reported behind a misleading
``OutOfResources: uni_sram``), which is the documented value-1 integer-argument
specialization class of this backend.  Two more platform facts constrain the
rewrite:

* ``tl.trans``/``tl.permute`` of a 2-D register tile does not compile either
  (same failure), so the transposition cannot be done in registers;
* a 2-D tile whose inner axis is not unit-stride silently returns wrong values
  (measured: a ``(BLOCK, BLOCK)`` tile read with a large inner stride gives
  transposed garbage), so a hand-written gather tile is not safe on this
  backend.

Implementation
--------------
``transpose_copy`` is a *bit-exact* strided copy: the result is a fresh
contiguous allocation whose logical index maps to the input through the two
swapped dimensions.  ``input.transpose(dim0, dim1)`` is a metadata-only view
with exactly the output shape, so the operation reduces to "copy this strided
view into a contiguous buffer":

1. ``tle_copy`` -- the backend copy engine -- is the fast path.  It moves
   contiguous runs with a 2-D DMA and, when the source's contiguous run and the
   destination's are different axes (a transpose), it transposes a square tile
   on chip through uni_sram.  This covers every plain (non-lazy) layout and is
   bit-exact for all of them;
2. ``_gather_copy_kernel``, a 1-D stride-decomposing word copy, covers the
   layouts tle refuses: lazy conjugate/negative views (their sign bits have to
   be flipped per component), 1-byte transposes (the SDNN transpose kernel
   faults on 1-byte elements), zero strides from ``expand`` and 16-byte
   elements.  It reads one integer word per lane, so it is exact for every
   dtype, complex included.

Both paths are pure copies: no aten compute and no host-side element access.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._kunlunxin.utils import tle_copy as _tle
from flag_gems.runtime.backend._kunlunxin.utils.tle_copy import tle_copy
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)

# Flat gather tile ladder, in integer words per program: throughput here is
# tile-depth driven (not grid driven), and 32K words is the measured optimum
# for multi-MB copies while 1K keeps a tiny copy on a single wave.
_BLOCK_LADDER = (
    (1 << 19, 32768),
    (1 << 16, 16384),
    (1 << 13, 8192),
    (1 << 10, 4096),
)
_BLOCK_MIN = 1024
# The gather kernel addresses one launch in int32; stay clear of the sign bit.
_MAX_WORDS_PER_LAUNCH = (1 << 31) - 1

_WORD_DTYPE = {8: torch.int8, 16: torch.int16, 32: torch.int32}


@triton.jit
def _gather_copy_kernel(
    src,
    dst,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    N_WORDS: tl.constexpr,
    START: tl.constexpr,
    WORDS: tl.constexpr,
    SIGN_MASK: tl.constexpr,
    CONJ: tl.constexpr,
    NEG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather ``N_WORDS`` words starting at flat word ``START``.

    ``dst`` is contiguous, so the flat word offset *is* the destination offset.
    The digit decomposition peels the innermost dimension first (original dim
    order); reversing that order silently swaps digits on this backend.
    ``START`` windows the flat word range so an oversized copy can be split
    without touching the layout; a nonzero window base widens the offsets to
    int64 so ``START + N_WORDS`` still fits.
    """
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    if START != 0:
        offsets = offsets.to(tl.int64) + START
    word = offsets % WORDS
    index = (offsets // WORDS).to(tl.int64)
    source = index * 0
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = index % SHAPE.value[dim]
        index = index // SHAPE.value[dim]
        source += coord * STRIDES.value[dim]
    source = source * WORDS + word
    if N_WORDS % BLOCK == 0:
        values = tl.load(src + source)
    else:
        mask = offsets < START + N_WORDS
        values = tl.load(src + source, mask=mask, other=0)
    if SIGN_MASK != 0:
        # The sign bit of each IEEE component: the real part lives in word
        # ``WORDS // 2 - 1`` and the imaginary one in the last word.
        flip = ((word == WORDS // 2 - 1) & NEG) | ((word == WORDS - 1) & (NEG != CONJ))
        values ^= tl.where(flip, SIGN_MASK, 0).to(values.dtype)
    if N_WORDS % BLOCK == 0:
        tl.store(dst + offsets, values)
    else:
        tl.store(dst + offsets, values, mask=offsets < START + N_WORDS)


def _pick_block(n_words: int) -> int:
    for bound, block in _BLOCK_LADDER:
        if n_words >= bound:
            return block
    return _BLOCK_MIN


def _normalize_dim(dim: int, ndim: int) -> int:
    lower = -ndim if ndim > 0 else -1
    upper = ndim - 1 if ndim > 0 else 0
    if dim < lower or dim > upper:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            f"[{lower}, {upper}], but got {dim})"
        )
    if ndim == 0:
        return 0
    return dim % ndim


def _is_neg_view(tensor: torch.Tensor) -> bool:
    is_neg = getattr(tensor, "is_neg", None)
    return bool(is_neg()) if is_neg is not None else False


def _has_lazy_metadata(tensor: torch.Tensor) -> bool:
    return tensor.is_conj() or _is_neg_view(tensor)


def _word_plan(tensor: torch.Tensor):
    """(word dtype, words per element, sign mask) for the gather kernel.

    Pair types move as raw integer words of 1/2/4 bytes.  ``complex32`` keeps two
    half-precision components inside 4 bytes, so its sign bits sit on 16-bit
    boundaries and it needs 16-bit words; everything else of 4 bytes or more is
    split into 4-byte words.
    """
    element_size = tensor.element_size()
    lazy = _has_lazy_metadata(tensor)
    if element_size == 1:
        bits = 8
    elif element_size == 2:
        bits = 16
    elif element_size == 4 and lazy and tensor.dtype.is_complex:
        bits = 16
    else:
        bits = 32
    words = element_size // (bits // 8)
    sign_mask = -(1 << (bits - 1)) if lazy else 0
    return _WORD_DTYPE[bits], words, sign_mask


def _gather_copy(src: torch.Tensor, out: torch.Tensor) -> None:
    """Copy the strided view ``src`` into the contiguous ``out`` (same shape)."""
    word_dtype, words, sign_mask = _word_plan(src)
    conj = src.is_conj()
    neg = _is_neg_view(src)
    shape = tuple(src.shape)
    n_words = out.numel() * words
    if n_words == 0:
        # An empty dimension makes the copy a no-op.
        return
    # Element strides; the kernel scales them by WORDS when it builds the flat
    # word offset, so they must not be pre-scaled here.
    strides = tuple(src.stride())
    # A zero-stride (expanded) dim contributes the same coordinate twice; keep
    # it, the decomposition handles stride 0 natively.
    block = _pick_block(n_words)
    src_words = StridedBuffer(src, shape=(n_words,), strides=(1,), dtype=word_dtype)
    dst_words = StridedBuffer(out, shape=(n_words,), strides=(1,), dtype=word_dtype)
    # Split the *flat word range* so every launch stays in int32.  Splitting on
    # a dimension instead cannot make progress when a single index of that
    # dimension already exceeds the cap (a leading dimension of 1, or an
    # ``expand``ed zero stride), so the window slides over the flat view: every
    # chunk is non-empty and strictly smaller than the remaining work, which
    # makes termination independent of the layout.
    for start in range(0, n_words, _MAX_WORDS_PER_LAUNCH):
        count = min(_MAX_WORDS_PER_LAUNCH, n_words - start)
        _gather_copy_kernel[(triton.cdiv(count, block),)](
            src_words,
            dst_words,
            shape,
            strides,
            count,
            start,
            words,
            sign_mask,
            conj,
            neg,
            block,
        )


class _RawPtr:
    """What ``_trans_launch`` needs from a tensor: a ``data_ptr``."""

    __slots__ = ("_ptr",)

    def __init__(self, ptr: int):
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


def _trans_axes(src: torch.Tensor, dst: torch.Tensor):
    """Tile geometry for the on-chip transpose, or None if it does not apply.

    ``tle_copy`` collapses the copy innermost-first *by destination stride*, so
    its transpose branch only fires when the axis that is second-fastest in the
    destination happens to be the source's contiguous one.  For a permutation
    that keeps the fast axis of one side at a large stride on the other -- e.g.
    ``(64, 128, 256)`` transposing dims 0 and 2 -- no such axis exists and it
    falls back to reading the source per element (measured 0.02x-0.07x of
    ``aten::transpose_copy``).  The tile kernel itself has no such requirement:
    it only needs one axis contiguous in the source (``rows``), one contiguous
    in the destination (``cols``) and at most three outer dimensions, so the
    roles are picked here from the stride pairs instead.
    """
    if src.element_size() not in (2, 4):
        # 1-byte elements fault the SDNN trans kernel, and 8-byte ones have no
        # DMA transfer width.  The gather fallback covers both.
        return None
    dims = [
        (n, ss, ds) for n, ss, ds in zip(src.shape, src.stride(), dst.stride()) if n > 1
    ]
    if len(dims) < 2:
        return None
    src_runs = [i for i, dim in enumerate(dims) if dim[1] == 1]
    dst_runs = [i for i, dim in enumerate(dims) if dim[2] == 1]
    if len(src_runs) != 1 or len(dst_runs) != 1 or src_runs[0] == dst_runs[0]:
        # Two unit-stride axes cannot happen in one layout; one shared axis is a
        # plain copy, which the tle tile path already moves at full speed.
        return None
    rows, _, t_row = dims[src_runs[0]]
    cols, s_col, _ = dims[dst_runs[0]]
    if rows < 2 or cols < 2 or s_col == 0 or t_row == 0:
        return None
    # Outside the tile: digits of the grid, fastest destination stride first so
    # consecutive programs stay close in the destination.
    outer = sorted(
        (dim for i, dim in enumerate(dims) if i not in (src_runs[0], dst_runs[0])),
        key=lambda dim: abs(dim[2]),
    )
    merged = []
    for n, ss, ds in outer:
        if merged:
            pn, pss, pds = merged[-1]
            if ss == pss * pn and ds == pds * pn:
                merged[-1] = (pn * n, pss, pds)
                continue
        merged.append((n, ss, ds))
    if len(merged) > 3:
        return None
    return rows, cols, s_col, t_row, merged


def _trans_copy(src: torch.Tensor, dst: torch.Tensor) -> bool:
    """Transpose-copy ``src`` into ``dst`` through a uni_sram tile; False if N/A."""
    axes = _trans_axes(src, dst)
    if axes is None or not _tle.tle_dma_available():
        return False
    rows, cols, s_col, t_row, outer = axes
    move = _tle._DSA_MOVE_DTYPE[src.element_size()]
    buf_dtype = _tle._DSA_BUF_DTYPE.get(move)
    if buf_dtype is None:
        return False
    tile = _tle.DSA_TRANS_TILE
    col_blocks = triton.cdiv(cols, tile)
    outer_numel = 1
    for size, _, _ in outer:
        outer_numel *= size
    grid = (col_blocks * outer_numel, triton.cdiv(rows, tile))
    pad = [(1, 0, 0)] * (3 - len(outer))
    padded = list(outer) + pad
    inner = (
        rows,
        cols,
        s_col,
        t_row,
        col_blocks,
        *(size for size, _, _ in padded),
        *(stride for _, stride, _ in padded),
        *(stride for _, _, stride in padded),
    )
    key = (
        _tle.driver.active.get_current_device(),
        src.shape,
        src.stride(),
        dst.stride(),
        src.dtype,
        move,
    )

    def build():
        probe = torch.empty(1, dtype=move, device=src.device)
        kernel = _tle._tle_dsa_trans_copy_kernel.warmup(
            probe,
            probe,
            *inner,
            grid=grid,
            OUTER_RANK=len(outer),
            TILE=tile,
            SRC_DTYPE=buf_dtype,
            DST_DTYPE=buf_dtype,
            CONVERT=False,
            TO_BOOL=False,
            is_sdnn=True,
            num_stages=2,
        )
        return (kernel, grid, inner)

    _tle._trans_launch(key, build, _RawPtr(src.data_ptr()), _RawPtr(dst.data_ptr()))
    logger.debug(
        "GEMS_KUNLUNXIN TRANSPOSE_COPY dsa trans rows=%d cols=%d outer=%d grid=%s",
        rows,
        cols,
        len(outer),
        grid,
    )
    return True


def transpose_copy(input: torch.Tensor, dim0: int, dim1: int) -> torch.Tensor:
    """Return a contiguous copy of ``input`` with ``dim0`` and ``dim1`` swapped."""
    logger.debug("GEMS_KUNLUNXIN TRANSPOSE_COPY")

    normalized_dim0 = _normalize_dim(dim0, input.ndim)
    normalized_dim1 = _normalize_dim(dim1, input.ndim)

    out_shape = list(input.shape)
    if input.ndim > 0:
        out_shape[normalized_dim0], out_shape[normalized_dim1] = (
            out_shape[normalized_dim1],
            out_shape[normalized_dim0],
        )
    out = torch.empty(out_shape, dtype=input.dtype, device=input.device)
    if input.numel() == 0:
        return out

    if input.device.type != "cpu" and input.layout == torch.strided:
        # Metadata-only permutation; both kernels consume the stride pair.
        source = (
            input
            if input.ndim == 0
            else input.transpose(normalized_dim0, normalized_dim1)
        )
        if not _has_lazy_metadata(input):
            try:
                if _trans_copy(source, out):
                    return out
            except Exception as error:  # noqa: BLE001 - engine refusal falls back
                logger.debug("GEMS_KUNLUNXIN TRANSPOSE_COPY trans refused: %s", error)
            try:
                if tle_copy(source, out):
                    return out
            except Exception as error:  # noqa: BLE001 - any engine refusal falls back
                logger.debug("GEMS_KUNLUNXIN TRANSPOSE_COPY tle refused: %s", error)
        _gather_copy(source, out)
        return out

    # CPU tensors and non-strided layouts never reach the kernels above; keep the
    # host-side semantics the generic implementation had for them.
    return input.transpose(normalized_dim0, normalized_dim1).clone(
        memory_format=torch.contiguous_format
    )
