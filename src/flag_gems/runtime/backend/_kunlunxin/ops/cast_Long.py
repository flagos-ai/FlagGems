"""FlagGems candidate for ``aten::_cast_Long`` (tensor -> torch.int64).

Two device kernels cover every layout:

* ``_cast_flat_kernel``  : used when the input is non-overlapping-and-dense and
  the output carries exactly the same strides, so the multiset of logical
  element offsets of both tensors is ``{0 .. numel-1}``.  A plain linear offset
  sweep is then correct *and* fully coalesced (covers contiguous vectors, the
  transposed dense benchmark view and channels_last views).
* ``_cast_rows_kernel``  : row-major sweep where the last dimension is walked
  with its own strides and the leading-dimension multi-index is decomposed once
  per program from constexpr shape/stride scalars (covers strided slices,
  non-dense permutations and expand views).

Both kernels are launched with a deliberately large contiguous chunk per thread
(16-32 elements), which is what this target rewards: 2 elements per thread made
the 16.7M float32 workload 2.8x slower, while changing only the CTA count at a
fixed chunk size was neutral.

The result layout is derived from metadata only (``_native_out_layout``) and
reproduces native ``_cast_Long``'s allocation exactly: a broadcast input
(zero stride on a non-unit dimension) yields a C-contiguous result, and any
other input yields the dense layout whose dimension order follows the input's
ascending strides (for a non-overlapping-and-dense input that is the input's own
stride tuple).  Verified against the device reference on 21 views.

Two portability guards keep the kernel selection correct on inputs the master
suite does not exercise: the row grid is flattened to one dimension so a view
with more than 65535 leading rows does not exceed the CUDA/XPU grid-Y limit,
and float8 sources are delegated to the established generic Triton
implementation because this target's direct ``fp8 -> i64`` conversion is not
reliable.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cast_Long import _FP8_DTYPES as _GENERIC_FP8_DTYPES
from flag_gems.ops.cast_Long import cast_Long as _generic_cast_Long

logger = logging.getLogger(__name__)

_MAX_LEAD = 4
# Maximum extent of a single grid dimension (CUDA/XPU x dimension).
_MAX_GRID_X = 2**31 - 1


@triton.jit
def _cast_flat_dual_kernel(
    out_ptr,
    in_ptr,
    half,
    BOOL_IN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Two independent, far-apart streams per program.

    Both loads are issued before either store, so each thread has two
    independent memory chains in flight while keeping the wide per-lane chunk
    that this target schedules best.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    o1 = pid * BLOCK + lane
    o2 = (pid + half) * BLOCK + lane
    x1 = tl.load(in_ptr + o1)
    x2 = tl.load(in_ptr + o2)
    if BOOL_IN:
        y1 = (x1 != 0).to(tl.int64)
        y2 = (x2 != 0).to(tl.int64)
    else:
        y1 = x1.to(tl.int64)
        y2 = x2.to(tl.int64)
    tl.store(out_ptr + o1, y1)
    tl.store(out_ptr + o2, y2)


@triton.jit
def _cast_flat_kernel(
    out_ptr,
    in_ptr,
    n_elements,
    BOOL_IN: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(in_ptr + offs)
        if BOOL_IN:
            y = (x != 0).to(tl.int64)
        else:
            y = x.to(tl.int64)
        tl.store(out_ptr + offs, y)
    else:
        mask = offs < n_elements
        x = tl.load(in_ptr + offs, mask=mask, other=0)
        if BOOL_IN:
            y = (x != 0).to(tl.int64)
        else:
            y = x.to(tl.int64)
        tl.store(out_ptr + offs, y, mask=mask)


@triton.jit
def _cast_stream_kernel(
    out_ptr,
    in_ptr,
    n_elements,
    N_LAST: tl.constexpr,
    DELTA: tl.constexpr,
    CHUNK: tl.constexpr,
    BOOL_IN: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Contiguous output sweep, source read through one affine offset term.

    For a rank-2 source whose rows do not overlap and whose last stride is 1,
    the flat output index ``o`` maps to ``in_off = o + (o // N_LAST) * DELTA``
    with ``DELTA = row_stride - N_LAST``, so the slice is traversed with exactly
    the streaming shape used for dense vectors instead of one row per tile.
    """
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_off = o + (o // N_LAST) * DELTA
    if CHUNK > 1:
        in_off = tl.max_contiguous(in_off, CHUNK)
    if EVEN:
        x = tl.load(in_ptr + in_off)
        if BOOL_IN:
            y = (x != 0).to(tl.int64)
        else:
            y = x.to(tl.int64)
        tl.store(out_ptr + o, y)
    else:
        mask = o < n_elements
        x = tl.load(in_ptr + in_off, mask=mask, other=0)
        if BOOL_IN:
            y = (x != 0).to(tl.int64)
        else:
            y = x.to(tl.int64)
        tl.store(out_ptr + o, y, mask=mask)


@triton.jit
def _cast_pair_kernel(
    out_ptr,
    in_ptr,
    n_elements,
    N_LAST: tl.constexpr,
    DELTA: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Rank-2 source with last stride 2, read as one contiguous wide element.

    ``o`` is the flat contiguous output index.  The wanted source element sits at
    byte offset ``8 * ((o // N_LAST) * WIDE_ROW + (o % N_LAST))`` for 4-byte
    inputs (4 bytes for 2-byte inputs), so reinterpreting the source pointer as a
    wider integer and masking the gap bits turns a stride-2 gather into a fully
    contiguous read that covers whole sectors.  MODE 0 = float32 (u64, low 32
    bits), MODE 1 = float16 (u32, low 16 bits), MODE 2 = bfloat16 (u32, low 16
    bits widened to float32 by a shift, since i16 -> bf16 bitcast is rejected by
    this backend).
    """
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_off = o + (o // N_LAST) * DELTA
    if MODE == 0:
        w = in_ptr.to(tl.pointer_type(tl.uint64))
        if EVEN:
            v = tl.load(w + in_off)
        else:
            mask0 = o < n_elements
            v = tl.load(w + in_off, mask=mask0, other=0)
        x = (v & 4294967295).to(tl.uint32).to(tl.float32, bitcast=True)
        y = x.to(tl.int64)
    else:
        w = in_ptr.to(tl.pointer_type(tl.uint32))
        if EVEN:
            v = tl.load(w + in_off)
        else:
            mask0 = o < n_elements
            v = tl.load(w + in_off, mask=mask0, other=0)
        bits = (v & 65535).to(tl.uint32)
        if MODE == 1:
            x = bits.to(tl.uint16).to(tl.float16, bitcast=True)
        else:
            x = (bits << 16).to(tl.float32, bitcast=True)
        y = x.to(tl.int64)
    if EVEN:
        tl.store(out_ptr + o, y)
    else:
        tl.store(out_ptr + o, y, mask=o < n_elements)


@triton.jit
def _cast_rows_kernel(
    out_ptr,
    in_ptr,
    N0: tl.constexpr,
    I0: tl.constexpr,
    O0: tl.constexpr,
    V0: tl.constexpr,
    N1: tl.constexpr,
    I1: tl.constexpr,
    O1: tl.constexpr,
    V1: tl.constexpr,
    N2: tl.constexpr,
    I2: tl.constexpr,
    O2: tl.constexpr,
    V2: tl.constexpr,
    N3: tl.constexpr,
    I3: tl.constexpr,
    O3: tl.constexpr,
    V3: tl.constexpr,
    RANK_LEAD: tl.constexpr,
    N_LAST: tl.constexpr,
    LAST_SIN: tl.constexpr,
    LAST_SOUT: tl.constexpr,
    BOOL_IN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    N_COL_BLOCKS: tl.constexpr,
):
    # The grid is one-dimensional: row * N_COL_BLOCKS + column-block.  A 2-D
    # grid would put the row count in program_id(1), whose CUDA/XPU limit is
    # 65535, so any view with more leading rows than that could not launch.
    flat_pid = tl.program_id(0)
    row = flat_pid // N_COL_BLOCKS
    pid = flat_pid % N_COL_BLOCKS

    in_base = 0
    out_base = 0
    if RANK_LEAD >= 1:
        idx = (row // V0) % N0
        in_base += idx * I0
        out_base += idx * O0
    if RANK_LEAD >= 2:
        idx = (row // V1) % N1
        in_base += idx * I1
        out_base += idx * O1
    if RANK_LEAD >= 3:
        idx = (row // V2) % N2
        in_base += idx * I2
        out_base += idx * O2
    if RANK_LEAD >= 4:
        idx = (row // V3) % N3
        in_base += idx * I3
        out_base += idx * O3

    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    in_off = in_base + cols * LAST_SIN
    out_off = out_base + cols * LAST_SOUT
    if EVEN_N:
        x = tl.load(in_ptr + in_off)
        if BOOL_IN:
            y = (x != 0).to(tl.int64)
        else:
            y = x.to(tl.int64)
        tl.store(out_ptr + out_off, y)
    else:
        mask = cols < N_LAST
        x = tl.load(in_ptr + in_off, mask=mask, other=0)
        if BOOL_IN:
            y = (x != 0).to(tl.int64)
        else:
            y = x.to(tl.int64)
        tl.store(out_ptr + out_off, y, mask=mask)


def _contiguous_strides(shape):
    out = [0] * len(shape)
    s = 1
    for d in range(len(shape) - 1, -1, -1):
        out[d] = s
        s *= shape[d]
    return tuple(out)


def _native_out_layout(shape, strides):
    """Strides of the tensor native ``_cast_Long`` returns for ``self``."""
    for s, n in zip(strides, shape):
        if s == 0 and n > 1:
            # broadcast view: native returns a C-contiguous result
            return _contiguous_strides(shape)
    order = sorted(range(len(shape)), key=strides.__getitem__)
    out = [0] * len(shape)
    s = 1
    for d in order:
        out[d] = s
        s *= shape[d]
    return tuple(out)


def _is_non_overlapping_and_dense(shape, strides):
    """Pure-metadata replica of TensorImpl::is_non_overlapping_and_dense()."""
    expected = 1
    for s, n in sorted(zip(strides, shape), key=lambda p: p[0]):
        if n > 1:
            if s != expected:
                return False
            expected *= n
        elif n == 0:
            return False
    return True


def _flat_config(n):
    """Give each thread a large contiguous chunk.

    Measured on this target: with 2 elements per thread the 16.7M float32
    workload takes 1.87 ms, with 16 elements per thread 0.667 ms, and changing
    only the CTA count at a fixed 16 elements per thread is neutral (256
    persistent CTAs 0.698 ms vs 8192 CTAs 0.667 ms).  Per-thread contiguity
    (independent in-flight accesses per thread), not CTA count and not sector
    coverage, is therefore the controlling knob, so it is pushed up here.
    """
    if n <= 4096:
        return 256, 2
    if n <= 1 << 16:
        return 2048, 2
    if n <= 1 << 21:
        return 8192, 4
    return 16384, 4


def _launch_rows(out, in_t, bool_in):
    """Row-major kernel for one tensor pair whose rank is small enough."""
    shape = in_t.shape
    strides = in_t.stride()
    out_strides = out.stride()
    n_last = shape[-1]
    rows = in_t.numel() // n_last

    lead_shape = shape[:-1]
    rank_lead = len(lead_shape)
    divisors = [0] * rank_lead
    suffix = 1
    for d in range(rank_lead - 1, -1, -1):
        divisors[d] = suffix
        suffix *= lead_shape[d]

    vals = []
    for d in range(_MAX_LEAD):
        if d < rank_lead:
            vals.extend(
                (
                    int(lead_shape[d]),
                    int(strides[d]),
                    int(out_strides[d]),
                    int(divisors[d]),
                )
            )
        else:
            vals.extend((1, 0, 0, 1))

    block_n = min(1024, max(32, triton.next_power_of_2(n_last)))
    even_n = n_last == block_n
    n_col_blocks = (n_last + block_n - 1) // block_n
    total_programs = n_col_blocks * rows
    if total_programs > _MAX_GRID_X:
        # Cannot happen for an addressable tensor on this target, but keep the
        # launch inside the 1-D grid limit by splitting a leading dimension.
        _launch_rows_split(out, in_t, bool_in, n_col_blocks, rows, shape)
        return
    grid = (total_programs,)
    _cast_rows_kernel[grid](
        out,
        in_t,
        *vals,
        RANK_LEAD=rank_lead,
        N_LAST=n_last,
        LAST_SIN=strides[-1],
        LAST_SOUT=out_strides[-1],
        BOOL_IN=bool_in,
        BLOCK_N=block_n,
        EVEN_N=even_n,
        N_COL_BLOCKS=n_col_blocks,
        num_warps=max(1, min(8, block_n // 512)),
    )


def _launch_rows_split(out, in_t, bool_in, n_col_blocks, rows, shape):
    """Split a leading extent so each launch stays under the 1-D grid limit."""
    for d in range(len(shape) - 1):
        if shape[d] <= 1:
            continue
        per_slice = rows // shape[d]
        chunk = max(1, _MAX_GRID_X // (n_col_blocks * per_slice))
        if chunk < shape[d]:
            for i in range(0, shape[d], chunk):
                index = [slice(None)] * len(shape)
                index[d] = slice(i, i + chunk)
                _launch_rows(out[tuple(index)], in_t[tuple(index)], bool_in)
            return
    raise RuntimeError("_cast_Long: single launch exceeds the grid limit")


def _try_pair(out, in_t, bool_in, n, shape, strides):
    """Wide-element read for rank-2 float sources whose last stride is 2."""
    if len(shape) != 2:
        return False
    n_last = shape[1]
    if strides[1] != 2 or n_last < 2:
        return False
    if out.stride() != (n_last, 1):
        return False
    if strides[0] < 2 * n_last or strides[0] % 2:
        return False
    if in_t.dtype == torch.float32:
        mode, align = 0, 8
    elif in_t.dtype == torch.float16:
        mode, align = 1, 4
    elif in_t.dtype == torch.bfloat16:
        mode, align = 2, 4
    else:
        return False
    if in_t.data_ptr() % align:
        return False
    block, warps = _flat_config(n)
    even = (n % block) == 0
    grid = ((n + block - 1) // block,)
    _cast_pair_kernel[grid](
        out,
        in_t,
        n,
        N_LAST=n_last,
        DELTA=strides[0] // 2 - n_last,
        MODE=mode,
        BLOCK=block,
        EVEN=even,
        num_warps=warps,
    )
    return True


def _try_stream(out, in_t, bool_in, n, shape, strides):
    """Flat sweep for rank-2 sources with contiguous rows (no overlap)."""
    if len(shape) != 2:
        return False
    n_last = shape[1]
    if strides[1] != 1 or strides[0] < n_last or n_last < 2:
        return False
    if out.stride() != (n_last, 1):
        return False
    block, warps = _flat_config(n)
    chunk = block // (32 * warps)
    if chunk < 2 or n_last % chunk:
        chunk = 1
    even = (n % block) == 0
    grid = ((n + block - 1) // block,)
    _cast_stream_kernel[grid](
        out,
        in_t,
        n,
        N_LAST=n_last,
        DELTA=strides[0] - n_last,
        CHUNK=chunk,
        BOOL_IN=bool_in,
        BLOCK=block,
        EVEN=even,
        num_warps=warps,
    )
    return True


def _rows_dispatch(out, in_t, bool_in):
    # Ranks above the specialised kernel are peeled along dim 0 (zero-copy
    # views); never reached by the tested workloads, kept for generality.
    if len(in_t.shape) - 1 > _MAX_LEAD:
        for i in range(in_t.shape[0]):
            _rows_dispatch(out[i], in_t[i], bool_in)
        return
    _launch_rows(out, in_t, bool_in)


def run(self, non_blocking=False):
    src = self
    if src.dtype == torch.int64:
        # native short-circuits the no-op cast and returns the very same tensor
        return src
    if src.dtype in _GENERIC_FP8_DTYPES:
        # The candidate kernels convert fp8 sources with a direct element
        # conversion; this target's compiler is not reliable for that path.
        # Reuse the established generic Triton implementation, which widens
        # fp8 through float32 with an integer-safe masked load.
        return _generic_cast_Long(src, non_blocking)

    n = src.numel()
    if n == 0:
        return torch.empty_like(src, dtype=torch.int64)
    shape = src.shape
    strides = src.stride()
    out_strides = _native_out_layout(shape, strides)
    out = torch.empty_strided(shape, out_strides, dtype=torch.int64, device=src.device)

    in_t = src
    bool_in = False
    if src.dtype == torch.bool:
        in_t = src.view(torch.int8)
        bool_in = True

    if out_strides == strides and _is_non_overlapping_and_dense(shape, strides):
        if n >= (1 << 20) and n % (2 * 8192) == 0:
            half = n // (2 * 8192)
            _cast_flat_dual_kernel[(half,)](
                out,
                in_t,
                half,
                BOOL_IN=bool_in,
                BLOCK=8192,
                num_warps=4,
            )
            return out
        block, warps = _flat_config(n)
        even = (n % block) == 0
        grid = ((n + block - 1) // block,)
        _cast_flat_kernel[grid](
            out,
            in_t,
            n,
            BOOL_IN=bool_in,
            BLOCK=block,
            EVEN=even,
            num_warps=warps,
        )
        return out

    if _try_pair(out, in_t, bool_in, n, shape, strides):
        return out
    if _try_stream(out, in_t, bool_in, n, shape, strides):
        return out

    _rows_dispatch(out, in_t, bool_in)
    return out


def cast_Long(self, non_blocking=False):
    """Kunlunxin entry point for ``aten::_cast_Long``.

    Thin wrapper around the generated candidate kernel selection.  The argument
    validation matches the generic ``flag_gems.ops.cast_Long`` contract; the
    device work itself is unchanged from the frozen candidate.
    """
    logger.debug("GEMS_KUNLUNXIN CAST_LONG")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Long() received an invalid combination of arguments - got %r, "
            "but expected Tensor self" % type(self).__name__
        )
    if not isinstance(non_blocking, bool):
        raise TypeError(
            "non_blocking must be a bool, got %r" % type(non_blocking).__name__
        )
    return run(self, non_blocking)
