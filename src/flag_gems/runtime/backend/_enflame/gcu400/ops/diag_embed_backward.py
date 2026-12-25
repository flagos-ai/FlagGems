# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""GCU400-specific ``diag_embed_backward``.

The shared implementation is a flat gather that reads the ``(offset, dim1, dim2)`` diagonal of
``grad_output``. Every lane re-derives the source address from three device-resident metadata
vectors, so each element pays a chain of integer divisions against *runtime* divisors plus three
global loads per view axis, and the host pays three tiny ``torch.tensor`` uploads per call. On
GCU400 that index arithmetic, not the one-element-per-address gather, sets the latency floor.

Two changes remove it:

* The metadata is compile-time constant: view sizes and strides are ``constexpr`` scalars, so the
  per-lane ``%`` / ``//`` chains fold into constant multiply-shift sequences and the three uploads
  disappear.
* When ``BLOCK`` divides ``diag_len`` (the usual case) a whole block sits inside one view row, so
  the view index is decomposed once per program as *scalar* work; only shapes whose ``diag_len``
  is not a multiple of the block fall back to per-lane decomposition.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# --- TUNING PARAMS START ---
# Generated per optimization round; all compile-time / launch-time config, semantics unchanged.
LANE_BYTES = 8192
MAX_BLOCK = 2048
MAX_BLOCK_NARROW = 1024
MIN_BLOCK = 64
NUM_WARPS = 4
NUM_STAGES = 2
UNROLL_SINGLE_ROW = 1
UNROLL_SHORT_ROW = 2
UNROLL_GENERAL = 1
UNROLL_NARROW_BLOCK = 1024
CONTIG_MIN_ELEMS = 1 << 17
# Small transfers fill the machine with one packed block per tile of this many blocks.
SMALL_SHAPE_BLOCKS = 16
# Persistent grid with a pipelined grid-stride loop amortizes launch and overlaps gather loads.
FIXED_GRID = 48
FIXED_GRID_NARROW = 24
# --- TUNING PARAMS END ---

# Launch modes: one whole view row per iteration, or the masked flat path. The kernel only sees
# the numbers, since Triton kernels cannot read plain module globals.
MODE_SINGLE_ROW = tl.constexpr(0)
MODE_GENERAL = tl.constexpr(1)

WIDE_NONE = tl.constexpr(0)
WIDE_CAST = tl.constexpr(1)
WIDE_FULL = tl.constexpr(2)

# A tensor ranks up to 8, so the diagonal view keeps at most 6 axes. Padding a shorter rank with
# size 1 / stride 0 keeps the decomposition branch-free.
_MAX_VIEW = 6


@libentry()
@triton.jit
def _diag_embed_backward_kernel(
    grad_output_ptr,
    grad_input_ptr,
    DIAG_LEN: tl.constexpr,
    DIAG_STRIDE: tl.constexpr,
    DIAG_BASE: tl.constexpr,
    N_VIEW: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    T3: tl.constexpr,
    T4: tl.constexpr,
    T5: tl.constexpr,
    N_TOTAL: tl.constexpr,
    MODE: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    ROW_SHIFT: tl.constexpr,
    WIDE: tl.constexpr,
    N_BLOCKS: tl.constexpr,
    GRID: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    UNROLL: tl.constexpr,
    CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather the diagonal into the contiguous gradient, one flat block per loop step.

    ``MODE`` picks how a block maps onto the view rows: one whole row per step, or the masked
    flat path. A persistent ``GRID``-wide program set walks the blocks with a pipelined loop so
    consecutive steps overlap their scattered loads.
    """
    pid = tl.program_id(axis=0)
    lane = tl.arange(0, BLOCK)
    if CONTIG:
        blocks_per_prog: tl.constexpr = N_BLOCKS // GRID
        extra_progs: tl.constexpr = N_BLOCKS % GRID
        start_block = pid * blocks_per_prog + tl.minimum(pid, extra_progs)
        end_block = start_block + blocks_per_prog + tl.where(pid < extra_progs, 1, 0)
        step: tl.constexpr = 1
    else:
        start_block = pid
        end_block = N_BLOCKS
        step: tl.constexpr = GRID
    for block_id in tl.range(
        start_block, end_block, step, num_stages=NUM_STAGES, loop_unroll_factor=UNROLL
    ):
        if ROWS_PER_BLOCK > 0:
            row = block_id * ROWS_PER_BLOCK + (lane >> ROW_SHIFT)
            diagonal_index = lane & (DIAG_LEN - 1)
            flat_index = block_id * BLOCK + lane
        elif MODE == MODE_SINGLE_ROW:
            blocks_per_row: tl.constexpr = DIAG_LEN // BLOCK
            row = block_id // blocks_per_row
            diagonal_index = (block_id % blocks_per_row) * BLOCK + lane
            flat_index = row * DIAG_LEN + diagonal_index
        else:
            flat_index = block_id * BLOCK + lane
            valid = flat_index < N_TOTAL
            row = flat_index // DIAG_LEN
            diagonal_index = flat_index % DIAG_LEN

        if N_VIEW == 1:
            # One view axis: row is already its coordinate, so the mod-chain is redundant.
            row_base = row * T0
        elif N_VIEW > 0:
            # View-row -> grad_output offset. The view index is row-major, so the decomposition
            # runs from the last axis backwards; padding (size 1, stride 0) contributes nothing,
            # so all six axes are unrolled unconditionally.
            remaining = row
            coord_5 = remaining % S5
            remaining = remaining // S5
            coord_4 = remaining % S4
            remaining = remaining // S4
            coord_3 = remaining % S3
            remaining = remaining // S3
            coord_2 = remaining % S2
            remaining = remaining // S2
            coord_1 = remaining % S1
            remaining = remaining // S1
            coord_0 = remaining % S0
            row_base = (
                coord_0 * T0
                + coord_1 * T1
                + coord_2 * T2
                + coord_3 * T3
                + coord_4 * T4
                + coord_5 * T5
            )
        else:
            row_base = tl.zeros_like(row)

        if WIDE == WIDE_FULL:
            source = (
                row_base.to(tl.int64)
                + diagonal_index.to(tl.int64) * DIAG_STRIDE
                + DIAG_BASE
            )
            destination = flat_index.to(tl.int64)
        elif WIDE == WIDE_CAST:
            source = (row_base + diagonal_index * DIAG_STRIDE + DIAG_BASE).to(tl.int64)
            destination = flat_index.to(tl.int64)
        else:
            source = row_base + diagonal_index * DIAG_STRIDE + DIAG_BASE
            destination = flat_index

        if MODE == MODE_GENERAL:
            value = tl.load(grad_output_ptr + source, mask=valid, other=0)
            tl.store(grad_input_ptr + destination, value, mask=valid)
        else:
            # The row mode tiles the output exactly, so every lane is a valid gather.
            value = tl.load(grad_output_ptr + source)
            tl.store(grad_input_ptr + destination, value)


def _highest_power_of_two_divisor(value):
    divisor = 1
    while value % (divisor * 2) == 0:
        divisor *= 2
    return divisor


def _choose_block(diag_len, element_size, n_total):
    """Pick the block of lanes and the launch mode that folds the diagonal onto blocks.

    * A power-of-two ``diag_len`` that fills the budget tiles one view row per block. A narrower
      row is packed several to a block for wider elements when the packed grid still fills the
      persistent program set; exact division keeps the unmasked row path.
    * A diagonal carrying a small odd factor cannot fill a block with whole rows; it keeps the
      widest dividing block when one exists, otherwise the masked flat path (a 1-lane block would
      idle the machine).
    """
    lane_target = max(MIN_BLOCK, LANE_BYTES // max(element_size, 1))
    max_block = MAX_BLOCK if element_size > 2 else MAX_BLOCK_NARROW
    budget = min(max_block, triton.next_power_of_2(lane_target))
    divisor = _highest_power_of_two_divisor(diag_len)
    if divisor == diag_len:
        if diag_len >= budget:
            return budget, MODE_SINGLE_ROW, 0, 0
        if n_total // SMALL_SHAPE_BLOCKS <= budget:
            packed = max(
                diag_len, triton.next_power_of_2(max(1, n_total // SMALL_SHAPE_BLOCKS))
            )
            if packed > diag_len and packed <= budget and n_total % packed == 0:
                return (
                    packed,
                    MODE_SINGLE_ROW,
                    packed // diag_len,
                    diag_len.bit_length() - 1,
                )
        if element_size > 2 and n_total // budget >= FIXED_GRID:
            if n_total % budget == 0:
                return (
                    budget,
                    MODE_SINGLE_ROW,
                    budget // diag_len,
                    diag_len.bit_length() - 1,
                )
            return budget, MODE_GENERAL, 0, 0
        # Narrow rows pack only past one full persistent wave, where the extra loop steps
        # overlap the gather latency.
        if n_total % budget == 0 and n_total // budget > FIXED_GRID:
            return (
                budget,
                MODE_SINGLE_ROW,
                budget // diag_len,
                diag_len.bit_length() - 1,
            )
        return diag_len, MODE_SINGLE_ROW, 0, 0
    if divisor >= MIN_BLOCK:
        return min(divisor, max_block), MODE_SINGLE_ROW, 0, 0
    return budget, MODE_GENERAL, 0, 0


def _diag_embed_backward_impl(
    grad_output: torch.Tensor, x: torch.Tensor, offset: int, dim1: int, dim2: int
):
    row_off = max(-offset, 0)
    col_off = max(offset, 0)
    rank = grad_output.ndim
    shape = list(grad_output.shape)
    strides = [1] * rank
    for axis in range(rank - 2, -1, -1):
        strides[axis] = strides[axis + 1] * shape[axis + 1]

    diag_len = min(shape[dim1] + min(offset, 0), shape[dim2] - max(offset, 0))
    if diag_len <= 0:
        return torch.empty_like(x)

    view_sizes = [shape[axis] for axis in range(rank) if axis != dim1 and axis != dim2]
    src_strides = [
        strides[axis] for axis in range(rank) if axis != dim1 and axis != dim2
    ]
    n_view = len(view_sizes)
    n_view_total = 1
    for size in view_sizes:
        n_view_total *= size
    n_total = n_view_total * diag_len

    # Fixed six-axis decomposition: size 1 needs no divide, stride 0 adds nothing.
    sizes = view_sizes + [1] * (_MAX_VIEW - n_view)
    srcs = src_strides + [0] * (_MAX_VIEW - n_view)

    # The diagonal advances dim1 and dim2 together, so its step and start are both constants.
    diag_stride = strides[dim1] + strides[dim2]
    diag_base = row_off * strides[dim1] + col_off * strides[dim2]
    largest_offset = (n_view_total - 1) * max(srcs) + diag_len * diag_stride + diag_base
    # The 32-bit path is only safe while the *byte* offset stays inside int32;
    # an element-offset check misses buffers above 2 GiB (e.g. 1025x1025x1024
    # fp16), whose byte addressing overflows and faults with a device Sip error.
    element_size = grad_output.element_size()
    if largest_offset >= 2**31 or n_total >= 2**31:
        wide = 2
    elif largest_offset * element_size >= 2**31:
        wide = 1
    else:
        wide = 0

    grad_input = torch.empty(
        view_sizes + [diag_len], dtype=grad_output.dtype, device=grad_output.device
    )

    block, mode, rows_per_block, row_shift = _choose_block(
        diag_len, element_size, n_total
    )
    n_blocks = triton.cdiv(n_total, block)
    if int(mode) == int(MODE_SINGLE_ROW):
        if rows_per_block > 0 and element_size <= 2:
            unroll = UNROLL_SHORT_ROW
        else:
            unroll = (
                UNROLL_SINGLE_ROW if block >= UNROLL_NARROW_BLOCK else UNROLL_SHORT_ROW
            )
    else:
        unroll = UNROLL_GENERAL
    contig = n_total >= CONTIG_MIN_ELEMS
    grid_target = FIXED_GRID_NARROW if (element_size <= 2 and contig) else FIXED_GRID
    nprog = min(grid_target, n_blocks)
    grid = (nprog,)
    with torch_device_fn.device(grad_output.device):
        _diag_embed_backward_kernel[grid](
            grad_output,
            grad_input,
            DIAG_LEN=diag_len,
            DIAG_STRIDE=diag_stride,
            DIAG_BASE=diag_base,
            N_VIEW=n_view,
            S0=sizes[0],
            S1=sizes[1],
            S2=sizes[2],
            S3=sizes[3],
            S4=sizes[4],
            S5=sizes[5],
            T0=srcs[0],
            T1=srcs[1],
            T2=srcs[2],
            T3=srcs[3],
            T4=srcs[4],
            T5=srcs[5],
            N_TOTAL=n_total,
            MODE=mode,
            ROWS_PER_BLOCK=rows_per_block,
            ROW_SHIFT=row_shift,
            WIDE=wide,
            N_BLOCKS=n_blocks,
            GRID=nprog,
            NUM_STAGES=NUM_STAGES,
            UNROLL=unroll,
            CONTIG=contig,
            BLOCK=block,
            num_warps=NUM_WARPS,
            num_stages=NUM_STAGES,
        )
    return grad_input


def diag_embed_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    offset: int = 0,
    dim1: int = -2,
    dim2: int = -1,
):
    """Gradient of ``torch.diag_embed``: the diagonal of the upstream gradient."""
    logger.debug("GEMS_ENFLAME_GCU400 DIAG_EMBED_BACKWARD")

    rank = x.ndim + 1
    a = dim1 % rank
    b = dim2 % rank

    if grad_output.numel() == 0:
        return torch.empty_like(x)

    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()

    return _diag_embed_backward_impl(grad_output, x, offset, a, b)


class DiagEmbedFunction(torch.autograd.Function):
    """autograd bridge so ``diag_embed`` differentiates through the Triton gather kernel."""

    @staticmethod
    def forward(ctx, x, offset, dim1, dim2):
        from .diag_embed import diag_embed

        ctx.offset = offset
        ctx.dim1 = dim1
        ctx.dim2 = dim2
        ctx.save_for_backward(x)
        return diag_embed(x, offset, dim1, dim2)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return (
            diag_embed_backward(grad_output, x, ctx.offset, ctx.dim1, ctx.dim2),
            None,
            None,
            None,
        )
