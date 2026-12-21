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

"""Atomics-free ``put(..., accumulate=True)`` for Kunlunxin (XPU).

``tl.atomic_add`` is not usable on this backend: it loses updates on duplicate
addresses (measured: ~1-5% of the adds with 512 duplicates per slot, and a
single masked lane was observed to add 40 times), and the same defect is
documented for ``index_reduce`` / ``ctc_loss`` backward.  ``put``'s accumulate
mode is a scatter-add, so it needs a different formulation.

This is the "winner loop" used by
``_kunlunxin/ops/_unsafe_masked_index_put_accumulate.py``, specialised for
``put``:

* A plain discrete store keeps exactly one writer per address, so one round
  picks one source per destination without any atomic;
* the sources that won are retired into private slots (``out_numel + i``), the
  rest claim the next round;
* after ``max_multiplicity`` rounds every source has been accounted for once,
  and a final pass writes ``out[d] = out[d] + sum_r value_of_round_r_winner(d)``.

Round kernels write only contiguous buffers (``dest_buf``) or addresses that
were just loaded; a ``tl.where``-computed store *address* reliably wedges the
card (status 721) on this backend, so the retire and claim halves are split.
The batch loop stops once no source is alive (one ``.cpu()`` read per batch).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Rounds per batch. Each batch costs one device->host read of the alive counters.
_ROUNDS_PER_BATCH = 8
# Hard stop for adversarial inputs (e.g. every source on one destination).
_MAX_BATCHES = 4096


@triton.jit(do_not_specialize=["N"])
def _put_acc_zero_kernel(ptr, N, BLOCK: tl.constexpr):
    """Zero a contiguous int32 buffer (replaces host ``tag.zero_()``)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offs, 0, mask=offs < N)


@triton.jit(do_not_specialize=["N", "out_numel"])
def _put_acc_prep_kernel(
    dest_buf,
    val_lookup,
    index_ptr,
    source_ptr,
    N,
    out_numel,
    SLOT_SCALE: tl.constexpr,
    SLOT_OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Flatten ``index`` into an int32 destination array; stage the values.

    ``SLOT_SCALE``/``SLOT_OFFSET`` map a logical slot to the real element slot
    (complex tensors are accumulated component-wise: slot ``i`` occupies real
    slots ``2*i`` and ``2*i + 1``).

    A source with a valid index gets ``dest = wrapped_index`` and its value in
    ``val_lookup[out_numel + i]``; an invalid one (the caller rejects those
    before launching, but stay in-bounds regardless) is parked on its private
    slot ``out_numel + i``.  Indices are clamped to int32: ``out_numel`` is
    below 2**31 for any tensor this path is used on.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < N
    src = tl.minimum(offs, N - 1)
    logical_numel = out_numel // SLOT_SCALE
    idx = tl.load(index_ptr + src).to(tl.int64)
    idx = tl.where(inb, idx, 0)
    idx = tl.where(idx < 0, idx + logical_numel, idx)
    valid = inb & (idx >= 0) & (idx < logical_numel)
    marker = (out_numel + offs).to(tl.int32)
    dest = idx.to(tl.int32) * SLOT_SCALE + SLOT_OFFSET
    tl.store(dest_buf + offs, tl.where(valid, dest, marker))
    # The value array is interleaved with the slot scale (complex tensors run
    # one component per call), so a source's component sits at
    # ``src * SLOT_SCALE + SLOT_OFFSET`` inside it.
    value = tl.load(source_ptr + src * SLOT_SCALE + SLOT_OFFSET)
    tl.store(val_lookup + out_numel + offs, value)


@triton.jit(do_not_specialize=["out_numel"])
def _put_acc_retire_kernel(dest_buf, tag_prev, out_numel, BLOCK: tl.constexpr):
    """Retire last round's winners: their destination becomes their private slot.

    A source whose destination holds its own marker won the previous round; it
    is removed from the competition so the next round can pick the next
    contribution for that target.  Only ``dest_buf`` (contiguous) is written.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(dest_buf + offs)
    w = tl.load(tag_prev + d)
    marker = (out_numel + offs).to(tl.int32)
    tl.store(dest_buf + offs, tl.where(w == marker, marker, d))


@triton.jit(do_not_specialize=["out_numel"])
def _put_acc_claim_kernel(dest_buf, tag_cur, out_numel, BLOCK: tl.constexpr):
    """Still-alive sources claim this round; one writer survives per target."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(dest_buf + offs)
    marker = (out_numel + offs).to(tl.int32)
    tl.store(tag_cur + d, marker)


@triton.jit(do_not_specialize=["out_numel"])
def _put_acc_finish_kernel(dest_buf, tag_last, alive, out_numel, BLOCK: tl.constexpr):
    """Retire the last round's winners and count the sources still alive."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(dest_buf + offs)
    w = tl.load(tag_last + d)
    marker = (out_numel + offs).to(tl.int32)
    d = tl.where(w == marker, marker, d)
    tl.store(dest_buf + offs, d)
    tl.store(alive + pid, tl.sum((d < out_numel).to(tl.int32), axis=0))


@triton.jit(do_not_specialize=["out_numel", "row"])
def _put_acc_combine_kernel(
    out_ptr,
    tag,
    val_lookup,
    out_numel,
    row,
    ROUNDS: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``out[d] += sum_r value of round-r winner on d``.

    ``tag[r][d] >= out_numel`` marks a winner (its private-slot marker, which is
    also the index of its value in ``val_lookup``); otherwise the read falls
    back to ``offs`` (a distinct, in-range address whose ``val_lookup`` entry is
    the zeroed target region), so the gather needs no mask.  ``out`` is both
    source and destination: each program owns a distinct block of offsets.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < out_numel
    acc = tl.load(out_ptr + offs, mask=inb, other=0).to(ACC_DTYPE)
    limit = out_numel.to(tl.int32)
    self_idx = offs.to(tl.int32)
    for r in tl.static_range(ROUNDS):
        tid = tl.load(tag + (r + 1) * row + offs)
        tid = tl.where(tid >= limit, tid, self_idx)
        acc += tl.load(val_lookup + tid).to(ACC_DTYPE)
    tl.store(out_ptr + offs, acc, mask=inb)


_ACC_DTYPE = {
    torch.float16: tl.float32,
    torch.bfloat16: tl.float32,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
    torch.int8: tl.int32,
    torch.uint8: tl.int32,
    torch.int16: tl.int32,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
}


def put_accumulate_into(
    out_row_major, index_flat, source_flat, slot_scale=1, slot_offset=0
):
    """In-place ``out_row_major += scatter(source_flat, index_flat)``, exact.

    ``out_row_major`` must be a contiguous tensor (any shape; it is treated as
    its row-major flattening, which is the order ``put`` addresses), and
    ``index_flat``/``source_flat`` contiguous 1-D with equal length.  Indices
    are expected to be in ``[-numel, numel)`` (the caller validates them); an
    out-of-range entry is ignored rather than written outside the tensor.
    """
    N = index_flat.numel()
    if N == 0 or out_row_major.numel() == 0:
        return out_row_major
    out_numel = out_row_major.numel()
    if out_numel >= 2**31:
        raise RuntimeError("put(accumulate=True) supports up to 2**31-1 elements")
    acc_dtype = _ACC_DTYPE.get(out_row_major.dtype)
    if acc_dtype is None:
        raise RuntimeError(
            f"put(accumulate=True) does not support {out_row_major.dtype}"
        )

    dev = out_row_major.device
    # 512 is the widest tile these round kernels lower cleanly: 1024/2048 make
    # the XPU vectorizer abort on the retire kernel's discrete gather (uni_sram
    # or an LLVM "dyn_cast on a non-existent value" assertion).  The lower
    # bound is 64, not 1: on this backend `tl.arange(0, n)` with n < 64 still
    # yields 64 lanes, which would run the round bookkeeping past its buffers.
    block = max(64, min(512, triton.next_power_of_2(N)))
    grid_m = (triton.cdiv(N, block),)
    m_pad = grid_m[0] * block
    block_n = max(64, min(1024, triton.next_power_of_2(out_numel)))
    grid_n = (triton.cdiv(out_numel, block_n),)

    # Target slots [0, out_numel) plus one private slot per source; the pad also
    # keeps the maskless tag gather in the combine pass in bounds.
    pad = max(m_pad, grid_n[0] * block_n - out_numel)
    row = out_numel + pad
    rounds = _ROUNDS_PER_BATCH

    # All-zero tag: 0 < out_numel always means "no winner" and can never equal
    # a marker (markers start at out_numel).
    tag = torch.zeros((rounds + 1) * row, dtype=torch.int32, device=dev)
    dest_buf = torch.empty(m_pad, dtype=torch.int32, device=dev)
    val_lookup = torch.zeros(row, dtype=out_row_major.dtype, device=dev)
    alive = torch.empty(grid_m[0], dtype=torch.int32, device=dev)

    with torch_device_fn.device(dev):
        _put_acc_prep_kernel[grid_m](
            dest_buf,
            val_lookup,
            index_flat,
            source_flat,
            N,
            out_numel,
            SLOT_SCALE=slot_scale,
            SLOT_OFFSET=slot_offset,
            BLOCK=block,
        )
        for batch in range(_MAX_BATCHES):
            if batch:
                zero_block = 1024
                _put_acc_zero_kernel[(triton.cdiv(tag.numel(), zero_block),)](
                    tag, tag.numel(), BLOCK=zero_block
                )
            for r in range(rounds):
                _put_acc_retire_kernel[grid_m](
                    dest_buf, tag[r * row :], out_numel, BLOCK=block
                )
                _put_acc_claim_kernel[grid_m](
                    dest_buf, tag[(r + 1) * row :], out_numel, BLOCK=block
                )
            _put_acc_finish_kernel[grid_m](
                dest_buf, tag[rounds * row :], alive, out_numel, BLOCK=block
            )
            _put_acc_combine_kernel[grid_n](
                out_row_major,
                tag,
                val_lookup,
                out_numel,
                row,
                ROUNDS=rounds,
                ACC_DTYPE=acc_dtype,
                BLOCK=block_n,
            )
            # The only device->host read of the loop. ``alive.cpu().sum()`` runs
            # the reduction on the host: this backend's device sum misbehaves on
            # small tensors (documented in the _unsafe_masked_index_put_accumulate
            # driver). Sum in Python over the small transferred list instead of
            # calling a PyTorch CPU reduction.
            if sum(alive.cpu().tolist()) == 0:
                break
        else:
            raise RuntimeError("put(accumulate=True) did not converge")
    return out_row_major
