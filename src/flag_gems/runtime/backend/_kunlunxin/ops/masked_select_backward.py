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
"""Kunlunxin override of :func:`flag_gems.masked_select_backward`.

``masked_select_backward(grad, input, mask)`` fills ``out`` (contiguous, same
shape as broadcast(input, mask)) with ``out[mask] = grad`` and zeros elsewhere.
It is an output-centric stream compaction whose cost is dominated by the
prefix sum and the monotone gather from ``grad``.

XPU3 compiler / hardware constraints that drive the implementation (all
reproduced with the probes under ``harness/perf_ir/masked_select_backward``):

* A ``tl.minimum`` clamp on per-lane load addresses de-vectorises the load to
  a per-lane gather (20-50x slower); worse, merely having a clamped load in a
  runtime branch inside a kernel poisons the affine codegen of the *other*
  branch as well.
* Therefore full tiles use pure affine loads (no clamp, no branch) and the
  partial tail uses a dedicated clamp+predicate kernel with a separate
  launch.  The mask load of full tiles stays affine block DMA.
* ``tl.where(sel, goff, 0)`` as a gather address makes every unselected lane
  load address 0 (same-address serialisation, ~16x slower); the monotone
  clamp ``tl.minimum(tl.maximum(goff, 0), grad_numel - 1)`` must be used.
* Masked loads (``mask=valid, other=...``) leak arbitrary in-bounds values on
  this stack, so the tail kernel clamps the address and applies an explicit
  ``valid`` predicate; all loads stay inside the allocations.
* A device kernel must never write pinned host memory (NOC fatal status 299).
  The count is packed with a 23-bit sequence tag into a device int64 scalar,
  copied asynchronously into a pinned host scalar and read by host spin; the
  copy is enqueued right after the count/scan kernel and before the apply
  kernels, so the readback overlaps with apply on multi-kernel paths
  (~14-16us readback floor only matters for single-kernel paths).
* The validation readback is skipped when ``grad.numel() >= n_elements``
  (the mask cannot select more than ``n_elements`` elements).
* The apply kernels overwrite every output element, so the result is
  allocated with ``torch.empty`` (no host memset kernel); only the
  ``grad.numel() == 0`` early-return path materialises zeros.

The host wrapper always returns a contiguous output (ATen's
``masked_select_backward`` materialises a dense result even for transposed or
channels-last inputs).
"""

import logging
import time

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.copy import copy_
from flag_gems.ops.masked_select_backward import _broadcast_views
from flag_gems.ops.neg import neg
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import bracket_next_power_of_2

logger = logging.getLogger(__name__)

_ERR_MSG = "Number of elements of source < number of ones in mask"
# Packed scalar layout: bits [0, 40) = count, bits [40, 63) = sequence tag.
_TAG_MASK = (1 << 23) - 1
_COUNT_MASK = (1 << 40) - 1
_TAG_COUNTER = 0
_STATE_CACHE = {}


def _next_tag():
    global _TAG_COUNTER
    tag = (_TAG_COUNTER + 1) & _TAG_MASK
    if tag == 0:
        tag = 1
    _TAG_COUNTER = tag
    return tag


def _readback_state(device):
    entry = _STATE_CACHE.get(device)
    if entry is None:
        dev_state = torch.zeros(1, dtype=torch.int64, device=device)
        pin_state = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        np_view = pin_state.numpy()
        entry = (dev_state, pin_state, np_view)
        _STATE_CACHE[device] = entry
    return entry


def _wait_tag(pin_state, np_view, dev_state, tag):
    v = int(np_view[0])
    if (v >> 40) == tag:
        return
    t0 = time.monotonic()
    it = 0
    while True:
        v = int(np_view[0])
        if (v >> 40) == tag:
            return
        it += 1
        if (it & 0xFFFF) == 0 and time.monotonic() - t0 > 5.0:
            torch_device_fn.synchronize()
            return


@libentry()
@triton.jit
def _msb_count_block_kernel(mask_ptr, part_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    selected = (tl.load(mask_ptr + offs) != 0).to(tl.int32)
    tl.store(part_ptr + pid, tl.sum(selected, axis=0))


@libentry()
@triton.jit(do_not_specialize=["seq_shift"])
def _msb_count_single_tag_kernel(mask_ptr, state_ptr, seq_shift, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    selected = (tl.load(mask_ptr + lane) != 0).to(tl.int32)
    total = tl.sum(selected, axis=0)
    tl.store(state_ptr, total.to(tl.int64) + seq_shift)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "tail_start", "tail_idx"])
def _msb_tail_count_kernel(
    mask_ptr, part_ptr, n_elements, tail_start, tail_idx, BLOCK_T: tl.constexpr
):
    lane = tl.arange(0, BLOCK_T)
    offs = tail_start + lane
    valid = offs < n_elements
    safe = tl.minimum(offs, n_elements - 1)
    selected = (tl.load(mask_ptr + safe) != 0) & valid
    cnt = tl.sum(selected.to(tl.int32), axis=0)
    tl.store(part_ptr + tail_idx, cnt)


@libentry()
@triton.jit(do_not_specialize=["n_blocks", "seq_shift"])
def _msb_scan_kernel(part_ptr, state_ptr, n_blocks, seq_shift, NP: tl.constexpr):
    offs = tl.arange(0, NP)
    valid = offs < n_blocks
    # ``part`` is allocated with NP slots, so the affine load stays in bounds;
    # padding lanes are discarded by the explicit ``valid`` predicate.
    counts = tl.load(part_ptr + offs)
    counts = tl.where(valid, counts, 0)
    total = tl.sum(counts, axis=0)
    tl.store(state_ptr, total.to(tl.int64) + seq_shift)
    prefixes = tl.cumsum(counts, axis=0) - counts
    tl.store(part_ptr + offs, prefixes)


@libentry()
@triton.jit(do_not_specialize=["grad_numel"])
def _msb_apply_block_kernel(
    grad_ptr,
    mask_ptr,
    part_ptr,
    out_ptr,
    grad_numel,
    USE_PREFIX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if USE_PREFIX:
        advance = tl.load(part_ptr + pid)
    else:
        advance = 0
    selected = tl.load(mask_ptr + offs) != 0
    grad_offsets = advance + tl.cumsum(selected.to(tl.int32), axis=0) - 1
    source_valid = selected & (grad_offsets < grad_numel)
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offs, tl.where(source_valid, values, 0))


@libentry()
@triton.jit(do_not_specialize=["grad_numel", "n_elements", "tail_start", "tail_idx"])
def _msb_apply_tail_kernel(
    grad_ptr,
    mask_ptr,
    part_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    tail_start,
    tail_idx,
    BLOCK_T: tl.constexpr,
):
    lane = tl.arange(0, BLOCK_T)
    offs = tail_start + lane
    valid = offs < n_elements
    safe_mask = tl.minimum(offs, n_elements - 1)
    advance = tl.load(part_ptr + tail_idx)
    selected = (tl.load(mask_ptr + safe_mask) != 0) & valid
    grad_offsets = advance + tl.cumsum(selected.to(tl.int32), axis=0) - 1
    source_valid = selected & (grad_offsets < grad_numel)
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offs, tl.where(source_valid, values, 0), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["grad_numel", "n_elements", "tail_start", "seq_shift"])
def _msb_tail_apply_tag_kernel(
    grad_ptr,
    mask_ptr,
    part_ptr,
    state_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    tail_start,
    seq_shift,
    BLOCK_T: tl.constexpr,
):
    lane = tl.arange(0, BLOCK_T)
    offs = tail_start + lane
    valid = offs < n_elements
    safe_mask = tl.minimum(offs, n_elements - 1)
    advance = tl.load(part_ptr)
    selected = (tl.load(mask_ptr + safe_mask) != 0) & valid
    selected_i = selected.to(tl.int32)
    tail_count = tl.sum(selected_i, axis=0)
    tl.store(state_ptr, (advance + tail_count).to(tl.int64) + seq_shift)
    grad_offsets = advance + tl.cumsum(selected_i, axis=0) - 1
    source_valid = selected & (grad_offsets < grad_numel)
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offs, tl.where(source_valid, values, 0), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["grad_numel", "last_idx", "seq_shift"])
def _msb_apply_block_tail1_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    state_ptr,
    grad_numel,
    last_idx,
    seq_shift,
    WRITE_TAG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    selected = (tl.load(mask_ptr + offs) != 0).to(tl.int32)
    grad_offsets = tl.cumsum(selected, axis=0) - 1
    source_valid = (selected != 0) & (grad_offsets < grad_numel)
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offs, tl.where(source_valid, values, 0))

    first_count = tl.sum(selected, axis=0)
    tail_selected = (tl.load(mask_ptr + last_idx) != 0).to(tl.int32)
    if WRITE_TAG:
        tl.store(state_ptr, (first_count + tail_selected).to(tl.int64) + seq_shift)
    tail_offset = first_count + tail_selected - 1
    tail_valid = (tail_selected != 0) & (tail_offset < grad_numel)
    tail_safe = tl.minimum(tl.maximum(tail_offset, 0), grad_numel - 1)
    tail_value = tl.load(grad_ptr + tail_safe)
    tl.store(out_ptr + last_idx, tl.where(tail_valid, tail_value, 0))


@libentry()
@triton.jit
def _msb_single_element_kernel(grad_ptr, mask_ptr, out_ptr):
    lane = tl.arange(0, 64)
    selected = tl.load(mask_ptr) != 0
    value = tl.load(grad_ptr)
    result = tl.where(lane == 0, tl.where(selected, value, 0), 0)
    tl.store(out_ptr + lane, result, mask=lane == 0)


@libentry()
@triton.jit(do_not_specialize=["grad_numel", "n_elements", "seq_shift"])
def _msb_small_clamped_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    state_ptr,
    grad_numel,
    n_elements,
    seq_shift,
    WRITE_TAG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    valid = lane < n_elements
    safe_mask = tl.minimum(lane, n_elements - 1)
    selected = (tl.load(mask_ptr + safe_mask) != 0) & valid
    selected_i = selected.to(tl.int32)
    if WRITE_TAG:
        total = tl.sum(selected_i, axis=0)
        tl.store(state_ptr, total.to(tl.int64) + seq_shift)
    grad_offsets = tl.cumsum(selected_i, axis=0) - 1
    source_valid = selected & (grad_offsets < grad_numel)
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + lane, tl.where(source_valid, values, 0), mask=valid)


# --------------------------------------------------------------------------
# Legacy sm_count-limited path, kept only as a correctness fallback for
# pathological sizes (num blocks > 8192 or tensors >= 2**31 elements).
# --------------------------------------------------------------------------
@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _legacy_count_kernel(
    mask_ptr,
    part_sums_ptr,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    offsets = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)

    count = 0
    for _ in range(start_block, last_block_id):
        count += tl.sum(
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)).to(tl.int32),
            axis=0,
        )
        offsets += BLOCK_SIZE
    valid = offsets < n_elements
    count += tl.sum(
        tl.where(
            valid,
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)),
            False,
        ).to(tl.int32),
        axis=0,
    )
    tl.store(part_sums_ptr + row_id, count)


@libentry()
@triton.jit(do_not_specialize=["num_programs"])
def _legacy_prefix_kernel(
    part_sums_ptr,
    total_count_ptr,
    num_programs,
    NP_BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, NP_BLOCK)
    valid = offsets < num_programs
    safe = tl.minimum(offsets, num_programs - 1)
    counts = tl.where(valid, tl.load(part_sums_ptr + safe), 0)
    tl.store(total_count_ptr, tl.sum(counts, axis=0))
    prefixes = tl.cumsum(counts, axis=0) - counts
    tl.store(part_sums_ptr + offsets, prefixes, mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _legacy_scatter_kernel(
    grad_ptr,
    mask_ptr,
    part_sums_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    offsets = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)

    grad_advance = tl.load(part_sums_ptr + row_id)

    for _ in range(start_block, last_block_id):
        selected = tl.where(
            offsets < n_elements,
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0,
            False,
        ).to(tl.int32)
        grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
        safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
        values = tl.load(grad_ptr + safe_grad)
        tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0))
        grad_advance += tl.sum(selected, axis=0)
        offsets += BLOCK_SIZE

    valid = offsets < n_elements
    selected = tl.where(
        valid, tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0, False
    ).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0), mask=valid)


def _legacy_real(grad, mask, out, validate=True):
    n_elements = out.numel()
    if n_elements == 0:
        return out
    if not grad.is_contiguous():
        grad = contiguous(grad)
    if not mask.is_contiguous():
        mask = contiguous(mask)
    grad_numel = grad.numel()
    if grad_numel == 0:
        return out

    total_count = torch.zeros((), dtype=torch.int64, device=out.device)
    block_size = bracket_next_power_of_2(n_elements, 128, 4096)
    num_warps = min(16, block_size // 32)
    sm_count = torch_device_fn.get_device_properties(mask.device).multi_processor_count
    num_blocks = triton.cdiv(n_elements, block_size)
    num_programs = min(num_blocks, sm_count)
    num_blocks_per_row = triton.cdiv(num_blocks, num_programs)
    num_programs = triton.cdiv(num_blocks, num_blocks_per_row)
    scan_block = triton.next_power_of_2(num_programs)
    index_dtype = torch.int32 if n_elements < 2**31 else torch.int64

    with torch_device_fn.device(out.device):
        part_sums = torch.empty(num_programs, dtype=index_dtype, device=out.device)
        _legacy_count_kernel[(num_programs,)](
            mask,
            part_sums,
            n_elements,
            num_blocks,
            num_blocks_per_row,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        _legacy_prefix_kernel[(1,)](
            part_sums,
            total_count,
            num_programs,
            NP_BLOCK=scan_block,
            num_warps=4,
        )
        _legacy_scatter_kernel[(num_programs,)](
            grad,
            mask,
            part_sums,
            out,
            grad_numel,
            n_elements,
            num_blocks,
            num_blocks_per_row,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    if validate and grad_numel < n_elements and grad_numel < total_count.item():
        raise RuntimeError(_ERR_MSG)
    return out


def _masked_select_backward_real(grad, mask, out, validate=True):
    n_elements = out.numel()
    if n_elements == 0:
        return out
    if not grad.is_contiguous():
        grad = contiguous(grad)
    if not mask.is_contiguous():
        mask = contiguous(mask)
    grad_numel = grad.numel()
    if grad_numel == 0:
        return out

    device = out.device
    dev_state, pin_state, np_state = _readback_state(device)
    seq_shift = _next_tag() << 40
    need_validate = validate and grad_numel < n_elements
    pow2 = (n_elements & (n_elements - 1)) == 0

    if n_elements == 1:
        # grad_numel > 0 here, so the validation condition (grad_numel < 1)
        # can never trigger; skip the tag/readback entirely.
        with torch_device_fn.device(device):
            _msb_single_element_kernel[(1,)](grad, mask, out, num_warps=4)
    elif n_elements >= 64 and n_elements <= 16384 and pow2:
        # Single dense block: count(tag) -> async copy -> apply(advance = 0).
        # When validation is impossible (grad_numel >= n_elements) the count
        # kernel and the readback are skipped altogether.
        with torch_device_fn.device(device):
            if need_validate:
                _msb_count_single_tag_kernel[(1,)](
                    mask, dev_state, seq_shift, BLOCK=n_elements, num_warps=4
                )
                pin_state.copy_(dev_state, non_blocking=True)
            _msb_apply_block_kernel[(1,)](
                grad,
                mask,
                dev_state,
                out,
                grad_numel,
                USE_PREFIX=False,
                BLOCK=n_elements,
                num_warps=4,
            )
    elif 4096 < n_elements < 8192 and n_elements == 4097:
        # One dense full block + single element tail fused into one kernel.
        block = 4096
        with torch_device_fn.device(device):
            _msb_apply_block_tail1_kernel[(1,)](
                grad,
                mask,
                out,
                dev_state,
                grad_numel,
                block,
                seq_shift,
                WRITE_TAG=need_validate,
                BLOCK=block,
                num_warps=4,
            )
            if need_validate:
                pin_state.copy_(dev_state, non_blocking=True)
    elif 4096 < n_elements < 8192:
        # One dense full block + clamped tail: count_block -> tail(apply+tag)
        # -> async copy -> apply full (advance = 0).
        block = 4096
        rem = n_elements - block
        block_t = max(64, triton.next_power_of_2(rem))
        with torch_device_fn.device(device):
            part = torch.empty(1, dtype=torch.int32, device=device)
            _msb_count_block_kernel[(1,)](mask, part, BLOCK=block, num_warps=4)
            _msb_tail_apply_tag_kernel[(1,)](
                grad,
                mask,
                part,
                dev_state,
                out,
                grad_numel,
                n_elements,
                block,
                seq_shift,
                BLOCK_T=block_t,
                num_warps=4,
            )
            if need_validate:
                pin_state.copy_(dev_state, non_blocking=True)
            _msb_apply_block_kernel[(1,)](
                grad,
                mask,
                part,
                out,
                grad_numel,
                USE_PREFIX=False,
                BLOCK=block,
                num_warps=4,
            )
    elif n_elements < 8192:
        # Small non-power-of-two (or < 64 lanes): single clamped pass.
        block = max(64, triton.next_power_of_2(n_elements))
        with torch_device_fn.device(device):
            _msb_small_clamped_kernel[(1,)](
                grad,
                mask,
                out,
                dev_state,
                grad_numel,
                n_elements,
                seq_shift,
                WRITE_TAG=need_validate,
                BLOCK=block,
                num_warps=4,
            )
            if need_validate:
                pin_state.copy_(dev_state, non_blocking=True)
    else:
        if n_elements <= 16384:
            block = 2048
        elif n_elements <= 2**21:
            block = 8192
        else:
            block = 16384
        grid_full = n_elements // block
        rem = n_elements - grid_full * block
        n_blocks = grid_full + (1 if rem else 0)
        np_block = triton.next_power_of_2(n_blocks)
        if n_blocks > 8192 or n_elements >= 2**31:
            return _legacy_real(grad, mask, out, validate)
        block_t = max(64, triton.next_power_of_2(rem)) if rem else 0
        tail_start = grid_full * block
        with torch_device_fn.device(device):
            part = torch.empty(np_block, dtype=torch.int32, device=device)
            _msb_count_block_kernel[(grid_full,)](mask, part, BLOCK=block, num_warps=4)
            if rem:
                _msb_tail_count_kernel[(1,)](
                    mask,
                    part,
                    n_elements,
                    tail_start,
                    grid_full,
                    BLOCK_T=block_t,
                    num_warps=4,
                )
            _msb_scan_kernel[(1,)](
                part, dev_state, n_blocks, seq_shift, NP=np_block, num_warps=4
            )
            if need_validate:
                pin_state.copy_(dev_state, non_blocking=True)
            _msb_apply_block_kernel[(grid_full,)](
                grad,
                mask,
                part,
                out,
                grad_numel,
                USE_PREFIX=True,
                BLOCK=block,
                num_warps=4,
            )
            if rem:
                _msb_apply_tail_kernel[(1,)](
                    grad,
                    mask,
                    part,
                    out,
                    grad_numel,
                    n_elements,
                    tail_start,
                    grid_full,
                    BLOCK_T=block_t,
                    num_warps=4,
                )

    if need_validate:
        tag = seq_shift >> 40
        _wait_tag(pin_state, np_state, dev_state, tag)
        count = int(np_state[0]) & _COUNT_MASK
        if grad_numel < count:
            raise RuntimeError(_ERR_MSG)
    return out


def masked_select_backward(grad, input, mask):
    logger.debug("GEMS_KUNLUNXIN MASKED_SELECT_BACKWARD")

    if mask.dtype != torch.bool:
        raise RuntimeError(
            f"masked_scatter_ only supports boolean masks, but got {mask.dtype}"
        )
    if grad.dtype != input.dtype:
        raise RuntimeError(
            "masked_scatter: expected self and source to have same dtypes but got "
            f"{input.dtype} and {grad.dtype}"
        )
    if grad.device != input.device or mask.device != input.device:
        raise RuntimeError("grad, input, and mask must be on the same device")

    if input.shape == mask.shape and mask.is_contiguous():
        out_shape = input.shape
        mask_contiguous = mask
    else:
        input_expanded, mask_expanded = _broadcast_views(input, mask)
        out_shape = input_expanded.shape
        mask_contiguous = contiguous(mask_expanded)

    n_elements = out_shape.numel()
    device = input.device
    if n_elements == 0:
        with torch_device_fn.device(device):
            return torch.empty(out_shape, dtype=input.dtype, device=device)
    if grad.numel() == 0:
        # No selected elements: all-zero result (also avoids grad_numel == 0
        # clamp arithmetic in the kernels).
        with torch_device_fn.device(device):
            return torch.zeros(out_shape, dtype=input.dtype, device=device)

    with torch_device_fn.device(device):
        result = torch.empty(out_shape, dtype=input.dtype, device=device)

    if input.is_complex():
        physical_grad = grad.conj() if grad.is_conj() else grad
        real_dtype = physical_grad.real.dtype
        real = torch.empty(out_shape, dtype=real_dtype, device=device)
        imag = torch.empty_like(real)
        _masked_select_backward_real(physical_grad.real, mask_contiguous, real)
        _masked_select_backward_real(
            neg(physical_grad.imag) if grad.is_conj() else physical_grad.imag,
            mask_contiguous,
            imag,
            validate=False,
        )
        copy_(result.real, real)
        copy_(result.imag, imag)
        return result

    _masked_select_backward_real(grad, mask_contiguous, result)
    return result
