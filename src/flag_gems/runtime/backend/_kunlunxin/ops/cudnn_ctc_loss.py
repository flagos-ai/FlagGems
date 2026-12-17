# Copyright 2026 The FlagOS Contributors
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

import logging

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.cudnn_ctc_loss import (
    _check_lengths,
    _check_log_probs,
    _check_target_total,
    _cudnn_ctc_loss_impl,
    _InputStats,
    _lengths_to_tensor,
    _logaddexp,
    _logaddexp3,
    _validate_length_vectors,
    _validate_targets_tensor,
)
from flag_gems.runtime import torch_device_fn

from ._ctc_loss import _ctc_loss_bar

logger = logging.getLogger(__name__)


@triton.jit
def _collect_stats(labels, lengths, sizes, offsets, stats, n, count):
    # A short vector reduction may only see the first label on KL3. Scan
    # metadata in one program so offsets and bounds describe the same rows.
    lo = tl.full((), 0x7FFFFFFFFFFFFFFF, tl.int64)
    hi = tl.full((), -1, tl.int64)
    shortest, longest = lo, hi
    total = tl.full((), 0, tl.int64)
    for i in range(n):
        length = tl.load(lengths + i)
        size = tl.load(sizes + i)
        tl.store(offsets + i, total)
        total += size
        lo = tl.minimum(lo, length)
        hi = tl.maximum(hi, length)
        shortest = tl.minimum(shortest, size)
        longest = tl.maximum(longest, size)
    low = tl.full((), 0x7FFFFFFF, tl.int32)
    high = tl.full((), -1, tl.int32)
    for i in range(count):
        label = tl.load(labels + i)
        low = tl.minimum(low, label)
        high = tl.maximum(high, label)
    tl.store(stats, lo)
    tl.store(stats + 1, hi)
    tl.store(stats + 2, shortest)
    tl.store(stats + 3, longest)
    tl.store(stats + 4, total)
    tl.store(stats + 5, low)
    tl.store(stats + 6, high)


def _stage_inputs(targets, input_lengths, target_lengths, device, n):
    _validate_targets_tensor(targets)
    if max(targets.numel(), n) > 2**31 - 1:
        raise RuntimeError("CTC inputs exceed the KL3 i32 index range")
    labels = targets.contiguous().to(device)
    lengths = _lengths_to_tensor(input_lengths, device)
    sizes = _lengths_to_tensor(target_lengths, device)
    _validate_length_vectors(lengths, sizes, n)
    offsets = sizes.new_empty(n)
    stats = sizes.new_empty(7)
    _collect_stats[(1,)](labels, lengths, sizes, offsets, stats, n, labels.numel())
    result = _InputStats(*stats.tolist())
    _check_target_total(result, labels.numel())
    return (labels, lengths, sizes, offsets), result


@triton.jit
def _load_label(labels, start, size, s):
    valid = (s >= 0) & (s < 2 * size) & (s % 2 == 1)
    idx = tl.where(valid, start + s // 2, 0)
    return tl.where(valid, tl.load(labels + idx), 0)


@triton.jit
def _load_strided(x, t, b, label, strides: tl.constexpr):
    # An input view may span more than i32 elements even if its output fits.
    offset = t.to(tl.int64) * strides[0] + b.to(tl.int64) * strides[1]
    return tl.load(x + offset + label.to(tl.int64) * strides[2])


@triton.jit
def _compute_lattice(
    x,
    labels,
    lengths,
    sizes,
    offsets,
    lattice,
    T,
    N,
    C,
    strides: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Run alpha and beta in separate programs. Each cluster exchanges neighbours
    # through two shared rows, avoiding cross-core register gathers.
    pid = tl.program_id(0)
    b = pid % N
    reverse = pid >= N
    length = tl.load(lengths + b).to(tl.int32)
    size = tl.load(sizes + b).to(tl.int32)
    start = tl.load(offsets + b)
    s = tl.arange(0, BLOCK)
    label = _load_label(labels, start, size, s)
    direction = tl.where(reverse, 1, -1)
    neighbour = s + direction
    skip = s + 2 * direction
    can_skip = (
        (s % 2 == 1)
        & (skip >= 0)
        & (skip < 2 * size)
        & (label != _load_label(labels, start, size, skip))
    )
    initial = tl.where(reverse, s >= 2 * size - 1, s <= 1) & (s <= 2 * size)
    # TLE allocates down from the top of SM. Leave its last 64 bytes
    # untouched for the KL3 atomic scratch area.
    buf = tle.gpu.alloc([2 * BLOCK + 16], tl.float32, layout=None, scope=tle.gpu.smem)
    out = tle.gpu.alloc([BLOCK], tl.float32, layout=None, scope=tle.gpu.smem)
    # Use the same cluster sync group as the KL3 CTC forward kernel.
    group = tl.full((BLOCK,), 65535, tl.int32)
    prev = tl.full((BLOCK,), -float("inf"), tl.float32)
    tl.store(tle.gpu.local_ptr(buf, (s,)), prev)
    first = tl.maximum(0, tl.minimum(neighbour, BLOCK - 1))
    second = tl.maximum(0, tl.minimum(skip, BLOCK - 1))
    for i in range(length):
        # Wait for the previous row and for the copy to release out.
        _ctc_loss_bar(group)
        source = (i % 2) * BLOCK
        one = tl.load(tle.gpu.local_ptr(buf, (source + first,)))
        two = tl.load(tle.gpu.local_ptr(buf, (source + second,)))
        one = tl.where((neighbour >= 0) & (neighbour <= 2 * size), one, -float("inf"))
        acc = _logaddexp3(prev, one, two, can_skip)
        acc = tl.where((i == 0) & initial, 0.0, acc)
        t = tl.where(reverse, length - 1 - i, i)
        if strides is None:
            lp = tl.load(x + (t * N + b) * C + label)
        else:
            lp = _load_strided(x, t, b, label, strides)
        prev = tl.where(s <= 2 * size, acc + lp, -float("inf"))
        tl.store(tle.gpu.local_ptr(buf, (BLOCK - source + s,)), prev)
        # Beta excludes the emission at t, already counted in alpha.
        tl.store(tle.gpu.local_ptr(out, (s,)), tl.where(reverse, acc, prev))
        _ctc_loss_bar(group)
        tle.gpu.copy(out, lattice, [BLOCK], [(pid * T + t) * BLOCK])
    tl.debug_barrier()


@triton.jit
def _compute_loss(alpha, lengths, sizes, raw, loss, T, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    length = tl.load(lengths + b)
    size = tl.load(sizes + b)
    value = tl.full((), 0.0, tl.float32)
    if length > 0 and size > 0:
        end = alpha + (b * T + length - 1) * BLOCK + 2 * size
        value = -_logaddexp(tl.load(end), tl.load(end - 1))
    # An impossible alignment has no posterior. Keep infinity internally
    # so the gradient seed can distinguish it from a zero loss.
    tl.store(raw + b, value)
    empty = (length == 0) & (size == 0)
    value = tl.where(value == float("inf"), 0.0, value)
    tl.store(loss + b, tl.where(empty, float("inf"), value))


@triton.jit
def _seed_gradient(
    x, lengths, loss, grad, total, N, C, strides: tl.constexpr, BLOCK: tl.constexpr
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    safe = tl.minimum(pos, total - 1)
    batch = (safe // C) % N
    active = safe // (N * C) < tl.load(lengths + batch)
    aligned = tl.load(loss + batch) != float("inf")
    if strides is None:
        lp = tl.load(x + safe)
    else:
        lp = _load_strided(x, safe // (N * C), batch, safe % C, strides)
    tl.store(grad + pos, tl.where((pos < total) & active & aligned, tl.exp(lp), 0.0))


@triton.jit
def _subtract_posteriors(
    labels,
    lengths,
    sizes,
    offsets,
    lattice,
    loss,
    grad,
    T,
    N,
    C,
    BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    # A lane owns one (batch, time) row. Visiting states in order resolves
    # repeated labels and blank collisions without atomics or sorting.
    pid = tl.program_id(0)
    b = pid % N
    t = pid // N * TILE + tl.arange(0, TILE)
    length = tl.load(lengths + b)
    size = tl.load(sizes + b).to(tl.int32)
    start = tl.load(offsets + b)
    nll = tl.load(loss + b)
    if length > 0 and size > 0 and nll != float("inf"):
        valid = t < length
        safe = tl.minimum(t, length.to(tl.int32) - 1)
        row = lattice + (b * T + safe) * BLOCK
        # Give each time lane beyond T one private scratch element. This
        # keeps both transfers nonempty even with zero-length DMA disabled.
        base = (tl.minimum(t, T - 1) * N + b) * C
        scratch = T * N * C + (t - T) * N + b
        for s in range(2 * size + 1):
            label = _load_label(labels, start, size, s)
            a = tl.load(row + s)
            beta = tl.load(row + N * T * BLOCK + s)
            ptr = grad + tl.where(t < T, base + label, scratch)
            delta = tl.where(valid, tl.exp(a + beta + nll), 0.0)
            tl.store(ptr, tl.load(ptr) - delta)


def _run_ctc(x, targets, input_lengths, target_lengths, blank):
    _check_log_probs(x, blank)
    t, n, c = x.shape
    # Validate the uploaded labels. CPU views can share a cache key but
    # have different strides, and inference tensors have no version counter.
    args, stats = _stage_inputs(targets, input_lengths, target_lengths, x.device, n)
    labels, lengths, sizes, offsets = args
    maximum = _check_lengths(stats, labels.numel(), c, t)
    if stats.input_min < 0 or c == 0:
        raise RuntimeError("Expected non-negative input lengths and at least one class")
    # Three f32 rows share the 128 KiB TLE allocation window on KL3.
    block = max(64, triton.next_power_of_2(2 * maximum + 1))
    if 3 * block * 4 + 64 > 128 * 1024:
        raise RuntimeError("CTC state rows exceed KL3 shared memory")
    tile = 64
    seed_block = 256
    # Pad the final time tile with one scalar per missing (time, batch)
    # row, then round up to a full unmasked seed block.
    padded = triton.cdiv(x.numel() + (-t % tile) * n, seed_block) * seed_block
    if max(padded, 2 * n * t * block) > 2**31 - 1:
        raise RuntimeError("CTC buffers exceed the KL3 i32 index range")
    # _load_label redirects blank and padding lanes to index zero.
    if labels.numel() == 0:
        labels = labels.new_zeros(1)
    # Read transposed log probabilities directly. The native KL3 contiguous
    # copy can stall on a batch-major input transposed to time-major.
    strides = None if x.is_contiguous() else x.stride()
    lattice = x.new_empty((2, n, t, block))
    raw = x.new_empty(n)
    loss = x.new_empty(n)
    grad = x.new_empty(padded)
    desc = TensorDescriptor.from_tensor(lattice.view(-1), block_shape=[block])
    _compute_lattice[(2 * n,)](
        x, labels, lengths, sizes, offsets, desc, t, n, c, strides, block, num_warps=1
    )
    _compute_loss[(n,)](lattice, lengths, sizes, raw, loss, t, block)
    _seed_gradient[(padded // seed_block,)](
        x, lengths, raw, grad, x.numel(), n, c, strides, seed_block
    )
    _subtract_posteriors[(n * triton.cdiv(t, tile),)](
        labels, lengths, sizes, offsets, lattice, raw, grad, t, n, c, block, tile
    )
    return loss, grad[: x.numel()].view(t, n, c)


def cudnn_ctc_loss(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    blank=0,
    deterministic=True,
    zero_infinity=False,
):
    logger.debug("GEMS_KUNLUNXIN CUDNN_CTC_LOSS")
    with torch_device_fn.device(log_probs.device):
        if triton.runtime.driver.active.get_current_target().arch != 3:
            return _cudnn_ctc_loss_impl(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
                blank,
                deterministic,
                zero_infinity,
            )
        # Both modes use ordered updates. ATen applies zero_infinity to raw grads.
        return _run_ctc(log_probs, targets, input_lengths, target_lengths, blank)
