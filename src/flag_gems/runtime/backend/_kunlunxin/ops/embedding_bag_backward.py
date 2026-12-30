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

"""Kunlunxin embedding-bag backward.

TritonXPU constraints that shape this implementation (verified on P800):

* data-dependent ``tl.atomic_add`` payloads do not lower (only constant
  payloads, e.g. a bincount, compile), so every scatter here is atomic-free;
* reductions along axis 0 of rank-2 tensors are rejected by the legalizer, so
  the original (block_l, block_d) generic kernels cannot be used;
* masked loads may ignore ``other=``, so every indirect load clamps its
  address and selects the value with ``tl.where``.

Dense SUM/MEAN reduces by target row: samples are grouped with the backend
sort on int32 keys and each row run is reduced by the scatter/reduce kernels.
Dense MAX is reduced over ``(row, feature)`` cells with the same sort and a
head-only run reduction.  Sparse output is a direct per-occurrence store in
position order.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_MAX_BLOCK = 1024
_VALIDATE_BLOCK = 256


@triton.jit(
    do_not_specialize=["num_indices", "num_offsets", "num_bags", "num_weights", "pad"]
)
def _ebb_validate(
    indices,
    offsets,
    mapping,
    bag_size,
    maximum_indices,
    err,
    keys_out,
    inv_bag,
    num_indices,
    num_offsets,
    num_bags,
    num_weights,
    embedding_dim: tl.constexpr,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    stride_m: tl.constexpr,
    stride_b: tl.constexpr,
    stride_x0: tl.constexpr,
    stride_x1: tl.constexpr,
    pad,
    has_map: tl.constexpr,
    check_size: tl.constexpr,
    check_sample: tl.constexpr,
    check_max: tl.constexpr,
    inline_bags: tl.constexpr,
    write_keys: tl.constexpr,
    compute_inv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    lane = tl.arange(0, BLOCK)
    code = tl.zeros((BLOCK,), tl.int32)

    live_n = off < num_indices
    i_safe = tl.where(live_n, off, 0)
    idx = tl.load(indices + i_safe * stride_i).to(tl.int64)
    bad_idx = live_n & ((idx < 0) | (idx >= num_weights))
    code |= bad_idx.to(tl.int32)

    bag_ok = tl.zeros((BLOCK,), tl.int1)
    if has_map:
        bag = tl.load(mapping + i_safe * stride_m).to(tl.int64)
        bag_ok = live_n & (bag >= 0) & (bag < num_bags)
        code |= 4 * (live_n & (~bag_ok)).to(tl.int32)
        prev_pos = tl.where((off > 0) & (off <= num_indices), off - 1, 0)
        prev_bag = tl.load(mapping + prev_pos * stride_m).to(tl.int64)
        bad_mono = (off > 0) & live_n & (bag < prev_bag)
        code |= 4 * bad_mono.to(tl.int32)
        if inline_bags:
            k_live = off < num_bags
            k_safe = tl.where(k_live, off, 0).to(tl.int64)
            o_start = tl.load(offsets + k_safe * stride_o).to(tl.int64)
            o_next_safe = tl.minimum(k_safe + 1, tl.maximum(num_offsets - 1, 0))
            o_next = tl.load(offsets + o_next_safe * stride_o).to(tl.int64)
            o_end = tl.where(k_safe + 1 < num_offsets, o_next, num_indices)
            nonempty = (
                k_live & (o_start >= 0) & (o_end > o_start) & (o_end <= num_indices)
            )
            st_safe = tl.minimum(tl.maximum(o_start, 0), tl.maximum(num_indices - 1, 0))
            en_safe = tl.minimum(
                tl.maximum(o_end - 1, 0), tl.maximum(num_indices - 1, 0)
            )
            b_first = tl.load(mapping + st_safe * stride_m).to(tl.int64)
            b_last = tl.load(mapping + en_safe * stride_m).to(tl.int64)
            bad_ep = nonempty & ((b_first != k_safe) | (b_last != k_safe))
            code |= 4 * bad_ep.to(tl.int32)
        if check_sample:
            bag_safe = tl.where(bag_ok, bag, 0).to(tl.int64)
            sample_size = tl.load(bag_size + bag_safe * stride_b)
            valid_idx = live_n & (idx >= 0) & (idx < num_weights) & (idx != pad)
            bad_sample = valid_idx & bag_ok & (sample_size <= 0)
            code |= 8 * bad_sample.to(tl.int32)
    if write_keys:
        # Inactive lanes clamp to sample 0 and recompute its key, so the
        # unmasked store at i_safe=0 is idempotent.
        valid_key = (idx >= 0) & (idx < num_weights) & (idx != pad)
        if has_map:
            valid_key = valid_key & (bag >= 0) & (bag < num_bags)
        key = tl.where(valid_key, idx, num_weights).to(keys_out.dtype.element_ty)
        tl.store(keys_out + i_safe, key)

    o_live = off < num_offsets
    o_safe = tl.where(o_live, off, 0)
    offv = tl.load(offsets + o_safe * stride_o)
    prev_safe = tl.where((off > 0) & (off <= num_offsets), off - 1, 0)
    prev = tl.load(offsets + prev_safe * stride_o)
    bad_off = o_live & ((offv < 0) | (offv > num_indices) | ((off > 0) & (offv < prev)))
    bad_off = bad_off | ((off == 0) & (num_offsets > 0) & (offv != 0))
    if num_offsets == num_bags + 1:
        bad_off = bad_off | ((off == num_bags) & (offv != num_indices))
    code |= 2 * bad_off.to(tl.int32)

    if check_size:
        b_live = off < num_bags
        b_safe = tl.where(b_live, off, 0)
        size = tl.load(bag_size + b_safe * stride_b)
        bstart = tl.load(offsets + b_safe * stride_o)
        bnxt = tl.minimum(b_safe + 1, tl.maximum(num_offsets - 1, 0))
        bend = tl.load(offsets + bnxt * stride_o)
        bend = tl.where(b_safe + 1 < num_offsets, bend, num_indices)
        bad_size = b_live & ((size < 0) | (size > bend - bstart))
        code |= 8 * bad_size.to(tl.int32)
    if compute_inv:
        b_live = off < num_bags
        b_safe = tl.where(b_live, off, 0)
        sz = tl.load(bag_size + b_safe * stride_b).to(tl.float32)
        inv = 1.0 / tl.maximum(sz, 1.0)
        tl.store(inv_bag + tl.where(b_live, off, num_bags + lane), inv)

    if check_max:
        n_cells = num_bags * embedding_dim
        x_safe = tl.where(off < n_cells, off, 0)
        row = x_safe // embedding_dim
        col = x_safe % embedding_dim
        mx = tl.load(maximum_indices + row * stride_x0 + col * stride_x1)
        limit = tl.maximum(num_weights, 1)
        bad_max = (off < n_cells) & ((mx < -1) | (mx >= limit))
        code |= 16 * bad_max.to(tl.int32)

    tl.store(err + pid, tl.max(code, 0))


@triton.jit(do_not_specialize=["num_indices", "num_offsets", "num_bags"])
def _ebb_validate_bags(
    offsets,
    mapping,
    err,
    num_indices,
    num_offsets,
    num_bags,
    stride_o: tl.constexpr,
    stride_m: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Validate that offset2bag endpoints match every bag range."""
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    k_live = off < num_bags
    k_safe = tl.where(k_live, off, 0).to(tl.int64)
    o_start = tl.load(offsets + k_safe * stride_o).to(tl.int64)
    o_next_safe = tl.minimum(k_safe + 1, tl.maximum(num_offsets - 1, 0))
    o_next = tl.load(offsets + o_next_safe * stride_o).to(tl.int64)
    o_end = tl.where(k_safe + 1 < num_offsets, o_next, num_indices)
    nonempty = k_live & (o_start >= 0) & (o_end > o_start) & (o_end <= num_indices)
    st_safe = tl.minimum(tl.maximum(o_start, 0), tl.maximum(num_indices - 1, 0))
    en_safe = tl.minimum(tl.maximum(o_end - 1, 0), tl.maximum(num_indices - 1, 0))
    b_first = tl.load(mapping + st_safe * stride_m).to(tl.int64)
    b_last = tl.load(mapping + en_safe * stride_m).to(tl.int64)
    bad_ep = nonempty & ((b_first != k_safe) | (b_last != k_safe))
    tl.store(err + pid, tl.max(4 * bad_ep.to(tl.int32), 0))


@triton.jit(do_not_specialize=["num_items", "bit_offset"])
def _ebb_radix_pass_single(
    in_k,
    in_p,
    out_k,
    out_p,
    num_items,
    bit_offset,
    BLOCK: tl.constexpr,
    NBIN: tl.constexpr,
    INIT: tl.constexpr = False,
):
    """One stable radix pass for a whole block (N <= BLOCK)."""
    lane = tl.arange(0, BLOCK)
    mask = lane < num_items
    lane_safe = tl.minimum(lane, num_items - 1)
    key = tl.load(in_k + lane_safe).to(tl.int32)
    if INIT:
        perm = lane_safe.to(tl.int32)
    else:
        perm = tl.load(in_p + lane_safe).to(tl.int32)
    digit = (key >> bit_offset) & (NBIN - 1)
    dest_idx = (lane - BLOCK).to(tl.int64)
    base = tl.zeros((), tl.int32)
    for b in range(NBIN):
        bin_mask = mask & (digit == b)
        cnt = tl.sum(tl.where(bin_mask, 1, 0), axis=0)
        local_rank = tl.cumsum(tl.where(bin_mask, 1, 0), axis=0) - 1
        dest_idx = tl.where(bin_mask, (base + local_rank).to(tl.int64), dest_idx)
        base = base + cnt
    tl.store(out_k + dest_idx, key)
    tl.store(out_p + dest_idx, perm)


@triton.jit(
    do_not_specialize=["num_indices", "num_offsets", "num_bags", "num_weights", "pad"]
)
def _ebb_dense_prepare_validate(
    indices,
    offsets,
    mapping,
    bag_size,
    keys_out,
    inv_bag,
    err,
    num_indices,
    num_offsets,
    num_bags,
    num_weights,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    stride_m: tl.constexpr,
    stride_b: tl.constexpr,
    pad,
    check_size: tl.constexpr,
    check_sample: tl.constexpr,
    compute_inv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Validate metadata and emit int32 grouping keys in one block."""
    pos = tl.arange(0, BLOCK)
    code = tl.zeros((BLOCK,), tl.int32)
    live_n = pos < num_indices
    n_safe = tl.where(live_n, pos, 0)
    idx = tl.load(indices + n_safe * stride_i).to(tl.int64)
    bag = tl.load(mapping + n_safe * stride_m).to(tl.int64)
    code |= (live_n & ((idx < 0) | (idx >= num_weights))).to(tl.int32)
    bag_ok = live_n & (bag >= 0) & (bag < num_bags)
    code |= 4 * (live_n & (~bag_ok)).to(tl.int32)
    prev_idx = tl.where((pos > 0) & (pos <= num_indices), pos - 1, 0)
    prev_bag = tl.load(mapping + prev_idx * stride_m).to(tl.int64)
    code |= 4 * ((pos > 0) & live_n & (bag < prev_bag)).to(tl.int32)

    valid = (
        live_n
        & (idx >= 0)
        & (idx < num_weights)
        & (idx != pad)
        & (bag >= 0)
        & (bag < num_bags)
    )
    key = tl.where(valid, idx, num_weights).to(keys_out.dtype.element_ty)
    tl.store(keys_out + pos, key)

    o_safe = tl.where(pos < num_offsets, pos, 0)
    offv = tl.load(offsets + o_safe * stride_o)
    prev_off_idx = tl.where((pos > 0) & (pos <= num_offsets), pos - 1, 0)
    prev_off = tl.load(offsets + prev_off_idx * stride_o)
    bad_off = (pos < num_offsets) & (
        (offv < 0) | (offv > num_indices) | ((pos > 0) & (offv < prev_off))
    )
    bad_off = bad_off | ((pos == 0) & (num_offsets > 0) & (offv != 0))
    if num_offsets == num_bags + 1:
        bad_off = bad_off | ((pos == num_bags) & (offv != num_indices))
    code |= 2 * bad_off.to(tl.int32)

    if check_sample:
        bag_safe = tl.where(bag_ok, bag, 0).to(tl.int64)
        sample_size = tl.load(bag_size + bag_safe * stride_b)
        valid_idx = live_n & (idx >= 0) & (idx < num_weights) & (idx != pad)
        code |= 8 * (valid_idx & bag_ok & (sample_size <= 0)).to(tl.int32)

    if check_size:
        b_safe = tl.where(pos < num_bags, pos, 0)
        size = tl.load(bag_size + b_safe * stride_b)
        bstart = tl.load(offsets + b_safe * stride_o)
        bnxt = tl.minimum(b_safe + 1, tl.maximum(num_offsets - 1, 0))
        bend = tl.load(offsets + bnxt * stride_o)
        bend = tl.where(b_safe + 1 < num_offsets, bend, num_indices)
        bad_size = (pos < num_bags) & ((size < 0) | (size > bend - bstart))
        code |= 8 * bad_size.to(tl.int32)

    if compute_inv:
        b_live = pos < num_bags
        b_safe = tl.where(b_live, pos, 0)
        sz = tl.load(bag_size + b_safe * stride_b).to(tl.float32)
        inv = 1.0 / tl.maximum(sz, 1.0)
        tl.store(inv_bag + tl.where(b_live, pos, num_bags + pos), inv)

    k_safe = tl.where(pos < num_bags, pos, 0).to(tl.int64)
    o_start = tl.load(offsets + k_safe * stride_o).to(tl.int64)
    o_next_safe = tl.minimum(k_safe + 1, tl.maximum(num_offsets - 1, 0))
    o_next = tl.load(offsets + o_next_safe * stride_o).to(tl.int64)
    o_end = tl.where(k_safe + 1 < num_offsets, o_next, num_indices)
    nonempty = (
        (pos < num_bags) & (o_start >= 0) & (o_end > o_start) & (o_end <= num_indices)
    )
    st_safe = tl.minimum(tl.maximum(o_start, 0), tl.maximum(num_indices - 1, 0))
    en_safe = tl.minimum(tl.maximum(o_end - 1, 0), tl.maximum(num_indices - 1, 0))
    b_first = tl.load(mapping + st_safe * stride_m).to(tl.int64)
    b_last = tl.load(mapping + en_safe * stride_m).to(tl.int64)
    bad_ep = nonempty & ((b_first != k_safe) | (b_last != k_safe))
    code |= 4 * bad_ep.to(tl.int32)
    tl.store(err, tl.max(code, 0))


@triton.jit(do_not_specialize=["num_indices", "num_bags", "num_weights", "pad"])
def _ebb_find_bags(
    indices,
    mapping,
    offsets,
    bags,
    num_indices,
    num_bags,
    num_weights,
    stride_i: tl.constexpr,
    stride_m: tl.constexpr,
    stride_o: tl.constexpr,
    pad,
    has_map: tl.constexpr,
    steps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per-sample bag index; an empty offset2bag falls back to offsets."""
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    live = pos < num_indices
    pos_safe = tl.where(live, pos, 0)
    if has_map:
        bag = tl.load(mapping + pos_safe * stride_m).to(tl.int64)
        bag = tl.where(live, bag, 0)
    else:
        lo = tl.zeros((BLOCK,), tl.int64)
        hi = tl.full((BLOCK,), num_bags, tl.int64)
        for _ in tl.static_range(steps):
            active = lo < hi
            mid = tl.minimum((lo + hi) // 2, tl.maximum(num_bags - 1, 0))
            start = tl.load(offsets + mid * stride_o).to(tl.int64)
            advance = start <= pos_safe
            lo = tl.where(active & advance, mid + 1, lo)
            hi = tl.where(active & (~advance), mid, hi)
        bag = lo - 1
    tl.store(bags + pos_safe, bag, live)


@triton.jit(do_not_specialize=["num_indices", "num_bags", "num_weights", "pad"])
def _ebb_build_keys(
    indices,
    bags,
    keys,
    num_indices,
    num_bags,
    num_weights,
    stride_i: tl.constexpr,
    pad,
    BLOCK: tl.constexpr,
):
    """key = index for valid samples, num_weights (sentinel group) otherwise."""
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    live = pos < num_indices
    pos_safe = tl.where(live, pos, 0)
    idx = tl.load(indices + pos_safe * stride_i).to(tl.int64)
    bag = tl.load(bags + pos_safe).to(tl.int64)
    # Inactive lanes clamp to sample 0 and recompute its key (idempotent store).
    valid = (
        (idx >= 0) & (idx < num_weights) & (idx != pad) & (bag >= 0) & (bag < num_bags)
    )
    tl.store(
        keys + pos_safe,
        tl.where(valid, idx, num_weights).to(keys.dtype.element_ty),
    )


@triton.jit(do_not_specialize=["num_items", "num_bags"])
def _ebb_gather_bags(
    perm,
    bags,
    out_bags,
    num_items,
    num_bags,
    BLOCK: tl.constexpr,
):
    """out_bags[p] = clamp(bags[perm[p]]), so later scatter kernels load an
    affine bag table instead of computing on a data-dependent index (which
    defeats TritonXPU vectorization)."""
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    live = pos < num_items
    ps = tl.where(live, pos, 0)
    sid = tl.load(perm + ps).to(tl.int64)
    bag = tl.load(bags + sid).to(tl.int64)
    safe = tl.minimum(tl.maximum(bag, 0), tl.maximum(num_bags - 1, 0))
    tl.store(out_bags + ps, safe)


@triton.jit(do_not_specialize=["total", "num_keys", "scratch_base"])
def _ebb_bounds_xsafe(
    sorted_keys,
    start,
    end,
    total,
    num_keys,
    scratch_base,
    BLOCK: tl.constexpr,
):
    """Mark run heads/tails into start/end without any colliding store."""
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    live = i < total
    i_safe = tl.where(live, i, 0)
    cur = tl.load(sorted_keys + i_safe).to(tl.int32)
    prev_safe = tl.where((i > 0) & (i <= total), i - 1, 0)
    prev = tl.load(sorted_keys + prev_safe).to(tl.int32)
    is_first = (i == 0) | (cur != prev)
    head = live & is_first & (cur < num_keys)
    new_group = live & (i > 0) & (cur != prev) & (prev < num_keys)
    last_group = live & (i == total - 1) & (cur < num_keys)
    tl.store(start + tl.where(head, cur, scratch_base + i), i.to(tl.int32))
    tl.store(end + tl.where(new_group, prev, scratch_base + i), i.to(tl.int32))
    tl.store(end + tl.where(last_group, cur, scratch_base + i), total)


@triton.jit(do_not_specialize=["total"])
def _ebb_scatter_vals(
    grad,
    perm,
    sorted_bags,
    bag_size,
    weights,
    inv_bag,
    vals,
    total,
    embedding_dim: tl.constexpr,
    stride_g0: tl.constexpr,
    stride_g1: tl.constexpr,
    stride_b: tl.constexpr,
    stride_w: tl.constexpr,
    mode: tl.constexpr,
    has_weights: tl.constexpr,
    use_inv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for base in range(pid * BLOCK, total, programs * BLOCK):
        flat = base + offs
        live = flat < total
        fs = tl.where(live, flat, 0)
        p = fs // embedding_dim
        col = fs % embedding_dim
        bag = tl.load(sorted_bags + p)
        g = tl.load(grad + bag * stride_g0 + col * stride_g1).to(tl.float32)
        if mode == 1:
            if use_inv:
                g = g * tl.load(inv_bag + bag)
            else:
                bsz = tl.load(bag_size + bag * stride_b).to(tl.float32)
                g = g / tl.maximum(bsz, 1.0)
        if has_weights:
            sid = tl.load(perm + p).to(tl.int64)
            g = g * tl.load(weights + sid * stride_w).to(tl.float32)
        tl.store(vals + fs, g)


@triton.jit(do_not_specialize=["total", "num_weights"])
def _ebb_reduce_flat(
    vals,
    start,
    end,
    out,
    total,
    num_weights,
    embedding_dim: tl.constexpr,
    count_freq: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for base in range(pid * BLOCK, total, programs * BLOCK):
        flat = base + offs
        live = flat < total
        fs = tl.where(live, flat, 0)
        row = fs // embedding_dim
        col = fs % embedding_dim
        first = tl.load(start + row)
        last = tl.load(end + row)
        cnt = tl.where(live, last - first, 0)
        k_max = tl.max(cnt, 0)
        acc = tl.zeros((BLOCK,), tl.float32)
        for k in range(0, k_max):
            act = k < cnt
            j = tl.where(act, first + k, 0)
            v = tl.load(vals + j * embedding_dim + col)
            acc += tl.where(act, v, 0.0)
        if count_freq:
            acc = acc / tl.maximum(cnt.to(tl.float32), 1.0)
        dst = tl.where(live, flat, total + pid * BLOCK + offs)
        tl.store(out + dst, acc.to(out.dtype.element_ty))


@triton.jit
def _ebb_scatter_vals_fast(
    grad,
    perm,
    sorted_bags,
    bag_size,
    weights,
    inv_bag,
    vals,
    embedding_dim: tl.constexpr,
    stride_g0: tl.constexpr,
    stride_g1: tl.constexpr,
    stride_b: tl.constexpr,
    stride_w: tl.constexpr,
    mode: tl.constexpr,
    has_weights: tl.constexpr,
    use_inv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fully-affine block version (grid covers [0, total) exactly)."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    flat = pid * BLOCK + offs
    p = flat // embedding_dim
    col = flat % embedding_dim
    bag = tl.load(sorted_bags + p)
    g = tl.load(grad + bag * stride_g0 + col * stride_g1).to(tl.float32)
    if mode == 1:
        if use_inv:
            g = g * tl.load(inv_bag + bag)
        else:
            bsz = tl.load(bag_size + bag * stride_b).to(tl.float32)
            g = g / tl.maximum(bsz, 1.0)
    if has_weights:
        sid = tl.load(perm + p).to(tl.int64)
        g = g * tl.load(weights + sid * stride_w).to(tl.float32)
    tl.store(vals + flat, g)


@triton.jit
def _ebb_reduce_flat_fast(
    vals,
    start,
    end,
    out,
    embedding_dim: tl.constexpr,
    count_freq: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fully-affine output block version (grid covers total exactly)."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    flat = pid * BLOCK + offs
    row = flat // embedding_dim
    col = flat % embedding_dim
    first = tl.load(start + row)
    last = tl.load(end + row)
    cnt = last - first
    k_max = tl.max(cnt, 0)
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in range(0, k_max):
        j = first + k
        v = tl.load(vals + j * embedding_dim + col)
        acc += tl.where(k < cnt, v, 0.0)
    if count_freq:
        acc = acc / tl.maximum(cnt.to(tl.float32), 1.0)
    tl.store(out + flat, acc.to(out.dtype.element_ty))


@triton.jit(do_not_specialize=["num_indices", "num_weights", "pad"])
def _ebb_sparse_prefix(
    indices,
    prefix,
    nnz,
    num_indices,
    num_weights,
    stride_i: tl.constexpr,
    pad,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    carry = tl.zeros((), tl.int32)
    for start in range(0, num_indices, BLOCK):
        pos = start + off
        live = pos < num_indices
        pos_safe = tl.where(live, pos, 0)
        idx = tl.load(indices + pos_safe * stride_i)
        sel = live & (idx >= 0) & (idx < num_weights) & (idx != pad)
        v = tl.where(sel, 1, 0)
        inc = tl.cumsum(v, 0)
        pos_store = tl.where(live, pos, num_indices)
        tl.store(prefix + pos_store, inc + carry)
        carry += tl.sum(v, 0)
    if tl.program_id(0) == 0:
        tl.store(nnz, carry)


@triton.jit
def _bf16_rne(x):
    """Round an f32 value to the nearest bf16 (ties-to-even), kept as f32.

    TritonXPU's bf16 conversion truncates, while ATen rounds to nearest even.
    Rounding the bits explicitly and keeping the result in f32 lets the final
    bf16 store (which may truncate) reproduce ATen exactly.
    """
    bits = x.to(tl.int32, bitcast=True)
    rounded = bits + 32767 + ((bits >> 16) & 1)
    return (rounded & -65536).to(tl.float32, bitcast=True)


@triton.jit(
    do_not_specialize=["tail", "total", "num_indices", "num_weights", "num_bags", "pad"]
)
def _ebb_sparse_flat(
    grad,
    indices,
    bags,
    bag_size,
    weights,
    prefix,
    values,
    tail,
    total,
    num_indices,
    num_weights,
    num_bags,
    embedding_dim: tl.constexpr,
    stride_g0: tl.constexpr,
    stride_g1: tl.constexpr,
    stride_i: tl.constexpr,
    stride_b: tl.constexpr,
    stride_w: tl.constexpr,
    pad,
    mode: tl.constexpr,
    has_weights: tl.constexpr,
    compact: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    for base in range(pid * BLOCK, total, programs * BLOCK):
        flat = base + offs
        pos = flat // embedding_dim
        col = flat % embedding_dim
        live = flat < total
        pos_safe = tl.where(live, pos, 0)
        idx = tl.load(indices + pos_safe * stride_i).to(tl.int64)
        bag = tl.load(bags + pos_safe).to(tl.int64)
        valid = (
            live
            & (idx >= 0)
            & (idx < num_weights)
            & (idx != pad)
            & (bag >= 0)
            & (bag < num_bags)
        )
        bag_safe = tl.where(valid, bag, 0)
        col_safe = tl.where(live, col, 0)
        g = tl.load(grad + bag_safe * stride_g0 + col_safe * stride_g1).to(tl.float32)
        if mode == 1:
            size = tl.load(bag_size + bag_safe * stride_b).to(tl.float32)
            size = tl.maximum(size, 1.0)
            if grad.dtype.element_ty == tl.bfloat16:
                inverse = _bf16_rne(1.0 / size)
            else:
                inverse = (1.0 / size).to(grad.dtype.element_ty).to(tl.float32)
            g = g * inverse
        if has_weights:
            g = g * tl.load(weights + pos_safe * stride_w).to(tl.float32)
        if compact:
            dst = tl.load(prefix + pos_safe) - 1
        else:
            dst = pos
        if grad.dtype.element_ty == tl.bfloat16:
            g = _bf16_rne(g)
        value_dst = tl.where(valid, dst, tail).to(tl.int64)
        tl.store(values + value_dst * embedding_dim + col_safe, g)


@triton.jit(do_not_specialize=["tail", "num_indices", "num_weights", "num_bags", "pad"])
def _ebb_sparse_indices(
    indices,
    bags,
    prefix,
    out_idx,
    tail,
    num_indices,
    num_weights,
    num_bags,
    stride_i: tl.constexpr,
    pad,
    compact: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    live = pos < num_indices
    pos_safe = tl.where(live, pos, 0)
    idx = tl.load(indices + pos_safe * stride_i).to(tl.int64)
    bag = tl.load(bags + pos_safe).to(tl.int64)
    valid = (
        live
        & (idx >= 0)
        & (idx < num_weights)
        & (idx != pad)
        & (bag >= 0)
        & (bag < num_bags)
    )
    if compact:
        dst = tl.load(prefix + pos_safe) - 1
    else:
        dst = pos
    dst_safe = tl.where(valid, dst, tail).to(tl.int64)
    tl.store(out_idx + dst_safe, idx)


@triton.jit(do_not_specialize=["num_indices", "num_weights", "pad"])
def _ebb_sparse_prefix_fast(
    indices,
    dst_rows,
    out_idx,
    nnz_buf,
    num_indices,
    num_weights,
    stride_i: tl.constexpr,
    pad,
    BLOCK: tl.constexpr,
):
    """One-pass affine compacting destination map for sparse output."""
    pid = tl.program_id(0)
    programs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    carry = tl.zeros((), tl.int32)
    total_blocks = num_indices // BLOCK
    for blk in range(pid, total_blocks, programs):
        pos = blk * BLOCK + offs
        idx = tl.load(indices + pos * stride_i)
        sel = (idx >= 0) & (idx < num_weights) & (idx != pad)
        v = sel.to(tl.int32)
        inc = tl.cumsum(v, 0)
        dst = tl.where(sel, inc + carry - 1, num_indices + pos)
        tl.store(dst_rows + pos, dst)
        tl.store(out_idx + dst.to(tl.int64), idx.to(tl.int64))
        carry += tl.sum(v, 0)
    if pid == programs - 1:
        tl.store(nnz_buf, carry)


@triton.jit(
    do_not_specialize=["num_indices", "num_offsets", "num_bags", "num_weights", "pad"]
)
def _ebb_sparse_prep_blocks(
    grad,
    indices,
    offsets,
    mapping,
    bag_size,
    rank_out,
    safe_bags,
    counts,
    err,
    inv_bag,
    num_indices,
    num_offsets,
    num_bags,
    num_weights,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    stride_m: tl.constexpr,
    stride_b: tl.constexpr,
    pad,
    check_size: tl.constexpr,
    check_sample: tl.constexpr,
    compute_inv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    pos = pid * BLOCK + offs
    code = tl.zeros((BLOCK,), tl.int32)
    idx = tl.load(indices + pos * stride_i).to(tl.int64)
    bag = tl.load(mapping + pos * stride_m).to(tl.int64)
    code |= ((idx < 0) | (idx >= num_weights)).to(tl.int32)
    bag_ok = (bag >= 0) & (bag < num_bags)
    code |= 4 * (~bag_ok).to(tl.int32)
    prev_pos = tl.where(pos > 0, pos - 1, 0)
    prev_bag = tl.load(mapping + prev_pos * stride_m).to(tl.int64)
    code |= 4 * ((pos > 0) & (bag < prev_bag)).to(tl.int32)
    tl.store(safe_bags + pos, tl.where(bag_ok, bag, 0))
    if check_sample:
        bag_safe = tl.where(bag_ok, bag, 0).to(tl.int64)
        sample_size = tl.load(bag_size + bag_safe * stride_b)
        valid_idx = (idx >= 0) & (idx < num_weights) & (idx != pad)
        code |= 8 * (valid_idx & bag_ok & (sample_size <= 0)).to(tl.int32)
    sel = (idx >= 0) & (idx < num_weights) & (idx != pad)
    v = sel.to(tl.int32)
    inc = tl.cumsum(v, 0)
    tl.store(rank_out + pos, inc)
    tl.store(counts + pid, tl.sum(v, 0))

    # The fast sparse path guarantees BLOCK >= num_offsets and BLOCK >= num_bags,
    # so offsets/bag validation and reciprocal precomputation need no loop.
    # Run them once (program 0): the bag-endpoint gathers would otherwise be
    # repeated by every position block and dominate the kernel.
    if pid == 0:
        ol = offs < num_offsets
        o_safe = tl.where(ol, offs, 0)
        offv = tl.load(offsets + o_safe * stride_o)
        prev_off_idx = tl.where((offs > 0) & (offs <= num_offsets), offs - 1, 0)
        prev_off = tl.load(offsets + prev_off_idx * stride_o)
        bad_off = ol & (
            (offv < 0) | (offv > num_indices) | ((offs > 0) & (offv < prev_off))
        )
        bad_off = bad_off | ((offs == 0) & (num_offsets > 0) & (offv != 0))
        bad_off = bad_off | (
            (num_offsets == num_bags + 1) & (offs == num_bags) & (offv != num_indices)
        )
        code |= 2 * bad_off.to(tl.int32)

        bl = offs < num_bags
        b_safe = tl.where(bl, offs, 0)
        o_start = tl.load(offsets + b_safe * stride_o).to(tl.int64)
        o_next_safe = tl.minimum(
            b_safe.to(tl.int64) + 1, tl.maximum(num_offsets - 1, 0)
        )
        o_next = tl.load(offsets + o_next_safe * stride_o).to(tl.int64)
        o_end = tl.where(b_safe.to(tl.int64) + 1 < num_offsets, o_next, num_indices)
        if check_size:
            size = tl.load(bag_size + b_safe * stride_b)
            bad_size = bl & ((size < 0) | (size > o_end - o_start))
            code |= 8 * bad_size.to(tl.int32)
        nonempty = bl & (o_start >= 0) & (o_end > o_start) & (o_end <= num_indices)
        st_safe = tl.minimum(tl.maximum(o_start, 0), tl.maximum(num_indices - 1, 0))
        en_safe = tl.minimum(tl.maximum(o_end - 1, 0), tl.maximum(num_indices - 1, 0))
        b_first = tl.load(mapping + st_safe * stride_m).to(tl.int64)
        b_last = tl.load(mapping + en_safe * stride_m).to(tl.int64)
        bad_ep = nonempty & ((b_first != b_safe) | (b_last != b_safe))
        code |= 4 * bad_ep.to(tl.int32)

        if compute_inv:
            sz = tl.load(bag_size + b_safe * stride_b).to(tl.float32)
            sz = tl.maximum(sz, 1.0)
            if grad.dtype.element_ty == tl.bfloat16:
                inv = _bf16_rne(1.0 / sz)
            else:
                inv = (1.0 / sz).to(grad.dtype.element_ty).to(tl.float32)
            tl.store(inv_bag + tl.where(bl, offs, num_bags + offs), inv)
    tl.store(err + pid, tl.max(code, 0))


@triton.jit(do_not_specialize=["num_blocks"])
def _ebb_sparse_scan_validate(
    counts,
    block_offsets,
    err,
    meta,
    num_blocks,
    BLOCK: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    c_safe = tl.minimum(offs, num_blocks - 1)
    live = offs < num_blocks
    cnt = tl.where(live, tl.load(counts + c_safe), 0)
    inc = tl.cumsum(cnt, 0)
    tl.store(block_offsets + offs, inc - cnt)
    perr = tl.where(live, tl.load(err + c_safe), 0)
    tl.store(meta, tl.sum(cnt, 0).to(meta.dtype.element_ty))
    tl.store(meta + 1, tl.max(perr, 0))


@triton.jit(do_not_specialize=["num_indices", "num_weights", "pad"])
def _ebb_sparse_write_blocks(
    indices,
    rank_out,
    block_offsets,
    dst_rows,
    num_indices,
    num_weights,
    stride_i: tl.constexpr,
    pad,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    pos = pid * BLOCK + offs
    idx = tl.load(indices + pos * stride_i).to(tl.int64)
    rank = tl.load(rank_out + pos)
    base = tl.load(block_offsets + pid)
    sel = (idx >= 0) & (idx < num_weights) & (idx != pad)
    dst = tl.where(sel, base + rank - 1, num_indices + pos)
    tl.store(dst_rows + pos, dst)


@triton.jit(do_not_specialize=["num_indices"])
def _ebb_sparse_write_idx(
    indices,
    dst_rows,
    out_idx,
    num_indices,
    stride_i: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    pos = pid * BLOCK + offs
    idx = tl.load(indices + pos * stride_i).to(tl.int64)
    dst = tl.load(dst_rows + pos).to(tl.int64)
    tl.store(out_idx + dst, idx)


@triton.jit(
    do_not_specialize=["num_indices", "num_offsets", "num_bags", "num_weights", "pad"]
)
def _ebb_sparse_prefix_validate(
    grad,
    indices,
    offsets,
    mapping,
    bag_size,
    dst_rows,
    out_idx,
    safe_bags,
    inv_bag,
    meta,
    num_indices,
    num_offsets,
    num_bags,
    num_weights,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    stride_m: tl.constexpr,
    stride_b: tl.constexpr,
    pad,
    check_size: tl.constexpr,
    check_sample: tl.constexpr,
    compute_inv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compact sparse COO rows and validate metadata in one launch."""
    offs = tl.arange(0, BLOCK)
    code = tl.zeros((BLOCK,), tl.int32)
    carry = tl.zeros((), tl.int32)
    total_blocks = num_indices // BLOCK
    for blk in range(0, total_blocks):
        pos = blk * BLOCK + offs
        idx = tl.load(indices + pos * stride_i).to(tl.int64)
        bag = tl.load(mapping + pos * stride_m).to(tl.int64)
        code |= ((idx < 0) | (idx >= num_weights)).to(tl.int32)
        bag_ok = (bag >= 0) & (bag < num_bags)
        code |= 4 * (~bag_ok).to(tl.int32)
        tl.store(safe_bags + pos, tl.where(bag_ok, bag, 0))
        prev_pos = tl.where(pos > 0, pos - 1, 0)
        prev_bag = tl.load(mapping + prev_pos * stride_m).to(tl.int64)
        code |= 4 * ((pos > 0) & (bag < prev_bag)).to(tl.int32)
        if check_sample:
            bag_safe = tl.where(bag_ok, bag, 0).to(tl.int64)
            sample_size = tl.load(bag_size + bag_safe * stride_b)
            valid_idx = (idx >= 0) & (idx < num_weights) & (idx != pad)
            code |= 8 * (valid_idx & bag_ok & (sample_size <= 0)).to(tl.int32)
        sel = (idx >= 0) & (idx < num_weights) & (idx != pad)
        v = sel.to(tl.int32)
        inc = tl.cumsum(v, 0)
        dst = tl.where(sel, inc + carry - 1, num_indices + pos)
        tl.store(dst_rows + pos, dst)
        tl.store(out_idx + dst.to(tl.int64), idx)
        carry += tl.sum(v, 0)

    o_safe = tl.where(offs < num_offsets, offs, 0)
    offv = tl.load(offsets + o_safe * stride_o)
    prev_off_idx = tl.where((offs > 0) & (offs <= num_offsets), offs - 1, 0)
    prev_off = tl.load(offsets + prev_off_idx * stride_o)
    bad_off = (offs < num_offsets) & (
        (offv < 0) | (offv > num_indices) | ((offs > 0) & (offv < prev_off))
    )
    bad_off = bad_off | ((offs == 0) & (num_offsets > 0) & (offv != 0))
    if num_offsets == num_bags + 1:
        bad_off = bad_off | ((offs == num_bags) & (offv != num_indices))
    code |= 2 * bad_off.to(tl.int32)

    if check_size:
        b_safe = tl.where(offs < num_bags, offs, 0)
        size = tl.load(bag_size + b_safe * stride_b)
        bstart = tl.load(offsets + b_safe * stride_o)
        bnxt = tl.minimum(b_safe + 1, tl.maximum(num_offsets - 1, 0))
        bend = tl.load(offsets + bnxt * stride_o)
        bend = tl.where(b_safe + 1 < num_offsets, bend, num_indices)
        bad_size = (offs < num_bags) & ((size < 0) | (size > bend - bstart))
        code |= 8 * bad_size.to(tl.int32)

    k_live = offs < num_bags
    k_safe = tl.where(k_live, offs, 0).to(tl.int64)
    o_start = tl.load(offsets + k_safe * stride_o).to(tl.int64)
    o_next_safe = tl.minimum(k_safe + 1, tl.maximum(num_offsets - 1, 0))
    o_next = tl.load(offsets + o_next_safe * stride_o).to(tl.int64)
    o_end = tl.where(k_safe + 1 < num_offsets, o_next, num_indices)
    nonempty = k_live & (o_start >= 0) & (o_end > o_start) & (o_end <= num_indices)
    st_safe = tl.minimum(tl.maximum(o_start, 0), tl.maximum(num_indices - 1, 0))
    en_safe = tl.minimum(tl.maximum(o_end - 1, 0), tl.maximum(num_indices - 1, 0))
    b_first = tl.load(mapping + st_safe * stride_m).to(tl.int64)
    b_last = tl.load(mapping + en_safe * stride_m).to(tl.int64)
    bad_ep = nonempty & ((b_first != k_safe) | (b_last != k_safe))
    code |= 4 * bad_ep.to(tl.int32)

    if compute_inv:
        # The fast sparse path guarantees num_bags <= BLOCK.
        bl = offs < num_bags
        bs = tl.where(bl, offs, 0)
        sz = tl.load(bag_size + bs * stride_b).to(tl.float32)
        sz = tl.maximum(sz, 1.0)
        if grad.dtype.element_ty == tl.bfloat16:
            inv = _bf16_rne(1.0 / sz)
        else:
            inv = (1.0 / sz).to(grad.dtype.element_ty).to(tl.float32)
        tl.store(inv_bag + tl.where(bl, offs, num_bags + offs), inv)

    if tl.program_id(0) == 0:
        tl.store(meta, carry.to(meta.dtype.element_ty))
        tl.store(meta + 1, tl.max(code, 0))


@triton.jit
def _ebb_sparse_vals_fast(
    grad,
    bags,
    bag_size,
    weights,
    inv_bag,
    dst_rows,
    values,
    embedding_dim: tl.constexpr,
    stride_g0: tl.constexpr,
    stride_g1: tl.constexpr,
    stride_b: tl.constexpr,
    stride_w: tl.constexpr,
    mode: tl.constexpr,
    has_weights: tl.constexpr,
    use_inv: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Affine block sparse value fill; excluded positions hit scratch rows."""
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    flat = pid * BLOCK + offs
    pos = flat // embedding_dim
    col = flat % embedding_dim
    bag = tl.load(bags + pos).to(tl.int64)
    g = tl.load(grad + bag * stride_g0 + col * stride_g1).to(tl.float32)
    if mode == 1:
        if use_inv:
            g = g * tl.load(inv_bag + bag)
        else:
            size = tl.load(bag_size + bag * stride_b).to(tl.float32)
            size = tl.maximum(size, 1.0)
            if grad.dtype.element_ty == tl.bfloat16:
                inverse = _bf16_rne(1.0 / size)
            else:
                inverse = (1.0 / size).to(grad.dtype.element_ty).to(tl.float32)
            g = g * inverse
    if has_weights:
        g = g * tl.load(weights + pos * stride_w).to(tl.float32)
    if grad.dtype.element_ty == tl.bfloat16:
        g = _bf16_rne(g)
    dst = tl.load(dst_rows + pos).to(tl.int64)
    tl.store(values + dst * embedding_dim + col, g)


def _raise_validation_error(code):
    if code & 1:
        raise RuntimeError("embedding_bag index is outside [0, num_weights)")
    if code & 2:
        raise RuntimeError(
            "offsets must start at zero, be nondecreasing, and end within indices"
        )
    if code & 4:
        raise RuntimeError("offset2bag does not match the bag boundaries")
    if code & 8:
        raise RuntimeError(
            "bag_size is invalid for the bag boundaries or nonpadding indices"
        )
    raise RuntimeError("maximum_indices contains an out-of-range row")


def _radix_sort_keys(keys, num_bits=None):
    if keys.dtype != torch.int32:
        keys = keys.to(torch.int32)
    n = keys.numel()
    if n <= 1:
        perm = torch.zeros((n,), dtype=torch.int64, device=keys.device)
        return keys.clone(), perm
    from .sort import radix_sort_low_mem  # backend-local reuse, no dispatch

    if num_bits is None:
        num_bits = 32
    values, perm = radix_sort_low_mem(keys.reshape(1, -1), k_bits=4, num_bits=num_bits)
    return values.reshape(-1), perm.reshape(-1)


def _sparse_prefix_block(n):
    """Prefix block for the sparse fast path.

    Avoids BLOCK=1024: the TritonXPU vectorizer rejects the prefix/validation
    kernel at that block size on P800 (it works for 256/512/2048).
    """
    block = min(2048, n & -n)
    if block == 1024:
        block = 512
    return block


def _embedding_bag_backward(
    grad,
    indices,
    offsets,
    offset2bag,
    bag_size,
    maximum_indices,
    num_weights,
    scale_grad_by_freq,
    mode,
    sparse,
    per_sample_weights=None,
    padding_idx=-1,
):
    logger.debug("GEMS_KUNLUNXIN EMBEDDING_BAG_BACKWARD")
    if grad.ndim != 2 or grad.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError("grad must be a two-dimensional floating-point tensor")
    if mode not in (0, 1, 2):
        raise RuntimeError("embedding_bag mode must be SUM (0), MEAN (1), or MAX (2)")
    if not isinstance(num_weights, int) or num_weights < 0:
        raise RuntimeError("num_weights must be a nonnegative integer")
    if padding_idx < -num_weights or padding_idx >= num_weights:
        if padding_idx != -1:
            raise RuntimeError("padding_idx must be within the number of embeddings")
    if padding_idx < -1:
        padding_idx += num_weights
    if sparse and scale_grad_by_freq:
        raise RuntimeError(
            "embedding_backward: scale_grad_by_freq not supported with sparse gradients"
        )
    n, b, d = indices.numel(), grad.shape[0], grad.shape[1]
    for name, tensor in (
        ("grad", grad),
        ("indices", indices),
        ("offsets", offsets),
        ("offset2bag", offset2bag),
        ("bag_size", bag_size),
        ("maximum_indices", maximum_indices),
    ):
        if tensor.device != grad.device or tensor.layout != torch.strided:
            raise RuntimeError(f"{name} must be strided and on the same device as grad")
        if name != "grad" and tensor.dtype not in (torch.int32, torch.int64):
            raise RuntimeError(f"{name} must have int32 or int64 dtype")
    if indices.ndim != 1 or offsets.ndim != 1 or offset2bag.ndim != 1:
        raise RuntimeError("indices, offsets, and offset2bag must be one-dimensional")
    if offsets.numel() not in (b, b + 1) or (b == 0 and n != 0):
        raise RuntimeError(
            "offsets length must match the number of bags, with an optional final boundary"
        )
    if offset2bag.numel() not in (0, n):
        raise RuntimeError("offset2bag must be empty or contain one entry per index")
    if (mode == 1 or (mode == 2 and not sparse)) and (
        bag_size.ndim != 1 or bag_size.numel() < b
    ):
        raise RuntimeError("bag_size must contain an entry for each bag")
    if mode == 2 and not sparse and maximum_indices.shape != grad.shape:
        raise RuntimeError("maximum_indices must have the same shape as grad for MAX")
    if per_sample_weights is not None:
        if mode != 0:
            raise RuntimeError("per_sample_weights is only supported for mode='sum'")
        if (
            per_sample_weights.ndim != 1
            or per_sample_weights.numel() != n
            or per_sample_weights.dtype != grad.dtype
            or per_sample_weights.device != grad.device
            or per_sample_weights.layout != torch.strided
        ):
            raise RuntimeError(
                "per_sample_weights must match indices length and grad dtype and device"
            )
    if (
        not sparse
        and n
        and d
        and torch.are_deterministic_algorithms_enabled()  # allow-torch-compute # torch-ok
    ):
        message = (
            "_embedding_bag_backward uses atomic accumulation and does not have "
            "a deterministic implementation"
        )
        if (
            torch.is_deterministic_algorithms_warn_only_enabled()  # allow-torch-compute # torch-ok
        ):
            warnings.warn(message, UserWarning, stacklevel=2)
        else:
            raise RuntimeError(message)

    pad = int(padding_idx)
    has_map = offset2bag.numel() != 0 and d != 0
    check_size = (mode == 1 or (mode == 2 and not sparse)) and d > 0
    check_sample = mode == 1 and d > 0
    check_max = mode == 2 and not sparse and d > 0
    num_offsets = offsets.numel()
    size_stride = bag_size.stride(0) if bag_size.ndim else 0
    max_strides = maximum_indices.stride() if maximum_indices.ndim == 2 else (0, 0)

    with torch_device_fn.device(grad.device):
        if check_max and n > 0 and num_weights > 0 and d > 0:
            return _max_backward(
                grad,
                indices,
                offsets,
                offset2bag,
                bag_size,
                maximum_indices,
                n,
                b,
                d,
                num_weights,
                pad,
                size_stride,
                max_strides,
            )
        fast_dense = (
            (not sparse)
            and mode in (0, 1)
            and n > 0
            and d > 0
            and num_weights > 0
            and has_map
            and offset2bag.numel() == n
            and offset2bag.stride(0) == 1
            and max(n, num_offsets, b) <= 4096
        )
        fast_sparse = False
        if (
            sparse
            and pad >= 0
            and n > 0
            and d > 0
            and num_weights > 0
            and has_map
            and offset2bag.numel() == n
            and offset2bag.stride(0) == 1
        ):
            fp = _sparse_prefix_block(n)
            fv = min(4096, (n * d) & -(n * d))
            fast_sparse = (
                fp >= 32
                and fv >= 32
                and n % fp == 0
                and (n * d) % fv == 0
                and fp >= max(num_offsets, b)
            )
        if fast_dense:
            return _dense_fast_backward(
                grad,
                indices,
                offsets,
                offset2bag,
                bag_size,
                n,
                b,
                d,
                num_weights,
                pad,
                mode,
                scale_grad_by_freq,
                per_sample_weights,
                size_stride,
            )
        if fast_sparse:
            return _sparse_fast_backward(
                grad,
                indices,
                offsets,
                offset2bag,
                bag_size,
                n,
                b,
                d,
                num_weights,
                pad,
                mode,
                per_sample_weights,
                size_stride,
            )
        # The validator clamps inactive lanes to slot 0, so empty inputs need a
        # one-element backing buffer to keep the unmasked loads in bounds.
        dummy = torch.empty((1,), dtype=torch.int64, device=grad.device)
        v_indices = indices if n else dummy
        v_offsets = offsets if num_offsets else dummy
        v_mapping = offset2bag if offset2bag.numel() else dummy
        v_bag_size = bag_size if bag_size.numel() else dummy
        v_maximum = maximum_indices if maximum_indices.numel() else dummy
        dense_general = (not sparse) and (not check_max)
        keys = torch.empty((n,), dtype=torch.int32, device=grad.device) if n else dummy
        inv_bag = (
            torch.empty((b + _VALIDATE_BLOCK,), dtype=torch.float32, device=grad.device)
            if mode == 1 and not sparse
            else grad
        )
        span = max(n, num_offsets, b * d if check_max else 0, b if check_size else 0, 1)
        nblocks = triton.cdiv(span, _VALIDATE_BLOCK)
        bag_blocks = triton.cdiv(b, _VALIDATE_BLOCK) if has_map and b > 0 else 0
        inline_bags = has_map and b > 0 and bag_blocks <= 1 and nblocks == 1
        err = torch.empty(
            (nblocks + (0 if inline_bags else bag_blocks),),
            dtype=torch.int32,
            device=grad.device,
        )
        _ebb_validate[(nblocks,)](
            v_indices,
            v_offsets,
            v_mapping,
            v_bag_size,
            v_maximum,
            err,
            keys if dense_general and has_map else v_indices,
            inv_bag,
            n,
            num_offsets,
            b,
            num_weights,
            d,
            indices.stride(0),
            offsets.stride(0),
            offset2bag.stride(0) if offset2bag.numel() else 0,
            size_stride,
            max_strides[0],
            max_strides[1],
            pad,
            has_map=has_map,
            check_size=check_size,
            check_sample=check_sample,
            check_max=check_max,
            inline_bags=inline_bags,
            write_keys=bool(dense_general and has_map),
            compute_inv=(mode == 1 and not sparse),
            BLOCK=_VALIDATE_BLOCK,
        )
        if bag_blocks and not inline_bags:
            _ebb_validate_bags[(bag_blocks,)](
                v_offsets,
                v_mapping,
                err[nblocks:],
                n,
                num_offsets,
                b,
                offsets.stride(0),
                offset2bag.stride(0),
                BLOCK=_VALIDATE_BLOCK,
            )
        if n == 0 or num_weights == 0 or (d == 0 and not sparse):
            code = max(err.tolist())
            if code:
                _raise_validation_error(code)
            if sparse:
                return torch.sparse_coo_tensor(
                    torch.empty((1, 0), dtype=torch.int64, device=grad.device),
                    torch.empty((0, d), dtype=grad.dtype, device=grad.device),
                    (num_weights, d),
                    dtype=grad.dtype,
                    device=grad.device,
                    is_coalesced=False,
                    check_invariants=False,
                )
            return torch.zeros((num_weights, d), dtype=grad.dtype, device=grad.device)

        if has_map and offset2bag.stride(0) == 1:
            # The forward mapping already holds the bag index per position.
            bags = offset2bag
        else:
            bags = torch.empty((n,), dtype=torch.int64, device=grad.device)
            _ebb_find_bags[(triton.cdiv(n, 256),)](
                indices,
                offset2bag,
                offsets,
                bags,
                n,
                b,
                num_weights,
                indices.stride(0),
                offset2bag.stride(0) if offset2bag.numel() else 0,
                offsets.stride(0),
                pad,
                has_map=has_map,
                steps=max(1, int(b).bit_length()),
                BLOCK=256,
            )

        if sparse:
            code = max(err.tolist())
            if code:
                _raise_validation_error(code)
            return _sparse_backward(
                grad,
                indices,
                bags,
                bag_size,
                per_sample_weights,
                n,
                b,
                d,
                num_weights,
                pad,
                mode,
                size_stride,
            )
        if not has_map:
            _ebb_build_keys[(triton.cdiv(n, 256),)](
                indices,
                bags,
                keys,
                n,
                b,
                num_weights,
                indices.stride(0),
                pad,
                BLOCK=256,
            )
        result = _dense_backward(
            grad,
            keys,
            bags,
            bag_size,
            inv_bag,
            n,
            b,
            d,
            num_weights,
            mode,
            scale_grad_by_freq,
            per_sample_weights,
            size_stride,
        )
        code = max(err.tolist())
        if code:
            _raise_validation_error(code)
        return result


def _sparse_backward(
    grad,
    indices,
    bags,
    bag_size,
    per_sample_weights,
    n,
    b,
    d,
    num_weights,
    pad,
    mode,
    size_stride,
):
    device = grad.device
    compact = pad >= 0 and n > 0
    if compact and d > 0:
        pblock = min(4096, n & -n)
        n_vals = n * d
        vblock = min(4096, n_vals & -n_vals)
        if pblock >= 32 and vblock >= 32 and n % pblock == 0 and n_vals % vblock == 0:
            dst_rows = torch.empty((n,), dtype=torch.int32, device=device)
            nnz_buf = torch.empty((1,), dtype=torch.int32, device=device)
            out_idx = torch.empty((1, 2 * n + 1), dtype=torch.int64, device=device)
            _ebb_sparse_prefix_fast[(1,)](
                indices,
                dst_rows,
                out_idx,
                nnz_buf,
                n,
                num_weights,
                indices.stride(0),
                pad,
                BLOCK=pblock,
            )
            nnz = int(nnz_buf.item())
            values = torch.empty((2 * n + 1, d), dtype=grad.dtype, device=device)
            if nnz:
                _ebb_sparse_vals_fast[(n_vals // vblock,)](
                    grad,
                    bags,
                    bag_size,
                    per_sample_weights if per_sample_weights is not None else grad,
                    grad,
                    dst_rows,
                    values,
                    d,
                    grad.stride(0),
                    grad.stride(1),
                    size_stride,
                    (
                        per_sample_weights.stride(0)
                        if per_sample_weights is not None
                        else 0
                    ),
                    mode=mode,
                    has_weights=per_sample_weights is not None,
                    use_inv=False,
                    BLOCK=vblock,
                )
            return torch.sparse_coo_tensor(
                out_idx[:, :nnz],
                values[:nnz],
                (num_weights, d),
                dtype=grad.dtype,
                device=device,
                is_coalesced=False,
                check_invariants=False,
            )
    if compact:
        prefix = torch.empty((n + 1,), dtype=torch.int32, device=device)
        nnz_buf = torch.empty((1,), dtype=torch.int32, device=device)
        _ebb_sparse_prefix[(1,)](
            indices,
            prefix,
            nnz_buf,
            n,
            num_weights,
            indices.stride(0),
            pad,
            BLOCK=1024,
        )
        nnz = int(nnz_buf.item())
    else:
        prefix = indices
        nnz = n
    out_idx = torch.empty((1, nnz + 1), dtype=torch.int64, device=device)
    values = torch.empty((nnz + 1, d), dtype=grad.dtype, device=device)
    block = 256
    if nnz and d and n:
        total = n * d
        grid = (min(triton.cdiv(total, block), 512),)
        _ebb_sparse_flat[grid](
            grad,
            indices,
            bags,
            bag_size,
            per_sample_weights if per_sample_weights is not None else grad,
            prefix,
            values,
            nnz,
            total,
            n,
            num_weights,
            b,
            d,
            grad.stride(0),
            grad.stride(1),
            indices.stride(0),
            size_stride,
            per_sample_weights.stride(0) if per_sample_weights is not None else 0,
            pad,
            mode=mode,
            has_weights=per_sample_weights is not None,
            compact=compact,
            BLOCK=block,
        )
    if nnz and n:
        _ebb_sparse_indices[(triton.cdiv(n, block),)](
            indices,
            bags,
            prefix,
            out_idx,
            nnz,
            n,
            num_weights,
            b,
            indices.stride(0),
            pad,
            compact=compact,
            BLOCK=block,
        )
    return torch.sparse_coo_tensor(
        out_idx[:, :nnz],
        values[:nnz],
        (num_weights, d),
        dtype=grad.dtype,
        device=device,
        is_coalesced=False,
        check_invariants=False,
    )


def _radix_sort_small(keys, n, num_weights, device):
    block = max(64, triton.next_power_of_2(n))
    alloc = block + n + block
    k_a = torch.empty((alloc,), dtype=torch.int32, device=device)
    k_b = torch.empty((alloc,), dtype=torch.int32, device=device)
    p_a = torch.empty((alloc,), dtype=torch.int32, device=device)
    p_b = torch.empty((alloc,), dtype=torch.int32, device=device)
    k_in = k_a[block : block + n]
    k_out = k_b[block : block + n]
    p_in = p_a[block : block + n]
    p_out = p_b[block : block + n]
    passes = max(1, (int(num_weights).bit_length() + 3) // 4)
    cur_k, cur_p, nxt_k, nxt_p = k_in, p_in, k_out, p_out
    for pas in range(passes):
        if pas == 0:
            src_k = keys
        else:
            src_k = cur_k
        _ebb_radix_pass_single[(1,)](
            src_k,
            cur_p,
            nxt_k,
            nxt_p,
            n,
            pas * 4,
            BLOCK=block,
            NBIN=16,
            INIT=pas == 0,
        )
        cur_k, nxt_k = nxt_k, cur_k
        cur_p, nxt_p = nxt_p, cur_p
    return cur_k, cur_p


def _dense_finish(
    sorted_keys,
    perm,
    grad,
    bags,
    bag_size,
    inv_bag,
    n,
    b,
    d,
    num_weights,
    mode,
    scale_grad_by_freq,
    per_sample_weights,
    size_stride,
    start=None,
    end=None,
):
    device = grad.device
    block = 256
    nblocks = triton.cdiv(n, block)
    scratch_base = ((num_weights + 1 + 15) // 16) * 16
    if start is None:
        se = torch.full(
            (2, scratch_base + nblocks * block),
            n,
            dtype=torch.int32,
            device=device,
        )
        start = se[0]
        end = se[1]
    _ebb_bounds_xsafe[(nblocks,)](
        sorted_keys,
        start,
        end,
        n,
        num_weights,
        scratch_base,
        BLOCK=block,
    )
    sorted_bags = torch.empty((n,), dtype=torch.int64, device=device)
    _ebb_gather_bags[(triton.cdiv(n, 256),)](perm, bags, sorted_bags, n, b, BLOCK=256)
    n_vals = n * d
    fast_vals = n_vals % 256 == 0
    vals = torch.empty(
        (n_vals * 2 if fast_vals else n_vals,), dtype=torch.float32, device=device
    )
    use_inv = mode == 1
    if fast_vals:
        fblock = min(4096, n_vals & -n_vals)
        _ebb_scatter_vals_fast[(n_vals // fblock,)](
            grad,
            perm,
            sorted_bags,
            bag_size,
            per_sample_weights if per_sample_weights is not None else grad,
            inv_bag,
            vals,
            d,
            grad.stride(0),
            grad.stride(1),
            size_stride,
            per_sample_weights.stride(0) if per_sample_weights is not None else 0,
            mode=mode,
            has_weights=per_sample_weights is not None,
            use_inv=use_inv,
            BLOCK=fblock,
        )
    else:
        block = 256
        vals_progs = min(triton.cdiv(n_vals, block), 512)
        _ebb_scatter_vals[(vals_progs,)](
            grad,
            perm,
            sorted_bags,
            bag_size,
            per_sample_weights if per_sample_weights is not None else grad,
            inv_bag,
            vals,
            n_vals,
            d,
            grad.stride(0),
            grad.stride(1),
            size_stride,
            per_sample_weights.stride(0) if per_sample_weights is not None else 0,
            mode=mode,
            has_weights=per_sample_weights is not None,
            use_inv=use_inv,
            BLOCK=block,
        )
    total = num_weights * d
    out = torch.empty((total,), dtype=grad.dtype, device=device)
    if total % 256 == 0:
        rblock = min(
            8192,
            total & -total,
            64 * triton.next_power_of_2(max(d, 1)),
        )
        _ebb_reduce_flat_fast[(total // rblock,)](
            vals,
            start,
            end,
            out,
            d,
            count_freq=bool(scale_grad_by_freq) and mode != 2,
            BLOCK=rblock,
        )
    else:
        grid_progs = min(triton.cdiv(total, 256), 512)
        out_buf = torch.empty(
            (total + grid_progs * 256,), dtype=grad.dtype, device=device
        )
        _ebb_reduce_flat[(grid_progs,)](
            vals,
            start,
            end,
            out_buf,
            total,
            num_weights,
            d,
            count_freq=bool(scale_grad_by_freq) and mode != 2,
            BLOCK=256,
        )
        out = out_buf[:total]
    return out.view(num_weights, d)


def _dense_backward(
    grad,
    keys,
    bags,
    bag_size,
    inv_bag,
    n,
    b,
    d,
    num_weights,
    mode,
    scale_grad_by_freq,
    per_sample_weights,
    size_stride,
):
    device = grad.device
    if n <= 4096:
        sorted_keys, perm = _radix_sort_small(keys, n, num_weights, device)
    else:
        sorted_keys, perm = _radix_sort_keys(
            keys, num_bits=max(1, int(num_weights).bit_length())
        )
    return _dense_finish(
        sorted_keys,
        perm,
        grad,
        bags,
        bag_size,
        inv_bag,
        n,
        b,
        d,
        num_weights,
        mode,
        scale_grad_by_freq,
        per_sample_weights,
        size_stride,
    )


def _dense_fast_backward(
    grad,
    indices,
    offsets,
    bags,
    bag_size,
    n,
    b,
    d,
    num_weights,
    pad,
    mode,
    scale_grad_by_freq,
    per_sample_weights,
    size_stride,
):
    device = grad.device
    block = max(64, triton.next_power_of_2(max(n, offsets.numel(), b)))
    keys = torch.empty((block,), dtype=torch.int32, device=device)
    err = torch.empty((1,), dtype=torch.int32, device=device)
    inv_bag = (
        torch.empty((b + block,), dtype=torch.float32, device=device)
        if mode == 1
        else grad
    )
    _ebb_dense_prepare_validate[(1,)](
        indices,
        offsets,
        bags,
        bag_size,
        keys,
        inv_bag,
        err,
        n,
        offsets.numel(),
        b,
        num_weights,
        indices.stride(0),
        offsets.stride(0),
        bags.stride(0),
        size_stride,
        pad,
        check_size=mode == 1,
        check_sample=mode == 1,
        compute_inv=mode == 1,
        BLOCK=block,
    )
    cur_k, cur_p = _radix_sort_small(keys[:n], n, num_weights, device)
    result = _dense_finish(
        cur_k,
        cur_p,
        grad,
        bags,
        bag_size,
        inv_bag,
        n,
        b,
        d,
        num_weights,
        mode,
        scale_grad_by_freq,
        per_sample_weights,
        size_stride,
    )
    code = int(err.item())
    if code:
        _raise_validation_error(code)
    return result


def _sparse_fast_backward(
    grad,
    indices,
    offsets,
    bags,
    bag_size,
    n,
    b,
    d,
    num_weights,
    pad,
    mode,
    per_sample_weights,
    size_stride,
):
    device = grad.device
    pblock = _sparse_prefix_block(n)
    n_vals = n * d
    vblock = min(4096, n_vals & -n_vals)
    dst_rows = torch.empty((n,), dtype=torch.int32, device=device)
    out_idx = torch.empty((1, 2 * n + 1), dtype=torch.int64, device=device)
    values = torch.empty((2 * n + 1, d), dtype=grad.dtype, device=device)
    safe_bags = torch.empty((n,), dtype=torch.int64, device=device)
    meta = torch.empty((2,), dtype=torch.int32, device=device)
    inv_bag = (
        torch.empty((b + pblock,), dtype=torch.float32, device=device)
        if mode == 1
        else grad
    )
    if n > 4096:
        num_blocks = n // pblock
        rank_out = torch.empty((n,), dtype=torch.int32, device=device)
        counts = torch.empty((num_blocks,), dtype=torch.int32, device=device)
        scan_block = max(64, triton.next_power_of_2(num_blocks))
        block_offsets = torch.empty((scan_block,), dtype=torch.int32, device=device)
        perr = torch.empty((num_blocks,), dtype=torch.int32, device=device)
        _ebb_sparse_prep_blocks[(num_blocks,)](
            grad,
            indices,
            offsets,
            bags,
            bag_size,
            rank_out,
            safe_bags,
            counts,
            perr,
            inv_bag,
            n,
            offsets.numel(),
            b,
            num_weights,
            indices.stride(0),
            offsets.stride(0),
            bags.stride(0),
            size_stride,
            pad,
            check_size=mode == 1,
            check_sample=mode == 1,
            compute_inv=mode == 1,
            BLOCK=pblock,
        )
        _ebb_sparse_scan_validate[(1,)](
            counts,
            block_offsets,
            perr,
            meta,
            num_blocks,
            BLOCK=scan_block,
        )
        _ebb_sparse_write_blocks[(num_blocks,)](
            indices,
            rank_out,
            block_offsets,
            dst_rows,
            n,
            num_weights,
            indices.stride(0),
            pad,
            BLOCK=pblock,
        )
        _ebb_sparse_write_idx[(num_blocks,)](
            indices,
            dst_rows,
            out_idx,
            n,
            indices.stride(0),
            BLOCK=pblock,
        )
    else:
        _ebb_sparse_prefix_validate[(1,)](
            grad,
            indices,
            offsets,
            bags,
            bag_size,
            dst_rows,
            out_idx,
            safe_bags,
            inv_bag,
            meta,
            n,
            offsets.numel(),
            b,
            num_weights,
            indices.stride(0),
            offsets.stride(0),
            bags.stride(0),
            size_stride,
            pad,
            check_size=mode == 1,
            check_sample=mode == 1,
            compute_inv=mode == 1,
            BLOCK=pblock,
        )
    if n_vals:
        _ebb_sparse_vals_fast[(n_vals // vblock,)](
            grad,
            safe_bags,
            bag_size,
            per_sample_weights if per_sample_weights is not None else grad,
            inv_bag,
            dst_rows,
            values,
            d,
            grad.stride(0),
            grad.stride(1),
            size_stride,
            per_sample_weights.stride(0) if per_sample_weights is not None else 0,
            mode=mode,
            has_weights=per_sample_weights is not None,
            use_inv=mode == 1,
            BLOCK=vblock,
        )
    nnz, code = (int(v) for v in meta.tolist())
    if code:
        _raise_validation_error(code)
    return torch.sparse_coo_tensor(
        out_idx[:, :nnz],
        values[:nnz],
        (num_weights, d),
        dtype=grad.dtype,
        device=device,
        is_coalesced=False,
        check_invariants=False,
    )


@triton.jit(
    do_not_specialize=["num_indices", "num_offsets", "num_bags", "num_weights", "pad"]
)
def _ebb_max_prepare(
    grad,
    indices,
    offsets,
    mapping,
    bag_size,
    maximum_indices,
    keys,
    vals,
    err,
    num_indices,
    num_offsets,
    num_bags,
    num_weights,
    embedding_dim: tl.constexpr,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    stride_m: tl.constexpr,
    stride_b: tl.constexpr,
    stride_g0: tl.constexpr,
    stride_g1: tl.constexpr,
    stride_x0: tl.constexpr,
    stride_x1: tl.constexpr,
    pad,
    has_map: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Validate dense MAX metadata and flatten (bag, feature) items in one launch."""
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    code = tl.zeros((BLOCK,), tl.int32)

    live_n = off < num_indices
    n_safe = tl.where(live_n, off, 0)
    idx = tl.load(indices + n_safe * stride_i).to(tl.int64)
    code |= (live_n & ((idx < 0) | (idx >= num_weights))).to(tl.int32)
    if has_map:
        bag = tl.load(mapping + n_safe * stride_m).to(tl.int64)
        bag_ok = live_n & (bag >= 0) & (bag < num_bags)
        code |= 4 * (live_n & (~bag_ok)).to(tl.int32)
        prev_pos = tl.where((off > 0) & (off <= num_indices), off - 1, 0)
        prev_bag = tl.load(mapping + prev_pos * stride_m).to(tl.int64)
        code |= 4 * ((off > 0) & live_n & (bag < prev_bag)).to(tl.int32)
        k_live = off < num_bags
        k_safe = tl.where(k_live, off, 0).to(tl.int64)
        o_start = tl.load(offsets + k_safe * stride_o).to(tl.int64)
        o_next_safe = tl.minimum(k_safe + 1, tl.maximum(num_offsets - 1, 0))
        o_next = tl.load(offsets + o_next_safe * stride_o).to(tl.int64)
        o_end = tl.where(k_safe + 1 < num_offsets, o_next, num_indices)
        nonempty = k_live & (o_start >= 0) & (o_end > o_start) & (o_end <= num_indices)
        st_safe = tl.minimum(tl.maximum(o_start, 0), tl.maximum(num_indices - 1, 0))
        en_safe = tl.minimum(tl.maximum(o_end - 1, 0), tl.maximum(num_indices - 1, 0))
        b_first = tl.load(mapping + st_safe * stride_m).to(tl.int64)
        b_last = tl.load(mapping + en_safe * stride_m).to(tl.int64)
        bad_ep = nonempty & ((b_first != k_safe) | (b_last != k_safe))
        code |= 4 * bad_ep.to(tl.int32)

    o_live = off < num_offsets
    o_safe = tl.where(o_live, off, 0)
    offv = tl.load(offsets + o_safe * stride_o)
    prev_safe = tl.where((off > 0) & (off <= num_offsets), off - 1, 0)
    prev = tl.load(offsets + prev_safe * stride_o)
    bad_off = o_live & ((offv < 0) | (offv > num_indices) | ((off > 0) & (offv < prev)))
    bad_off = bad_off | ((off == 0) & (num_offsets > 0) & (offv != 0))
    bad_off = bad_off | (
        (num_offsets == num_bags + 1) & (off == num_bags) & (offv != num_indices)
    )
    code |= 2 * bad_off.to(tl.int32)

    b_live = off < num_bags
    b_safe = tl.where(b_live, off, 0)
    size = tl.load(bag_size + b_safe * stride_b)
    bstart = tl.load(offsets + b_safe * stride_o)
    bnxt = tl.minimum(b_safe + 1, tl.maximum(num_offsets - 1, 0))
    bend = tl.load(offsets + bnxt * stride_o)
    bend = tl.where(b_safe + 1 < num_offsets, bend, num_indices)
    code |= 8 * (b_live & ((size < 0) | (size > bend - bstart))).to(tl.int32)

    total = num_bags * embedding_dim
    num_keys = num_weights * embedding_dim
    item_live = off < total
    item_safe = tl.where(item_live, off, 0)
    ibag = item_safe // embedding_dim
    icol = item_safe % embedding_dim
    mx = tl.load(maximum_indices + ibag * stride_x0 + icol * stride_x1).to(tl.int64)
    limit = tl.maximum(num_weights, 1)
    code |= 16 * (item_live & ((mx < -1) | (mx >= limit))).to(tl.int32)
    sz_item = tl.load(bag_size + ibag * stride_b).to(tl.int64)
    gval = tl.load(grad + ibag * stride_g0 + icol * stride_g1).to(tl.float32)
    # Inactive lanes clamp to item 0 and recompute its key/value (idempotent).
    valid = (sz_item > 0) & (mx >= 0) & (mx < num_weights) & (mx != pad)
    cell = mx * embedding_dim + icol
    key = tl.where(valid, cell, num_keys).to(keys.dtype.element_ty)
    tl.store(keys + item_safe, key)
    tl.store(vals + item_safe, tl.where(valid, gval, 0.0))
    tl.store(err + pid, tl.max(code, 0))


@triton.jit(do_not_specialize=["total", "num_keys"])
def _ebb_max_head_reduce(
    sorted_keys,
    perm,
    vals,
    start,
    end,
    out_buf,
    total,
    num_keys,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    live = i < total
    i_safe = tl.where(live, i, 0)
    key = tl.load(sorted_keys + i_safe).to(tl.int32)
    prev_safe = tl.where((i > 0) & (i <= total), i - 1, 0)
    prev = tl.load(sorted_keys + prev_safe).to(tl.int32)
    head = live & ((i == 0) | (key != prev)) & (key < num_keys)
    key_safe = tl.where(head, key, 0)
    st = tl.load(start + key_safe)
    en = tl.load(end + key_safe)
    cnt = tl.where(head, en - st, 0)
    k_max = tl.max(cnt, 0)
    acc = tl.zeros((BLOCK,), tl.float32)
    for k in range(0, k_max):
        in_run = k < cnt
        j = tl.where(in_run, i + k, 0)
        sid = tl.load(perm + j).to(tl.int64)
        vv = tl.load(vals + sid).to(tl.float32)
        acc += tl.where(in_run, vv, 0.0)
    dst = tl.where(head, key, num_keys + i_safe)
    tl.store(out_buf + dst.to(tl.int64), acc.to(out_buf.dtype.element_ty))


def _max_backward(
    grad,
    indices,
    offsets,
    mapping,
    bag_size,
    maximum_indices,
    n,
    b,
    d,
    num_weights,
    pad,
    size_stride,
    max_strides,
):
    device = grad.device
    total = b * d
    num_keys = num_weights * d
    keys = torch.empty((total,), dtype=torch.int32, device=device)
    vals = torch.empty((total,), dtype=torch.float32, device=device)
    prep_block = 256
    span = max(n, offsets.numel(), b)
    nblocks = max(triton.cdiv(span, prep_block), triton.cdiv(total, prep_block))
    err = torch.empty((nblocks,), dtype=torch.int32, device=device)
    has_map = mapping.numel() != 0
    _ebb_max_prepare[(nblocks,)](
        grad,
        indices,
        offsets,
        mapping if has_map else indices,
        bag_size,
        maximum_indices,
        keys,
        vals,
        err,
        n,
        offsets.numel(),
        b,
        num_weights,
        d,
        indices.stride(0),
        offsets.stride(0),
        mapping.stride(0) if has_map else 0,
        size_stride,
        grad.stride(0),
        grad.stride(1),
        max_strides[0],
        max_strides[1],
        pad,
        has_map=has_map,
        BLOCK=prep_block,
    )
    if total <= 4096:
        sorted_keys, perm = _radix_sort_small(keys, total, num_keys, device)
    else:
        sorted_keys, perm = _radix_sort_keys(
            keys, num_bits=max(1, int(num_keys).bit_length())
        )
    block = 256
    nblocks_b = triton.cdiv(total, block)
    scratch_base = num_keys
    se = torch.empty(
        (2, scratch_base + nblocks_b * block),
        dtype=torch.int32,
        device=device,
    )
    start_buf = se[0]
    end_buf = se[1]
    _ebb_bounds_xsafe[(nblocks_b,)](
        sorted_keys,
        start_buf,
        end_buf,
        total,
        num_keys,
        scratch_base,
        BLOCK=block,
    )
    out_buf = torch.zeros((num_keys + total,), dtype=grad.dtype, device=device)
    hblock = 256
    _ebb_max_head_reduce[(triton.cdiv(total, hblock),)](
        sorted_keys,
        perm,
        vals,
        start_buf,
        end_buf,
        out_buf,
        total,
        num_keys,
        BLOCK=hblock,
    )
    code = max(err.tolist())
    if code:
        _raise_validation_error(code)
    return out_buf[:num_keys].view(num_weights, d)


# Same-named alias for the ``embedding_bag_backward`` operator id declared in
# conf/operators.yaml (whose ATen entry point is ``_embedding_bag_backward``).
embedding_bag_backward = _embedding_bag_backward
