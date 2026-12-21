import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.unique_dim import unique_dim as _generic_unique_dim
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.libentry import libentry

from ..utils.int64 import compare_words
from .concatenation import cat as _cat
from .cumsum import cumsum as _cumsum
from .median import _words
from .nonzero import nonzero as _nonzero
from .sort import sort as _sort
from .sort import sort_stable as _sort_stable

logger = logging.getLogger(__name__)
_UNIQUE_DIM_COMPARE_BLOCK_SIZE = 1024
_UNIQUE_DIM_GATHER_BLOCK_SIZE = 1024
_UNIQUE_DIM_GROUP_SCAN_BLOCK_SIZE = 4096
_UNIQUE_DIM_RANK_SORT_MAX_KEYS = 2048
_UNIQUE_DIM_HASH_MIN_ROW_LEN = 1024
_UNIQUE_DIM_BUILD_KEY_FLOAT_BLOCK_SIZE = 256
_INT_DTYPE_BITS = {
    torch.bool: 1,
    torch.int8: 8,
    torch.uint8: 8,
    torch.int16: 16,
    torch.int32: 32,
    torch.float16: 16,
    torch.bfloat16: 16,
    torch.float32: 32,
}


@libentry()
@triton.jit
def _unique_dim_argsort_rank_kernel(
    keys_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    sorted_keys_ptr: tl.tensor,
    num_keys: int,
    BLOCK_SIZE: tl.constexpr,
    STORE_SORTED_KEYS: tl.constexpr,
    WIDE: tl.constexpr,
):
    row = ext.program_id(0)
    candidates = tl.arange(0, BLOCK_SIZE)
    mask = candidates < num_keys
    if WIDE:
        cur = tl.load(keys_ptr + 2 * row)
        cur_high = tl.load(keys_ptr + 2 * row + 1)
        vals = tl.load(keys_ptr + 2 * candidates, mask=mask, other=0)
        vals_high = tl.load(keys_ptr + 2 * candidates + 1, mask=mask, other=0)
        less = compare_words(vals, vals_high, cur, cur_high, "lt")
        equal = compare_words(vals, vals_high, cur, cur_high, "eq")
        before = (less | (equal & (candidates < row))) & mask
    else:
        cur = tl.load(keys_ptr + row)
        vals = tl.load(keys_ptr + candidates, mask=mask, other=0)
        before = ((vals < cur) | (vals == cur) & (candidates < row)) & mask
    rank = tl.sum(before.to(tl.int32), axis=0)
    tl.store(indices_ptr + rank, row)
    if STORE_SORTED_KEYS:
        if WIDE:
            tl.store(sorted_keys_ptr + 2 * rank, cur)
            tl.store(sorted_keys_ptr + 2 * rank + 1, cur_high)
        else:
            tl.store(sorted_keys_ptr + rank, cur)


@libentry()
@triton.jit
def _unique_dim_gather_1d_kernel(
    input_ptr: tl.tensor,
    index_ptr: tl.tensor,
    output_ptr: tl.tensor,
    num_elements: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    indices = tl.load(index_ptr + offsets, mask=mask, other=0)
    values = tl.load(input_ptr + indices, mask=mask)
    tl.store(output_ptr + offsets, values, mask=mask)


@libentry()
@triton.jit
def _unique_dim_group_id_kernel(
    composite_ptr: tl.tensor,
    group_id_ptr: tl.tensor,
    last_group_id_ptr: tl.tensor,
    num_rows: int,
    BLOCK_SIZE: tl.constexpr,
    WIDE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_rows
    prev_offsets = tl.where(offsets == 0, 0, offsets - 1)
    if WIDE:
        cur = tl.load(composite_ptr + 2 * offsets, mask=mask, other=0)
        cur_high = tl.load(composite_ptr + 2 * offsets + 1, mask=mask, other=0)
        prev = tl.load(
            composite_ptr + 2 * prev_offsets, mask=(offsets > 0) & mask, other=0
        )
        prev_high = tl.load(
            composite_ptr + 2 * prev_offsets + 1, mask=(offsets > 0) & mask, other=0
        )
        diff = ((cur != prev) | (cur_high != prev_high)) & mask
    else:
        cur = tl.load(composite_ptr + offsets, mask=mask, other=0)
        prev = tl.load(composite_ptr + prev_offsets, mask=(offsets > 0) & mask, other=0)
        diff = (cur - prev != 0) & mask
    diff = tl.where(offsets == 0, False, diff)
    group_id = tl.cumsum(diff.to(tl.int32), axis=0)
    tl.store(group_id_ptr + offsets, group_id, mask=mask)
    last = tl.sum(tl.where(offsets == num_rows - 1, group_id, 0), axis=0)
    tl.store(last_group_id_ptr, last)


@libentry()
@triton.jit
def _unique_dim_adjacent_diff_kernel(
    keys_ptr: tl.tensor,
    diff_ptr: tl.tensor,
    num_pairs: int,
    BLOCK_SIZE: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = ext.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_pairs
    next_offsets = offsets + 1
    if WIDE:
        prev = tl.load(keys_ptr + 2 * offsets, mask=mask, other=0)
        prev_high = tl.load(keys_ptr + 2 * offsets + 1, mask=mask, other=0)
        cur = tl.load(keys_ptr + 2 * next_offsets, mask=mask, other=0)
        cur_high = tl.load(keys_ptr + 2 * next_offsets + 1, mask=mask, other=0)
        diff = ((cur != prev) | (cur_high != prev_high)).to(tl.int32)
    else:
        prev = tl.load(keys_ptr + offsets, mask=mask, other=0)
        cur = tl.load(keys_ptr + next_offsets, mask=mask, other=0)
        diff = (cur != prev).to(tl.int32)
    tl.store(diff_ptr + offsets, diff, mask=mask)


@libentry()
@triton.jit
def _unique_dim_row_hash_chunk_kernel(
    flat_ptr: tl.tensor,
    chunk_hash_ptr: tl.tensor,
    num_rows: int,
    row_len: int,
    num_chunks: int,
    BLOCK_SIZE: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    offsets = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_len
    vals = tl.load(flat_ptr + row * row_len + offsets, mask=mask, other=0)
    # This hash is an equality prefilter. Collisions always run the original
    # full row comparison, so deterministic modular Int32 arithmetic is enough.
    vals_i32 = vals.to(tl.int32)
    offsets_i32 = offsets.to(tl.int32)
    mix = (vals_i32 + (offsets_i32 + 1) * 1009 + 9176) * 131071
    mix = tl.where(mask, mix, 0)
    tl.store(chunk_hash_ptr + row * num_chunks + chunk, tl.sum(mix, axis=0))


@libentry()
@triton.jit
def _unique_dim_row_hash_reduce_kernel(
    chunk_hash_ptr: tl.tensor,
    row_hash_ptr: tl.tensor,
    num_chunks: int,
    BLOCK_CHUNKS: tl.constexpr,
):
    row = ext.program_id(0)
    chunks = tl.arange(0, BLOCK_CHUNKS)
    mask = chunks < num_chunks
    vals = tl.load(chunk_hash_ptr + row * num_chunks + chunks, mask=mask, other=0)
    tl.store(row_hash_ptr + row, tl.sum(vals, axis=0))


@libentry()
@triton.jit
def _unique_dim_row_chunk_diff_kernel(
    flat_ptr: tl.tensor,
    sorted_indices_ptr: tl.tensor,
    row_chunk_diff_ptr: tl.tensor,
    num_rows: int,
    row_len: int,
    num_chunks: int,
    BLOCK_SIZE: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    offsets = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_len
    out = tl.full((), 0, dtype=tl.int32)
    if row == 0:
        out = tl.where(chunk == 0, 1, 0)
    else:
        cur_row = tl.load(sorted_indices_ptr + row)
        prev_row = tl.load(sorted_indices_ptr + row - 1)
        cur = tl.load(flat_ptr + cur_row * row_len + offsets, mask=mask)
        prev = tl.load(flat_ptr + prev_row * row_len + offsets, mask=mask)
        neq = (cur != prev) & mask
        has_diff = tl.sum(neq.to(tl.int32), axis=0) != 0
        out = has_diff.to(tl.int32)
    tl.store(row_chunk_diff_ptr + row * num_chunks + chunk, out)


@libentry()
@triton.jit
def _unique_dim_row_chunk_diff_hash_kernel(
    flat_ptr: tl.tensor,
    sorted_indices_ptr: tl.tensor,
    row_hash_ptr: tl.tensor,
    row_chunk_diff_ptr: tl.tensor,
    num_rows: int,
    row_len: int,
    num_chunks: int,
    BLOCK_SIZE: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    offsets = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_len
    out = tl.full((), 0, dtype=tl.int32)
    if row == 0:
        out = tl.where(chunk == 0, 1, 0)
    else:
        cur_row = tl.load(sorted_indices_ptr + row)
        prev_row = tl.load(sorted_indices_ptr + row - 1)
        cur_hash = tl.load(row_hash_ptr + cur_row)
        prev_hash = tl.load(row_hash_ptr + prev_row)
        if cur_hash != prev_hash:
            out = tl.where(chunk == 0, 1, 0)
        else:
            cur = tl.load(flat_ptr + cur_row * row_len + offsets, mask=mask)
            prev = tl.load(flat_ptr + prev_row * row_len + offsets, mask=mask)
            neq = (cur != prev) & mask
            has_diff = tl.sum(neq.to(tl.int32), axis=0) != 0
            out = has_diff.to(tl.int32)
    tl.store(row_chunk_diff_ptr + row * num_chunks + chunk, out)


@libentry()
@triton.jit
def _unique_dim_row_diff_reduce_kernel(
    row_chunk_diff_ptr: tl.tensor,
    is_first_ptr: tl.tensor,
    num_chunks: int,
    BLOCK_CHUNKS: tl.constexpr,
):
    row = ext.program_id(0)
    chunks = tl.arange(0, BLOCK_CHUNKS)
    mask = chunks < num_chunks
    vals = tl.load(row_chunk_diff_ptr + row * num_chunks + chunks, mask=mask, other=0)
    tl.store(is_first_ptr + row, tl.sum(vals, axis=0) != 0)


@libentry()
@triton.jit
def _unique_dim_row_single_chunk_first_kernel(
    flat_ptr: tl.tensor,
    sorted_indices_ptr: tl.tensor,
    is_first_ptr: tl.tensor,
    num_rows: int,
    row_len: int,
    BLOCK_SIZE: tl.constexpr,
):
    row = ext.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_len
    out = tl.full((), True, dtype=tl.int1)
    if row != 0:
        cur_row = tl.load(sorted_indices_ptr + row)
        prev_row = tl.load(sorted_indices_ptr + row - 1)
        cur = tl.load(flat_ptr + cur_row * row_len + offsets, mask=mask)
        prev = tl.load(flat_ptr + prev_row * row_len + offsets, mask=mask)
        neq = (cur != prev) & mask
        out = tl.sum(neq.to(tl.int32), axis=0) != 0
    tl.store(is_first_ptr + row, out)


@libentry()
@triton.jit
def _unique_dim_gather_moved_kernel(
    flat_ptr: tl.tensor,
    unique_indices_ptr: tl.tensor,
    output_ptr: tl.tensor,
    num_unique: int,
    row_len: int,
    BLOCK_SIZE: tl.constexpr,
):
    row = ext.program_id(0)
    chunk = ext.program_id(1)
    col = chunk * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = col < row_len
    src_row = tl.load(unique_indices_ptr + row)
    values = tl.load(flat_ptr + src_row * row_len + col, mask=mask)
    tl.store(output_ptr + row * row_len + col, values, mask=mask)


@libentry()
@triton.jit
def _unique_dim_inverse_permutation_kernel(
    sorted_indices_ptr: tl.tensor,
    inverse_ptr: tl.tensor,
    num_rows: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_rows
    sorted_indices = tl.load(sorted_indices_ptr + offsets, mask=mask, other=0)
    tl.store(inverse_ptr + sorted_indices, offsets.to(tl.int32), mask=mask)


@libentry()
@triton.jit
def _unique_dim_inverse_kernel(
    sorted_indices_ptr: tl.tensor,
    inverse_sorted_ptr: tl.tensor,
    inverse_ptr: tl.tensor,
    num_rows: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_rows
    sorted_indices = tl.load(sorted_indices_ptr + offsets, mask=mask)
    inverse_sorted = tl.load(inverse_sorted_ptr + offsets, mask=mask)
    tl.store(inverse_ptr + sorted_indices, inverse_sorted, mask=mask)


@libentry()
@triton.jit
def _unique_dim_counts_kernel(
    first_positions_ptr: tl.tensor,
    counts_ptr: tl.tensor,
    num_rows: int,
    num_unique: int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_unique
    positions = tl.load(first_positions_ptr + offsets, mask=mask)
    next_positions = tl.load(
        first_positions_ptr + offsets + 1, mask=offsets + 1 < num_unique, other=num_rows
    )
    tl.store(counts_ptr + offsets, next_positions - positions, mask=mask)


def _triton_num_warps(block_size: int) -> int:
    return 1


def _monotonic_key_bits(dtype: torch.dtype):
    """Return the per-element key width for ``dtype`` if it can be mapped
    into a monotonic int64 view, else ``None``."""
    return _INT_DTYPE_BITS.get(dtype)


_REMAP_INT = 0
_REMAP_FP16 = 1
_REMAP_FP32 = 2


def _remap_info(flat: torch.Tensor):
    """Return ``(int_view, remap_kind, key_offset)`` describing how to map this
    dtype to an order-preserving non-negative int64 in the fused key kernel.

    ``int_view`` reinterprets the buffer as an integer type the kernel can load
    directly (floats are bit-cast); the remap itself happens on-device.
    """
    dt = flat.dtype
    if dt == torch.bool:
        return (flat.view(torch.uint8), _REMAP_INT, 0)
    if dt == torch.uint8:
        return (flat, _REMAP_INT, 0)
    if dt == torch.int8:
        return (flat, _REMAP_INT, 1 << 7)
    if dt == torch.int16:
        return (flat, _REMAP_INT, 1 << 15)
    if dt == torch.int32:
        return (flat, _REMAP_INT, 1 << 31)
    if dt in (torch.float16, torch.bfloat16):
        return (flat.view(torch.int16), _REMAP_FP16, 0)
    if dt == torch.float32:
        return (flat.view(torch.int32), _REMAP_FP32, 0)
    raise NotImplementedError(dt)


@libentry()
@triton.jit
def _unique_dim_build_key_kernel(
    flat_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    group_id_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_rows: int,
    row_stride: tl.constexpr,
    col: int,
    KEY_OFFSET: tl.constexpr,
    KEY_SCALE: tl.constexpr,
    REMAP_KIND: tl.constexpr,
    FIRST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Preserve group_id * key_scale + monotonic(value) in two Int32 words."""
    pid = ext.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_rows
    if FIRST:
        row = offsets
    else:
        row = tl.load(indices_ptr + offsets, mask=mask, other=0)
    base = row * row_stride + col
    if REMAP_KIND == 0:
        x = tl.load(flat_ptr + base, mask=mask, other=0).to(tl.int32)
        if KEY_OFFSET == 2147483648:
            val = x.to(tl.uint32) ^ 2147483648
        else:
            val = (x + KEY_OFFSET).to(tl.uint32)
    elif REMAP_KIND == 1:
        bits = tl.load(flat_ptr + base, mask=mask, other=0).to(tl.uint32) & 65535
        sign = bits & 32768 != 0
        val = tl.where(sign, bits ^ 65535, bits ^ 32768)
    else:
        bits = tl.load(flat_ptr + base, mask=mask, other=0).to(tl.uint32)
        sign = bits & 2147483648 != 0
        val = tl.where(sign, bits ^ 4294967295, bits ^ 2147483648)
    if FIRST:
        gid = tl.full((BLOCK_SIZE,), 0, tl.uint32)
    else:
        gid = tl.load(group_id_ptr + offsets, mask=mask, other=0).to(tl.uint32)
    if KEY_SCALE == 4294967296:
        low, high = val, gid
    else:
        if KEY_SCALE == 65536:
            key_bits: tl.constexpr = 16
        elif KEY_SCALE == 256:
            key_bits: tl.constexpr = 8
        else:
            key_bits: tl.constexpr = 1
        low = (gid << key_bits) | val
        high = gid >> (32 - key_bits)
    tl.store(out_ptr + 2 * offsets, low, mask=mask)
    tl.store(out_ptr + 2 * offsets + 1, high, mask=mask)


def _build_composite_key(
    flat_view: torch.Tensor,
    col: int,
    indices: torch.Tensor | None,
    group_id: torch.Tensor | None,
    num_rows: int,
    row_stride: int,
    key_offset: int,
    key_scale: int,
    remap_kind: int,
) -> torch.Tensor:
    """One-launch composite key for cascade pass ``col``.

    ``indices``/``group_id`` are ``None`` on the first pass; otherwise they are
    the current permutation and running group ids.
    """
    out = torch.empty(num_rows, dtype=torch.int64, device=flat_view.device)
    first = indices is None
    indices_arg = flat_view if first else indices
    group_id_arg = flat_view if first else group_id
    block_size = (
        _UNIQUE_DIM_GATHER_BLOCK_SIZE
        if remap_kind == _REMAP_INT
        else _UNIQUE_DIM_BUILD_KEY_FLOAT_BLOCK_SIZE
    )
    grid = (triton.cdiv(num_rows, block_size), 1, 1)
    with torch_device_fn.device(flat_view.device.index):
        _unique_dim_build_key_kernel[grid](
            flat_view,
            indices_arg,
            group_id_arg,
            _words(out),
            num_rows,
            row_stride,
            col,
            KEY_OFFSET=key_offset,
            KEY_SCALE=key_scale,
            REMAP_KIND=remap_kind,
            FIRST=first,
            BLOCK_SIZE=block_size,
            num_warps=1,
            num_stages=1,
        )
    return out


def _triton_gather_1d(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    num_elements = indices.numel()
    output = torch.empty(num_elements, dtype=values.dtype, device=values.device)
    if num_elements == 0:
        return output
    grid = (triton.cdiv(num_elements, _UNIQUE_DIM_GATHER_BLOCK_SIZE), 1, 1)
    with torch_device_fn.device(values.device.index):
        _unique_dim_gather_1d_kernel[grid](
            values,
            indices,
            output,
            num_elements,
            BLOCK_SIZE=_UNIQUE_DIM_GATHER_BLOCK_SIZE,
            num_warps=1,
            num_stages=1,
        )
    return output


def _argsort_keys(keys: torch.Tensor):
    """Stable ascending argsort of a 1D key tensor.

    Returns ``(perm, sorted_keys)`` where ``sorted_keys = keys[perm]``.

    Small key counts use the single-launch Triton rank-sort kernel (cheap for
    tiny shapes). Larger counts delegate to ``torch.sort``; under FlagGems op
    interception this dispatches to the backend's Triton radix sort.
    """
    num_keys = keys.numel()
    if num_keys == 0:
        return (torch.empty(0, dtype=torch.int32, device=keys.device), keys)
    if num_keys <= _UNIQUE_DIM_RANK_SORT_MAX_KEYS:
        perm = torch.empty(num_keys, dtype=torch.int32, device=keys.device)
        sorted_keys = torch.empty_like(keys)
        block_size = triton.next_power_of_2(num_keys)
        wide = keys.dtype == torch.int64
        with torch_device_fn.device(keys.device.index):
            _unique_dim_argsort_rank_kernel[num_keys, 1, 1](
                _words(keys.contiguous()) if wide else keys.contiguous(),
                perm,
                _words(sorted_keys) if wide else sorted_keys,
                num_keys,
                BLOCK_SIZE=block_size,
                STORE_SORTED_KEYS=True,
                WIDE=wide,
                num_warps=_triton_num_warps(block_size),
            )
        return (perm, sorted_keys)
    # Call the EVAS sort implementation directly so direct flag_gems.unique_dim
    # calls outside use_gems() do not hit native torch_lpu int64 sort limits.
    sorted_keys, perm = _sort(keys, dim=-1)
    perm = perm.to(torch.int32)
    return (perm, sorted_keys)


def _group_id_from_sorted(sorted_keys: torch.Tensor):
    """Dense lexicographic group ids for an ascending key tensor.

    Returns ``(group_id, last_group_id)`` where ``group_id[i]`` is the count of
    distinct key values strictly before position ``i`` and ``last_group_id`` is
    the (host-side) value of ``group_id[-1]`` (or ``-1`` when empty).

    Small row counts use the single-launch scan kernel. Larger counts use a
    safe ``int64`` adjacent-difference followed by ``torch.cumsum`` (a FlagGems
    multi-block scan under op interception). The difference is computed as
    ``int64 - int64`` then ``!= 0`` against a scalar; running through the
    registered tensor-vs-tensor comparison op would route int64 through float32
    and lose precision around ``2**24``.
    """
    num_rows = sorted_keys.numel()
    device = sorted_keys.device
    if num_rows == 0:
        return (torch.empty(0, dtype=torch.int32, device=device), -1)
    if num_rows <= _UNIQUE_DIM_GROUP_SCAN_BLOCK_SIZE:
        group_id = torch.empty(num_rows, dtype=torch.int32, device=device)
        last_group_id = torch.empty((), dtype=torch.int32, device=device)
        block_size = triton.next_power_of_2(num_rows)
        with torch_device_fn.device(device.index):
            _unique_dim_group_id_kernel[1, 1, 1](
                (
                    _words(sorted_keys)
                    if sorted_keys.dtype == torch.int64
                    else sorted_keys
                ),
                group_id,
                last_group_id,
                num_rows,
                BLOCK_SIZE=block_size,
                WIDE=sorted_keys.dtype == torch.int64,
                num_warps=_triton_num_warps(block_size),
            )
        return (group_id, int(last_group_id.item()))
    num_pairs = num_rows - 1
    diff = torch.empty(num_pairs, dtype=torch.int32, device=device)
    wide = sorted_keys.dtype == torch.int64
    keys_contig = sorted_keys.contiguous()
    grid = (triton.cdiv(num_pairs, _UNIQUE_DIM_GATHER_BLOCK_SIZE), 1, 1)
    with torch_device_fn.device(device.index):
        _unique_dim_adjacent_diff_kernel[grid](
            _words(keys_contig) if wide else keys_contig,
            diff,
            num_pairs,
            BLOCK_SIZE=_UNIQUE_DIM_GATHER_BLOCK_SIZE,
            WIDE=wide,
            num_warps=1,
            num_stages=1,
        )
    group_id = _cat(
        [
            torch.zeros(1, dtype=torch.int32, device=device),
            _cumsum(diff, dim=0, dtype=torch.int32),
        ],
        dim=0,
    )
    return (group_id, int(group_id[-1].item()))


def _lex_argsort_rows_composite(flat: torch.Tensor):
    """Lex-sort rows by packing ``(group_id, monotonic_key)`` per column.

    Mirrors the way ATen's CUDA ``unique_dim`` does a single comparator-driven
    sort: each cascade step performs *one* argsort on an int64 key that encodes
    the "current lex prefix" in the high bits and "this column's value" in the
    low bits. As soon as every row has a unique prefix we terminate; for random
    data this happens after one or two columns even when ``M`` is large,
    replacing ``M`` argsorts with a small constant.
    """
    key_bits = _monotonic_key_bits(flat.dtype)
    if key_bits is None:
        return None
    num_rows, num_cols = flat.shape
    device = flat.device
    if num_cols == 0:
        indices = torch.arange(num_rows, dtype=torch.int32, device=device)
        return (indices, False)
    if num_rows <= 1:
        indices = torch.arange(num_rows, dtype=torch.int32, device=device)
        return (indices, True)
    key_scale = 1 << key_bits
    flat_view, remap_kind, key_offset = _remap_info(flat)
    indices = None
    group_id = None
    all_unique = False
    for col in range(num_cols):
        keys = _build_composite_key(
            flat_view,
            col,
            indices,
            group_id,
            num_rows,
            num_cols,
            key_offset,
            key_scale,
            remap_kind,
        )
        perm, sorted_keys = _argsort_keys(keys)
        indices = perm if col == 0 else _triton_gather_1d(indices, perm)
        group_id, last_group_id = _group_id_from_sorted(sorted_keys)
        if last_group_id == num_rows - 1:
            all_unique = True
            break
    return (indices, all_unique)


def _lex_argsort_rows_cascade(flat: torch.Tensor) -> torch.Tensor:
    """Generic-dtype fallback: cascade of stable argsorts, least to most
    significant column. ``O(M)`` argsorts of length ``D`` with ``O(D)`` memory
    traffic per step. Used for dtypes without a monotonic int64 remap."""
    num_rows, num_cols = flat.shape
    indices = torch.arange(num_rows, dtype=torch.int32, device=flat.device)
    if num_rows <= 1 or num_cols == 0:
        return indices
    flat_t = flat.t().contiguous()
    for col in range(num_cols - 1, -1, -1):
        keys = _triton_gather_1d(flat_t[col], indices)
        _, perm = _sort_stable(keys, stable=True, dim=-1)
        perm = perm.to(torch.int32)
        indices = _triton_gather_1d(indices, perm)
    return indices


def _lex_argsort_rows(flat: torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Return indices that sort rows of a 2D tensor lexicographically."""
    composite = _lex_argsort_rows_composite(flat)
    if composite is not None:
        return composite
    return (_lex_argsort_rows_cascade(flat), False)


def _unique_dim_row_hash(flat: torch.Tensor) -> torch.Tensor:
    num_rows, row_len = flat.shape
    block_size = min(_UNIQUE_DIM_COMPARE_BLOCK_SIZE, triton.next_power_of_2(row_len))
    num_chunks = triton.cdiv(row_len, block_size)
    chunk_hash = torch.empty(
        (num_rows, num_chunks), dtype=torch.int32, device=flat.device
    )
    row_hash = torch.empty(num_rows, dtype=torch.int32, device=flat.device)
    with torch_device_fn.device(flat.device.index):
        _unique_dim_row_hash_chunk_kernel[num_rows, num_chunks, 1](
            flat,
            chunk_hash,
            num_rows,
            row_len,
            num_chunks,
            BLOCK_SIZE=block_size,
            num_warps=_triton_num_warps(block_size),
        )
        _unique_dim_row_hash_reduce_kernel[num_rows, 1, 1](
            chunk_hash,
            row_hash,
            num_chunks,
            BLOCK_CHUNKS=triton.next_power_of_2(num_chunks),
            num_warps=_triton_num_warps(triton.next_power_of_2(num_chunks)),
        )
    return row_hash


def _unique_dim_first_mask(flat: torch.Tensor, sorted_indices: torch.Tensor):
    """Return a bool mask for first rows in sorted lexicographic groups."""
    num_rows, row_len = flat.shape
    if num_rows == 1 or row_len == 0:
        is_first = torch.zeros(num_rows, dtype=torch.bool, device=flat.device)
        is_first[0] = True
        return is_first
    block_size = min(_UNIQUE_DIM_COMPARE_BLOCK_SIZE, triton.next_power_of_2(row_len))
    num_chunks = triton.cdiv(row_len, block_size)
    is_first = torch.empty(num_rows, dtype=torch.bool, device=flat.device)
    if num_chunks == 1:
        with torch_device_fn.device(flat.device.index):
            _unique_dim_row_single_chunk_first_kernel[num_rows, 1, 1](
                flat,
                sorted_indices,
                is_first,
                num_rows,
                row_len,
                BLOCK_SIZE=block_size,
                num_warps=_triton_num_warps(block_size),
            )
        return is_first
    row_chunk_diff = torch.empty(
        (num_rows, num_chunks), dtype=torch.int32, device=flat.device
    )
    grid = (num_rows, num_chunks, 1)
    row_hash = (
        _unique_dim_row_hash(flat) if row_len >= _UNIQUE_DIM_HASH_MIN_ROW_LEN else None
    )
    with torch_device_fn.device(flat.device.index):
        if row_hash is None:
            _unique_dim_row_chunk_diff_kernel[grid](
                flat,
                sorted_indices,
                row_chunk_diff,
                num_rows,
                row_len,
                num_chunks,
                BLOCK_SIZE=block_size,
                num_warps=_triton_num_warps(block_size),
            )
        else:
            _unique_dim_row_chunk_diff_hash_kernel[grid](
                flat,
                sorted_indices,
                row_hash,
                row_chunk_diff,
                num_rows,
                row_len,
                num_chunks,
                BLOCK_SIZE=block_size,
                num_warps=_triton_num_warps(block_size),
            )
        _unique_dim_row_diff_reduce_kernel[num_rows, 1, 1](
            row_chunk_diff,
            is_first,
            num_chunks,
            BLOCK_CHUNKS=triton.next_power_of_2(num_chunks),
            num_warps=_triton_num_warps(triton.next_power_of_2(num_chunks)),
        )
    return is_first


def _unique_dim_gather_output(
    moved: torch.Tensor, unique_indices: torch.Tensor, dim: int, input_shape: torch.Size
) -> torch.Tensor:
    num_unique = unique_indices.numel()
    output_shape = (
        tuple(input_shape[:dim]) + (num_unique,) + tuple(input_shape[dim + 1 :])
    )
    if num_unique == 0:
        return torch.empty(output_shape, dtype=moved.dtype, device=moved.device)
    row_len = moved[0].numel()
    flat = moved.reshape(moved.shape[0], row_len)
    moved_output = torch.empty(
        (num_unique,) + tuple(moved.shape[1:]), dtype=moved.dtype, device=moved.device
    )
    num_chunks = triton.cdiv(row_len, _UNIQUE_DIM_GATHER_BLOCK_SIZE)
    grid = (num_unique, num_chunks, 1)
    with torch_device_fn.device(moved.device.index):
        _unique_dim_gather_moved_kernel[grid](
            flat,
            unique_indices,
            moved_output,
            num_unique,
            row_len,
            BLOCK_SIZE=_UNIQUE_DIM_GATHER_BLOCK_SIZE,
            num_warps=1,
            num_stages=1,
        )
    return moved_output.movedim(0, dim)


def _unique_dim_inverse_from_permutation(sorted_indices: torch.Tensor) -> torch.Tensor:
    """Inverse mapping for the all-unique case: ``inverse[sorted_indices[i]] = i``.

    A plain 1D scatter (no per-element column predicate) avoids masked
    inverse-store miscompilation across backends.
    """
    num_rows = sorted_indices.numel()
    inverse_indices = torch.empty_like(sorted_indices)
    if num_rows == 0:
        return inverse_indices
    grid = (triton.cdiv(num_rows, _UNIQUE_DIM_GATHER_BLOCK_SIZE), 1, 1)
    with torch_device_fn.device(sorted_indices.device.index):
        _unique_dim_inverse_permutation_kernel[grid](
            sorted_indices,
            inverse_indices,
            num_rows,
            BLOCK_SIZE=_UNIQUE_DIM_GATHER_BLOCK_SIZE,
            num_warps=1,
            num_stages=1,
        )
    return inverse_indices


def _unique_dim_inverse(
    sorted_indices: torch.Tensor, is_first: torch.Tensor
) -> torch.Tensor:
    """Inverse mapping: scatter dense group ids back to original positions."""
    num_rows = sorted_indices.numel()
    inverse_indices = torch.empty(
        num_rows, dtype=torch.int32, device=sorted_indices.device
    )
    if num_rows == 0:
        return inverse_indices
    cumsum_first = _cumsum(is_first.to(torch.int32), dim=0, dtype=torch.int32)
    inverse_in_sorted = cumsum_first - 1
    grid = (triton.cdiv(num_rows, _UNIQUE_DIM_GATHER_BLOCK_SIZE), 1, 1)
    with torch_device_fn.device(sorted_indices.device.index):
        _unique_dim_inverse_kernel[grid](
            sorted_indices,
            inverse_in_sorted,
            inverse_indices,
            num_rows,
            BLOCK_SIZE=_UNIQUE_DIM_GATHER_BLOCK_SIZE,
            num_warps=1,
            num_stages=1,
        )
    return inverse_indices


def _unique_dim_unique_indices(
    sorted_indices: torch.Tensor, is_first: torch.Tensor
) -> torch.Tensor:
    """Original-space indices of the first row in each sorted group."""
    # Call EVAS nonzero directly so direct flag_gems.unique_dim calls outside
    # use_gems() avoid native torch_lpu nonzero's corrupted double-die shards.
    nz = _nonzero(is_first, as_tuple=False)
    first_positions = nz.to(torch.int32).flatten()
    return _triton_gather_1d(sorted_indices, first_positions)


def _unique_dim_unique_indices_and_inverse(
    sorted_indices: torch.Tensor, is_first: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    unique_indices = _unique_dim_unique_indices(sorted_indices, is_first)
    inverse_indices = _unique_dim_inverse(sorted_indices, is_first)
    return (unique_indices, inverse_indices)


def _unique_dim_counts(is_first: torch.Tensor, num_rows: int) -> torch.Tensor:
    # Call EVAS nonzero directly so direct flag_gems.unique_dim calls outside
    # use_gems() avoid native torch_lpu nonzero's corrupted double-die shards.
    nz = _nonzero(is_first, as_tuple=False)
    first_positions = nz.to(torch.int32).flatten()
    num_unique = first_positions.numel()
    counts = torch.empty(num_unique, dtype=torch.int32, device=is_first.device)
    if num_unique == 0:
        return counts
    grid = (triton.cdiv(num_unique, _UNIQUE_DIM_GATHER_BLOCK_SIZE), 1, 1)
    with torch_device_fn.device(is_first.device.index):
        _unique_dim_counts_kernel[grid](
            first_positions,
            counts,
            num_rows,
            num_unique,
            BLOCK_SIZE=_UNIQUE_DIM_GATHER_BLOCK_SIZE,
            num_warps=1,
            num_stages=1,
        )
    return counts


def _unique_dim32(
    input: torch.Tensor,
    dim: int,
    sorted: bool = True,
    return_inverse: bool = False,
    return_counts: bool = False,
):
    """Dimension-aware ``torch.unique`` (a.k.a. ``aten::unique_dim``).

    Treats each slice along ``dim`` as a single element, returning the unique
    slices, an optional inverse mapping of shape ``(input.size(dim),)`` and an
    optional per-unique count tensor of shape ``(output.size(dim),)``.
    """
    logger.debug("GEMS_EVAS UNIQUE_DIM")
    ndim = input.ndim if input.ndim > 0 else 1
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= max(input.ndim, 1):
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-input.ndim}, {input.ndim - 1}], but got {dim})"
        )
    device = input.device
    size_dim = input.size(dim) if input.ndim > 0 else input.numel()
    if size_dim == 0:
        output = input.clone()
        inverse_indices = torch.empty(0, dtype=torch.int32, device=device)
        counts = torch.empty(0, dtype=torch.int32, device=device)
        return (output, inverse_indices, counts)
    moved = input.movedim(dim, 0).contiguous()
    flat = moved.reshape(size_dim, -1)
    sorted_indices, all_unique = _lex_argsort_rows(flat)
    inverse_indices = torch.empty(0, dtype=torch.int32, device=device)
    counts = torch.empty(0, dtype=torch.int32, device=device)
    if all_unique:
        if return_counts:
            counts = torch.ones(size_dim, dtype=torch.int32, device=device)
        if return_inverse:
            inverse_indices = _unique_dim_inverse_from_permutation(sorted_indices)
        output = _unique_dim_gather_output(moved, sorted_indices, dim, input.shape)
        return (output, inverse_indices, counts)
    is_first = _unique_dim_first_mask(flat, sorted_indices)
    if return_inverse:
        unique_in_orig, inverse_indices = _unique_dim_unique_indices_and_inverse(
            sorted_indices, is_first
        )
    else:
        unique_in_orig = _unique_dim_unique_indices(sorted_indices, is_first)
    if return_counts:
        counts = _unique_dim_counts(is_first, size_dim)
    output = _unique_dim_gather_output(moved, unique_in_orig, dim, input.shape)
    return (output, inverse_indices, counts)


def unique_dim(input, dim, sorted=True, return_inverse=False, return_counts=False):
    logger.debug("GEMS_EVAS UNIQUE_DIM")
    if (
        2 * input.numel() + 2 * _UNIQUE_DIM_GATHER_BLOCK_SIZE > 2147483647
        or input.dtype not in _INT_DTYPE_BITS
    ):
        return _generic_unique_dim(input, dim, sorted, return_inverse, return_counts)
    output, inverse, counts = _unique_dim32(
        input, dim, sorted, return_inverse, return_counts
    )
    return (output, inverse.to(torch.int64), counts.to(torch.int64))
