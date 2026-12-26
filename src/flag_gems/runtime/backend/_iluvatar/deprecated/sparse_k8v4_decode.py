from __future__ import annotations

import torch
import triton
import triton.language as tl

_PAGES_PER_GROUP = 4
_PAGE_SIZE = 16
_RECENT_GROUPS = 16
_MIN_LENGTH = 8192


@triton.jit
def score_kv_groups(
    query,
    key,
    scales,
    lengths,
    table,
    scores,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kp: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kd: tl.constexpr,
    stride_sp: tl.constexpr,
    stride_st: tl.constexpr,
    stride_sh: tl.constexpr,
    stride_lp: tl.constexpr,
    stride_tp: tl.constexpr,
    stride_tc: tl.constexpr,
    group_count: tl.constexpr,
    sample_count: tl.constexpr,
    min_length: tl.constexpr,
    recent_groups: tl.constexpr,
    page_size: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    length = tl.load(lengths + row * stride_lp)
    first_recent = tl.cdiv(length, page_size * 4) - recent_groups
    tile_count = tl.cdiv(first_recent * 4, sample_count)
    if (length > min_length) & (tl.program_id(2) < tile_count):
        dim = tl.arange(0, 128)
        heads = tl.arange(0, 16)
        q = tl.load(
            query
            + row * stride_qt
            + (kv_head * 8 + heads[:, None]) * stride_qh
            + dim[None, :] * stride_qd,
            heads[:, None] < 8,
            0,
        ).to(tl.bfloat16)
        for tile in range(tl.program_id(2), tile_count, tl.num_programs(2)):
            sample = tile * sample_count + tl.arange(0, sample_count)
            page_index = tl.minimum(sample, first_recent * 4 - 1)
            page = tl.load(table + row * stride_tp + page_index * stride_tc).to(
                tl.int64
            )
            key_tile = tl.load(
                key
                + page[None, :] * stride_kp
                + (page_size // 2) * stride_kt
                + kv_head * stride_kh
                + dim[:, None] * stride_kd,
            ).to(tl.bfloat16)
            scale = tl.load(
                scales
                + page * stride_sp
                + (page_size // 2) * stride_st
                + kv_head * stride_sh
            )
            scale = (scale << 16).to(tl.float32, bitcast=True)
            logits = tl.dot(q, key_tile) * scale[None, :]
            peak = tl.max(tl.where(heads[:, None] < 8, logits, -float("inf")), axis=0)
            peak = tl.max(tl.reshape(peak, (sample_count // 4, 4)), axis=1)
            group_id = tile * (sample_count // 4) + tl.arange(0, sample_count // 4)
            tl.store(
                scores + (row * 2 + kv_head) * group_count + group_id,
                peak,
                group_id < first_recent,
            )


@triton.jit
def compose_decode_table(
    lengths,
    table,
    scores,
    new_lengths,
    new_table,
    stride_lp: tl.constexpr,
    stride_tp: tl.constexpr,
    stride_tc: tl.constexpr,
    page_columns: tl.constexpr,
    group_count: tl.constexpr,
    rank_width: tl.constexpr,
    copy_width: tl.constexpr,
    keep_history: tl.constexpr,
    recent_groups: tl.constexpr,
    page_size: tl.constexpr,
    min_length: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row * stride_lp)
    table_row = table + row * stride_tp
    output_row = new_table + row * page_columns
    if length <= min_length:
        pages = tl.arange(0, copy_width)
        valid_pages = pages < tl.cdiv(length, page_size)
        dense_pages = tl.load(table_row + pages * stride_tc, valid_pages, 0)
        tl.store(output_row + pages, dense_pages, valid_pages)
        tl.store(new_lengths + row, length)
    else:
        groups = tl.cdiv(length, page_size * 4)
        first_recent = groups - recent_groups
        group_id = tl.arange(0, rank_width)
        valid = (group_id > 0) & (group_id < first_recent)
        score0 = tl.load(
            scores + row * 2 * group_count + group_id, valid, -float("inf")
        )
        score1 = tl.load(
            scores + (row * 2 + 1) * group_count + group_id, valid, -float("inf")
        )
        bits = (
            tl.maximum(score0, score1)
            .to(tl.bfloat16)
            .to(tl.uint16, bitcast=True)
            .to(tl.uint32)
        )
        ordered = bits ^ tl.where((bits & 32768) != 0, 65535, 32768).to(tl.uint32)
        ranked = tl.topk((ordered << 16) | group_id.to(tl.uint32), keep_history)
        selected = tl.sort((ranked & 65535).to(tl.int32), descending=False)
        within_group = tl.arange(0, 4)
        old_page = selected[:, None] * 4 + within_group[None, :]
        new_page = (1 + tl.arange(0, keep_history))[:, None] * 4 + within_group[None, :]
        tl.store(output_row + new_page, tl.load(table_row + old_page * stride_tc))

        tail = tl.arange(0, recent_groups * 4)
        old_page = first_recent * 4 + tail
        valid_tail = old_page < tl.cdiv(length, page_size)
        tail_pages = tl.load(table_row + old_page * stride_tc, valid_tail, 0)
        tl.store(output_row + (1 + keep_history) * 4 + tail, tail_pages, valid_tail)
        tl.store(
            output_row + within_group, tl.load(table_row + within_group * stride_tc)
        )
        removed = (first_recent - 1 - keep_history) * 4 * page_size
        tl.store(new_lengths + row, length - removed)


def select_decode_pages(
    query: torch.Tensor,
    key: torch.Tensor,
    scales: torch.Tensor,
    lengths: torch.Tensor,
    table: torch.Tensor,
    keep_history: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select shared 64-token groups for recipient layers and preserve sink and recent pages."""
    rows, page_columns = table.shape
    sample_count = 32
    group_count = triton.cdiv(page_columns, _PAGES_PER_GROUP)
    min_length = max(
        _MIN_LENGTH, (1 + keep_history + _RECENT_GROUPS) * _PAGES_PER_GROUP * _PAGE_SIZE
    )
    if page_columns * _PAGE_SIZE <= min_length:
        return lengths, table

    scores = torch.empty(
        (rows, 2, group_count), dtype=torch.float32, device=query.device
    )
    new_lengths = torch.empty((rows,), dtype=lengths.dtype, device=lengths.device)
    new_table = torch.empty(
        (rows, page_columns), dtype=table.dtype, device=table.device
    )
    grid_tiles = min(32, triton.cdiv(group_count, sample_count // _PAGES_PER_GROUP))
    score_kv_groups[(rows, 2, grid_tiles)](
        query,
        key,
        scales,
        lengths,
        table,
        scores,
        *query.stride(),
        key.stride(1),
        key.stride(0),
        key.stride(2),
        key.stride(3),
        *scales.stride(),
        lengths.stride(0),
        *table.stride(),
        group_count,
        sample_count,
        min_length,
        _RECENT_GROUPS,
        _PAGE_SIZE,
        num_warps=4,
    )
    compose_decode_table[(rows,)](
        lengths,
        table,
        scores,
        new_lengths,
        new_table,
        lengths.stride(0),
        *table.stride(),
        page_columns,
        group_count,
        triton.next_power_of_2(group_count),
        triton.next_power_of_2(triton.cdiv(min_length, _PAGE_SIZE)),
        keep_history,
        _RECENT_GROUPS,
        _PAGE_SIZE,
        min_length,
        num_warps=4,
    )
    return new_lengths, new_table
