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

"""Standalone backward operator for :func:`flag_gems.ops.embedding_spmdm`.

The backward is split into two independent Triton kernels because the
table gradient is a conflicting scatter-add (different bags may collide on
the same embedding row), whereas the per-sample-weight gradient is a
conflict-free dot product over the embedding dimension.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)

_OUT_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


def _validate_embedding_spmdm_grad_inputs(
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    per_sample_weights: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    """Validate backward inputs and return ``(V, D, B, S)``."""
    if not isinstance(embedding_table, torch.Tensor):
        raise TypeError("embedding_table must be a torch.Tensor")
    if not isinstance(indices, torch.Tensor):
        raise TypeError("indices must be a torch.Tensor")
    if embedding_table.ndim != 2:
        raise ValueError("embedding_table must be 2-dimensional with shape [V, D]")
    if indices.ndim != 2:
        raise ValueError("indices must be 2-dimensional with shape [B, bag_size]")
    if embedding_table.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "embedding_table supports only torch.float16, torch.bfloat16, "
            f"and torch.float32, got {embedding_table.dtype}"
        )
    if indices.dtype not in _SUPPORTED_INDEX_DTYPES:
        raise TypeError(
            f"indices must have dtype torch.int32 or torch.int64, got {indices.dtype}"
        )
    if embedding_table.device != indices.device:
        raise ValueError("embedding_table and indices must be on the same device")

    num_embeddings, embedding_dim = embedding_table.shape
    batch_size, bag_size = indices.shape
    if min(num_embeddings, embedding_dim, batch_size, bag_size) <= 0:
        raise ValueError("V, D, B, and bag_size must all be positive")

    if per_sample_weights is not None:
        if not isinstance(per_sample_weights, torch.Tensor):
            raise TypeError("per_sample_weights must be a torch.Tensor or None")
        if per_sample_weights.device != embedding_table.device:
            raise ValueError("per_sample_weights must be on the same device")
        if per_sample_weights.dtype != embedding_table.dtype:
            raise TypeError(
                "per_sample_weights must have the same dtype as embedding_table"
            )
        if tuple(per_sample_weights.shape) != tuple(indices.shape):
            raise ValueError(
                "per_sample_weights must have exactly the same shape as indices"
            )

    return num_embeddings, embedding_dim, batch_size, bag_size


@libentry()
@triton.jit
def embedding_spmdm_grad_table_kernel(
    grad_output_ptr,
    indices_ptr,
    weights_ptr,
    grad_table_ptr,
    cursor_ptr,
    perm_ptr,
    go_ext_ptr,
    num_embeddings,
    embedding_dim,
    num_samples,
    cap,
    go_total,
    stride_go_b,
    stride_go_d,
    stride_idx_b,
    stride_idx_p,
    stride_w_b,
    stride_w_p,
    MODE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    PAD_BLOCK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    NUM_D_BLOCKS: tl.constexpr,
    BAG_SIZE: tl.constexpr,
    INDEX_CONTIG: tl.constexpr,
    USE_SHIFT: tl.constexpr,
    BAG_SHIFT: tl.constexpr,
    COPY_PAD: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_V: tl.constexpr,
    SCALED: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    if MODE == 0:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        if COPY_PAD:
            offs_c = tl.arange(0, BLOCK_C)
            for i0 in range(pid * BLOCK_C, go_total, nprog * BLOCK_C):
                idx = i0 + offs_c
                m = idx < go_total
                v = tl.load(grad_output_ptr + idx, mask=m, other=0.0)
                tl.store(go_ext_ptr + idx, v, mask=m)
            if pid == 0:
                cols = tl.arange(0, PAD_BLOCK)
                tl.store(
                    go_ext_ptr + go_total + cols,
                    tl.zeros((PAD_BLOCK,), OUT_DTYPE),
                    mask=cols < embedding_dim,
                )
        for s0 in range(pid * BLOCK_M, num_samples, nprog * BLOCK_M):
            s = s0 + tl.arange(0, BLOCK_M)
            s_mask = s < num_samples
            if INDEX_CONTIG:
                idx = tl.load(indices_ptr + s, mask=s_mask, other=0).to(tl.int32)
            else:
                bag = s // BAG_SIZE
                pos = s - bag * BAG_SIZE
                idx = tl.load(
                    indices_ptr + bag * stride_idx_b + pos * stride_idx_p,
                    mask=s_mask,
                    other=0,
                ).to(tl.int32)
            valid = s_mask & (idx >= 0) & (idx < num_embeddings)
            slot = tl.atomic_add(cursor_ptr + idx, 1, mask=valid, sem="relaxed")
            tl.store(
                perm_ptr + slot * num_embeddings + idx,
                s,
                mask=valid & (slot < cap),
            )
    elif MODE == 1:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        offs_r = tl.arange(0, BLOCK_R)
        offs_d = tl.arange(0, BLOCK_D)
        num_rb = num_embeddings // BLOCK_R
        for rb in range(pid, num_rb, nprog):
            rows = rb * BLOCK_R + offs_r
            cnt = tl.load(cursor_ptr + rows)
            tl.store(cursor_ptr + rows, tl.zeros((BLOCK_R,), tl.int32))
            cnt_use = tl.minimum(cnt, cap)
            max_cnt = tl.max(cnt_use, axis=0)
            acc = tl.zeros((BLOCK_R, BLOCK_D), tl.float32)
            for j in range(0, max_cnt):
                active = j < cnt_use
                s = tl.load(
                    perm_ptr + j * num_embeddings + rows,
                    mask=active,
                    other=num_samples,
                ).to(tl.int32)
                bag = s >> BAG_SHIFT
                g = tl.load(
                    go_ext_ptr + bag[:, None] * embedding_dim + offs_d[None, :],
                ).to(tl.float32)
                if SCALED:
                    pos = s - (bag << BAG_SHIFT)
                    w = tl.load(
                        weights_ptr + bag * stride_w_b + pos * stride_w_p,
                        mask=active,
                        other=0.0,
                    ).to(tl.float32)
                    acc += g * w[:, None]
                else:
                    acc += g
            tl.store(
                grad_table_ptr + rows[:, None] * embedding_dim + offs_d[None, :],
                acc.to(OUT_DTYPE),
            )
    else:
        pid = tl.program_id(0)
        nprog = tl.num_programs(0)
        offs_r = tl.arange(0, BLOCK_R)
        offs_d = tl.arange(0, BLOCK_D)
        num_row_blocks = tl.cdiv(num_embeddings, BLOCK_R)
        for rb in range(pid, num_row_blocks, nprog):
            rows = rb * BLOCK_R + offs_r
            row_mask = rows < num_embeddings
            if EVEN_V:
                cnt_raw = tl.load(cursor_ptr + rows)
            else:
                cnt_raw = tl.load(cursor_ptr + rows, mask=row_mask, other=0)
            tl.store(
                cursor_ptr + rows,
                tl.zeros((BLOCK_R,), tl.int32),
                mask=row_mask,
            )
            cnt_use = tl.minimum(cnt_raw, cap)
            max_cnt = tl.max(cnt_use, axis=0)
            for db in tl.static_range(NUM_D_BLOCKS):
                cols = db * BLOCK_D + offs_d
                d_mask = cols < embedding_dim
                acc = tl.zeros((BLOCK_R, BLOCK_D), tl.float32)
                for j in range(0, max_cnt):
                    slot_active = (
                        (j < cnt_use) if EVEN_V else (row_mask & (j < cnt_use))
                    )
                    s = tl.load(
                        perm_ptr + j * num_embeddings + rows,
                        mask=slot_active,
                        other=0,
                    ).to(tl.int32)
                    if USE_SHIFT:
                        bag = s >> BAG_SHIFT
                        pos = s - (bag << BAG_SHIFT)
                    else:
                        bag = s // BAG_SIZE
                        pos = s - bag * BAG_SIZE
                    if EVEN_D:
                        g = tl.load(
                            grad_output_ptr
                            + bag[:, None] * stride_go_b
                            + cols[None, :] * stride_go_d,
                            mask=slot_active[:, None],
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        g = tl.load(
                            grad_output_ptr
                            + bag[:, None] * stride_go_b
                            + cols[None, :] * stride_go_d,
                            mask=slot_active[:, None] & d_mask[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    if SCALED:
                        w = tl.load(
                            weights_ptr + bag * stride_w_b + pos * stride_w_p,
                            mask=slot_active,
                            other=0.0,
                        ).to(tl.float32)
                        acc += g * w[:, None]
                    else:
                        acc += g
                if EVEN_D:
                    if EVEN_V:
                        tl.store(
                            grad_table_ptr
                            + rows[:, None] * embedding_dim
                            + cols[None, :],
                            acc.to(OUT_DTYPE),
                        )
                    else:
                        tl.store(
                            grad_table_ptr
                            + rows[:, None] * embedding_dim
                            + cols[None, :],
                            acc.to(OUT_DTYPE),
                            mask=row_mask[:, None],
                        )
                else:
                    tl.store(
                        grad_table_ptr + rows[:, None] * embedding_dim + cols[None, :],
                        acc.to(OUT_DTYPE),
                        mask=row_mask[:, None] & d_mask[None, :],
                    )


@libentry()
@triton.jit
def embedding_spmdm_grad_weights_kernel(
    grad_output_ptr,
    table_ptr,
    indices_ptr,
    grad_w_ptr,
    num_embeddings,
    embed_dim,
    num_samples,
    stride_go_b,
    stride_go_d,
    stride_table_r,
    stride_table_d,
    stride_idx_b,
    stride_idx_p,
    BAG_SIZE: tl.constexpr,
    USE_SHIFT: tl.constexpr,
    BAG_SHIFT: tl.constexpr,
    INDEX_CONTIG: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_D_BLOCKS: tl.constexpr,
    EVEN_D: tl.constexpr,
    EVEN_S: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    num_blocks = tl.cdiv(num_samples, BLOCK_S)
    for b in range(pid, num_blocks, nprog):
        s = b * BLOCK_S + offs_s
        if EVEN_S:
            if USE_SHIFT:
                bag = s >> BAG_SHIFT
                pos = s - (bag << BAG_SHIFT)
            else:
                bag = s // BAG_SIZE
                pos = s - bag * BAG_SIZE
            if INDEX_CONTIG:
                idx = tl.load(indices_ptr + s).to(tl.int32)
            else:
                idx = tl.load(indices_ptr + bag * stride_idx_b + pos * stride_idx_p).to(
                    tl.int32
                )
            valid = (idx >= 0) & (idx < num_embeddings)
        else:
            s_mask = s < num_samples
            if USE_SHIFT:
                bag = s >> BAG_SHIFT
                pos = s - (bag << BAG_SHIFT)
            else:
                bag = s // BAG_SIZE
                pos = s - bag * BAG_SIZE
            if INDEX_CONTIG:
                idx = tl.load(indices_ptr + s, mask=s_mask, other=0).to(tl.int32)
            else:
                idx = tl.load(
                    indices_ptr + bag * stride_idx_b + pos * stride_idx_p,
                    mask=s_mask,
                    other=0,
                ).to(tl.int32)
            valid = s_mask & (idx >= 0) & (idx < num_embeddings)
        dot = tl.zeros((BLOCK_S,), tl.float32)
        for db in tl.static_range(NUM_D_BLOCKS):
            cols = db * BLOCK_D + offs_d
            if EVEN_S:
                if EVEN_D:
                    g = tl.load(
                        grad_output_ptr
                        + bag[:, None] * stride_go_b
                        + cols[None, :] * stride_go_d
                    ).to(tl.float32)
                    idx_safe = tl.minimum(tl.maximum(idx, 0), num_embeddings - 1)
                    t = tl.load(
                        table_ptr
                        + idx_safe[:, None] * stride_table_r
                        + cols[None, :] * stride_table_d
                    ).to(tl.float32)
                    dot += tl.sum(g * t, axis=1)
                else:
                    d_mask = cols < embed_dim
                    g = tl.load(
                        grad_output_ptr
                        + bag[:, None] * stride_go_b
                        + cols[None, :] * stride_go_d,
                        mask=d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    t = tl.load(
                        table_ptr
                        + idx[:, None] * stride_table_r
                        + cols[None, :] * stride_table_d,
                        mask=valid[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dot += tl.sum(g * t, axis=1)
            else:
                s_mask = s < num_samples
                if EVEN_D:
                    g = tl.load(
                        grad_output_ptr
                        + bag[:, None] * stride_go_b
                        + cols[None, :] * stride_go_d,
                        mask=s_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    t = tl.load(
                        table_ptr
                        + idx[:, None] * stride_table_r
                        + cols[None, :] * stride_table_d,
                        mask=valid[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    dot += tl.sum(g * t, axis=1)
                else:
                    d_mask = cols < embed_dim
                    g = tl.load(
                        grad_output_ptr
                        + bag[:, None] * stride_go_b
                        + cols[None, :] * stride_go_d,
                        mask=s_mask[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    t = tl.load(
                        table_ptr
                        + idx[:, None] * stride_table_r
                        + cols[None, :] * stride_table_d,
                        mask=valid[:, None] & d_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dot += tl.sum(g * t, axis=1)
        if EVEN_S:
            if EVEN_D:
                dot = dot * valid.to(tl.float32)
            tl.store(grad_w_ptr + s, dot.to(OUT_DTYPE))
        else:
            tl.store(
                grad_w_ptr + s,
                dot.to(OUT_DTYPE),
                mask=s < num_samples,
            )


def _validate_grad_output(
    grad_output: torch.Tensor,
    embedding_table: torch.Tensor,
    batch_size: int,
    embedding_dim: int,
) -> None:
    if not isinstance(grad_output, torch.Tensor):
        raise TypeError("grad_output must be a torch.Tensor")
    if grad_output.ndim != 2 or tuple(grad_output.shape) != (
        batch_size,
        embedding_dim,
    ):
        raise ValueError(f"grad_output must have shape [{batch_size}, {embedding_dim}]")
    if grad_output.device != embedding_table.device:
        raise ValueError("grad_output must be on the same device as embedding_table")
    if grad_output.dtype != embedding_table.dtype:
        raise TypeError("grad_output must have the same dtype as embedding_table")


_SCRATCH_CACHE: dict = {}
_GO_EXT_CACHE: dict = {}


def _get_scratch(device, num_embeddings, cap):
    key = (device, num_embeddings, cap)
    entry = _SCRATCH_CACHE.get(key)
    if entry is None:
        cursor = torch.zeros((num_embeddings,), dtype=torch.int32, device=device)
        perm = torch.empty((cap, num_embeddings), dtype=torch.int32, device=device)
        entry = (cursor, perm)
        _SCRATCH_CACHE[key] = entry
    return entry


def _get_go_ext(device, batch_size, embedding_dim, dtype):
    key = (device, batch_size, embedding_dim, dtype)
    go_ext = _GO_EXT_CACHE.get(key)
    if go_ext is None:
        go_ext = torch.empty(
            (batch_size + 1, embedding_dim), dtype=dtype, device=device
        )
        _GO_EXT_CACHE[key] = go_ext
    return go_ext


def _choose_scatter_block_m(num_samples: int) -> int:
    if num_samples <= 2048:
        return 16
    if num_samples <= 4096:
        return 32
    return 64


def _choose_reduce_sentinel_config(
    num_embeddings: int, block_d: int, scaled: bool, is_fp32: bool
) -> tuple[int, int]:
    if num_embeddings <= 1024:
        return 32, 1
    if block_d >= 256:
        return 64, 2
    if block_d <= 64:
        if num_embeddings >= 65536:
            return 256, 2
        return 128, (2 if scaled or is_fp32 else 1)
    if num_embeddings <= 4096:
        return 128, (2 if scaled and not is_fp32 else 1)
    if num_embeddings <= 8192:
        if is_fp32:
            return 128, 1
        return 64, 1
    if is_fp32 or not scaled:
        return 128, 1
    return 128, 2


def _choose_weights_config(
    num_samples: int, block_d: int, is_fp32: bool
) -> tuple[int, int]:
    if num_samples <= 512:
        return 32, 1
    if num_samples <= 1024:
        return 64, 2
    if block_d >= 256:
        return 128, 4
    if num_samples <= 4096:
        if block_d <= 64:
            return (256, 2) if is_fp32 else (128, 2)
        return (256, 4) if is_fp32 else (64, 4)
    if num_samples <= 8192:
        return 64, 4
    if is_fp32 and block_d >= 128:
        return 256, 4
    return 256, 2


def embedding_spmdm_grad(
    grad_output: torch.Tensor,
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return gradients for the embedding table and optional sample weights.

    The table gradient is always produced.  The sample-weight gradient is
    produced only when ``per_sample_weights`` was present in the forward
    call.  Internally these are independent Triton kernels because the
    former is a conflicting scatter-add and the latter is a conflict-free
    dot product.

    Args:
        grad_output: upstream gradient of shape ``[B, D]`` and same dtype
            as ``embedding_table``.
        embedding_table: the same table passed to ``embedding_spmdm``.
        indices: the same ``[B, S]`` index matrix passed to the forward.
        per_sample_weights: the same weight tensor passed to the forward,
            or ``None`` if the forward was unweighted.

    Returns:
        Tuple ``(grad_embedding_table, grad_per_sample_weights)`` where
        ``grad_per_sample_weights`` is ``None`` when ``per_sample_weights``
        itself was ``None``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMBEDDING_SPMDM_GRAD")
    num_embeddings, embedding_dim, batch_size, bag_size = (
        _validate_embedding_spmdm_grad_inputs(
            embedding_table, indices, per_sample_weights
        )
    )
    _validate_grad_output(grad_output, embedding_table, batch_size, embedding_dim)
    dtype = embedding_table.dtype
    out_tl = _OUT_TL_DTYPE[dtype]
    num_samples = batch_size * bag_size
    has_w = per_sample_weights is not None
    if num_embeddings * num_samples <= 4 * 1024 * 1024:
        cap = num_samples
    else:
        cap = min(64, max(1, num_samples))

    device = embedding_table.device
    grad_table = torch.empty(
        (num_embeddings, embedding_dim), dtype=dtype, device=device
    )
    cursor, perm = _get_scratch(device, num_embeddings, cap)
    grad_w = (
        torch.empty((batch_size, bag_size), dtype=dtype, device=device)
        if has_w
        else None
    )
    if has_w:
        w_ptr = per_sample_weights
        w_strides = per_sample_weights.stride()
    else:
        w_ptr = embedding_table
        w_strides = (0, 0)

    index_contig = indices.is_contiguous() and indices.stride(1) == 1
    use_shift = (bag_size & (bag_size - 1)) == 0
    bag_shift = (bag_size.bit_length() - 1) if use_shift else 0
    block_m = _choose_scatter_block_m(num_samples)
    block_d = min(256, triton.next_power_of_2(embedding_dim))
    num_d_blocks = triton.cdiv(embedding_dim, block_d)
    even_d = embedding_dim == block_d
    go_total = batch_size * embedding_dim

    sentinel_block_r, sentinel_nw = _choose_reduce_sentinel_config(
        num_embeddings, block_d, has_w, dtype == torch.float32
    )
    if sentinel_block_r > max(1, num_embeddings):
        sentinel_block_r = max(1, triton.next_power_of_2(num_embeddings))
    use_sentinel = (
        grad_output.is_contiguous()
        and even_d
        and block_d <= 256
        and num_d_blocks == 1
        and use_shift
        and num_embeddings >= sentinel_block_r
        and num_embeddings % sentinel_block_r == 0
    )
    go_ext = (
        _get_go_ext(device, batch_size, embedding_dim, dtype)
        if use_sentinel
        else grad_table
    )

    with torch_device_fn.device(device):
        embedding_spmdm_grad_table_kernel.fn[
            (min(48, triton.cdiv(num_samples, block_m)),)
        ](
            grad_output,
            indices,
            w_ptr,
            grad_table,
            cursor,
            perm,
            go_ext,
            num_embeddings,
            embedding_dim,
            num_samples,
            cap,
            go_total,
            grad_output.stride(0),
            grad_output.stride(1),
            indices.stride(0),
            indices.stride(1),
            w_strides[0],
            w_strides[1],
            MODE=0,
            BLOCK_M=block_m,
            BLOCK_C=1024,
            PAD_BLOCK=256,
            BLOCK_D=block_d,
            BLOCK_R=1,
            NUM_D_BLOCKS=1,
            BAG_SIZE=bag_size,
            INDEX_CONTIG=index_contig,
            USE_SHIFT=use_shift,
            BAG_SHIFT=bag_shift,
            COPY_PAD=use_sentinel,
            EVEN_D=True,
            EVEN_V=True,
            SCALED=has_w,
            OUT_DTYPE=out_tl,
            num_warps=4,
        )

        if use_sentinel:
            nb = num_embeddings // sentinel_block_r
            embedding_spmdm_grad_table_kernel.fn[(min(48, nb),)](
                grad_output,
                indices,
                w_ptr,
                grad_table,
                cursor,
                perm,
                go_ext,
                num_embeddings,
                embedding_dim,
                num_samples,
                cap,
                go_total,
                grad_output.stride(0),
                grad_output.stride(1),
                indices.stride(0),
                indices.stride(1),
                w_strides[0],
                w_strides[1],
                MODE=1,
                BLOCK_M=1,
                BLOCK_C=1,
                PAD_BLOCK=1,
                BLOCK_D=block_d,
                BLOCK_R=sentinel_block_r,
                NUM_D_BLOCKS=1,
                BAG_SIZE=bag_size,
                INDEX_CONTIG=False,
                USE_SHIFT=use_shift,
                BAG_SHIFT=bag_shift,
                COPY_PAD=False,
                EVEN_D=True,
                EVEN_V=True,
                SCALED=has_w,
                OUT_DTYPE=out_tl,
                num_warps=sentinel_nw,
            )
        else:
            if num_embeddings <= 1024:
                block_r = min(32, max(1, triton.next_power_of_2(num_embeddings)))
                reduce_nw = 1
            else:
                block_r = min(128, max(1, triton.next_power_of_2(num_embeddings)))
                reduce_nw = 2
            even_v = num_embeddings % block_r == 0
            n_row_blocks = triton.cdiv(num_embeddings, block_r)
            embedding_spmdm_grad_table_kernel.fn[(min(48, n_row_blocks),)](
                grad_output,
                indices,
                w_ptr,
                grad_table,
                cursor,
                perm,
                go_ext,
                num_embeddings,
                embedding_dim,
                num_samples,
                cap,
                go_total,
                grad_output.stride(0),
                grad_output.stride(1),
                indices.stride(0),
                indices.stride(1),
                w_strides[0],
                w_strides[1],
                MODE=2,
                BLOCK_M=1,
                BLOCK_C=1,
                PAD_BLOCK=1,
                BLOCK_D=block_d,
                BLOCK_R=block_r,
                NUM_D_BLOCKS=num_d_blocks,
                BAG_SIZE=bag_size,
                INDEX_CONTIG=False,
                USE_SHIFT=use_shift,
                BAG_SHIFT=bag_shift,
                COPY_PAD=False,
                EVEN_D=even_d,
                EVEN_V=even_v,
                SCALED=has_w,
                OUT_DTYPE=out_tl,
                num_warps=reduce_nw,
            )

        if has_w:
            block_s_w, weights_nw = _choose_weights_config(
                num_samples, block_d, dtype == torch.float32
            )
            even_s = num_samples % block_s_w == 0
            embedding_spmdm_grad_weights_kernel.fn[
                (min(65535, triton.cdiv(num_samples, block_s_w)),)
            ](
                grad_output,
                embedding_table,
                indices,
                grad_w,
                num_embeddings,
                embedding_dim,
                num_samples,
                grad_output.stride(0),
                grad_output.stride(1),
                embedding_table.stride(0),
                embedding_table.stride(1),
                indices.stride(0),
                indices.stride(1),
                BAG_SIZE=bag_size,
                USE_SHIFT=use_shift,
                BAG_SHIFT=bag_shift,
                INDEX_CONTIG=index_contig,
                BLOCK_D=block_d,
                BLOCK_S=block_s_w,
                NUM_D_BLOCKS=num_d_blocks,
                EVEN_D=even_d,
                EVEN_S=even_s,
                OUT_DTYPE=out_tl,
                num_warps=weights_nw,
            )
    return grad_table, grad_w


__all__ = ["embedding_spmdm_grad"]
