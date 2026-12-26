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

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# tl.topk (bitonic selection) was added in newer Triton releases; fall back to
# the iterative kernel when the installed Triton does not provide it.
_HAS_TOPK = hasattr(tl, "topk")


@triton.jit
def topk_gating_softmax_kernel(
    input_ptr,
    output_ptr,
    indices_ptr,
    source_rows_ptr,
    num_rows,
    num_experts,
    renormalize: tl.constexpr,
    INDEX_TY: tl.constexpr,
    K: tl.constexpr,
    KB: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < num_rows
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < num_experts

    offs = rows[:, None] * num_experts + cols[None, :]
    logits = tl.load(
        input_ptr + offs,
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    logits = tl.where(col_mask[None, :], logits, -float("inf"))
    logits = tl.where(row_mask[:, None], logits, 0.0)

    k_ar = tl.arange(0, KB)
    k_valid = k_ar < K

    if renormalize:
        # The global softmax denominator cancels in renormalization: select
        # top-k directly in the logits domain and only exp/normalize the K
        # selected logits.
        weights = tl.full([BLOCK_ROWS, KB], -float("inf"), dtype=tl.float32)
        work = logits
        for ki in tl.static_range(K):
            val, idx = tl.max(work, axis=1, return_indices=True)
            sel = k_ar[None, :] == ki
            weights = tl.where(sel, val[:, None], weights)
            tl.store(indices_ptr + rows * K + ki, idx.to(INDEX_TY), mask=row_mask)
            tl.store(
                source_rows_ptr + rows * K + ki,
                (ki * num_rows + rows).to(tl.int32),
                mask=row_mask,
            )
            work = tl.where(cols[None, :] == idx[:, None], -float("inf"), work)

        top1 = tl.max(weights, axis=1)
        e = tl.exp(weights - top1[:, None])
        wsum = tl.sum(e, axis=1) + 1e-8
        # fast div: one reciprocal + multiplies instead of per-element division
        inv = tl.math.fdiv(1.0, wsum)
        weights = e * inv[:, None]

        out_offs = rows[:, None] * K + k_ar[None, :]
        out_mask = row_mask[:, None] & k_valid[None, :]
        tl.store(output_ptr + out_offs, weights, mask=out_mask)
    else:
        # The output is the softmax probability itself, so the full softmax
        # denominator is required.
        row_max = tl.max(logits, axis=1)
        exp_vals = tl.exp(logits - row_max[:, None])
        denom = tl.sum(exp_vals, axis=1) + 1e-8
        # fast div: one reciprocal + multiplies instead of per-element division
        inv = tl.math.fdiv(1.0, denom)
        probs = exp_vals * inv[:, None]

        work = probs
        for ki in tl.static_range(K):
            val, idx = tl.max(work, axis=1, return_indices=True)
            tl.store(output_ptr + rows * K + ki, val, mask=row_mask)
            tl.store(indices_ptr + rows * K + ki, idx.to(INDEX_TY), mask=row_mask)
            tl.store(
                source_rows_ptr + rows * K + ki,
                (ki * num_rows + rows).to(tl.int32),
                mask=row_mask,
            )
            work = tl.where(cols[None, :] == idx[:, None], -float("inf"), work)


@triton.jit
def topk_packed_gating_kernel(
    input_ptr,
    output_ptr,
    indices_ptr,
    source_rows_ptr,
    num_rows,
    num_experts,
    renormalize: tl.constexpr,
    INDEX_TY: tl.constexpr,
    PACK64: tl.constexpr,
    K: tl.constexpr,
    KB: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Top-k via bitonic selection on order-preserving packed (value, index) keys.

    The leading bits of the packed key are the order-preserving unsigned
    representation of the logit, and the low 10 bits hold the reversed column
    index so the descending sort reproduces the lower-index tie break used by
    ``tl.max(return_indices=True)``.  FP32 needs 32 key bits and is packed into
    int64; FP16/BF16 need 16 key bits and fit in int32.
    """
    pid = tl.program_id(0)
    rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    row_mask = rows < num_rows
    cols = tl.arange(0, BLOCK_E)
    col_mask = cols < num_experts
    offs = rows[:, None] * num_experts + cols[None, :]
    load_mask = row_mask[:, None] & col_mask[None, :]
    col_safe = tl.where(col_mask, cols, 1023)

    if PACK64:
        logits = tl.load(input_ptr + offs, mask=load_mask, other=-float("inf")).to(
            tl.float32
        )
        bits = logits.to(tl.int32, bitcast=True)
        key = tl.where(bits < 0, ~bits, bits ^ (-2147483648))
        packed = (key.to(tl.uint32).to(tl.int64) << 10) | (1023 - col_safe).to(tl.int64)
    else:
        raw = tl.load(input_ptr + offs, mask=load_mask, other=float("-inf"))
        logits = raw.to(tl.float32)
        bits = raw.to(tl.int16, bitcast=True).to(tl.int32)
        key = tl.where(bits < 0, ~bits, bits ^ (-32768)) & 0xFFFF
        packed = (key << 10) | (1023 - col_safe)

    top = tl.topk(packed, KB)
    k_ar = tl.arange(0, KB)
    valid_k = k_ar[None, :] < K
    sel_idx = 1023 - (top & 1023).to(tl.int32)
    out_mask = row_mask[:, None] & valid_k
    sel_logits = tl.load(
        input_ptr + rows[:, None] * num_experts + sel_idx,
        mask=out_mask,
        other=-float("inf"),
    ).to(tl.float32)

    out_offs = rows[:, None] * K + k_ar[None, :]
    if renormalize:
        top1 = tl.max(sel_logits, axis=1)
        e = tl.exp(sel_logits - top1[:, None])
        wsum = tl.sum(e, axis=1) + 1e-8
        inv = tl.math.fdiv(1.0, wsum)
        w = e * inv[:, None]
        tl.store(output_ptr + out_offs, w, mask=out_mask)
    else:
        row_max = tl.max(logits, axis=1)
        ex = tl.exp(logits - row_max[:, None])
        denom = tl.sum(ex, axis=1) + 1e-8
        inv = tl.math.fdiv(1.0, denom)
        e = tl.exp(sel_logits - row_max[:, None])
        w = e * inv[:, None]
        tl.store(output_ptr + out_offs, w, mask=out_mask)

    tl.store(indices_ptr + out_offs, sel_idx.to(INDEX_TY), mask=out_mask)
    tl.store(
        source_rows_ptr + out_offs,
        (k_ar[None, :] * num_rows + rows[:, None]).to(tl.int32),
        mask=out_mask,
    )


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
) -> None:
    logger.debug("GEMS TOPK_SOFTMAX")
    num_tokens, num_experts = gating_output.shape
    topk = topk_weights.size(-1)
    assert topk <= 32

    if topk_indices.dtype == torch.int32:
        index_ty = tl.int32
    elif topk_indices.dtype == torch.uint32:
        index_ty = tl.uint32
    elif topk_indices.dtype == torch.int64:
        index_ty = tl.int64
    else:
        raise TypeError("topk_indices must be int32/int64/uint32")

    block_e = triton.next_power_of_2(num_experts)
    block_e = min(block_e, 1024)
    kb = triton.next_power_of_2(topk)

    # Packed bitonic selection wins for every 16-bit gating batch up to 512
    # experts, and for small/medium FP32 batches with 128/256 experts; the
    # iterative logits kernel handles the remaining FP32 cases (large batches
    # with 256/512 experts and >1024 experts).
    is_16bit = gating_output.dtype in (torch.float16, torch.bfloat16)
    use_packed = (
        _HAS_TOPK
        and 2 <= kb <= block_e
        and (
            (
                is_16bit
                and block_e in (64, 128, 256, 512)
                and not (block_e == 512 and not renormalize and kb >= 8)
            )
            or (not is_16bit and block_e in (128, 256) and num_tokens <= 2048)
        )
    )

    if use_packed:
        if is_16bit:
            if num_tokens <= 128:
                block_rows = 1
            elif num_tokens < 4096:
                # ~512 elements per CTA (capped at 4 rows) amortizes the
                # bitonic selection for medium batches without spilling.
                block_rows = min(4, max(1, 512 // block_e))
            else:
                block_rows = 4
        else:
            block_rows = 2 if block_e == 128 and num_tokens >= 1024 else 1
        num_warps = 1
        grid = (triton.cdiv(num_tokens, block_rows),)
        topk_packed_gating_kernel[grid](
            input_ptr=gating_output,
            output_ptr=topk_weights,
            indices_ptr=topk_indices,
            source_rows_ptr=token_expert_indices,
            num_rows=num_tokens,
            num_experts=num_experts,
            renormalize=renormalize,
            INDEX_TY=index_ty,
            PACK64=gating_output.dtype == torch.float32,
            K=topk,
            KB=kb,
            BLOCK_ROWS=block_rows,
            BLOCK_E=block_e,
            num_warps=num_warps,
        )
        return

    # One warp per CTA keeps every row reduction inside a single warp and
    # targets ~256 elements per CTA (e.g. 1x512, 1x256, 2x128, 4x64).
    block_rows = max(1, min(16, 256 // block_e))
    num_warps = 1 if block_e <= 512 else 8
    if (
        block_e == 512
        and renormalize
        and topk <= 4
        and gating_output.dtype in (torch.float16, torch.bfloat16)
    ):
        # Only reached when tl.topk is unavailable and the iterative kernel is
        # used; avoids a single-warp codegen assertion on MetaX Triton 3.6.
        num_warps = 2
    grid = (triton.cdiv(num_tokens, block_rows),)
    topk_gating_softmax_kernel[grid](
        input_ptr=gating_output,
        output_ptr=topk_weights,
        indices_ptr=topk_indices,
        source_rows_ptr=token_expert_indices,
        num_rows=num_tokens,
        num_experts=num_experts,
        renormalize=renormalize,
        INDEX_TY=index_ty,
        K=topk,
        KB=kb,
        BLOCK_ROWS=block_rows,
        BLOCK_E=block_e,
        num_warps=num_warps,
    )
