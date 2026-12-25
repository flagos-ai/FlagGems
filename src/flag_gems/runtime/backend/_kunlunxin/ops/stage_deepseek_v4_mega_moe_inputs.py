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

"""Kunlunxin staging of DeepSeekV4 Mega-MoE inputs.

The operator only writes ``float8_e4m3fn`` *bytes*; it never feeds fp8 values
into arithmetic.  Kunlunxin's Triton has no fp8 dtype (``fp8e4nv`` is not a
supported architecture dtype) and its torch runtime has no fp32 -> fp8 cast,
so the encoding is done here with integer/float bit manipulation and stored
through a ``uint8`` view of the output buffer.  The produced bit patterns are
identical to ``torch.Tensor.to(torch.float8_e4m3fn)`` on CPU, including
round-to-nearest-even, subnormals, signed zero and the ``fn`` overflow -> NaN
behaviour.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _fp32_to_e4m3_bits(x):
    """Encode fp32 values as float8_e4m3fn bit patterns.

    Mirrors PyTorch's ``Float8_e4m3fn`` conversion: RNE from the 23-bit
    mantissa, gradual underflow to the 3-bit subnormal range, the ``-0.0``
    sign, and NaN for values that round past the largest finite value (448)
    or are Inf/NaN.
    """
    u = x.to(tl.int32, bitcast=True)
    sign = (u >> 24) & 0x80
    a = u & 0x7FFFFFFF
    exp = (a >> 23) & 0xFF
    mant = a & 0x7FFFFF
    e = exp - 120

    # Normal range: round the 23-bit mantissa down to 3 bits (RNE).
    base = mant >> 20
    rem = mant & 0xFFFFF
    base = base + ((rem > 0x80000) | ((rem == 0x80000) & ((base & 1) == 1))).to(
        tl.int32
    )
    e_norm = e + (base >> 3)
    m_norm = base & 7

    # Subnormal range: q = round_half_even(|x| * 2^9), q in [0, 8].
    # |x| is clamped to 1.0 so that Inf/NaN cannot reach the int cast; those
    # values are overridden by the final selection.
    y = tl.minimum(tl.abs(x), 1.0) * 512.0
    qi = y.to(tl.int32)
    frac = y - qi.to(tl.float32)
    q = qi + ((frac > 0.5) | ((frac == 0.5) & ((qi & 1) == 1))).to(tl.int32)
    q = tl.minimum(q, 8)

    out = tl.where(
        (a >= 0x7F800000) | (e >= 16) | (e_norm >= 16),
        sign | 0x7F,
        tl.where(e >= 1, sign | (e_norm << 3) | m_norm, sign | q),
    )
    return out


@triton.jit
def _ue8m0_scale_inv(group_amax):
    """UE8M0 ceil scale (2^e) and its exact reciprocal for one group."""
    amax = tl.maximum(group_amax, 1.0e-4)
    scale = amax / 448.0
    scale_bits = scale.to(tl.uint32, bitcast=True)
    scale_exp = ((scale_bits >> 23) & 0xFF) + ((scale_bits & 0x7FFFFF) != 0).to(
        tl.uint32
    )
    scale_exp = tl.minimum(tl.maximum(scale_exp, 1), 254)
    # 2^e with e in [1, 254] is a normal power of two, so its reciprocal is
    # exact (the rounded scale is a power of two).
    inv = 1.0 / (scale_exp << 23).to(tl.float32, bitcast=True)
    return scale_exp, inv


@triton.jit
def _stage_deepseek_v4_mega_moe_inputs_kernel(
    hidden_states,
    x_fp8_u8,
    x_sf,
    topk_ids,
    topk_weights,
    topk_idx_out,
    topk_weights_out,
    hidden_stride_m: tl.constexpr,
    hidden_stride_k: tl.constexpr,
    x_stride_m: tl.constexpr,
    x_stride_k: tl.constexpr,
    x_sf_stride_m: tl.constexpr,
    x_sf_stride_k: tl.constexpr,
    topk_ids_stride_m: tl.constexpr,
    topk_ids_stride_k: tl.constexpr,
    topk_weights_stride_m: tl.constexpr,
    topk_weights_stride_k: tl.constexpr,
    topk_idx_stride_m: tl.constexpr,
    topk_idx_stride_k: tl.constexpr,
    topk_weights_out_stride_m: tl.constexpr,
    topk_weights_out_stride_k: tl.constexpr,
    hidden_size: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_K: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
) -> None:
    token_id = tl.program_id(0)
    k_block_id = tl.program_id(1)

    local_offsets = tl.arange(0, BLOCK_K)
    k_offsets = k_block_id * BLOCK_K + local_offsets
    k_mask = k_offsets < hidden_size
    hidden = tl.load(
        hidden_states + token_id * hidden_stride_m + k_offsets * hidden_stride_k,
        mask=k_mask,
        other=0.0,
    ).to(tl.float32)

    # Kunlunxin's Triton cannot lower a 2-D reshape + row reduction, so the
    # NUM_GROUPS group maxima are taken by masked 1-D reductions of the same
    # BLOCK_K vector and the per-group scales are selected back element-wise.
    num_groups: tl.constexpr = BLOCK_K // GROUP_K
    group_of_lane = local_offsets // GROUP_K
    abs_hidden = tl.abs(hidden)

    amax0 = tl.max(tl.where(group_of_lane == 0, abs_hidden, 0.0), axis=0)
    scale0, inv0 = _ue8m0_scale_inv(amax0)
    if num_groups > 1:
        amax1 = tl.max(tl.where(group_of_lane == 1, abs_hidden, 0.0), axis=0)
        scale1, inv1 = _ue8m0_scale_inv(amax1)
    if num_groups > 2:
        amax2 = tl.max(tl.where(group_of_lane == 2, abs_hidden, 0.0), axis=0)
        scale2, inv2 = _ue8m0_scale_inv(amax2)
    if num_groups > 3:
        amax3 = tl.max(tl.where(group_of_lane == 3, abs_hidden, 0.0), axis=0)
        scale3, inv3 = _ue8m0_scale_inv(amax3)

    inv = tl.where(group_of_lane == 0, inv0, inv0)
    if num_groups > 1:
        inv = tl.where(group_of_lane == 1, inv1, inv)
    if num_groups > 2:
        inv = tl.where(group_of_lane == 2, inv2, inv)
    if num_groups > 3:
        inv = tl.where(group_of_lane == 3, inv3, inv)

    scaled = hidden * inv
    bits = _fp32_to_e4m3_bits(scaled)
    tl.store(
        x_fp8_u8 + token_id * x_stride_m + k_offsets * x_stride_k,
        bits.to(tl.uint8),
        mask=k_mask,
    )

    packed_scale = scale0
    if num_groups > 1:
        packed_scale = packed_scale | (scale1 << 8)
    if num_groups > 2:
        packed_scale = packed_scale | (scale2 << 16)
    if num_groups > 3:
        packed_scale = packed_scale | (scale3 << 24)
    tl.store(
        x_sf + token_id * x_sf_stride_m + k_block_id * x_sf_stride_k,
        packed_scale.to(tl.int32, bitcast=True),
    )

    if k_block_id == 0:
        topk_offsets = tl.arange(0, BLOCK_TOPK)
        topk_mask = topk_offsets < top_k

        ids = tl.load(
            topk_ids + token_id * topk_ids_stride_m + topk_offsets * topk_ids_stride_k,
            mask=topk_mask,
            other=0,
        ).to(tl.int64)
        tl.store(
            topk_idx_out
            + token_id * topk_idx_stride_m
            + topk_offsets * topk_idx_stride_k,
            ids,
            mask=topk_mask,
        )

        weights = tl.load(
            topk_weights
            + token_id * topk_weights_stride_m
            + topk_offsets * topk_weights_stride_k,
            mask=topk_mask,
            other=0.0,
        )
        tl.store(
            topk_weights_out
            + token_id * topk_weights_out_stride_m
            + topk_offsets * topk_weights_out_stride_k,
            weights,
            mask=topk_mask,
        )


def stage_deepseek_v4_mega_moe_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_idx_out: torch.Tensor,
    topk_weights_out: torch.Tensor,
) -> None:
    num_tokens, hidden_size = hidden_states.shape
    if num_tokens == 0:
        return
    if hidden_size % 128 != 0:
        raise ValueError(
            "DeepSeek V4 MegaMoE input staging requires hidden_size to be "
            "a multiple of 128."
        )
    top_k = topk_ids.shape[1]
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            "DeepSeek V4 MegaMoE input staging requires topk_weights and "
            "topk_ids to have the same shape."
        )

    # The fp8 output is filled byte-wise; its dtype never reaches the kernel.
    x_fp8_u8 = x_fp8.view(torch.uint8)

    block_k = 128
    grid = (num_tokens, triton.cdiv(hidden_size, block_k))
    block_topk = triton.next_power_of_2(top_k)
    with torch_device_fn.device(hidden_states.device):
        _stage_deepseek_v4_mega_moe_inputs_kernel[grid](
            hidden_states,
            x_fp8_u8,
            x_sf,
            topk_ids,
            topk_weights,
            topk_idx_out,
            topk_weights_out,
            hidden_states.stride(0),
            hidden_states.stride(1),
            x_fp8_u8.stride(0),
            x_fp8_u8.stride(1),
            x_sf.stride(0),
            x_sf.stride(1),
            topk_ids.stride(0),
            topk_ids.stride(1),
            topk_weights.stride(0),
            topk_weights.stride(1),
            topk_idx_out.stride(0),
            topk_idx_out.stride(1),
            topk_weights_out.stride(0),
            topk_weights_out.stride(1),
            hidden_size,
            top_k,
            BLOCK_K=block_k,
            GROUP_K=32,
            BLOCK_TOPK=block_topk,
            num_warps=4,
        )


_stage_deepseek_v4_mega_moe_inputs = stage_deepseek_v4_mega_moe_inputs
