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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def upsample_linear1d_kernel(
    input_ptr,
    output_ptr,
    total,
    W_in,
    W_out,
    scale,
    bias,
    BLOCK_SIZE: tl.constexpr,
):
    # Flat 1D grid over the whole [NC, W_out] output. The store index is the raw
    # `o = pid * BLOCK + arange` (provably stride-1 -> contiguous block DMA). The
    # old kernel wrote `base_out + (offs % W_out)`: the runtime `%` in the store
    # index defeats OffsetAnalysis and collapses the store to discrete access
    # (~3-4x slower). A `min(o, total-1)` clamp has the same problem (measured
    # ~3.5x slower), so we keep the raw `o` plus a single tail bool mask.
    #
    # (nc, w) are recovered via div/mod only to compute the GATHER load address
    # (input is read at data-dependent lower/upper -> discrete regardless), so the
    # div/mod adds no penalty over the already-discrete load. On KunlunXin the
    # masked load/store here is correctly suppressed for out-of-range tail lanes
    # (verified on tiny buffers), so no modulo wrap or clamp is needed.
    pid = tl.program_id(0)
    o = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = o < total

    nc = o // W_out
    w = o - nc * W_out

    src = w.to(tl.float32) * scale + bias

    # Clamp source position to [0, W_in - 1]
    src = tl.maximum(0.0, tl.minimum(src, W_in - 1.0))

    # For non-negative src, int truncation equals floor
    lower = src.to(tl.int32)
    upper = tl.minimum(lower + 1, W_in - 1)

    t = src - lower.to(tl.float32)
    w0 = 1.0 - t
    w1 = t

    base_in = nc * W_in
    x0 = tl.load(input_ptr + base_in + lower, mask=mask, other=0.0)
    x1 = tl.load(input_ptr + base_in + upper, mask=mask, other=0.0)

    x0_f = x0.to(tl.float32)
    x1_f = x1.to(tl.float32)

    out = w0 * x0_f + w1 * x1_f

    out = out.to(x0.dtype)
    tl.store(output_ptr + o, out, mask=mask)


@triton.jit
def upsample_linear1d_x2_kernel(
    input_ptr,
    output_ptr,
    W_in,
    total_in,
    total_blocks,
    two_scale,
    ALIGN_CORNERS: tl.constexpr,
    PACK_KIND: tl.constexpr,
    BOUNDARY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Exact 2x upsampling with W_in a multiple of BLOCK. Each program owns one
    # input block ``offs`` and writes the pair of outputs ``2*p, 2*p+1`` for
    # every input element ``p``.  The input is read as three contiguous blocks
    # (left/main/right neighbours) and the two output values are packed into
    # one wider word (2x16-bit into int32, or 2x32-bit into int64) so both the
    # load and the store stay unit-stride block DMA instead of the per-lane
    # gather the general kernel needs.
    #
    # ``tl.interleave``/``tl.join`` do not compile on this backend (uni_sram
    # failure, see upsample_nearest2d), hence the bit packing.
    if BOUNDARY:
        # Program 0 owns the first block, program 1 the last one. Clamp the
        # neighbour indices so the two global edge lanes never address outside
        # the allocation (their values are discarded by the row-edge select).
        block_id = tl.program_id(0) * (total_blocks - 1)
    else:
        # Interior blocks 1 .. total_blocks-2 strictly inside the allocation.
        block_id = tl.program_id(0) + 1

    base = block_id * BLOCK
    offs = base + tl.arange(0, BLOCK)
    row_start = (base // W_in) * W_in
    k = offs - row_start

    x_m = tl.load(input_ptr + offs)
    if BOUNDARY:
        x_l = tl.load(input_ptr + tl.maximum(offs - 1, 0))
        x_r = tl.load(input_ptr + tl.minimum(offs + 1, total_in - 1))
    else:
        x_l = tl.load(input_ptr + offs - 1)
        x_r = tl.load(input_ptr + offs + 1)

    x_lf = x_l.to(tl.float32)
    x_mf = x_m.to(tl.float32)
    x_rf = x_r.to(tl.float32)
    kf = k.to(tl.float32)

    if ALIGN_CORNERS:
        # source(2k) = 2k*scale, source(2k+1) = (2k+1)*scale with
        # scale = (W_in-1)/(2*W_in-1). ``two_scale`` = 2*scale is exact in
        # float32, so these products round like ATen's source computation:
        #   t_even = 2k*scale - (k-1),  t_odd = (2k+1)*scale - k
        t_e = kf * two_scale - (kf - 1.0)
        even = tl.where(k == 0, x_mf, (1.0 - t_e) * x_lf + t_e * x_mf)
        t_o = (kf + 0.5) * two_scale - kf
        odd = tl.where(k == W_in - 1, x_mf, (1.0 - t_o) * x_mf + t_o * x_rf)
    else:
        # source(2k) = k - 0.25, source(2k+1) = k + 0.25
        even = tl.where(k == 0, x_mf, 0.25 * x_lf + 0.75 * x_mf)
        odd = tl.where(k == W_in - 1, x_mf, 0.75 * x_mf + 0.25 * x_rf)

    if PACK_KIND == 2:
        # fp32: two outputs -> one int64 word
        ei = even.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        oi = odd.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
        tl.store(output_ptr + offs, ei | (oi << 32))
    elif PACK_KIND == 0:
        # fp16: two outputs -> one int32 word
        e = even.to(tl.float16)
        o = odd.to(tl.float16)
        ei = e.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        oi = o.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
        tl.store(output_ptr + offs, ei | (oi << 16))
    else:
        # bf16: the backend has no 16-bit bf16 register type to bitcast, so
        # round through the bf16 cast and take the high 16 bits of the fp32
        # representation, packing two of them into one int32 word.
        e = even.to(tl.bfloat16)
        o = odd.to(tl.bfloat16)
        ei32 = e.to(tl.float32).to(tl.int32, bitcast=True)
        oi32 = o.to(tl.float32).to(tl.int32, bitcast=True)
        ei = (ei32 >> 16) & 0xFFFF
        oi = oi32 & -65536
        tl.store(output_ptr + offs, ei | oi)


def upsample_linear1d(
    self: torch.Tensor,
    output_size,
    align_corners: bool,
    scales: float = None,
):
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_LINEAR1D")
    assert self.ndim == 3, "Input must be [N, C, W]"

    N, C, W_in = self.shape
    NC = N * C

    if output_size is not None:
        W_out = int(
            output_size[0] if isinstance(output_size, (list, tuple)) else output_size
        )
    else:
        assert (
            scales is not None
        ), "scales must be specified if output_size is not provided."
        W_out = int(math.floor(W_in * scales))

    inp = self.contiguous().view(NC, W_in)
    out = torch.empty((NC, W_out), device=self.device, dtype=self.dtype)

    if align_corners:
        if W_out > 1:
            scale_val = (W_in - 1.0) / (W_out - 1.0)
        else:
            scale_val = 0.0
        bias_val = 0.0
    else:
        if scales is not None:
            real_scale = 1.0 / scales
        else:
            real_scale = W_in / W_out

        scale_val = real_scale
        bias_val = 0.5 * real_scale - 0.5

    if self.dtype == torch.float16:
        pack_kind = 0
    elif self.dtype == torch.bfloat16:
        pack_kind = 1
    elif self.dtype == torch.float32:
        pack_kind = 2
    else:
        pack_kind = None
    X2_BLOCK = None
    if pack_kind is not None and W_out == 2 * W_in:
        if pack_kind == 1:
            # bf16 align_corners=False must stay at 1024: at 2048 the backend
            # miscompiles the packed bit-manipulation there (lanes within each
            # 32-lane group are permuted). The align_corners=True kernel
            # compiles correctly at 2048 and is measurably faster.
            candidates = (2048,) if align_corners else (1024,)
        else:
            candidates = (4096, 2048)
        for blk in candidates:
            if W_in % blk == 0:
                X2_BLOCK = blk
                break

    total_in = NC * W_in
    use_x2 = (
        pack_kind is not None
        and X2_BLOCK is not None
        and total_in >= 2 * X2_BLOCK
        and total_in <= (1 << 30)
        and (
            align_corners
            or (scales is None and output_size is not None)
            or (scales is not None and scales == 2.0)
        )
    )
    if use_x2:
        total_blocks = total_in // X2_BLOCK
        two_scale = 2.0 * scale_val
        if pack_kind == 2:
            out_words = out.view(torch.int64)
        else:
            out_words = out.view(torch.int32)
        with torch_device_fn.device(self.device):
            if total_blocks > 2:
                upsample_linear1d_x2_kernel[(total_blocks - 2,)](
                    inp,
                    out_words,
                    W_in,
                    total_in,
                    total_blocks,
                    two_scale,
                    ALIGN_CORNERS=align_corners,
                    PACK_KIND=pack_kind,
                    BOUNDARY=False,
                    BLOCK=X2_BLOCK,
                )
            upsample_linear1d_x2_kernel[(2,)](
                inp,
                out_words,
                W_in,
                total_in,
                total_blocks,
                two_scale,
                ALIGN_CORNERS=align_corners,
                PACK_KIND=pack_kind,
                BOUNDARY=True,
                BLOCK=X2_BLOCK,
            )
        return out.view(N, C, W_out)

    BLOCK_SIZE = 1024
    total = NC * W_out
    grid = (triton.cdiv(total, BLOCK_SIZE),)

    with torch_device_fn.device(self.device):
        upsample_linear1d_kernel[grid](
            inp,
            out,
            total,
            W_in,
            W_out,
            scale_val,
            bias_val,
            BLOCK_SIZE=BLOCK_SIZE,
        )

    return out.view(N, C, W_out)
