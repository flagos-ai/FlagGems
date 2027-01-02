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
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn

logger = logging.getLogger(__name__)
device = device.name


# NOTE (kunlunxin/XPU): flat 1D grid over ALL output elements (decode nc/od/oh/ow
# from the flat index, no per-plane loop) exposes full program-level parallelism.
# XPU perf pass 2026-08-21 (XPU 4, following trilinear3d XPU7 / nearest2d XPU7
# precedent): geometry (OD/OH/OW/ID/IH/IW) is tl.constexpr so the per-lane
# div/mod chain (ow=%OW, oh=(//OW)%OH, od=//(OW*OH), nc=//(OD*OH*OW)) is
# strength-reduced to constant arithmetic instead of generic vector integer
# divides; nc is clamped to NC-1 and the nearest indices are clamped to the
# source extent before use so every load is in-bounds for ANY decoded lane and
# the loads drop the mask (masked-memory path is penalized on XPU, see upsample
# family records); the tail store is guarded by a NEED_MASK constexpr only when
# total_out does not divide BLOCK_SIZE. The residual gap to torch is the XPU
# discrete-gather wall (1 data-dependent gather per output lane).
@triton.jit
def upsample_nearest3d_kernel(
    ptr_o,
    ptr_i,
    NC,
    total_out,
    reciprocal_scale_d,
    reciprocal_scale_h,
    reciprocal_scale_w,
    OD: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    SAME_D: tl.constexpr,
    SAME_H: tl.constexpr,
    SAME_W: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    USE_INT32_IDX: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    if USE_INT32_IDX:
        pid = tl.program_id(axis=0)
    else:
        pid = tl.program_id(axis=0).to(tl.int64)

    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    total_spatial = OD * OH * OW
    sp = idx % total_spatial
    ow = sp % OW
    oh = (sp // OW) % OH
    od = sp // (OW * OH)
    # Tail lanes beyond total_out may decode nc >= NC; clamping keeps the
    # (unmasked) nearest load in-bounds -- the store is masked instead.
    nc = tl.minimum(idx // total_spatial, NC - 1)

    if SAME_D:
        id = od
    else:
        id = tl.minimum(
            tl.math.floor(od.to(tl.float32) * reciprocal_scale_d).to(tl.int32),
            ID - 1,
        )
    if SAME_H:
        ih = oh
    else:
        ih = tl.minimum(
            tl.math.floor(oh.to(tl.float32) * reciprocal_scale_h).to(tl.int32),
            IH - 1,
        )
    if SAME_W:
        iw = ow
    else:
        iw = tl.minimum(
            tl.math.floor(ow.to(tl.float32) * reciprocal_scale_w).to(tl.int32),
            IW - 1,
        )

    d_stride_in = IH * IW
    h_stride_in = IW
    spatial_in_stride = ID * IH * IW
    base = nc * spatial_in_stride
    input_offset = base + id * d_stride_in + ih * h_stride_in + iw

    data = tl.load(ptr_i + input_offset)
    if NEED_MASK:
        tl.store(ptr_o + idx, data, mask=idx < total_out)
    else:
        tl.store(ptr_o + idx, data)


@triton.jit
def upsample_nearest3d_packed_kernel(
    ptr_o,
    ptr_i,
    NELEM,
    IWC: tl.constexpr,
    ID: tl.constexpr,
    IH: tl.constexpr,
    SD: tl.constexpr,
    SH: tl.constexpr,
    OD: tl.constexpr,
    OH: tl.constexpr,
    NPACK: tl.constexpr,
    EBITS: tl.constexpr,
    WBITS: tl.constexpr,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Duplicate lanes in the value domain, flat-tile the input.

    Same idea as the upsample_nearest2d packed kernel: no irregular address is
    formed.  SW copies of one input element are packed into a single integer
    word, so every output row holds IWC words and each word is stored with a
    unit-stride run.  SD*SH row copies are written as `out_row + kd*OH + kh`
    word offsets.  The input flat word index `f` decodes (nc, d, h, w) with
    constexpr divisors; `NELEM` is the input word count.
    """
    f = tl.program_id(axis=0) * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        m = f < NELEM
        u = tl.load(ptr_i + f, mask=m, other=0)
    else:
        u = tl.load(ptr_i + f)
    if NPACK == 1:
        w = u
    else:
        # The narrow load sign-extends, so mask back to the element bits
        # before replicating them into the upper halves of the container.
        if WBITS == 64:
            u = u.to(tl.int64)
        else:
            u = u.to(tl.int32)
        if EBITS == 8:
            u = u & 0xFF
        elif EBITS == 16:
            u = u & 0xFFFF
        else:
            u = u & 0xFFFFFFFF
        w = u
        for j in tl.static_range(1, NPACK):
            w = w | (u << (j * EBITS))
    w_idx = f % IWC
    row = f // IWC
    h = row % IH
    d = (row // IH) % ID
    nc = row // (IH * ID)
    out_base = ((nc * OD + d * SD) * OH + h * SH) * IWC + w_idx
    for kd in tl.static_range(SD):
        for kh in tl.static_range(SH):
            if NEED_MASK:
                tl.store(ptr_o + out_base + (kd * OH + kh) * IWC, w, mask=m)
            else:
                tl.store(ptr_o + out_base + (kd * OH + kh) * IWC, w)


_INT_OF_BYTES = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _integer_scales_3d(OD, OH, OW, ID, IH, IW, scales_d, scales_h, scales_w):
    """Return (SD, SH, SW) when nearest indexing is an exact integer divide."""
    if ID <= 0 or IH <= 0 or IW <= 0 or OD <= 0 or OH <= 0 or OW <= 0:
        return None
    if OD % ID or OH % IH or OW % IW:
        return None
    SD, SH, SW = OD // ID, OH // IH, OW // IW
    if scales_d is not None and float(scales_d) != float(SD):
        return None
    if scales_h is not None and float(scales_h) != float(SH):
        return None
    if scales_w is not None and float(scales_w) != float(SW):
        return None
    return SD, SH, SW


def _packed_plan_3d(elem_bytes, SD, SH, SW, IW):
    """Pick the integer container for the packed 3D kernel, or None."""
    if SD < 1 or SH < 1 or SW < 1:
        return None
    if SW > 1:
        wbytes = elem_bytes * SW
        if wbytes not in (4, 8):
            return None
        src_dtype = _INT_OF_BYTES.get(elem_bytes)
        dst_dtype = _INT_OF_BYTES.get(wbytes)
        if src_dtype is None or dst_dtype is None:
            return None
        return (
            src_dtype,
            dst_dtype,
            IW,
            SW,
            elem_bytes * 8,
            wbytes * 8,
            1,
        )
    # SW == 1: no horizontal duplication; widen the copy granularity so the
    # flat input tile still moves several elements per lane.
    for wbytes in (8, 4):
        if wbytes < elem_bytes or wbytes % elem_bytes:
            continue
        group = wbytes // elem_bytes
        if IW % group:
            continue
        wide = _INT_OF_BYTES.get(wbytes)
        if wide is None:
            continue
        return (wide, wide, IW // group, 1, 0, wbytes * 8, group)
    return None


def _try_packed_3d(input, output, SD, SH, SW, ID, IH, IW, OD, OH):
    """Run the packed kernel; return True on success, False to fall back."""
    # Odd row widths expose the same store codegen issue documented in
    # upsample_nearest2d._try_packed on the CI XPU stack.
    if IW % SW:
        return False
    if not input.is_contiguous():
        return False
    if input.numel() == 0:
        return False
    if SD > 16 or SH > 16 or SD * SH > 32:
        # Bounded static unroll; past a few dozen copies the IR bloat stops
        # paying for itself.
        return False
    plan = _packed_plan_3d(input.element_size(), SD, SH, SW, IW)
    if plan is None:
        return False
    src_dtype, dst_dtype, IWC, NPACK, EBITS, WBITS, group = plan
    try:
        src = input.view(src_dtype)
        dst = output.view(dst_dtype)
    except (RuntimeError, ValueError):
        return False
    nelem = input.numel() // group
    block = min(16384, max(1024, triton.next_power_of_2(nelem)))
    if output.numel() + block > (2**31 - 1):
        return False
    grid = (triton.cdiv(nelem, block),)
    upsample_nearest3d_packed_kernel[grid](
        dst,
        src,
        nelem,
        IWC,
        ID,
        IH,
        SD,
        SH,
        OD,
        OH,
        NPACK,
        EBITS,
        WBITS,
        BLOCK=block,
        NEED_MASK=(nelem % block != 0),
    )
    return True


def upsample_nearest3d(
    input: torch.Tensor,
    output_size: Tuple[int, int, int],
    scales_d: Optional[float] = None,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
):
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_NEAREST3D")
    assert input.device.type == device
    assert input.ndim == 5, "The ndim of input must be 5"

    input = input.contiguous()
    OD, OH, OW = output_size
    N, C, ID, IH, IW = input.shape
    NC = N * C

    def calculate_scale(in_sz, out_sz, s):
        if s is not None:
            return float(torch.tensor(1.0 / s, dtype=torch.float32).item())
        return float(
            (
                torch.tensor(in_sz, dtype=torch.float32)
                / torch.tensor(out_sz, dtype=torch.float32)
            ).item()
        )

    reciprocal_scale_d = calculate_scale(ID, OD, scales_d)
    reciprocal_scale_h = calculate_scale(IH, OH, scales_h)
    reciprocal_scale_w = calculate_scale(IW, OW, scales_w)

    output = torch.empty((N, C, OD, OH, OW), device=input.device, dtype=input.dtype)
    if output.numel() == 0:
        return output

    # Exact integer upscale (the common 2x case) goes through the packed
    # value-domain kernel; the flat gather below is the general fallback.
    scales = _integer_scales_3d(OD, OH, OW, ID, IH, IW, scales_d, scales_h, scales_w)
    with torch_device_fn.device(input.device):
        if scales is not None:
            SD, SH, SW = scales
            if _try_packed_3d(input, output, SD, SH, SW, ID, IH, IW, OD, OH):
                return output

        total_out = NC * OD * OH * OW
        BLOCK_SIZE = 1024
        need_mask = total_out % BLOCK_SIZE != 0
        grid = (triton.cdiv(total_out, BLOCK_SIZE),)
        upsample_nearest3d_kernel[grid](
            output,
            input,
            NC,
            total_out,
            reciprocal_scale_d,
            reciprocal_scale_h,
            reciprocal_scale_w,
            OD=OD,
            OH=OH,
            OW=OW,
            ID=ID,
            IH=IH,
            IW=IW,
            SAME_D=(OD == ID),
            SAME_H=(OH == IH),
            SAME_W=(OW == IW),
            BLOCK_SIZE=BLOCK_SIZE,
            USE_INT32_IDX=(total_out + BLOCK_SIZE <= (2**31 - 1)),
            NEED_MASK=need_mask,
            num_warps=4,
        )
    return output
