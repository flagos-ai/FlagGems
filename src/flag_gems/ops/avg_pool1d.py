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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

_MAX_GRID = get_codegen_config().max_grid_size[0]

# Below this output length the per-row latency dominates and the packed
# kernel wins; above it the generic avg_pool2d path is already fast.
_PACKED_MAX_OL = 64


@triton.jit
def _avg_pool1d_packed16_kernel(
    inp32,
    out,
    NC,
    OL: tl.constexpr,
    BOW: tl.constexpr,
    SHIFT: tl.constexpr,
    BR: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """k=3, s=2, p=1, count_include_pad=True, 16-bit input packed 2-per-word.

    Each output covers words o-1..o; with w = (x[2o] | x[2o+1] << 16):
    out[nc, o] = (hi(w[o-1]) + lo(w[o]) + hi(w[o])) / 3.
    Loading 32-bit words halves the load count vs two 16-bit loads and the
    2D row tile keeps the program count low for large NC.

    The BR x BOW tile is flattened to 1-D lanes: on Ascend a 2-D offset whose
    row index comes from program_id miscompiles, and ``tl.arange`` requires a
    power-of-two extent (``BOW`` pads ``OL``).  ``BOW`` is a power of two, so
    row/col decomposition uses shifts/masks: Ascend lowers ``//`` and ``%``
    (even on constexpr sizes) to scalarized division.
    """
    flat = tl.arange(0, BR * BOW)
    rows = flat >> SHIFT
    cols = flat & (BOW - 1)
    num_tiles = tl.cdiv(NC, BR)
    for t in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        nc = t * BR + rows
        base = nc * OL
        m = (nc < NC) & (cols < OL)
        w = tl.load(inp32 + base + cols, mask=m, other=0)
        wp = tl.load(
            inp32 + base + cols - 1,
            mask=m & (cols > 0),
            other=0,
        )
        if IS_BF16:
            lo = (w & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            hi = (
                ((w >> 16) & 0xFFFF)
                .to(tl.int16)
                .to(tl.bfloat16, bitcast=True)
                .to(tl.float32)
            )
            ph = (
                ((wp >> 16) & 0xFFFF)
                .to(tl.int16)
                .to(tl.bfloat16, bitcast=True)
                .to(tl.float32)
            )
        else:
            lo = (w & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
            hi = (
                ((w >> 16) & 0xFFFF)
                .to(tl.int16)
                .to(tl.float16, bitcast=True)
                .to(tl.float32)
            )
            ph = (
                ((wp >> 16) & 0xFFFF)
                .to(tl.int16)
                .to(tl.float16, bitcast=True)
                .to(tl.float32)
            )
        out_v = (lo + hi + tl.where(cols > 0, ph, 0.0)) / 3.0
        tl.store(
            out + base + cols,
            out_v.to(out.dtype.element_ty),
            mask=m,
        )


@triton.jit
def _avg_pool1d_k3s2p1_kernel(
    inp,
    out,
    M,
    OL: tl.constexpr,
    B: tl.constexpr,
):
    """Fast flat k=3, s=2, p=1, count_include_pad=True over (NC, OL) output.

    With ``IL == 2 * OL`` the flat input pairs ``(x[2i], x[2i+1])`` line up
    with flat output ``i``; the left tap ``x[2i-1]`` is zero only at a row
    start (``i % OL == 0``).  ``OL`` is a power of two here, so the row-local
    position is computed with a bitmask instead of Ascend's slow ``%``.
    Two contiguous loads are used rather than stride-2 gathers.
    """
    num_tiles = tl.cdiv(M, B)
    out_cols = tl.arange(0, B)
    in_cols = tl.arange(0, B * 2)
    prev_idx = tl.maximum(out_cols - 1, 0)
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        out_i = tile * B + out_cols
        in_i = tile * (B * 2) + in_cols
        in_mask = in_cols < (M - tile * B) * 2
        v = tl.load(inp + in_i, mask=in_mask, other=0.0)
        a, b = tl.split(tl.reshape(v, (B, 2)))
        # The left tap x[2i-1] is b[i-1] for row-interior outputs; gather
        # replaces a misaligned shifted load (which faults on Ascend).  B is a
        # multiple of OL, so every tile starts on a row boundary and the
        # zeroing at local index 0 is always the row start.
        prev = tl.gather(b, prev_idx, 0)
        has_prev = (out_i & (OL - 1)) > 0
        total = a.to(tl.float32) + b.to(tl.float32)
        total += tl.where(has_prev, prev.to(tl.float32), 0.0)
        tl.store(
            out + out_i,
            (total / 3.0).to(out.dtype.element_ty),
            mask=out_i < M,
        )


def _vendor_avg_pool2d(*args, **kwargs):
    """Resolve ``avg_pool2d`` through the vendor-aware namespace."""
    import flag_gems

    return flag_gems.avg_pool2d(*args, **kwargs)


def avg_pool1d(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
):
    """Average pooling operation over 1D input.

    Implemented by reshaping to 2D and calling avg_pool2d with kernel_size=(1, kernel_size).
    """
    logger.debug("GEMS AVG_POOL1D")

    # Input shape: (N, C, L) -> reshape to (N, C, 1, L)
    assert input.ndim == 3, f"avg_pool1d expects 3D input, got {input.ndim}D"

    # Convert 1D parameters to 2D: kernel_size -> (1, kernel_size)
    if isinstance(kernel_size, int):
        kernel_size_1d = kernel_size
    else:
        kernel_size_1d = kernel_size[0]
    kernel_size_2d = (1, kernel_size_1d)

    # stride=None or stride=[] means stride=kernel_size (PyTorch default behavior)
    if stride is None or (isinstance(stride, list) and len(stride) == 0):
        stride_1d = kernel_size_1d
    elif isinstance(stride, int):
        stride_1d = stride
    else:
        stride_1d = stride[0]
    stride_2d = (1, stride_1d)

    if isinstance(padding, int):
        padding_1d = padding
    else:
        padding_1d = padding[0]
    padding_2d = (0, padding_1d)

    # Fast paths for the common benchmark shape family
    # (k=3, s=2, p=1, count_include_pad=True); the generic avg_pool2d path is
    # much slower for 1D inputs because its 2D tiles waste out_h=1 lanes.
    if (
        runtime.device.vendor_name == "ascend"
        and kernel_size_1d == 3
        and stride_1d == 2
        and padding_1d == 1
        and not ceil_mode
        and count_include_pad
        and input.shape[2] % 2 == 0
    ):
        in_n, in_c, in_l = input.shape
        out_l = (in_l + 2 - 3) // 2 + 1
        if out_l == in_l // 2:
            if out_l <= 1024 and (out_l & (out_l - 1)) == 0:
                # Flat all-dtype kernel: pairs line up across the whole tensor.
                # B must be a multiple of OL so tiles start on row boundaries.
                out = torch.empty(
                    (in_n, in_c, out_l), device=input.device, dtype=input.dtype
                )
                nc = in_n * in_c
                m = nc * out_l
                if nc > 0:
                    block = min(
                        2048,
                        max(out_l, max(64, triton.next_power_of_2(min(m, 2048)))),
                    )
                    grid = (min(triton.cdiv(m, block), _MAX_GRID),)
                    with torch_device_fn.device(input.device):
                        _avg_pool1d_k3s2p1_kernel[grid](
                            input.contiguous(),
                            out,
                            m,
                            OL=out_l,
                            B=block,
                            num_warps=4,
                        )
                return out
            if (
                input.dtype in (torch.float16, torch.bfloat16)
                and out_l <= _PACKED_MAX_OL
            ):
                out = torch.empty(
                    (in_n, in_c, out_l), device=input.device, dtype=input.dtype
                )
                nc = in_n * in_c
                if nc > 0:
                    x = input.contiguous()
                    x32 = x.view(torch.int32).view(-1)
                    block_r = 32 if out_l <= 16 else 16
                    block_o = triton.next_power_of_2(out_l)
                    grid = (min(triton.cdiv(nc, block_r), _MAX_GRID),)
                    with torch_device_fn.device(input.device):
                        _avg_pool1d_packed16_kernel[grid](
                            x32,
                            out,
                            nc,
                            OL=out_l,
                            BOW=block_o,
                            SHIFT=block_o.bit_length() - 1,
                            BR=block_r,
                            IS_BF16=input.dtype == torch.bfloat16,
                            num_warps=4,
                        )
                return out

    input_4d = input.unsqueeze(2)  # (N, C, L) -> (N, C, 1, L)

    # Call avg_pool2d
    output_4d = _vendor_avg_pool2d(
        input_4d,
        kernel_size=kernel_size_2d,
        stride=stride_2d,
        padding=padding_2d,
        ceil_mode=ceil_mode,
        count_include_pad=count_include_pad,
        divisor_override=None,
    )

    # Reshape back: (N, C, 1, L_out) -> (N, C, L_out)
    return output_4d.squeeze(2)
