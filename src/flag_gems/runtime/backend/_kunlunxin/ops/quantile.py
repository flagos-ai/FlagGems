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
import numbers

import torch
import triton
import triton.language as tl
from torch import Tensor

from flag_gems.ops.quantile import _quantile_interpolate
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)
INTERPOLATION_METHOD = ["linear", "lower", "higher", "nearest", "midpoint"]


# def heur_block_q(args):
#     return triton.next_power_of_2(min(triton.cdiv(args["Q"], 8), 16))


# def heur_block_n(args):
#     if args["N"] >= 65536:
#         return triton.next_power_of_2(triton.cdiv(args["N"], 512))
#     elif args["N"] >= 4096:
#         return triton.next_power_of_2(triton.cdiv(args["N"], 128))
#     elif args["N"] >= 64:
#         return 32
#     elif args["N"] >= 32:
#         return 4
#     else:
#         return 1


def _block_qn(Q, N):
    import builtins

    block_q = builtins.min(triton.next_power_of_2(Q), 1024)
    block_n = builtins.min(triton.next_power_of_2(N), 1024)
    # A square 2D tile (BLOCK_N == BLOCK_Q) triggers a uni_sram overflow /
    # PassManager crash in ConvertTritonXPUToLLVM on XPU for this gather kernel.
    # Perturb one dim so the tile is never square (masking keeps it correct).
    if block_n == block_q:
        block_n = builtins.min(block_n * 2, 1024) if block_n < 1024 else block_n // 2
    return block_q, block_n


@libentry()
@triton.jit
def quantile_kernel(
    inp,
    q,
    out,
    N,
    M,
    Q,
    Q_STRIDE,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    interpolation: tl.constexpr,
):
    pid_Q = ext.program_id(0)
    pid_N = ext.program_id(1)
    ctype = inp.dtype.element_ty

    offsets_Q = pid_Q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask_Q = offsets_Q < Q
    q_ptrs = q + offsets_Q.to(tl.int64) * Q_STRIDE

    offsets_N = pid_N * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_N = offsets_N < N

    out_ptrs = out + offsets_N[:, None] * Q + offsets_Q[None, :]
    mask_out = mask_N[:, None] & mask_Q[None, :]

    q_block = tl.load(q_ptrs, mask_Q, 0.0).to(ctype) * (M - 1)
    q_lower = tl.floor(q_block).to(tl.int32)
    q_upper = tl.ceil(q_block).to(tl.int32)

    inp_lower = tl.load(
        inp + offsets_N[:, None] * M + q_lower[None, :], mask_N[:, None], 0.0
    )
    inp_upper = tl.load(
        inp + offsets_N[:, None] * M + q_upper[None, :], mask_N[:, None], 0.0
    )

    if interpolation == "linear" or interpolation == "midpoint":
        result = _quantile_interpolate(
            inp_lower,
            inp_upper,
            q_block[None, :],
            q_lower[None, :],
            interpolation,
        )
    elif interpolation == "lower":
        result = inp_lower
    elif interpolation == "higher":
        result = inp_upper
    else:  # nearest
        q_round = tl.extra.xpu.libdevice.rint(q_block)
        result = tl.where(q_round == q_upper, inp_upper, inp_lower)

    # The row is already sorted. NaNs at either edge propagate for every q.
    row_ptrs = inp + offsets_N.to(tl.int64) * M
    first = tl.load(row_ptrs, mask_N, 0.0)
    last = tl.load(row_ptrs + (M - 1), mask_N, 0.0)
    has_nan = (first != first) | (last != last)
    tl.store(out_ptrs, tl.where(has_nan[:, None], float("nan"), result), mask_out)


def _quantile_result(output, out):
    if out is None:
        return output
    if out.shape != output.shape:
        out.resize_(output.shape)
    if output.numel():
        from .copy import copy_

        copy_(out, output)
    return out


def quantile(
    inp, q, dim=None, keepdim=False, interpolation="linear", out=None
) -> Tensor:
    logger.debug("GEMS_KUNLUNXIN QUANTILE")
    if inp.dtype not in (torch.float32, torch.float64):
        raise RuntimeError(
            "quantile() input tensor must be either float or double dtype"
        )
    if inp.numel() == 0:
        raise RuntimeError("quantile() input tensor must be non-empty")
    if interpolation not in INTERPOLATION_METHOD:
        raise RuntimeError(
            f"quantile() interpolation must be one of {INTERPOLATION_METHOD}"
        )
    if dim is not None:
        if not isinstance(dim, int):
            raise TypeError("quantile() dim must be an integer")
        rank = max(inp.ndim, 1)
        if dim < -rank or dim >= rank:
            raise IndexError("Dimension out of range")
    if out is not None:
        if out.dtype != inp.dtype:
            raise RuntimeError("quantile() out tensor must be same dtype as input")
        if out.device != inp.device:
            raise RuntimeError("quantile() out tensor must be on the input device")

    if isinstance(q, numbers.Real):
        if not 0.0 <= q <= 1.0:
            raise RuntimeError("quantile() q values must be in the range [0, 1]")
        q = torch.tensor(float(q), dtype=inp.dtype, device=inp.device)
    elif not isinstance(q, torch.Tensor):
        raise TypeError("quantile() q must be a scalar or tensor")
    if q.ndim > 1:
        raise RuntimeError("quantile() q must be a scalar or 1D tensor")
    if q.dtype != inp.dtype or q.device != inp.device:
        raise RuntimeError("quantile() q must have the same dtype and device as input")
    scalar_q = q.ndim == 0
    Q = 1 if q.numel() == 1 else len(q)

    shape = tuple(inp.shape)
    if dim is None or not shape:
        axis = 0
        reduced_shape = (1,) * len(shape) if keepdim else ()
    else:
        axis = dim % len(shape)
        reduced_shape = shape[:axis] + ((1,) if keepdim else ()) + shape[axis + 1 :]
    output_shape = reduced_shape if scalar_q else (Q,) + reduced_shape
    if Q == 0:
        return _quantile_result(
            torch.empty(output_shape, dtype=inp.dtype, device=inp.device), out
        )

    assert torch.all(q >= 0.0) and torch.all(q <= 1.0)
    if dim is None or not shape:
        inp = inp.ravel()
    inp = dim_compress(inp, axis)
    M = inp.shape[-1]
    N = inp.numel() // M

    inp, _ = inp.sort()  # Sort the input with torch.sort()
    output = torch.empty(inp.shape[:-1] + (Q,), dtype=inp.dtype, device=inp.device)

    BLOCK_Q, BLOCK_N = _block_qn(Q, N)
    grid = (triton.cdiv(Q, BLOCK_Q), triton.cdiv(N, BLOCK_N))

    with torch_device_fn.device(inp.device):
        quantile_kernel[grid](
            inp,
            q,
            output,
            N,
            M,
            Q,
            Q_STRIDE=q.stride(0) if q.ndim else 1,
            BLOCK_Q=BLOCK_Q,
            BLOCK_N=BLOCK_N,
            interpolation=interpolation,
        )

    output = output.movedim(-1, 0)
    if keepdim and shape:
        if dim is None:
            output = output.reshape((Q,) + reduced_shape)
        else:
            output = output.unsqueeze(axis + 1)
    if scalar_q:
        output = output.squeeze(0)
    return _quantile_result(output, out)
