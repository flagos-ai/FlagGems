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
from packaging.version import parse as parse_version
from torch import Tensor

from flag_gems.ops.topk import argsort
from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)
INTERPOLATION_METHOD = ("linear", "lower", "higher", "nearest", "midpoint")
# The in-register bitonic sort produces incorrect finite values on 910B3.
# A single element needs no sort; larger Ascend rows use sort_stable below.
MAX_BITONIC_M = 1 if runtime_device.vendor_name == "ascend" else 1024
MAX_REDUCTION_SIZE = 1 << 24
_DOUBLE_RANKS = parse_version(torch.__version__) >= parse_version("2.14")


@triton.jit
def _quantile_interpolate(lower, upper, rank, lower_rank, interpolation: tl.constexpr):
    if interpolation == "lower":
        result = lower
    elif interpolation == "higher":
        result = upper
    elif interpolation == "nearest":
        fraction = rank - lower_rank
        round_up = (fraction > 0.5) | ((fraction == 0.5) & ((lower_rank & 1) != 0))
        result = tl.where(round_up, upper, lower)
    else:
        # Match ATen's numerically stable lerp (including selected infinities).
        # Midpoint always uses weight 0.5, also at an integral rank.
        weight = (
            0.5 if interpolation == "midpoint" else (rank - lower_rank).to(lower.dtype)
        )
        difference = upper - lower
        result = tl.where(
            weight < 0.5,
            lower + weight * difference,
            upper - difference * (1.0 - weight),
        )
    return result


@triton.jit
def _quantile_rank(q_value, width, in_range, WIDE: tl.constexpr):
    q_value = tl.where(in_range, q_value, 0.0)
    if WIDE:
        q_value = q_value.to(tl.float64)
    return q_value * (width - 1)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["N", "M", "Q", "Q_STRIDE"])
def quantile_kernel(
    inp,
    q,
    out,
    N,
    M,
    Q,
    Q_STRIDE,
    WIDE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_N: tl.constexpr,
    interpolation: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    q_tiles = tl.cdiv(Q, BLOCK_Q)
    q_offsets = (pid % q_tiles) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    row = (pid // q_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_q = q_offsets < Q
    q_value = tl.load(q + q_offsets * Q_STRIDE, valid_q, other=0.0)
    in_range = (q_value >= 0.0) & (q_value <= 1.0)
    tl.device_assert((~valid_q) | in_range, "quantile() q values must be in [0, 1]")
    # Invalid device q must never become an unchecked gather address. Like
    # ATen, the accelerator path does not synchronize q back to the host.
    ranks = _quantile_rank(q_value, M, in_range, WIDE)
    lower_rank = tl.floor(ranks).to(tl.int64)
    upper_rank = tl.ceil(ranks).to(tl.int64)
    valid = (row[:, None] < N) & valid_q[None, :] & in_range[None, :]
    base = row[:, None] * M
    lower = tl.load(inp + base + lower_rank[None, :], valid, other=float("nan"))
    upper = tl.load(inp + base + upper_rank[None, :], valid, other=float("nan"))
    first = tl.load(inp + row * M, row < N, other=0.0)
    last = tl.load(inp + row * M + M - 1, row < N, other=0.0)
    result = _quantile_interpolate(
        lower, upper, ranks[None, :], lower_rank[None, :], interpolation
    )
    result = tl.where(
        ((first != first) | (last != last))[:, None], float("nan"), result
    )
    tl.store(
        out + row[:, None] * Q + q_offsets[None, :],
        result,
        (row[:, None] < N) & valid_q[None, :],
    )


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["M", "Q", "Q_STRIDE"])
def quantile_bitonic_kernel(
    inp,
    q,
    out,
    M,
    Q,
    Q_STRIDE,
    WIDE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    interpolation: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK_M)
    values = tl.load(inp + row * M + lane, lane < M, other=float("inf"))
    is_nan = values != values
    sorted_values, _ = argsort(tl.where(is_nan, float("inf"), values), lane, 0, False)
    has_nan = tl.sum(is_nan.to(tl.int32), 0) > 0
    q_offsets = tl.arange(0, BLOCK_Q).to(tl.int64)
    valid_q = q_offsets < Q
    q_value = tl.load(q + q_offsets * Q_STRIDE, valid_q, other=0.0)
    in_range = (q_value >= 0.0) & (q_value <= 1.0)
    tl.device_assert((~valid_q) | in_range, "quantile() q values must be in [0, 1]")
    ranks = _quantile_rank(q_value, M, in_range, WIDE)
    lower_rank = tl.floor(ranks).to(tl.int32)
    upper_rank = tl.ceil(ranks).to(tl.int32)
    # A register gather does not multiply unselected infinities/NaNs by zero.
    # Some Triton backends (e.g. MetaX) fail to compile tl.gather when the
    # source tensor spans fewer than 128 elements (the lowering emits a warp
    # shuffle the backend cannot map), so fall back to a masked select-sum
    # there. tl.where never multiplies, so unselected +inf/NaN lanes stay
    # inert and the selected value (even inf) is preserved exactly.
    src_small: tl.constexpr = BLOCK_M < 128
    if src_small:
        lower = tl.sum(
            tl.where(lane[None, :] == lower_rank[:, None], sorted_values[None, :], 0.0),
            1,
        )
        upper = tl.sum(
            tl.where(lane[None, :] == upper_rank[:, None], sorted_values[None, :], 0.0),
            1,
        )
    else:
        lower = tl.gather(sorted_values, lower_rank, axis=0)
        upper = tl.gather(sorted_values, upper_rank, axis=0)
    result = _quantile_interpolate(lower, upper, ranks, lower_rank, interpolation)
    result = tl.where(has_nan | ~in_range, float("nan"), result)
    tl.store(out + row * Q + q_offsets, result, valid_q)


def quantile(
    inp, q, dim=None, keepdim=False, interpolation="linear", out=None
) -> Tensor:
    """Compute quantiles for probabilities in [0, 1].

    Python scalar probabilities are checked before launch. The generic
    accelerator forward does not read tensor q back to the host; ATen checks
    tensor q values on CPU only. Both generic kernels keep gathers bounded.
    If device assertions are disabled, the generic forward writes NaN for an
    unsupported q lane. This is a safety measure, not an out-of-domain
    result guarantee across backends or for gradients.
    """
    if (
        out is None
        and inp.device.type in ("cuda", "musa")
        and torch.compiler.is_compiling()
    ):
        from flag_gems.ops.quantile_pt2 import quantile_compiled

        return quantile_compiled(inp, q, dim, keepdim, interpolation)
    logger.debug("GEMS QUANTILE")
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
    original_shape = tuple(inp.shape)
    rank = inp.ndim
    if dim is not None:
        if not isinstance(dim, int):
            raise TypeError("quantile() dim must be an integer")
        if dim < -max(rank, 1) or dim >= max(rank, 1):
            raise IndexError("Dimension out of range")
        dim %= max(rank, 1)
    if out is not None:
        if out.dtype != inp.dtype:
            raise RuntimeError("quantile() out tensor must be same dtype as input")
        if out.device != inp.device:
            raise RuntimeError("quantile() out tensor must be on the input device")

    scalar_q = isinstance(q, numbers.Real)
    if scalar_q:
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
    q_count = q.numel()
    q_stride = q.stride(0) if q.ndim else 0

    if dim is None:
        reduced_shape = (1,) * rank if keepdim else ()
        m = inp.numel()
        rows = inp
    elif rank:
        reduced_shape = (
            tuple(
                (1 if axis == dim else size) for axis, size in enumerate(original_shape)
            )
            if keepdim
            else original_shape[:dim] + original_shape[dim + 1 :]
        )
        m = inp.shape[dim]
        rows = inp.movedim(dim, -1)
    else:
        reduced_shape = ()
        m = 1
        rows = inp
    if not _DOUBLE_RANKS and m > MAX_REDUCTION_SIZE:
        raise RuntimeError("quantile() input tensor is too large")
    output_shape = (() if scalar_q else (q_count,)) + reduced_shape
    n = inp.numel() // m
    output = torch.empty((n, q_count), dtype=inp.dtype, device=inp.device)
    if q_count:
        if not rows.is_contiguous():
            from flag_gems.ops.contiguous import contiguous

            rows = contiguous(rows)
        rows = rows.reshape(n, m)
        with torch_device_fn.device(inp.device):
            if m <= MAX_BITONIC_M and q_count <= 16:
                quantile_bitonic_kernel[(n,)](
                    rows,
                    q,
                    output,
                    m,
                    q_count,
                    q_stride,
                    WIDE=_DOUBLE_RANKS,
                    BLOCK_Q=triton.next_power_of_2(q_count),
                    BLOCK_M=triton.next_power_of_2(m),
                    interpolation=interpolation,
                    enable_fp_fusion=False,
                )
            else:
                # Sort once for many quantiles, then tile over every Q value.
                from flag_gems import sort_stable

                sorted_values, _ = sort_stable(rows, stable=True, dim=-1)
                quantile_kernel[(triton.cdiv(q_count, 16) * triton.cdiv(n, 4),)](
                    sorted_values,
                    q,
                    output,
                    n,
                    m,
                    q_count,
                    q_stride,
                    WIDE=_DOUBLE_RANKS,
                    BLOCK_Q=16,
                    BLOCK_N=4,
                    interpolation=interpolation,
                    enable_fp_fusion=False,
                )
    result = (
        output.reshape(output_shape) if scalar_q else output.t().reshape(output_shape)
    )
    if out is not None:
        if tuple(out.shape) != output_shape:
            out.resize_(output_shape)
        if q_count == 0 and runtime_device.vendor_name == "ascend":
            # The validated output already has its final shape and no values to copy.
            return out
        from flag_gems.ops.copy import copy_

        copy_(out, result)
        return out
    return result
