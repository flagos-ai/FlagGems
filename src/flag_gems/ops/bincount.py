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
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def bincount_kernel(
    inp_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Kernel for bincount without weights."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load input values (indices)
    indices = tl.load(inp_ptr + offsets, mask=mask, other=0)

    # Atomic add 1 to the output at each index
    # Use int64 for the atomic add
    ones = tl.full((BLOCK_SIZE,), 1, dtype=tl.int64)
    tl.atomic_add(out_ptr + indices, ones, mask=mask, sem="relaxed")


@libentry()
@triton.jit
def bincount_weights_kernel(
    inp_ptr,
    weights_ptr,
    out_ptr,
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Kernel for bincount with weights."""
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    # Load input values (indices) and weights
    indices = tl.load(inp_ptr + offsets, mask=mask, other=0)
    weights = tl.load(weights_ptr + offsets, mask=mask, other=0.0)

    # Atomic add weights to the output at each index
    tl.atomic_add(
        out_ptr + indices,
        weights.to(out_ptr.dtype.element_ty),
        mask=mask,
        sem="relaxed",
    )


@triton.jit
def _bincount_limits(
    X, Result, N, STRIDE: tl.constexpr, DIRECT: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + pos * STRIDE, pos < N, 0)
    largest = tl.max(value, 0)
    lowest = tl.min(value, 0)
    if DIRECT:
        tl.store(Result, tl.where(lowest < 0, -1, largest))
    else:
        tl.store(Result + pid, largest)
        tl.store(Result + tl.num_programs(0) + pid, lowest)


@triton.jit
def _bincount_size(Limits, Size, K, BLOCK: tl.constexpr):
    pos = tl.arange(0, BLOCK)
    largest = tl.max(tl.load(Limits + pos, pos < K, 0), 0)
    lowest = tl.min(tl.load(Limits + K + pos, pos < K, 0), 0)
    tl.store(Size, tl.where(lowest < 0, -1, largest))


@triton.jit
def _bincount_histogram(
    X, Out, N, BINS: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(X + pos * STRIDE, pos < N, 0).to(tl.int32)
    counts = tl.histogram(index, BINS, mask=pos < N)
    tl.atomic_add(
        Out + tl.arange(0, BINS), counts.to(tl.int64), counts != 0, sem="relaxed"
    )


@triton.jit
def _bincount_single(
    X,
    W,
    Out,
    N: tl.constexpr,
    BINS,
    SX: tl.constexpr,
    SW: tl.constexpr,
    WEIGHTED: tl.constexpr,
    BLOCK: tl.constexpr,
    BUCKETS: tl.constexpr,
):
    pos = tl.arange(0, BLOCK)
    index = tl.load(X + pos * SX, pos < N, 0)
    bucket = tl.program_id(0) * BUCKETS + tl.arange(0, BUCKETS)
    match = (pos[:, None] < N) & (index[:, None] == bucket[None, :])
    if WEIGHTED:
        weights = tl.load(W + pos * SW, pos < N, 0)
        # Match the FP32 accumulation of the general half-precision path.
        if weights.dtype == tl.float16 or weights.dtype == tl.bfloat16:
            weights = weights.to(tl.float32)
        counts = tl.sum(tl.where(match, weights[:, None], 0), 0)
    else:
        counts = tl.sum(match.to(tl.int32), 0)
    tl.store(Out + bucket, counts, bucket < BINS)


def bincount(inp, weights=None, minlength=0):
    """
    Count the frequency of each value in an array of non-negative ints.

    Args:
        inp: 1-d int tensor of non-negative integers
        weights: optional weights tensor of same size as inp
        minlength: optional minimum number of bins

    Returns:
        Tensor of shape (max(inp) + 1,) or (minlength,) if minlength is larger
    """
    logger.debug("GEMS BINCOUNT")

    # Input validation
    assert inp.ndim == 1, "bincount only supports 1-d tensors"
    assert inp.dtype in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ), "bincount only supports integer tensors"

    N = inp.numel()
    if minlength < 0:
        raise RuntimeError("minlength must be non-negative")

    # Handle empty input
    if N == 0:
        if weights is not None:
            return torch.zeros(minlength, dtype=weights.dtype, device=inp.device)
        return torch.zeros(minlength, dtype=torch.int64, device=inp.device)

    if runtime.device.vendor_name == "nvidia" and N <= 2**26:
        with torch_device_fn.device(inp.device):
            block = min(2048, triton.next_power_of_2(N))
            tiles = triton.cdiv(N, block)
            size = torch.empty((), dtype=torch.int64, device=inp.device)
            if tiles == 1:
                _bincount_limits[(1,)](inp, size, N, inp.stride(0), True, block)
            else:
                limits = torch.empty(2 * tiles, dtype=inp.dtype, device=inp.device)
                _bincount_limits[(tiles,)](inp, limits, N, inp.stride(0), False, block)
                _bincount_size[(1,)](limits, size, tiles, triton.next_power_of_2(tiles))
            max_val = size.item()
            if max_val < 0:
                raise RuntimeError("bincount only supports non-negative inputs")
            output_size = max(max_val + 1, minlength)
            if weights is not None:
                assert (
                    weights.shape == inp.shape
                ), "weights must have same shape as input"
            if (
                N <= 256
                and output_size <= 8192
                and (weights is None or weights.is_floating_point())
            ):
                dtype = torch.int64 if weights is None else weights.dtype
                out = torch.empty(output_size, dtype=dtype, device=inp.device)
                _bincount_single[(triton.cdiv(output_size, 16),)](
                    inp,
                    inp if weights is None else weights,
                    out,
                    N,
                    output_size,
                    inp.stride(0),
                    0 if weights is None else weights.stride(0),
                    weights is not None,
                    triton.next_power_of_2(N),
                    16,
                )
                return out
            if weights is None and max_val < 256:
                out = torch.zeros(output_size, dtype=torch.int64, device=inp.device)
                bins = triton.next_power_of_2(max_val + 1)
                _bincount_histogram[(triton.cdiv(N, 1024),)](
                    inp,
                    out,
                    N,
                    bins,
                    inp.stride(0),
                    1024,
                    num_warps=4,
                )
                return out
    else:
        max_val = int(inp.max().item())
    output_size = max(max_val + 1, minlength)

    # Ensure input is contiguous
    inp = inp.contiguous()

    if weights is not None:
        assert weights.shape == inp.shape, "weights must have same shape as input"
        weights = weights.contiguous()

        # Output dtype matches weights dtype
        # For atomic_add compatibility, convert to float32 if float16/bfloat16
        weights_dtype = weights.dtype
        if weights_dtype in (torch.float16, torch.bfloat16):
            if runtime.device.vendor_name != "nvidia":
                weights = weights.to(torch.float32)
            out = torch.zeros(output_size, dtype=torch.float32, device=inp.device)
        else:
            out = torch.zeros(output_size, dtype=weights.dtype, device=inp.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        bincount_weights_kernel[grid](
            inp,
            weights,
            out,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        # Convert back if needed
        if weights_dtype in (torch.float16, torch.bfloat16):
            out = out.to(weights_dtype)

        return out
    else:
        # No weights: count occurrences
        out = torch.zeros(output_size, dtype=torch.int64, device=inp.device)

        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N, BLOCK_SIZE),)

        bincount_kernel[grid](
            inp,
            out,
            N,
            BLOCK_SIZE=BLOCK_SIZE,
        )

        return out
