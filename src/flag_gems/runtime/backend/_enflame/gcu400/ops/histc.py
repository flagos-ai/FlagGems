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

import builtins
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
NUM_SIPS = 24


@triton.jit
def _histc_range(min_ptr, max_ptr, min_val, max_val, DEVICE_BOUNDS: tl.constexpr):
    # Range and bin width live on the device when the caller left min/max at the
    # (0, 0) sentinel, so the host never has to materialize the extremes with a
    # .item() sync; explicit bounds stay scalar kernel arguments. Both arms then
    # collapse min == max in _histc_bin instead of branching on the host, since
    # the defaulted range is only known after the reduction.
    if DEVICE_BOUNDS:
        mn = tl.load(min_ptr).to(tl.float32)
        mx = tl.load(max_ptr).to(tl.float32)
    else:
        mn = min_val
        mx = max_val
    return mn, mx


@triton.jit
def _histc_bin(x, mn, mx, inv, bins):
    # Bin index and in-range predicate. A degenerate range (mn == mx, i.e. every
    # defaulted-range input is the same value) is encoded by inv == 0; aten maps
    # that single value to the middle bin (bins // 2), so pin the index there
    # instead of dividing by zero.
    same = mx == mn
    bin_idx = ((x - mn) * inv).to(tl.int32)
    in_range = (x >= mn) & (x <= mx)
    in_range = tl.where(same, x == mn, in_range)
    bin_idx = tl.where(same, bins // 2, bin_idx)
    return bin_idx, in_range


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def histc_kernel_simple(
    inp_ptr,
    out_ptr,
    min_ptr,
    max_ptr,
    N_total,
    bins,
    min_val,
    max_val,
    BLOCK: tl.constexpr,
    DEVICE_BOUNDS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    mn, mx = _histc_range(min_ptr, max_ptr, min_val, max_val, DEVICE_BOUNDS)
    same = mx == mn
    inv = tl.where(same, 0.0, bins / (mx - mn))
    for block_id in tl.range(pid, (N_total + BLOCK - 1) // BLOCK, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        inp_val = tl.load(inp_ptr + off, mask=mask, other=float("nan")).to(tl.float32)
        bin_idx, in_range = _histc_bin(inp_val, mn, mx, inv, bins)
        bin_idx = tl.where(inp_val == mx, bins - 1, bin_idx)
        bin_idx = tl.where(bin_idx < 0, 0, bin_idx)
        bin_idx = tl.where(bin_idx >= bins, bins - 1, bin_idx)
        valid_mask = mask & in_range
        tl.atomic_add(out_ptr + bin_idx, 1.0, mask=valid_mask, sem="relaxed")


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def histc_kernel_local(
    inp_ptr,
    out_ptr,
    min_ptr,
    max_ptr,
    N_total,
    bins,
    min_val,
    max_val,
    BLOCK: tl.constexpr,
    NBINS: tl.constexpr,
    DEVICE_BOUNDS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    bin_range = tl.arange(0, NBINS)
    hist = tl.zeros((NBINS,), dtype=tl.int32)
    mn, mx = _histc_range(min_ptr, max_ptr, min_val, max_val, DEVICE_BOUNDS)
    same = mx == mn
    inv = tl.where(same, 0.0, bins / (mx - mn))
    for block_id in tl.range(pid, (N_total + BLOCK - 1) // BLOCK, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        inp_val = tl.load(inp_ptr + off, mask=mask, other=float("nan")).to(tl.float32)
        bin_idx, in_range = _histc_bin(inp_val, mn, mx, inv, bins)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        valid = mask & in_range
        key = tl.where(valid, bin_idx, NBINS - 1)
        hist += tl.histogram(key, NBINS)
    tl.atomic_add(
        out_ptr + bin_range,
        hist.to(out_ptr.dtype.element_ty),
        mask=bin_range < bins,
        sem="relaxed",
    )


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def histc_kernel_dot(
    inp_ptr,
    out_ptr,
    min_ptr,
    max_ptr,
    N_total,
    bins,
    min_val,
    max_val,
    BLOCK: tl.constexpr,
    NBINS: tl.constexpr,
    DEVICE_BOUNDS: tl.constexpr,
):
    # GCU400: tl.histogram lowers to a ~30ns/element serialized update, which
    # dominates large inputs. Counting via a one-hot compare reduced with
    # tl.dot runs the reduction on the MMA path instead:
    #   count[b] = sum_e (key_e == b)  ->  ones[16, BLOCK] @ onehot[BLOCK, NBINS]
    # int8 operands halve the one-hot materialization/staging bytes vs fp16
    # (measured 12-14% faster; the int32 accumulator is exact for any count).
    # All 16 accumulator rows are identical (ones is constant); tl.max extracts
    # one row without a 2D tl.sum reduction, which is pathologically slow on
    # this backend. Keys outside [0, bins) and NaN/out-of-range loads are
    # mapped to NBINS - 1, which the final bin_range < bins mask discards.
    # num_warps=1 is required for the dot path (measured 1.7x faster than
    # num_warps=2 at N >= 16M); tl.sum-based one-hot variants regress 2-5x.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    bin_range = tl.arange(0, NBINS)
    ones = tl.full((16, BLOCK), 1, dtype=tl.int8)
    acc = tl.zeros((16, NBINS), dtype=tl.int32)
    mn, mx = _histc_range(min_ptr, max_ptr, min_val, max_val, DEVICE_BOUNDS)
    same = mx == mn
    inv = tl.where(same, 0.0, bins / (mx - mn))
    for block_id in tl.range(pid, (N_total + BLOCK - 1) // BLOCK, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        inp_val = tl.load(inp_ptr + off, mask=mask, other=float("nan")).to(tl.float32)
        bin_idx, in_range = _histc_bin(inp_val, mn, mx, inv, bins)
        bin_idx = tl.minimum(bin_idx, bins - 1)
        key = tl.where(mask & in_range, bin_idx, NBINS - 1)
        onehot = (key[:, None] == bin_range[None, :]).to(tl.int8)
        acc = tl.dot(ones, onehot, acc, out_dtype=tl.int32)
    hist = tl.max(acc, axis=0)
    tl.atomic_add(
        out_ptr + bin_range,
        hist.to(out_ptr.dtype.element_ty),
        mask=bin_range < bins,
        sem="relaxed",
    )


def _next_pow2(x):
    n = 1
    while n < x:
        n *= 2
    return n


# Above this element count the tl.dot one-hot kernel beats tl.histogram
# (measured on GCU400/Libra: crossover lies between 65K and 1M elements;
# 1M 434us vs 719us, 16M 2.58ms vs 9.84ms, 64M 9.42ms vs 39.1ms).
_DOT_MIN_N = 262144
_DOT_BLOCK = 512


def histc(inp, bins=100, min=0, max=0):
    logger.debug("GEMS_ENFLAME_GCU400 HISTC")
    inp = inp.contiguous()

    N = inp.numel()
    out = torch.zeros(bins, dtype=torch.float32, device=inp.device)
    if N == 0:
        return out.to(inp.dtype)

    # The (0, 0) sentinel means "take the range from the data". Leave that
    # reduction on the device: the Triton aminmax writes two scalars that the
    # histogram kernels read themselves, so the host never syncs on the
    # extremes and never runs a torch reduction here (Host Function Isolation).
    # Explicit bounds are already host scalars and stay kernel arguments, which
    # keeps the common benchmark shapes traffic-free; min == max is handled
    # inside the kernels for both cases.
    device_bounds = min == 0 and max == 0
    if device_bounds:
        from .aminmax import aminmax as _aminmax

        min_dev, max_dev = _aminmax(inp)
        min_val = max_val = 0.0
    else:
        min_dev = max_dev = inp
        min_val = float(min)
        max_val = float(max)

    NBINS = _next_pow2(bins + 1)
    if 16 <= NBINS <= 128 and N > _DOT_MIN_N:
        grid = builtins.min((N + _DOT_BLOCK - 1) // _DOT_BLOCK, NUM_SIPS * 2)
        with torch_device_fn.device(inp.device):
            histc_kernel_dot[(grid,)](
                inp,
                out,
                min_dev,
                max_dev,
                N,
                bins,
                min_val,
                max_val,
                BLOCK=_DOT_BLOCK,
                NBINS=NBINS,
                DEVICE_BOUNDS=device_bounds,
                num_warps=1,
            )
    elif NBINS <= 2048:
        if N <= 8192:
            BLOCK = 1024
        elif N <= 98304:
            BLOCK = 2048
        else:
            BLOCK = 4096
        grid = builtins.min((N + BLOCK - 1) // BLOCK, NUM_SIPS * 2)
        with torch_device_fn.device(inp.device):
            histc_kernel_local[(grid,)](
                inp,
                out,
                min_dev,
                max_dev,
                N,
                bins,
                min_val,
                max_val,
                BLOCK=BLOCK,
                NBINS=NBINS,
                DEVICE_BOUNDS=device_bounds,
                num_warps=4,
            )
    else:
        BLOCK = 64
        grid = builtins.min((N + BLOCK - 1) // BLOCK, NUM_SIPS * 2)
        with torch_device_fn.device(inp.device):
            histc_kernel_simple[(grid,)](
                inp,
                out,
                min_dev,
                max_dev,
                N,
                bins,
                min_val,
                max_val,
                BLOCK=BLOCK,
                DEVICE_BOUNDS=device_bounds,
                num_warps=4,
            )
    return out.to(inp.dtype)
