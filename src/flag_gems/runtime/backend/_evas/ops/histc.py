"""EVAS histogram with disjoint output-bin owners and no atomic operations."""

import logging
import math
import operator

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _histc_extrema_kernel(inp, minimum, maximum, invalid, size, BLOCK: tl.constexpr):
    block = tl.program_id(0)
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    values = tl.load(inp + offsets, valid, other=0).to(tl.float32)
    bits = values.to(tl.uint32, bitcast=True)
    finite = (bits & 0x7F800000) != 0x7F800000
    tl.store(invalid + block, tl.sum((valid & ~finite).to(tl.int32), 0))
    tl.store(minimum + block, tl.min(tl.where(valid & finite, values, float("inf")), 0))
    tl.store(
        maximum + block, tl.max(tl.where(valid & finite, values, float("-inf")), 0)
    )


def _histc_extrema(inp):
    blocks = triton.cdiv(inp.numel(), 1024)
    minimum = torch.empty((blocks,), dtype=torch.float32, device=inp.device)
    maximum = torch.empty_like(minimum)
    invalid = torch.empty((blocks,), dtype=torch.int32, device=inp.device)
    _histc_extrema_kernel[(blocks,)](
        inp, minimum, maximum, invalid, inp.numel(), BLOCK=1024, num_warps=1
    )
    if invalid.any().item():
        raise RuntimeError("torch.histc: input range is not finite")
    return float(minimum.min().item()), float(maximum.max().item())


def _histc_bounds(inp, minimum, maximum):
    left, right = float(minimum), float(maximum)
    if left == right and inp.numel():
        left, right = _histc_extrema(inp)
    if left == right:
        if inp.dtype == torch.float32:
            # Match this Torch version's correction to adjacent FP32 values.
            # CPU tensors here contain only the two scalar range endpoints.
            value = torch.tensor(left, dtype=torch.float32, device="cpu")
            limits = torch.finfo(torch.float32)
            previous = torch.nextafter(  # allow-torch-compute: CPU scalar metadata
                value, torch.tensor(limits.min, dtype=torch.float32, device="cpu")
            ).item()
            following = torch.nextafter(  # allow-torch-compute: CPU scalar metadata
                value, torch.tensor(limits.max, dtype=torch.float32, device="cpu")
            ).item()
            left = min(float(previous), left - 1.0)
            right = max(float(following), right + 1.0)
        else:
            left, right = left - 1.0, right + 1.0
    if not math.isfinite(left) or not math.isfinite(right):
        raise RuntimeError("torch.histc: range is not finite")
    if left >= right:
        raise RuntimeError("torch.histc: max must be larger than min")
    # Histc's CPU bin-edge tensor has the input dtype. Preserve its endpoint
    # rounding and scalar-overflow checks without copying any input to CPU.
    edges = torch.linspace(  # allow-torch-compute: CPU scalar metadata
        left, right, 2, dtype=inp.dtype, device="cpu"
    )
    return float(edges[0].item()), float(edges[1].item())


@libentry()
@triton.jit
def _histc_kernel(
    inp,
    out,
    size,
    minimum,
    maximum,
    BINS: tl.constexpr,
    SAME_EDGES: tl.constexpr,
    BLOCK: tl.constexpr,
    BLOCK_BINS: tl.constexpr,
):
    bins = tl.program_id(0) * BLOCK_BINS + tl.arange(0, BLOCK_BINS)
    bin_valid = bins < BINS
    counts = tl.zeros((BLOCK_BINS,), tl.float32)
    for start in range(0, size, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        valid = offsets < size
        values = tl.load(inp + offsets, valid, other=0).to(tl.float32)
        bits = values.to(tl.uint32, bitcast=True)
        finite = (bits & 0x7F800000) != 0x7F800000
        in_range = valid & finite & (values >= minimum) & (values <= maximum)
        if SAME_EDGES:
            selected = tl.zeros((BLOCK,), tl.int32)
        else:
            safe_values = tl.where(in_range, values, minimum)
            numerator = (safe_values - minimum) * BINS
            selected = tl.div_rn(numerator, maximum - minimum).to(tl.int32)
            selected = tl.where(values == maximum, BINS - 1, selected)
            selected = tl.maximum(0, tl.minimum(selected, BINS - 1))
        matches = (
            bin_valid[:, None]
            & in_range[None, :]
            & (bins[:, None] == selected[None, :])
        )
        counts += tl.sum(matches.to(tl.int32), axis=1).to(tl.float32)
    tl.store(out + bins, counts, bin_valid)


def histc(inp, bins=100, min=0, max=0):
    logger.debug("GEMS_EVAS HISTC")
    bins = operator.index(bins)
    if bins <= 0:
        raise RuntimeError("torch.histc: bins must be greater than zero")
    if inp.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise NotImplementedError("EVAS histc supports float16, bfloat16 and float32")
    inp = inp.contiguous()
    with torch_device_fn.device(inp.device):
        left, right = _histc_bounds(inp, min, max)
        output = torch.empty((bins,), dtype=inp.dtype, device=inp.device)
        if not inp.numel():
            return output.zero_()
        _histc_kernel[(triton.cdiv(bins, 16),)](
            inp,
            output,
            inp.numel(),
            left,
            right,
            BINS=bins,
            SAME_EDGES=left == right,
            BLOCK=64,
            BLOCK_BINS=16,
            enable_fp_fusion=False,
            num_warps=1,
        )
    return output
