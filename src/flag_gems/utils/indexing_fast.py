"""Layout-based indexing kernels; all dimensions and strides remain general."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.libentry import libentry, libtuner


@libentry()
@triton.jit
def copy_dense_kernel(inp, out, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(inp + offsets, offsets < N)
    tl.store(out + offsets, values, offsets < N)


def copy_dense(inp):
    out = torch.empty_like(inp, memory_format=torch.contiguous_format)
    if inp.numel():
        with torch_device_fn.device(inp.device):
            copy_dense_kernel[(triton.cdiv(inp.numel(), 1024),)](
                inp, out, inp.numel(), 1024, num_warps=4
            )
    return out


@libentry()
@triton.jit
def bounds_kernel(
    index,
    flag,
    N: tl.constexpr,
    STRIDE: tl.constexpr,
    BOUND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    valid = tl.full((BLOCK,), True, tl.int1)
    for block in range(tl.cdiv(N, BLOCK)):
        positions = block * BLOCK + offsets
        values = tl.load(index + positions * STRIDE, positions < N, other=0).to(
            tl.int64
        )
        valid &= (positions >= N) | ((values >= 0) & (values < BOUND))
    tl.store(flag, tl.min(valid.to(tl.int32), axis=0) != 0)


def assert_index_in_bounds(index, upper_bound):
    flag = torch.empty((), dtype=torch.bool, device=index.device)
    stride = index.stride(0) if index.ndim else 0
    with torch_device_fn.device(index.device):
        bounds_kernel[(1,)](
            index, flag, index.numel(), stride, upper_bound, 1024, num_warps=4
        )
    if not flag.item():
        raise AssertionError("0 <= index < self.size(dim)")


@libentry()
@triton.jit
def index_add_dense_kernel(
    src,
    index,
    out,
    N: tl.constexpr,
    LENGTH: tl.constexpr,
    WIDTH: tl.constexpr,
    INNER: tl.constexpr,
    INDEX_STRIDE: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    outer = offsets // (LENGTH * INNER)
    columns = (offsets // INNER) % LENGTH
    suffix = offsets % INNER
    dest = tl.load(index + columns * INDEX_STRIDE, mask, other=0)
    values = tl.load(src + offsets, mask, other=0).to(tl.float32) * ALPHA
    target = (outer * WIDTH + dest) * INNER + suffix
    tl.atomic_add(out + target, values, mask, sem="relaxed")


@libentry()
@triton.jit
def scatter_dense_kernel(
    src,
    index,
    out,
    TOTAL: tl.constexpr,
    INDEX_WIDTH: tl.constexpr,
    OUTPUT_WIDTH: tl.constexpr,
    SRC_STRIDE_0: tl.constexpr,
    SRC_STRIDE_1: tl.constexpr,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < TOTAL
    rows = offsets // INDEX_WIDTH
    columns = offsets % INDEX_WIDTH
    indices = tl.load(index + offsets, mask, other=0)
    values = tl.load(src + rows * SRC_STRIDE_0 + columns * SRC_STRIDE_1, mask, other=0)
    target = rows * OUTPUT_WIDTH + indices
    if ADD:
        tl.atomic_add(out + target, values, mask, sem="relaxed")
    else:
        tl.store(out + target, values, mask)


@libentry()
@triton.jit
def initialize_heads(heads, flag, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(heads + offsets, -1, offsets < N)
    if tl.program_id(0) == 0:
        tl.store(flag, 1)


@libentry()
@triton.jit
def build_index_links(
    index,
    heads,
    links,
    flag,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = positions < N
    columns = tl.load(index + positions * STRIDE, mask, other=0)
    valid = mask & (columns >= 0) & (columns < WIDTH)
    if tl.sum((mask & ~valid).to(tl.int32), axis=0) > 0:
        tl.atomic_min(flag, 0, sem="relaxed")
    previous = tl.atomic_xchg(heads + columns, positions, valid, sem="relaxed")
    tl.store(links + positions, tl.where(valid, previous, -1), mask)


@libentry()
@triton.jit
def index_add_gather_kernel(
    inp,
    src,
    heads,
    links,
    out,
    TOTAL: tl.constexpr,
    WIDTH: tl.constexpr,
    LENGTH: tl.constexpr,
    INNER: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < TOTAL
    outer = offsets // (WIDTH * INNER)
    columns = offsets // INNER % WIDTH
    suffix = offsets % INNER
    positions = tl.load(heads + columns, mask, other=-1)
    result = tl.load(inp + offsets, mask, other=0).to(tl.float32)
    while tl.sum((positions >= 0).to(tl.int32), axis=0) > 0:
        active = mask & (positions >= 0)
        values = tl.load(
            src + (outer * LENGTH + positions) * INNER + suffix, active, other=0
        ).to(tl.float32)
        result += values * ALPHA
        positions = tl.load(links + positions, active, other=-1)
    tl.store(out + offsets, result, mask)


def index_add_gather(inp, index, src, dim, alpha):
    """Invert the index once, then fuse the input copy with each row's sum."""
    if not src.numel():
        return copy_dense(inp)
    import math

    width = inp.size(dim)
    length = src.size(dim)
    inner = math.prod(inp.shape[dim + 1 :])
    heads = torch.empty((width,), dtype=torch.int32, device=inp.device)
    links = torch.empty((length,), dtype=torch.int32, device=inp.device)
    flag = torch.empty((), dtype=torch.int32, device=inp.device)
    out = torch.empty_like(inp, memory_format=torch.contiguous_format)
    with torch_device_fn.device(inp.device):
        initialize_heads[(triton.cdiv(width, 1024),)](
            heads, flag, width, 1024, num_warps=4
        )
        build_index_links[(triton.cdiv(length, 512),)](
            index, heads, links, flag, length, width, index.stride(0), 512, num_warps=4
        )
        index_add_gather_kernel[(triton.cdiv(inp.numel(), 1024),)](
            inp,
            src,
            heads,
            links,
            out,
            inp.numel(),
            width,
            length,
            inner,
            alpha,
            1024,
            num_warps=4,
        )
    if not flag.item():
        raise AssertionError("0 <= index < self.size(dim)")
    return out


@libentry()
@libtuner(
    configs=[
        triton.Config({"BLOCK": block}, num_warps=warps)
        for block, warps in [
            (256, 4),
            (512, 4),
            (1024, 4),
            (2048, 4),
            (4096, 4),
            (1024, 8),
        ]
    ],
    key=["N"],
)
@triton.jit
def masked_fill_inplace_dense(inp, mask, value, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    selected = tl.load(mask + offsets, offsets < N, other=0) == 1
    tl.store(inp + offsets, value, (offsets < N) & selected)
