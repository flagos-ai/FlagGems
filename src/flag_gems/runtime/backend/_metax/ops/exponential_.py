import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)

logger = logging.getLogger(__name__)


class _ExponentialInplace(torch.autograd.Function):
    """Record the in-place RNG write; the draw is a leaf constant for autograd."""

    @staticmethod
    def forward(ctx, x, lambd, generator, write):
        ctx.mark_dirty(x)
        write(x, lambd, generator=generator)
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return torch.zeros_like(grad_output), None, None, None


def _with_exponential_autograd(write):
    """Wrap a forward-only exponential_ writer with autograd + version bumping."""

    def exponential_(x, lambd: float = 1.0, *, generator=None):
        logger.debug("GEMS_METAX EXPONENTIAL_")
        if torch.is_grad_enabled() and x.requires_grad:
            return _ExponentialInplace.apply(x, lambd, generator, write)
        write(x, lambd, generator=generator)
        torch.autograd.graph.increment_version(x)
        return x

    return exponential_


# eps for double, float, float16, bfloat16
# Precomputed constants - inlined as literals in JIT functions below
# eps = [2.220446049250313e-16, 1.1920928955078125e-07, 0.0009765625, 0.0078125]
# eps_1 = [-0.5 * x for x in eps]  => [-1.110223024625157e-16, -5.960464477539063e-08, -0.00048828125, -0.00390625]
# eps_2 = [1.0 + x for x in eps_1] => [0.9999999999999999, 0.9999999403953552, 0.99951171875, 0.99609375]
# trans_scale = 1.0 / 1.4426950408889634 = 0.6931471805599453


def heur_block(args):
    if args["N"] <= 512:
        return 256
    elif args["N"] <= 1024:
        return 512
    else:
        return 1024


def heur_num_warps(args):
    if args["N"] <= 512:
        return 4
    else:
        # MetaX max threads per block = 512 (warp_size=64, max num_warps=8)
        return 8


@triton.heuristics(
    {
        "BLOCK": heur_block,
        "num_warps": heur_num_warps,
    }
)
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def fused_exponential_kernel(
    out_ptr,
    N,
    is_double,
    lambd,
    eps,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    if is_double:
        d0 = uint_to_uniform_float(paste_u64(r0, r2))
        d1 = uint_to_uniform_float(paste_u64(r1, r3))
        y0 = transform_exponential(d0, lambd, eps)
        y1 = transform_exponential(d1, lambd, eps)
        UNROLL = 2
        start = tl.program_id(0).to(tl.uint64) * BLOCK * UNROLL
        off_0 = start + tl.arange(0, BLOCK)
        off_1 = off_0 + BLOCK
        tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
    else:
        f0 = uint_to_uniform_float(r0)
        f1 = uint_to_uniform_float(r1)
        f2 = uint_to_uniform_float(r2)
        f3 = uint_to_uniform_float(r3)
        y0 = transform_exponential(f0, lambd, eps)
        y1 = transform_exponential(f1, lambd, eps)
        y2 = transform_exponential(f2, lambd, eps)
        y3 = transform_exponential(f3, lambd, eps)
        UNROLL = 4
        start = tl.program_id(0).to(tl.uint64) * BLOCK * UNROLL
        off_0 = start + tl.arange(0, BLOCK)
        off_1 = off_0 + BLOCK
        off_2 = off_1 + BLOCK
        off_3 = off_2 + BLOCK
        tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_2, y2, mask=off_2 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_3, y3, mask=off_3 < N, eviction_policy="evict_first")


# lambda == 1
@triton.heuristics(
    {
        "BLOCK": heur_block,
        "num_warps": heur_num_warps,
    }
)
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def fused_exponential_kernel_opt(
    out_ptr,
    N,
    dtype,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 += i4
    _O = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, _O, _O)
    if dtype == 0:
        d0 = uint_to_uniform_float(paste_u64(r0, r2))
        d1 = uint_to_uniform_float(paste_u64(r1, r3))
        y0 = transform_exponential_double(d0)
        y1 = transform_exponential_double(d1)
        UNROLL = 2
        start = tl.program_id(0).to(tl.uint64) * BLOCK * UNROLL
        off_0 = start + tl.arange(0, BLOCK)
        off_1 = off_0 + BLOCK
        tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
    else:
        f0 = uint_to_uniform_float(r0)
        f1 = uint_to_uniform_float(r1)
        f2 = uint_to_uniform_float(r2)
        f3 = uint_to_uniform_float(r3)
        if dtype == 1:
            y0 = transform_exponential_float(f0)
            y1 = transform_exponential_float(f1)
            y2 = transform_exponential_float(f2)
            y3 = transform_exponential_float(f3)
        elif dtype == 2:
            y0 = transform_exponential_float16(f0)
            y1 = transform_exponential_float16(f1)
            y2 = transform_exponential_float16(f2)
            y3 = transform_exponential_float16(f3)
        else:
            y0 = transform_exponential_bfloat16(f0)
            y1 = transform_exponential_bfloat16(f1)
            y2 = transform_exponential_bfloat16(f2)
            y3 = transform_exponential_bfloat16(f3)

        UNROLL = 4
        start = tl.program_id(0).to(tl.uint64) * BLOCK * UNROLL
        off_0 = start + tl.arange(0, BLOCK)
        off_1 = off_0 + BLOCK
        off_2 = off_1 + BLOCK
        off_3 = off_2 + BLOCK
        tl.store(out_ptr + off_0, y0, mask=off_0 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_1, y1, mask=off_1 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_2, y2, mask=off_2 < N, eviction_policy="evict_first")
        tl.store(out_ptr + off_3, y3, mask=off_3 < N, eviction_policy="evict_first")


@triton.jit
def paste_u64(hi, lo):
    hi = hi.to(tl.uint64) << 32
    x = hi | lo.to(tl.uint64)
    return x


@triton.jit
def transform_exponential(u, lambd, eps):
    eps1 = -0.5 * eps
    is_min = u >= 1.0 + eps1
    log = tl.where(is_min, eps1, tl.math.log(u))
    v = -1.0 / lambd * log

    return v


@triton.jit
def transform_exponential_double(u):
    eps1 = -1.110223024625157e-16
    is_min = u >= 0.9999999999999999
    log = tl.where(is_min, eps1, tl.math.log(u))
    v = -1.0 * log

    return v


@triton.jit
def transform_exponential_float(u):
    eps1 = -5.960464477539063e-08
    is_min = u >= 0.9999999403953552
    log = tl.where(is_min, eps1, tl.math.log2(u) * 0.6931471805599453)
    v = -1.0 * log

    return v


@triton.jit
def transform_exponential_float16(u):
    eps1 = -0.00048828125
    is_min = u >= 0.99951171875
    log = tl.where(is_min, eps1, tl.math.log2(u) * 0.6931471805599453)
    v = -1.0 * log

    return v


@triton.jit
def transform_exponential_bfloat16(u):
    eps1 = -0.00390625
    is_min = u >= 0.99609375
    log = tl.where(is_min, eps1, tl.math.log2(u) * 0.6931471805599453)
    v = -1.0 * log

    return v


def exponential_(x, lambd: float = 1.0, *, generator=None):
    logger.debug("GEMS_METAX EXPONENTIAL_")
    dtype = x.dtype
    device = x.device
    inplace = x.is_contiguous()
    lst = [torch.float64, torch.float32, torch.float16, torch.bfloat16]
    assert dtype in lst
    is_double = dtype in (torch.float64,)
    UNROLL = 2 if is_double else 4
    N = x.numel()
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
    # (TODO) Using Triton autotuner makes kernel parameters opaque to the caller,
    # hence we cannot obtain the per thread offset as in Pytorch.
    # MetaX ATen's exponential_ advances a Generator offset by 4 per call for
    # small draws (vLLM discards a sample with
    # ``gen.set_offset(gen.get_offset() - 4)``, Issue #8764). The override
    # reserved ``cdiv(N, UNROLL)`` counters instead, so that rewind contract
    # broke and consecutive calls overlapped counter ranges. Reserve 4 units
    # per call and give each call a disjoint counter domain by placing the
    # call index (offset / 4) in the high word of the kernel-side offset; the
    # low word stays zero for the whole call.
    philox_seed, philox_offset = philox_backend_seed_offset(4, generator=generator)
    call_index = (philox_offset >> 2) & 0x7FFFFFFF
    kernel_offset = call_index << 32
    eps = torch.finfo(dtype).eps
    x_ = x if inplace else torch.empty(x.size(), dtype=dtype, device=device)
    type_index = lst.index(dtype)
    with torch_device_fn.device(device):
        if lambd == 1.0:
            fused_exponential_kernel_opt[grid_fn](
                x_, N, type_index, philox_seed, kernel_offset
            )
        else:
            fused_exponential_kernel[grid_fn](
                x_, N, is_double, lambd, eps, philox_seed, kernel_offset
            )
    if not inplace:
        x.copy_(x_)
    return x


exponential_ = _with_exponential_autograd(exponential_)
