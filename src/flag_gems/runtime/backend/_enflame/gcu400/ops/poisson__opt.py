import logging
import math

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._enflame.gcu400.ops.poisson import NUM_SIPS
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import philox_backend_seed_offset
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)

__all__ = ["poisson"]

_CODE = {}


_ZERO_BLOCK_SMALL = 2048
_ZERO_BLOCK_LARGE = 32768
_ZERO_SMALL_N = 16384
_ZERO_NUM_WARPS_SMALL = 1
_ZERO_NUM_WARPS_LARGE = 1


@triton.jit(do_not_specialize=["N", "M"])
def _zeros_kernel(A, B, N, M, BLOCK: tl.constexpr, EXACT: tl.constexpr):
    pid = tl.program_id(0)
    npid = tl.num_programs(0)
    ar = tl.arange(0, BLOCK)
    zero_a = tl.full((BLOCK,), 0, A.dtype.element_ty)
    nblk = (N + BLOCK - 1) // BLOCK
    for blk in tl.range(pid, nblk, npid):
        off = blk * BLOCK + ar
        if EXACT:
            tl.store(A + off, zero_a)
        else:
            tl.store(A + off, zero_a, off < N)
    if M > 0:
        zero_b = tl.full((BLOCK,), 0, B.dtype.element_ty)
        mblk = (M + BLOCK - 1) // BLOCK
        for blk in tl.range(pid, mblk, npid):
            off = blk * BLOCK + ar
            tl.store(B + off, zero_b, off < M)


def make_zero_plan(*inputs):
    specs = tuple(((tuple(x.shape), x.dtype, x.device) for x in inputs))
    sizes = tuple((math.prod(s[0]) for s in specs))
    assert 1 <= len(specs) <= 2
    n, m = sizes[0], sizes[1] if len(sizes) == 2 else 0
    max_elems = max(n, m)
    if max_elems <= _ZERO_SMALL_N:
        block = _ZERO_BLOCK_SMALL
        num_warps = _ZERO_NUM_WARPS_SMALL
    else:
        block = _ZERO_BLOCK_LARGE
        num_warps = _ZERO_NUM_WARPS_LARGE
    exact = n % block == 0
    grid = min(triton.cdiv(max_elems, block), NUM_SIPS) if max_elems else 0
    key = (specs, n, m)
    entry = _CODE.get(key)
    single = len(specs) == 1
    shape0, dtype0, device0 = specs[0]
    template0 = inputs[0]

    def backward():
        nonlocal entry
        if single:
            outputs = (
                torch.empty_like(template0, memory_format=torch.contiguous_format),
            )
        else:
            outputs = tuple(
                (torch.empty(spec[0], dtype=spec[1], device=spec[2]) for spec in specs)
            )
        if grid:
            b = outputs[1] if m else outputs[0]
            if entry is None:
                with torch_device_fn.device(device0):
                    compiled = _zeros_kernel[(grid,)](
                        outputs[0],
                        b,
                        n,
                        m,
                        block,
                        exact,
                        num_warps=num_warps,
                    )
                entry = (
                    compiled.run.launch,
                    compiled.packed_metadata,
                    compiled.function,
                    driver.active.get_current_stream,
                    device0.index or 0,
                )
                _CODE[key] = entry
            launch, packed_metadata, function, get_stream, dev = entry
            launch(
                grid,
                1,
                1,
                get_stream(dev),
                function,
                packed_metadata,
                None,
                None,
                None,
                outputs[0],
                b,
                n,
                m,
                block,
                exact,
            )
        return outputs

    return backward


_BLOCK_SMALL = 256
_BLOCK_LARGE = 4096
_SMALL_N = 16384
_LAMBDA_THRESHOLD = 30.0
_PHILOX_STRIDE = 64
_MAX_UNIFORMS = 64
# off * STRIDE must stay inside uint32 for the fast counter path.
_U32_COUNTER_MAX_ELEMS = 2**32 // _PHILOX_STRIDE


@triton.jit
def _u24(r):
    return (r >> 8).to(tl.float32) * 5.960464477539063e-08


@triton.jit
def _inv_cdf(lam, u, K: tl.constexpr):
    p = tl.exp(-lam)
    s = p
    k = (lam * 0).to(tl.int32)
    for j in tl.static_range(1, K + 1):
        step = u > s
        k = tl.where(step, k + 1, k)
        p = tl.where(step, p * (lam * (1.0 / j)), p)
        s = tl.where(step, s + p, s)
    return k.to(tl.float32)


@triton.jit
def _poisson_large(lam, seed, c0, c1, z):
    r0, r1, r2, r3 = tl.philox(seed, c0, c1, z, z)
    u1 = tl.maximum(_u24(r0), 1e-10)
    u2 = _u24(r1)
    two_pi = 6.283185307179586
    radius = tl.sqrt(-2.0 * tl.log(u1))
    result = lam + tl.sqrt(lam) * (radius * tl.cos(two_pi * u2))
    return tl.floor(tl.maximum(result, 0.0) + 0.5)


@triton.jit
def _sample(
    lam,
    bmax,
    seed,
    c0,
    c1v,
    z,
    LAMBDA_THRESHOLD: tl.constexpr,
    MAX_UNIFORMS: tl.constexpr,
):
    bl = tl.minimum(bmax, LAMBDA_THRESHOLD * 1.0)
    need = tl.minimum(bl + 3.0 * tl.sqrt(bl) + 3.0, MAX_UNIFORMS * 1.0)
    nit = (need * 0.25).to(tl.int32) + 1
    n2 = (nit + 1) // 2
    L = tl.exp(-lam)
    p = lam * 0.0 + 1.0
    k = (lam * 0).to(tl.int32)
    for _ in tl.range(0, n2):
        ra0, ra1, ra2, ra3 = tl.philox(seed, c0, c1v, z, z)
        rb0, rb1, rb2, rb3 = tl.philox(seed, c0 + 1, c1v, z, z)
        c0 = c0 + 2
        pp = p * _u24(ra0)
        k = tl.where(pp > L, k + 1, k)
        p = pp
        pp = p * _u24(ra1)
        k = tl.where(pp > L, k + 1, k)
        p = pp
        pp = p * _u24(ra2)
        k = tl.where(pp > L, k + 1, k)
        p = pp
        pp = p * _u24(ra3)
        k = tl.where(pp > L, k + 1, k)
        p = pp
        pp = p * _u24(rb0)
        k = tl.where(pp > L, k + 1, k)
        p = pp
        pp = p * _u24(rb1)
        k = tl.where(pp > L, k + 1, k)
        p = pp
        pp = p * _u24(rb2)
        k = tl.where(pp > L, k + 1, k)
        p = pp
        pp = p * _u24(rb3)
        k = tl.where(pp > L, k + 1, k)
        p = pp
    result = k.to(tl.float32)
    if bmax > LAMBDA_THRESHOLD:
        large = _poisson_large(lam, seed, c0, c1v, z)
        result = tl.where(lam <= LAMBDA_THRESHOLD, result, large)
    return result


@libentry()
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def poisson_kernel_dyn(
    inp_ptr,
    out_ptr,
    N,
    philox_seed,
    philox_offset,
    BLOCK: tl.constexpr,
    LAMBDA_THRESHOLD: tl.constexpr,
    STRIDE: tl.constexpr,
    MAX_UNIFORMS: tl.constexpr,
    WIDE: tl.constexpr,
    TWO_PASS: tl.constexpr,
):
    seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0_base = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    pid = tl.program_id(0)
    npid = tl.num_programs(0)
    ar = tl.arange(0, BLOCK)
    nblk = (N + BLOCK - 1) // BLOCK
    if TWO_PASS:
        vmax = tl.zeros((BLOCK,), tl.float32)
        for blk in tl.range(pid, nblk, npid):
            off0 = blk * BLOCK + ar
            lam0 = tl.load(inp_ptr + off0, mask=off0 < N, other=0.0).to(tl.float32)
            vmax = tl.maximum(vmax, lam0)
        bmax = tl.max(tl.maximum(vmax, 0.0))
    for blk in tl.range(pid, nblk, npid):
        off = blk * BLOCK + ar
        mask = off < N
        if not TWO_PASS:
            lam_b = tl.maximum(
                tl.load(inp_ptr + off, mask=mask, other=0.0).to(tl.float32), 0.0
            )
            bmax = tl.max(lam_b)
        bl = tl.minimum(bmax, LAMBDA_THRESHOLD * 1.0)
        if bl <= 1.0 and BLOCK >= 1024:
            j = tl.arange(0, BLOCK // 4)
            o0 = blk * BLOCK + j
            if WIDE:
                counter4 = c0_base.to(tl.int64) + o0.to(tl.int64) * STRIDE
                c0g = (counter4 & 0xFFFFFFFF).to(tl.uint32)
                c1g = ((counter4 >> 32) & 0xFFFFFFFF).to(tl.uint32)
            else:
                c0g = c0_base + o0.to(tl.uint32) * STRIDE
                c1g = c1
            zg = c0g * 0
            rr0, rr1, rr2, rr3 = tl.philox(seed, c0g, c1g, zg, zg)
            o1 = o0 + BLOCK // 4
            o2 = o0 + 2 * (BLOCK // 4)
            o3 = o0 + 3 * (BLOCK // 4)
            l0 = tl.maximum(
                tl.load(inp_ptr + o0, mask=o0 < N, other=0.0).to(tl.float32), 0.0
            )
            l1 = tl.maximum(
                tl.load(inp_ptr + o1, mask=o1 < N, other=0.0).to(tl.float32), 0.0
            )
            l2 = tl.maximum(
                tl.load(inp_ptr + o2, mask=o2 < N, other=0.0).to(tl.float32), 0.0
            )
            l3 = tl.maximum(
                tl.load(inp_ptr + o3, mask=o3 < N, other=0.0).to(tl.float32), 0.0
            )
            tl.store(out_ptr + o0, _inv_cdf(l0, _u24(rr0), 8), mask=o0 < N)
            tl.store(out_ptr + o1, _inv_cdf(l1, _u24(rr1), 8), mask=o1 < N)
            tl.store(out_ptr + o2, _inv_cdf(l2, _u24(rr2), 8), mask=o2 < N)
            tl.store(out_ptr + o3, _inv_cdf(l3, _u24(rr3), 8), mask=o3 < N)
        else:
            if TWO_PASS:
                lam = tl.maximum(
                    tl.load(inp_ptr + off, mask=mask, other=0.0).to(tl.float32), 0.0
                )
            else:
                lam = lam_b
            if WIDE:
                counter = c0_base.to(tl.int64) + off.to(tl.int64) * STRIDE
                c0 = (counter & 0xFFFFFFFF).to(tl.uint32)
                c1v = ((counter >> 32) & 0xFFFFFFFF).to(tl.uint32)
            else:
                # uint32 keeps the per-element counter arithmetic off the (emulated)
                # int64 path; off * STRIDE cannot wrap because WIDE is False.
                c0 = c0_base + off.to(tl.uint32) * STRIDE
                c1v = c1
            z = c0 * 0
            if bl <= 1.0:
                r0, r1, r2, r3 = tl.philox(seed, c0, c1v, z, z)
                result = _inv_cdf(lam, _u24(r0), 8)
            else:
                result = _sample(
                    lam, bmax, seed, c0, c1v, z, LAMBDA_THRESHOLD, MAX_UNIFORMS
                )
            tl.store(out_ptr + off, result, mask=mask)


def poisson(input, generator=None):
    """
    Returns a tensor of the same size as input with each element sampled
    from a Poisson distribution with rate parameter given by the corresponding
    element in input.
    """
    logger.debug("GEMS_ENFLAME_GCU400 POISSON")
    if torch.is_grad_enabled() and input.requires_grad:
        return Poisson.apply(input, generator)
    return _poisson_forward_impl(input, generator)


def _poisson_forward_impl(input, generator=None):
    assert input.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), f"Unsupported dtype: {input.dtype}"

    inp = input.contiguous()
    N = volume(inp.shape)
    out = torch.empty_like(inp)
    if N == 0:
        return out

    block = _BLOCK_SMALL if N <= _SMALL_N else _BLOCK_LARGE
    cdiv = (N + block - 1) // block
    # GCU400 wants SIP-aligned grids: one program per SIP beats two, and
    # intermediate counts leave some SIPs with two programs and others with
    # one (~45% slower at 1M fp32).  Small launches fit inside NUM_SIPS.
    grid = cdiv if cdiv <= NUM_SIPS else NUM_SIPS
    increment = triton.cdiv(N * _PHILOX_STRIDE, 4)
    philox_seed, philox_offset = philox_backend_seed_offset(
        increment, generator=generator
    )
    with torch_device_fn.device(inp.device):
        poisson_kernel_dyn[(grid,)](
            inp,
            out,
            N,
            philox_seed,
            philox_offset,
            BLOCK=block,
            LAMBDA_THRESHOLD=_LAMBDA_THRESHOLD,
            STRIDE=_PHILOX_STRIDE,
            MAX_UNIFORMS=_MAX_UNIFORMS,
            WIDE=N > _U32_COUNTER_MAX_ELEMS,
            TWO_PASS=cdiv > grid,
            num_warps=4,
        )
    return out


class Poisson(torch.autograd.Function):

    @staticmethod
    def forward(ctx, input, generator=None):
        out = _poisson_forward_impl(input, generator)
        ctx.zero = make_zero_plan(input)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        grad_lam = ctx.zero()[0]
        return (grad_lam, None)
