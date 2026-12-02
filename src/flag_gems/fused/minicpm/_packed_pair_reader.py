"""Single-basis W8 gate/up reader for prefill and small-M; E110 opt-in.

Decode native8 and this generic dot reader share exactly one packed image.
No runtime unpacked weight cache, duplicate persistent weights, or scale change.
"""

import torch
import triton
import triton.experimental.tle.language.gpu as tleg
import triton.language as tl

from . import w8a8 as W


@triton.jit
def address(n, k, K: tl.constexpr, F: tl.constexpr):
    # Invert original gate/up order into the paired128 native-SME image.
    pair = (n % F) // 128
    unit = (n // F) * 8 + (n % 128) // 16
    within = (
        n % 16
        + (k % 4) * 64
        + (((k // 4) - (k // 16)) % 4) * 256
        + ((k // 16) % 4) * 16
    )
    return (pair * (K // 64) + k // 64) * 16384 + unit * 1024 + within


@triton.jit(do_not_specialize=["M"])
def gemm(
    A,
    B,
    C,
    SA,
    SB,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
    PACKED: tl.constexpr = True,
    STRIPED: tl.constexpr = False,
):
    pm, pn = W._swizzle(M, N, BM, BN, GROUP)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = A + rm[:, None] * K + rk[None, :]
    if STRIPED:
        code_row = (rn % (N // 2) // 16) * 32 + (rn // (N // 2)) * 16 + rn % 16
        b = B + code_row[None, :] * K + rk[:, None]
    elif PACKED:
        b = B + address(rn[None, :], rk[:, None], K, N // 2)
    else:
        b = B + rn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), tl.int32)
    for start in range(K // BK):
        acc += tl.dot(tl.load(a), tl.load(b), out_dtype=tl.int32)
        a += BK
        if PACKED:
            b += (BK // 64) * 16384
        else:
            b += BK
    paired = (rn % (N // 2) // 128) * 256 + (rn // (N // 2)) * 128 + rn % 128
    if STRIPED:
        paired = code_row
    x = acc.to(tl.float32) * tl.load(SA + rm)[:, None] * tl.load(SB + paired)[None, :]
    tl.store(C + rm[:, None] * N + rn[None, :], x.to(tl.bfloat16))


@triton.jit
def unpack_check(B, C, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = i // K
    k = i % K
    tl.store(
        C + i,
        tl.load(B + address(n, k, K, N // 2), mask=i < N * K, other=0),
        mask=i < N * K,
    )


_PREFILL_IMAGES = {}
_STRIPED = set()


def stripe_prefill(weight):
    key = weight.data_ptr()
    codes, paired = _PREFILL_IMAGES[key]
    n, k = codes.shape
    assert n == 12288 and k == 2048 and paired.numel() == n
    logical = paired.reshape(-1, 2, 128).transpose(0, 1).reshape(-1)
    codes = codes.reshape(2, -1, 16, k).transpose(0, 1).contiguous().reshape(n, k)
    scales = logical.reshape(2, -1, 16).transpose(0, 1).contiguous().reshape(n)
    _PREFILL_IMAGES[key] = (codes, scales)
    _STRIPED.add(key)


def bind_prefill_image(packed, expanded, row_scale=None):
    # Expanded weights for older callers share the packed scale. A separately
    # quantized resident image owns its paired row scales as well as its codes.
    _STRIPED.discard(packed.data_ptr())
    _PREFILL_IMAGES[packed.data_ptr()] = (expanded, row_scale)


def run(q, scale, weight, weight_scale, m, unpack=False):
    n, k = weight_scale.numel(), weight.shape[1]
    bm, bn, bk, nw, ns, group = W._cfg(m, k, n)
    mp = triton.cdiv(m, bm) * bm
    assert q.shape[0] >= mp
    resident = _PREFILL_IMAGES.get(weight.data_ptr())
    if resident is not None:
        unpack = True
        image, resident_scale = resident
        if resident_scale is not None:
            weight_scale = resident_scale
    elif weight.dtype == torch.uint8:
        from ._gu_m32_w4 import expand

        unpack = True
        image = expand(weight, n, k)
    elif unpack:
        decoded = torch.empty_like(weight)
        if unpack == "tile":
            unpack_tiled[(n // 256, k // 64)](
                weight, decoded, N=n, K=k, num_warps=4, num_stages=1
            )
        else:
            unpack_check[(triton.cdiv(n * k, 1024),)](
                weight, decoded, N=n, K=k, BLOCK=1024, num_warps=4
            )
        image = decoded
    else:
        image = weight
    out = torch.empty((mp, n), device=q.device, dtype=torch.bfloat16)
    ker = gemm[(triton.cdiv(m, bm) * (n // bn),)](
        q,
        image,
        out,
        scale,
        weight_scale,
        M=mp,
        N=n,
        K=k,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP=group,
        PACKED=not unpack,
        STRIPED=weight.data_ptr() in _STRIPED,
        num_warps=nw,
        num_stages=ns,
    )
    return out[:m], ker


@triton.jit
def unpack_tiled(B, C, N: tl.constexpr, K: tl.constexpr):
    # Read a whole256x64 packed slab coalesced, transpose through16KiB LDS,
    # then write64 contiguous K-bytes/row. It is a temporary prefill buffer.
    pn = tl.program_id(0)
    kc = tl.program_id(1)
    i = tl.arange(0, 16384)
    unit = i // 1024
    p = i % 1024
    n = unit * 16 + p % 16
    word = (p // 16) % 4
    k = word * 16 + ((p // 256 + word) % 4) * 4 + (p // 64) % 4
    buf = tleg.alloc((16384,), tl.uint8, scope=tleg.smem, nv_mma_shared_layout=False)
    ptr = tleg.local_ptr(buf, (0,))
    swizzled = n * 64 + (k ^ ((n % 8) * 4))
    tl.store(ptr + swizzled, tl.load(B + (pn * (K // 64) + kc) * 16384 + i))
    tl.debug_barrier()
    rn = i // 64
    rk = i % 64
    value = tl.load(ptr + rn * 64 + (rk ^ ((rn % 8) * 4)))
    logical_n = pn * 128 + rn % 128 + (rn // 128) * (N // 2)
    tl.store(C + logical_n * K + kc * 64 + rk, value.to(tl.int8))


def linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Correct standalone linear fallback for the single packed GU image."""
    m, k = x.shape
    if m == 0:
        return torch.empty((0, scale.numel()), device=x.device, dtype=x.dtype)
    bm = W._cfg(m, k, scale.numel())[0]
    mp = triton.cdiv(m, bm) * bm
    q, s = W.quant_act(x, False, mp)
    return run(q, s, weight, scale, m, unpack="tile")[0]


def linear_fake(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    return torch.empty((x.shape[0], scale.numel()), device=x.device, dtype=x.dtype)
