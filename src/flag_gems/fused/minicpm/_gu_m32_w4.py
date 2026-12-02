"""Packed W4 gate/up producer for the M64 group-A8 MLP.

Numerical contract: q4 is signed [-8,7], the matrix operands decode to q4<<4,
and scale16 is the original W4 row scale divided by 16. The result must match
the frozen E214 producer running the expanded q4<<4 image with scale16.
The native core changes only ownership and supply; BF16/SiLU/H128/A8 stay.
"""

import torch
import triton
import triton.experimental.tle.language.gpu as tleg
import triton.language as tl

from ._gu_m32_w4_layout import core_assembly, h32_assembly, max8_assembly

CORE = tl.constexpr(core_assembly())
CORE_CONS = tl.constexpr(
    ",".join(
        [f"=&{{v{i}}}" for i in range(64)]
        + [f"=&{{s{i}}}" for i in range(48)]
        + ["r"] * 10
        + ["~{memory}"]
    )
)
H32 = tl.constexpr(h32_assembly())
H32_CONS = tl.constexpr(",".join(["=&r"] * 33 + [str(i) for i in range(16)] + ["r"]))
MAX8 = tl.constexpr(max8_assembly())
MAX8_CONS = tl.constexpr(",".join(["=&r"] * 17 + [str(i) for i in range(8)] + ["r"]))


@triton.jit
def pack_b4(W, P, LUT, K: tl.constexpr):
    pair, kc = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, 1024)
    nf = pair * 2 + i // 512
    word, lane, byte = (i % 512) // 256, (i % 256) // 4, i % 4
    n = nf * 16 + lane % 16
    k = kc * 64 + word * 32 + 4 * (lane // 16) + byte
    lo = tl.load(W + n * K + k).to(tl.int32) & 15
    hi = tl.load(W + n * K + k + 16).to(tl.int32) & 15
    offset = ((nf // 16) * (K // 64) + kc) * 8192 + (pair % 8) * 1024
    tl.store(P + offset + tl.load(LUT + i), (lo | (hi << 4)).to(tl.uint8))


@triton.jit
def producer(
    A,
    B,
    SA,
    SB16,
    Q,
    S,
    RAW,
    K: tl.constexpr,
    F: tl.constexpr,
    RAW_INTEGER: tl.constexpr = False,
):
    pn = tl.program_id(0)
    tid = tl.arange(0, 512)
    warp, lane, z = tid // 64, tid % 64, tid * 0
    rowbase, quarter = (warp // 4) * 32 + lane // 16, warp % 4
    colbase = pn * 256 + quarter * 32 + lane % 16
    # 8KiB double A + 16KiB double packed B. After the native core completes,
    # the entire same 32KiB allocation becomes sixteen FP32 word planes.
    scratch = tleg.alloc(
        (8192,), tl.float32, scope=tleg.smem, nv_mma_shared_layout=False
    )
    ptr = tleg.local_ptr(scratch, (0,))
    tl.store(ptr, 0.0)
    tl.debug_barrier()
    ap = (A + warp * (16 * K) + z).to(tl.uint64)
    bp = (B + pn * (K // 64) * 8192 + warp * 1024 + z).to(tl.uint64)
    values = tl.inline_asm_elementwise(
        CORE,
        CORE_CONS,
        [
            (ap & 0xFFFFFFFF).to(tl.int32),
            (ap >> 32).to(tl.int32),
            (bp & 0xFFFFFFFF).to(tl.int32),
            (bp >> 32).to(tl.int32),
            z + K // 64,
            z + K,
            warp,
            ptr.to(tl.uint64).to(tl.int32) + z,
            (ptr + 2048).to(tl.uint64).to(tl.int32) + z,
            lane * 4,
        ],
        dtype=(tl.int32,) * 112,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()
    if RAW_INTEGER:
        for gu in tl.static_range(2):
            for nf in tl.static_range(2):
                for mt in tl.static_range(2):
                    for r in tl.static_range(4):
                        row = rowbase + mt * 16 + 4 * r
                        col = pn * 128 + quarter * 32 + nf * 16 + lane % 16 + gu * F
                        tl.store(
                            RAW + row * (2 * F) + col,
                            values[gu * 16 + nf * 8 + mt * 4 + r],
                        )
        return

    activated = ()
    for nf in tl.static_range(2):
        for mt in tl.static_range(2):
            for r in tl.static_range(4):
                sa = tl.load(SA + rowbase + mt * 16 + 4 * r)
                sg = tl.load(SB16 + colbase + nf * 16)
                su = tl.load(SB16 + colbase + nf * 16 + 128)
                # Preserve the frozen expanded-image multiplication order.
                gate = (
                    (values[nf * 8 + mt * 4 + r].to(tl.float32) * sa * sg)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                up = (
                    (values[16 + nf * 8 + mt * 4 + r].to(tl.float32) * sa * su)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                value = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
                activated += (value,)
    h = tl.inline_asm_elementwise(
        H32,
        H32_CONS,
        activated + (lane,),
        dtype=(tl.float32,) * 33,
        is_pure=False,
        pack=1,
    )
    for i in tl.static_range(16):
        tl.store(ptr + i * 512 + tid, h[i])
    tl.debug_barrier()
    outputs, maxima = (), ()
    for i in tl.static_range(16):
        x = h[i]
        x1 = tl.load(ptr + i * 512 + (tid ^ 64))
        x2 = tl.load(ptr + i * 512 + (tid ^ 128))
        x3 = tl.load(ptr + i * 512 + (tid ^ 192))
        # Logical Hadamard bit5, then bit6: exactly the frozen H64
        # register-bit8 stage followed by the cross-warp H128 stage.
        p0, p1 = x + x1, x2 + x3
        n0 = tl.where((quarter & 1) == 0, x - x1, x1 - x)
        n1 = tl.where((quarter & 1) == 0, x2 - x3, x3 - x2)
        pp = ((p0 + p1) * (128**-0.5)).to(tl.bfloat16).to(tl.float32)
        np = ((n0 + n1) * (128**-0.5)).to(tl.bfloat16).to(tl.float32)
        pn_value = (
            (tl.where(quarter < 2, p0 - p1, p1 - p0) * (128**-0.5))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        nn = (
            (tl.where(quarter < 2, n0 - n1, n1 - n0) * (128**-0.5))
            .to(tl.bfloat16)
            .to(tl.float32)
        )
        own = tl.where(
            quarter == 0,
            pp,
            tl.where(quarter == 1, np, tl.where(quarter == 2, pn_value, nn)),
        )
        both = tl.maximum(
            tl.maximum(tl.abs(pp), tl.abs(np)), tl.maximum(tl.abs(pn_value), tl.abs(nn))
        )
        outputs += (own,)
        maxima += (both,)
    local_max = ()
    for r in tl.static_range(8):
        local_max += (tl.maximum(maxima[r], maxima[r + 8]),)
    mx = tl.inline_asm_elementwise(
        MAX8,
        MAX8_CONS,
        local_max + (lane,),
        dtype=(tl.float32,) * 17,
        is_pure=False,
        pack=1,
    )
    for rr in tl.static_range(8):
        row = rowbase + (rr // 4) * 16 + (rr % 4) * 4
        scale = tl.maximum(mx[rr], 1.0e-8) / 127.0
        tl.store(
            S + row * (F // 128) + pn, scale, mask=(quarter == 0) & (lane % 16 == 0)
        )
        for nf in tl.static_range(2):
            value = outputs[nf * 8 + rr]
            code = tl.minimum(
                tl.maximum(tl.floor(value / scale + 0.5), -127.0), 127.0
            ).to(tl.int8)
            col = pn * 128 + quarter * 32 + nf * 16 + lane % 16
            tl.store(Q + row * F + col, code)


def prepare_weight(q4, scale16):
    from flag_gems.fused.minicpm._native_pair_mlp import lut

    assert q4.ndim == 2 and q4.dtype == torch.int8 and q4.is_contiguous()
    n, k = q4.shape
    assert n % 256 == 0 and k % 64 == 0
    assert scale16.dtype == torch.float32 and scale16.numel() == n
    f = n // 2
    paired = q4.view(2, f // 128, 128, k).permute(1, 0, 2, 3).contiguous().view(n, k)
    ps = scale16.reshape(2, f // 128, 128).permute(1, 0, 2).contiguous().flatten()
    packed = torch.empty(n * k // 2, dtype=torch.uint8, device=q4.device)
    pack_b4[(n // 32, k // 64)](paired, packed, lut(q4.device), K=k, num_warps=4)
    return packed, ps


def run(q, scale, packed, weight_scale16, codes, scales, raw=None):
    assert q.ndim == 2 and q.shape[0] == 64 and q.dtype == torch.int8
    assert scale.dtype == torch.float32 and weight_scale16.dtype == torch.float32
    assert codes.dtype == torch.int8 and scales.dtype == torch.float32
    assert packed.dtype == torch.uint8 and packed.is_contiguous()
    k, f = q.shape[1], codes.shape[1]
    assert k % 64 == 0 and f % 128 == 0
    assert packed.numel() == f * k and weight_scale16.numel() == 2 * f
    assert tuple(scales.shape) == (64, f // 128)
    if raw is not None:
        assert tuple(raw.shape) == (64, 2 * f) and raw.dtype == torch.int32
    return producer[(f // 128,)](
        q,
        packed,
        scale,
        weight_scale16,
        codes,
        scales,
        codes if raw is None else raw,
        K=k,
        F=f,
        RAW_INTEGER=raw is not None,
        num_warps=8,
        num_stages=1,
    )


@triton.jit
def fit_weight(
    X,
    Q,
    SCALE,
    K: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ROW_SCALE: tl.constexpr,
):
    row, group = tl.program_id(0), tl.program_id(1)
    r = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + group * WIDTH + r, r < WIDTH, other=0.0).to(tl.float32)
    base = tl.maximum(tl.max(tl.abs(x), 0), 1.0e-8) / 7.0
    best, best_error = base, tl.full((), float("inf"), tl.float32)
    for j in tl.static_range(8):
        factor = (0.65 + 0.06 * j) if ROW_SCALE else (0.70 + 0.05 * j)
        scale = base * factor
        q = tl.minimum(tl.maximum(tl.floor(x / scale + 0.5), -8.0), 7.0)
        delta = x - q * scale
        error = tl.sum(tl.where(r < WIDTH, delta * delta, 0.0), 0)
        best = tl.where(error < best_error, scale, best)
        best_error = tl.minimum(best_error, error)
    q = tl.minimum(tl.maximum(tl.floor(x / best + 0.5), -8.0), 7.0)
    tl.store(Q + row * K + group * WIDTH + r, q.to(tl.int8), r < WIDTH)
    tl.store(SCALE + row * (K // WIDTH) + group, best)


@triton.jit
def unpack_tiled(B, C, LUT, N: tl.constexpr, K: tl.constexpr):
    pn, kc = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, 8192)
    pair, j = i // 1024, i % 1024
    nf = 2 * pair + j // 512
    word, lane, byte = (j % 512) // 256, (j % 256) // 4, j % 4
    n = nf * 16 + lane % 16
    k = word * 32 + 4 * (lane // 16) + byte
    byte4 = tl.load(
        B + (pn * (K // 64) + kc) * 8192 + pair * 1024 + tl.load(LUT + j)
    ).to(tl.int32)
    buf = tleg.alloc((16384,), tl.uint8, scope=tleg.smem, nv_mma_shared_layout=False)
    ptr = tleg.local_ptr(buf, (0,))
    row_mask = (n % 8) * 4
    tl.store(ptr + n * 64 + (k ^ row_mask), (byte4 << 4).to(tl.uint8))
    tl.store(ptr + n * 64 + ((k + 16) ^ row_mask), (byte4 & 240).to(tl.uint8))
    tl.debug_barrier()
    for offset in tl.static_range(2):
        index = i + offset * 8192
        rn, rk = index // 64, index % 64
        value = tl.load(ptr + rn * 64 + (rk ^ ((rn % 8) * 4)))
        logical_n = pn * 128 + rn % 128 + (rn // 128) * (N // 2)
        tl.store(C + logical_n * K + kc * 64 + rk, value.to(tl.int8))


def expand(weight, n, k):
    from flag_gems.fused.minicpm._native_pair_mlp import lut

    out = torch.empty((n, k), dtype=torch.int8, device=weight.device)
    unpack_tiled[(n // 256, k // 64)](
        weight, out, lut(weight.device), N=n, K=k, num_warps=4, num_stages=1
    )
    return out
