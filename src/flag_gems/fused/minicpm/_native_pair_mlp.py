"""8-warp native packed-W8 group-A8 MLP producer kernel for Iluvatar BI-V150."""

import torch
import triton
import triton.experimental.tle.language.gpu as tleg
import triton.language as tl


@triton.jit
def _activation8(
    values,
    SA,
    SB,
    row,
    col,
    NF: tl.constexpr,
    R: tl.constexpr,
    W8: tl.constexpr = False,
    UP_OFFSET: tl.constexpr = 128,
):
    scale = tl.load(SA + row + 4 * R)
    g = (
        (
            values[4 * NF + R].to(tl.float32)
            * (1.0 if W8 else 0.0625)
            * scale
            * tl.load(SB + col + NF * 16)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    u = (
        (
            values[16 + 4 * NF + R].to(tl.float32)
            * (1.0 if W8 else 0.0625)
            * scale
            * tl.load(SB + col + UP_OFFSET + NF * 16)
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    return (g * tl.sigmoid(g) * u).to(tl.bfloat16).to(tl.float32)


@triton.jit
def producer(
    A,
    B,
    SA,
    SB,
    Q,
    S,
    K: tl.constexpr,
    F: tl.constexpr,
    W8: tl.constexpr = True,
    RAW_H: tl.constexpr = False,
    DIRECT_A: tl.constexpr = False,
    DENSE_B: tl.constexpr = False,
):
    tl.static_assert(W8, "W8-only native producer")
    pn = tl.program_id(0)
    tid = tl.arange(0, 512)
    warp = tid // 64
    lane = tid % 64
    z = tid * 0
    row = (warp // 2) * 16 + lane // 16
    half = warp % 2
    col = pn * (128 if DENSE_B else 256) + half * 64 + lane % 16
    # The32KiB native word planes reuse dead A/B staging after the core.
    buf = tleg.alloc((8192,), tl.float32, scope=tleg.smem, nv_mma_shared_layout=False)
    ptr = tleg.local_ptr(buf, (0,))
    tl.store(ptr, 0.0)
    if W8:
        abuf = tleg.alloc(
            (2048,), tl.float32, scope=tleg.smem, nv_mma_shared_layout=False
        )
        abase = tleg.local_ptr(abuf, (0,))
        tl.store(abase, 0.0)
        bbase = ptr
    else:
        abase = ptr
        bbase = ptr + 2048
    tl.debug_barrier()
    ap = (A + warp * (16 * K if DIRECT_A else 1024) + z).to(tl.uint64)
    bp = (
        B + pn * (K // 64) * (16384 if W8 else 8192) + warp * (2048 if W8 else 1024) + z
    ).to(tl.uint64)
    if DENSE_B:
        bp = (B + (pn * 128 + (warp // 4) * F + (warp % 4) * 32) * K + z).to(tl.uint64)
    code: tl.constexpr = (
        DENSE_W8_ASM8 if DENSE_B else (DIRECT_W8_ASM8 if DIRECT_A else REGISTER_W8_ASM8)
    )
    values = tl.inline_asm_elementwise(
        code,
        CONS8,
        [
            (ap & 0xFFFFFFFF).to(tl.int32),
            (ap >> 32).to(tl.int32),
            (bp & 0xFFFFFFFF).to(tl.int32),
            (bp >> 32).to(tl.int32),
            z,
            z,
            z + K // 64,
            z + (K if DIRECT_A else 2 * F),
            warp,
            abase.to(tl.uint64).to(tl.int32) + z,
            bbase.to(tl.uint64).to(tl.int32) + z,
            lane * 4,
            z,
        ],
        dtype=(tl.int32,) * 112,
        is_pure=False,
        pack=1,
    )
    tl.debug_barrier()
    a0 = _activation8(
        values, SA, SB, row, col, NF=0, R=0, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a1 = _activation8(
        values, SA, SB, row, col, NF=0, R=1, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a2 = _activation8(
        values, SA, SB, row, col, NF=0, R=2, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a3 = _activation8(
        values, SA, SB, row, col, NF=0, R=3, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a4 = _activation8(
        values, SA, SB, row, col, NF=1, R=0, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a5 = _activation8(
        values, SA, SB, row, col, NF=1, R=1, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a6 = _activation8(
        values, SA, SB, row, col, NF=1, R=2, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a7 = _activation8(
        values, SA, SB, row, col, NF=1, R=3, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a8 = _activation8(
        values, SA, SB, row, col, NF=2, R=0, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a9 = _activation8(
        values, SA, SB, row, col, NF=2, R=1, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a10 = _activation8(
        values, SA, SB, row, col, NF=2, R=2, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a11 = _activation8(
        values, SA, SB, row, col, NF=2, R=3, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a12 = _activation8(
        values, SA, SB, row, col, NF=3, R=0, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a13 = _activation8(
        values, SA, SB, row, col, NF=3, R=1, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a14 = _activation8(
        values, SA, SB, row, col, NF=3, R=2, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    a15 = _activation8(
        values, SA, SB, row, col, NF=3, R=3, W8=W8, UP_OFFSET=(F if DENSE_B else 128)
    )
    h = tl.inline_asm_elementwise(
        H64_ASM,
        H64_CONS,
        [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, lane],
        dtype=(tl.float32,) * 33,
        is_pure=False,
        pack=1,
    )
    tl.store(ptr + 0 + tid, h[0])
    tl.store(ptr + 512 + tid, h[1])
    tl.store(ptr + 1024 + tid, h[2])
    tl.store(ptr + 1536 + tid, h[3])
    tl.store(ptr + 2048 + tid, h[4])
    tl.store(ptr + 2560 + tid, h[5])
    tl.store(ptr + 3072 + tid, h[6])
    tl.store(ptr + 3584 + tid, h[7])
    tl.store(ptr + 4096 + tid, h[8])
    tl.store(ptr + 4608 + tid, h[9])
    tl.store(ptr + 5120 + tid, h[10])
    tl.store(ptr + 5632 + tid, h[11])
    tl.store(ptr + 6144 + tid, h[12])
    tl.store(ptr + 6656 + tid, h[13])
    tl.store(ptr + 7168 + tid, h[14])
    tl.store(ptr + 7680 + tid, h[15])
    tl.debug_barrier()
    if RAW_H:
        # Preserve original E071 unnormalized FP32 H128 output for its H4 pass.
        for i in tl.static_range(16):
            partner = tl.load(ptr + i * 512 + (tid ^ 64))
            y = tl.where(half == 0, h[i] + partner, partner - h[i])
            tl.store(
                Q
                + (row + 4 * (i % 4)) * F
                + pn * 128
                + half * 64
                + 16 * (i // 4)
                + lane % 16,
                y,
            )
        return
    p0 = tl.load(ptr + 0 + (tid ^ 64))
    y0 = (
        (tl.where(half == 0, h[0] + p0, p0 - h[0]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other0 = (
        (tl.where(half == 0, p0 - h[0], h[0] + p0) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both0 = tl.maximum(tl.abs(y0), tl.abs(other0))
    p1 = tl.load(ptr + 512 + (tid ^ 64))
    y1 = (
        (tl.where(half == 0, h[1] + p1, p1 - h[1]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other1 = (
        (tl.where(half == 0, p1 - h[1], h[1] + p1) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both1 = tl.maximum(tl.abs(y1), tl.abs(other1))
    p2 = tl.load(ptr + 1024 + (tid ^ 64))
    y2 = (
        (tl.where(half == 0, h[2] + p2, p2 - h[2]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other2 = (
        (tl.where(half == 0, p2 - h[2], h[2] + p2) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both2 = tl.maximum(tl.abs(y2), tl.abs(other2))
    p3 = tl.load(ptr + 1536 + (tid ^ 64))
    y3 = (
        (tl.where(half == 0, h[3] + p3, p3 - h[3]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other3 = (
        (tl.where(half == 0, p3 - h[3], h[3] + p3) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both3 = tl.maximum(tl.abs(y3), tl.abs(other3))
    p4 = tl.load(ptr + 2048 + (tid ^ 64))
    y4 = (
        (tl.where(half == 0, h[4] + p4, p4 - h[4]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other4 = (
        (tl.where(half == 0, p4 - h[4], h[4] + p4) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both4 = tl.maximum(tl.abs(y4), tl.abs(other4))
    p5 = tl.load(ptr + 2560 + (tid ^ 64))
    y5 = (
        (tl.where(half == 0, h[5] + p5, p5 - h[5]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other5 = (
        (tl.where(half == 0, p5 - h[5], h[5] + p5) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both5 = tl.maximum(tl.abs(y5), tl.abs(other5))
    p6 = tl.load(ptr + 3072 + (tid ^ 64))
    y6 = (
        (tl.where(half == 0, h[6] + p6, p6 - h[6]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other6 = (
        (tl.where(half == 0, p6 - h[6], h[6] + p6) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both6 = tl.maximum(tl.abs(y6), tl.abs(other6))
    p7 = tl.load(ptr + 3584 + (tid ^ 64))
    y7 = (
        (tl.where(half == 0, h[7] + p7, p7 - h[7]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other7 = (
        (tl.where(half == 0, p7 - h[7], h[7] + p7) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both7 = tl.maximum(tl.abs(y7), tl.abs(other7))
    p8 = tl.load(ptr + 4096 + (tid ^ 64))
    y8 = (
        (tl.where(half == 0, h[8] + p8, p8 - h[8]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other8 = (
        (tl.where(half == 0, p8 - h[8], h[8] + p8) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both8 = tl.maximum(tl.abs(y8), tl.abs(other8))
    p9 = tl.load(ptr + 4608 + (tid ^ 64))
    y9 = (
        (tl.where(half == 0, h[9] + p9, p9 - h[9]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other9 = (
        (tl.where(half == 0, p9 - h[9], h[9] + p9) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both9 = tl.maximum(tl.abs(y9), tl.abs(other9))
    p10 = tl.load(ptr + 5120 + (tid ^ 64))
    y10 = (
        (tl.where(half == 0, h[10] + p10, p10 - h[10]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other10 = (
        (tl.where(half == 0, p10 - h[10], h[10] + p10) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both10 = tl.maximum(tl.abs(y10), tl.abs(other10))
    p11 = tl.load(ptr + 5632 + (tid ^ 64))
    y11 = (
        (tl.where(half == 0, h[11] + p11, p11 - h[11]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other11 = (
        (tl.where(half == 0, p11 - h[11], h[11] + p11) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both11 = tl.maximum(tl.abs(y11), tl.abs(other11))
    p12 = tl.load(ptr + 6144 + (tid ^ 64))
    y12 = (
        (tl.where(half == 0, h[12] + p12, p12 - h[12]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other12 = (
        (tl.where(half == 0, p12 - h[12], h[12] + p12) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both12 = tl.maximum(tl.abs(y12), tl.abs(other12))
    p13 = tl.load(ptr + 6656 + (tid ^ 64))
    y13 = (
        (tl.where(half == 0, h[13] + p13, p13 - h[13]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other13 = (
        (tl.where(half == 0, p13 - h[13], h[13] + p13) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both13 = tl.maximum(tl.abs(y13), tl.abs(other13))
    p14 = tl.load(ptr + 7168 + (tid ^ 64))
    y14 = (
        (tl.where(half == 0, h[14] + p14, p14 - h[14]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other14 = (
        (tl.where(half == 0, p14 - h[14], h[14] + p14) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both14 = tl.maximum(tl.abs(y14), tl.abs(other14))
    p15 = tl.load(ptr + 7680 + (tid ^ 64))
    y15 = (
        (tl.where(half == 0, h[15] + p15, p15 - h[15]) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    other15 = (
        (tl.where(half == 0, p15 - h[15], h[15] + p15) * (128**-0.5))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    both15 = tl.maximum(tl.abs(y15), tl.abs(other15))
    m0 = tl.maximum(tl.maximum(both0, both4), tl.maximum(both8, both12))
    m1 = tl.maximum(tl.maximum(both1, both5), tl.maximum(both9, both13))
    m2 = tl.maximum(tl.maximum(both2, both6), tl.maximum(both10, both14))
    m3 = tl.maximum(tl.maximum(both3, both7), tl.maximum(both11, both15))
    mx = tl.inline_asm_elementwise(
        MAX_ASM,
        MAX_CONS,
        [m0, m1, m2, m3, lane],
        dtype=(tl.float32,) * 9,
        is_pure=False,
        pack=1,
    )
    s0 = tl.maximum(mx[0], 1e-8) / 127.0
    s1 = tl.maximum(mx[1], 1e-8) / 127.0
    s2 = tl.maximum(mx[2], 1e-8) / 127.0
    s3 = tl.maximum(mx[3], 1e-8) / 127.0
    q0 = tl.minimum(tl.maximum(tl.floor(y0 / s0 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 0) * F + pn * 128 + half * 64 + 0 + lane % 16, q0)
    q1 = tl.minimum(tl.maximum(tl.floor(y1 / s1 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 4) * F + pn * 128 + half * 64 + 0 + lane % 16, q1)
    q2 = tl.minimum(tl.maximum(tl.floor(y2 / s2 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 8) * F + pn * 128 + half * 64 + 0 + lane % 16, q2)
    q3 = tl.minimum(tl.maximum(tl.floor(y3 / s3 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 12) * F + pn * 128 + half * 64 + 0 + lane % 16, q3)
    q4 = tl.minimum(tl.maximum(tl.floor(y4 / s0 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 0) * F + pn * 128 + half * 64 + 16 + lane % 16, q4)
    q5 = tl.minimum(tl.maximum(tl.floor(y5 / s1 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 4) * F + pn * 128 + half * 64 + 16 + lane % 16, q5)
    q6 = tl.minimum(tl.maximum(tl.floor(y6 / s2 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 8) * F + pn * 128 + half * 64 + 16 + lane % 16, q6)
    q7 = tl.minimum(tl.maximum(tl.floor(y7 / s3 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 12) * F + pn * 128 + half * 64 + 16 + lane % 16, q7)
    q8 = tl.minimum(tl.maximum(tl.floor(y8 / s0 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 0) * F + pn * 128 + half * 64 + 32 + lane % 16, q8)
    q9 = tl.minimum(tl.maximum(tl.floor(y9 / s1 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 4) * F + pn * 128 + half * 64 + 32 + lane % 16, q9)
    q10 = tl.minimum(tl.maximum(tl.floor(y10 / s2 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 8) * F + pn * 128 + half * 64 + 32 + lane % 16, q10)
    q11 = tl.minimum(tl.maximum(tl.floor(y11 / s3 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 12) * F + pn * 128 + half * 64 + 32 + lane % 16, q11)
    q12 = tl.minimum(tl.maximum(tl.floor(y12 / s0 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 0) * F + pn * 128 + half * 64 + 48 + lane % 16, q12)
    q13 = tl.minimum(tl.maximum(tl.floor(y13 / s1 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 4) * F + pn * 128 + half * 64 + 48 + lane % 16, q13)
    q14 = tl.minimum(tl.maximum(tl.floor(y14 / s2 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 8) * F + pn * 128 + half * 64 + 48 + lane % 16, q14)
    q15 = tl.minimum(tl.maximum(tl.floor(y15 / s3 + 0.5), -127.0), 127.0).to(tl.int8)
    tl.store(Q + (row + 12) * F + pn * 128 + half * 64 + 48 + lane % 16, q15)
    tl.store(S + (row + 0) * (F // 128) + pn, s0, mask=(lane % 16 == 0) & (half == 0))
    tl.store(S + (row + 4) * (F // 128) + pn, s1, mask=(lane % 16 == 0) & (half == 0))
    tl.store(S + (row + 8) * (F // 128) + pn, s2, mask=(lane % 16 == 0) & (half == 0))
    tl.store(S + (row + 12) * (F // 128) + pn, s3, mask=(lane % 16 == 0) & (half == 0))


def _assembly8(registers=False, w8=False, direct_a=False, dense_b=False):
    if dense_b and not (registers and w8 and direct_a):
        raise ValueError("denseB requires W8 registercore/directA")
    if direct_a and not (registers and w8):
        raise ValueError("directA onlyvalidated with W8 registercore")
    lines = []
    e = lines.append
    addr, lane_reg, aa, bb, out = (50, 51, 52, 53, 54) if w8 else (44, 45, 46, 47, 48)
    for i, reg in enumerate((16, 17, 20, 21, 24, 25, 36, 37, 38, 39, 40)):
        e(f"ml_mov_v2s_b32 s{reg}, ${112+i}, 0x0")
    e(f"ml_mov_b32 v{lane_reg}, $123")
    e(f"ml_mov_b32 v{out}, $124")
    for first in (16, 20):
        e(f"sl_mov_b32 s{first+2}, 0x40000000")
        e(
            f"sl_mov_b32 s{first+3}, s37"
            if (direct_a and first == 16) or (dense_b and first == 20)
            else f"sl_mov_b32 s{first+3}, 0x40"
        )
    e("sl_mov_b32 s26, 0x40000000")
    e("sl_mov_b32 s27, 0xffffffff")
    for r in range(32):
        e(f"ml_mov_b32 v{r}, 0x0")
    e("sl_mov_b32 s2, 0x0")

    def copy(stage, label):
        # First four warps transport the four M16 A tiles once per CTA.
        e("sl_cmp_lt_i32 wcr, s38, 0x4")
        e(f"sl_cbr_wcrz .Lr8_skipA_{label}")
        e("sl_shl_b32 s4, s38, 0xa")
        e(f"sl_add_i32 s33, s39, {stage}")
        e("sl_add_i32 s33, s33, s4")
        e("sl_mov_b32 s32, 0x0")
        e("sl_sme_load_16x1b64_rowxfb8 s[16:19], s[32:33], 0x0, 0x0, 0x0, 0x1")
        e(f".Lr8_skipA_{label}:")
        # All eight warps transport one compressed B1024 unit each.
        e("sl_shl_b32 s4, s38, 0xb" if w8 else "sl_shl_b32 s4, s38, 0xa")
        e(f"sl_shl_b32 s5, {stage}, 0x{2 if w8 else 1:x}")
        e("sl_add_i32 s35, s40, s5")
        e("sl_add_i32 s35, s35, s4")
        for j in range(2 if w8 else 1):
            if dense_b:
                e(f"sl_mull_u32 s30, s37, 0x{j*16:x}")
            else:
                e(f"sl_mov_b32 s30, 0x{j*1024:x}")
            e(f"sl_add_i32 s31, s35, 0x{j*1024:x}")
            e(
                "sl_sme_load_16x1b64_col s[20:23], s[30:31], 0x0, 0x0, 0x0, 0x1"
                if dense_b
                else "sl_sme_load_16x1b64_rowxfb8 s[20:23], s[30:31], 0x0, 0x0, 0x0, 0x1"
            )
        e(
            "sl_add_i64 s[16:17], s[16:17], 0x40"
            if direct_a
            else "sl_add_i64 s[16:17], s[16:17], 0x1000"
        )
        e(
            "sl_add_i64 s[20:21], s[20:21], 0x40"
            if dense_b
            else (
                "sl_add_i64 s[20:21], s[20:21], 0x4000"
                if w8
                else "sl_add_i64 s[20:21], s[20:21], 0x2000"
            )
        )

    copy("s2", "first")
    e(".Lr8_loop:")
    e("sl_wait g2scnt(0)")
    e("sl_barrier")
    e("sl_xor_b32 s3, s2, 0x1000")
    e("sl_cmp_gt_i32 wcr, s36, 0x1")
    e("sl_cbr_wcrz .Lr8_no_prefetch")
    copy("s3", "next")
    e(".Lr8_no_prefetch:")
    e("sl_srl_b32 s4, s38, 0x1")
    e("sl_shl_b32 s4, s4, 0xa")
    e("sl_add_i32 s4, s4, s39")
    e("sl_add_i32 s4, s4, s2")
    e("sl_mov_b32 s6, s4")
    e(f"ml_add_i32 v{aa}, s4, v{lane_reg}")
    e("sl_and_b32 s4, s38, 0x1")
    e(f"sl_shl_b32 s4, s4, 0x{12 if w8 else 11:x}")
    e(f"sl_shl_b32 s5, s2, 0x{2 if w8 else 1:x}")
    e("sl_add_i32 s5, s5, s40")
    e("sl_add_i32 s5, s5, s4")
    if dense_b:
        e(f"ml_and_b32 v{addr}, v{lane_reg}, 0x30")
        e(f"ml_shl_b32 v{addr}, v{addr}, 0x4")
        e(f"ml_or_b32 v{bb}, v{lane_reg}, v{addr}")
        e(f"ml_add_i32 v{bb}, s5, v{bb}")
    else:
        e(f"ml_add_i32 v{bb}, s5, v{lane_reg}")
    for step in range(2):
        for w in range(2):
            word = 2 * step + w
            if direct_a:
                e(f"ml_add_i32 v{addr}, v{lane_reg}, 0x{word*64:x}")
                e(f"ml_and_b32 v{addr}, v{addr}, 0xff")
                e(f"ml_add_i32 v{addr}, s6, v{addr}")
                e(f"ml_slb_load_b32x1 v{32+w}, v{addr}, noreg, #{word*256}, null")
            else:
                e(f"ml_slb_load_b32x1 v{32+w}, v{aa}, noreg, #{word*256}, null")
        for nf in range(8):
            for w in range(2 if w8 else 1):
                offset = (
                    ((nf // 4) * 8 + nf % 4) * (1024 if w8 else 512)
                    + step * (512 if w8 else 256)
                    + w * 256
                )
                if dense_b:
                    e(f"ml_xor_b32 v{addr}, v{bb}, 0x{(2*step+w)*16:x}")
                    e(f"ml_add_i32 v{addr}, v{addr}, 0x{((nf//4)*8+nf%4)*1024:x}")
                else:
                    e(f"ml_add_i32 v{addr}, v{bb}, 0x{offset:x}")
                e(
                    f"ml_slb_load_b32x1 v{34+(2*nf+w if w8 else nf)}, v{addr}, noreg, #0, null"
                )
        e("sl_wait lmcnt(0)")
        for nf in range(8):
            r = 4 * nf
            if w8:
                br = 34 + 2 * nf
            else:
                br = 42
                e(f"ml_shl_b32 v42, v{34+nf}, 0x4")
                e("ml_and_b32 v42, v42, 0xf0f0f0f0")
                e(f"ml_and_b32 v43, v{34+nf}, 0xf0f0f0f0")
            e(
                f"ml_matrix_mad_i32_i8_m16n16k32 v[{r}:{r+3}], v[32:33], v[{br}:{br+1}], v[{r}:{r+3}]"
            )
    e("sl_add_i32 s36, s36, 0xffffffff")
    e("sl_mov_b32 s2, s3")
    e("sl_cmp_gt_i32 wcr, s36, 0x0")
    e("sl_cbr_wcrnz .Lr8_loop")
    if registers:
        return ";\n".join(lines) + ";\n"
    for r in range(4):
        e(f"sl_mull_u32 s8, s37, 0x{r*16:x}")
        for nf in range(8):
            e(
                f"ml_lsa_store_dword v{nf*4+r}, s[24:27], unsigned v{out}, s8, #{((nf//4)*128+nf%4*16)*4}, wb"
            )
    e("sl_wait vmcnt(0)")
    return ";\n".join(lines) + ";\n"


def _h64_assembly():
    lines = []
    e = lines.append
    for bit in range(4):
        e(f"ml_xor_b32 $32, $49, 0x{1<<bit:x}")
        for r in range(16):
            e(f"ml_slb_shuffle_rtn_b32 ${16+r}, ${r}, $32")
        e("sl_wait lmcnt(0)")
        e(f"ml_shl_b32 $32, $49, 0x{31-bit:x}")
        e("ml_and_b32 $32, $32, 0x80000000")
        for r in range(16):
            e(f"ml_xor_b32 ${r}, ${r}, $32")
            e(f"ml_add_f32 ${r}, ${r}, ${16+r}")
    for bit in (4, 8):
        for r in range(16):
            if r & bit:
                continue
            p = r ^ bit
            e(f"ml_add_f32 $32, ${r}, ${p}")
            e(f"ml_sub_f32 ${p}, ${r}, ${p}")
            e(f"ml_mov_b32 ${r}, $32")
    return ";\n".join(lines) + ";\n"


def _row_max_assembly():
    lines = []
    e = lines.append
    for bit in range(4):
        e(f"ml_xor_b32 $8, $13, 0x{1<<bit:x}")
        for r in range(4):
            e(f"ml_slb_shuffle_rtn_b32 ${4+r}, ${r}, $8")
        e("sl_wait lmcnt(0)")
        for r in range(4):
            e(f"ml_max_f32 ${r}, ${r}, ${4+r}")
    return ";\n".join(lines) + ";\n"


@triton.jit
def pack_a(A, P, LUT, K: tl.constexpr):
    kc = tl.program_id(0)
    mt = tl.program_id(1)
    i = tl.arange(0, 1024)
    word = i // 256
    lane = (i % 256) // 4
    byte = i % 4
    m = mt * 16 + 4 * (lane // 16) + byte
    k = kc * 64 + 16 * word + lane % 16
    tl.store(P + (kc * 4 + mt) * 1024 + tl.load(LUT + i), tl.load(A + m * K + k))


@triton.jit
def pack_b8(W, P, LUT, K: tl.constexpr):
    nf = tl.program_id(0)
    kc = tl.program_id(1)
    i = tl.arange(0, 1024)
    word = i // 256
    lane = (i % 256) // 4
    byte = i % 4
    n = nf * 16 + lane % 16
    k = kc * 64 + 16 * word + 4 * (lane // 16) + byte
    offset = ((nf // 16) * (K // 64) + kc) * 16384 + (nf % 16) * 1024
    tl.store(P + offset + tl.load(LUT + i), tl.load(W + n * K + k))


REGISTER_W8_ASM8 = tl.constexpr(_assembly8(registers=True, w8=True))
REGISTER_ASM8 = REGISTER_W8_ASM8
DIRECT_W8_ASM8 = tl.constexpr(_assembly8(registers=True, w8=True, direct_a=True))
DENSE_W8_ASM8 = tl.constexpr(
    _assembly8(registers=True, w8=True, direct_a=True, dense_b=True)
)
CONS8 = tl.constexpr(
    ",".join(
        [f"=&{{v{i}}}" for i in range(64)]
        + [f"=&{{s{i}}}" for i in range(48)]
        + ["r"] * 13
        + ["~{memory}"]
    )
)
H64_ASM = tl.constexpr(_h64_assembly())
H64_CONS = tl.constexpr(",".join(["=&r"] * 33 + [str(i) for i in range(16)] + ["r"]))
MAX_ASM = tl.constexpr(_row_max_assembly())
MAX_CONS = tl.constexpr(",".join(["=&r"] * 9 + [str(i) for i in range(4)] + ["r"]))
_LUT = {}
SME_MAPPING = (
    0,
    64,
    128,
    192,
    1,
    65,
    129,
    193,
    2,
    66,
    130,
    194,
    3,
    67,
    131,
    195,
    4,
    68,
    132,
    196,
    5,
    69,
    133,
    197,
    6,
    70,
    134,
    198,
    7,
    71,
    135,
    199,
    8,
    72,
    136,
    200,
    9,
    73,
    137,
    201,
    10,
    74,
    138,
    202,
    11,
    75,
    139,
    203,
    12,
    76,
    140,
    204,
    13,
    77,
    141,
    205,
    14,
    78,
    142,
    206,
    15,
    79,
    143,
    207,
    256,
    320,
    384,
    448,
    257,
    321,
    385,
    449,
    258,
    322,
    386,
    450,
    259,
    323,
    387,
    451,
    260,
    324,
    388,
    452,
    261,
    325,
    389,
    453,
    262,
    326,
    390,
    454,
    263,
    327,
    391,
    455,
    264,
    328,
    392,
    456,
    265,
    329,
    393,
    457,
    266,
    330,
    394,
    458,
    267,
    331,
    395,
    459,
    268,
    332,
    396,
    460,
    269,
    333,
    397,
    461,
    270,
    334,
    398,
    462,
    271,
    335,
    399,
    463,
    512,
    576,
    640,
    704,
    513,
    577,
    641,
    705,
    514,
    578,
    642,
    706,
    515,
    579,
    643,
    707,
    516,
    580,
    644,
    708,
    517,
    581,
    645,
    709,
    518,
    582,
    646,
    710,
    519,
    583,
    647,
    711,
    520,
    584,
    648,
    712,
    521,
    585,
    649,
    713,
    522,
    586,
    650,
    714,
    523,
    587,
    651,
    715,
    524,
    588,
    652,
    716,
    525,
    589,
    653,
    717,
    526,
    590,
    654,
    718,
    527,
    591,
    655,
    719,
    768,
    832,
    896,
    960,
    769,
    833,
    897,
    961,
    770,
    834,
    898,
    962,
    771,
    835,
    899,
    963,
    772,
    836,
    900,
    964,
    773,
    837,
    901,
    965,
    774,
    838,
    902,
    966,
    775,
    839,
    903,
    967,
    776,
    840,
    904,
    968,
    777,
    841,
    905,
    969,
    778,
    842,
    906,
    970,
    779,
    843,
    907,
    971,
    780,
    844,
    908,
    972,
    781,
    845,
    909,
    973,
    782,
    846,
    910,
    974,
    783,
    847,
    911,
    975,
    784,
    848,
    912,
    976,
    785,
    849,
    913,
    977,
    786,
    850,
    914,
    978,
    787,
    851,
    915,
    979,
    788,
    852,
    916,
    980,
    789,
    853,
    917,
    981,
    790,
    854,
    918,
    982,
    791,
    855,
    919,
    983,
    792,
    856,
    920,
    984,
    793,
    857,
    921,
    985,
    794,
    858,
    922,
    986,
    795,
    859,
    923,
    987,
    796,
    860,
    924,
    988,
    797,
    861,
    925,
    989,
    798,
    862,
    926,
    990,
    799,
    863,
    927,
    991,
    16,
    80,
    144,
    208,
    17,
    81,
    145,
    209,
    18,
    82,
    146,
    210,
    19,
    83,
    147,
    211,
    20,
    84,
    148,
    212,
    21,
    85,
    149,
    213,
    22,
    86,
    150,
    214,
    23,
    87,
    151,
    215,
    24,
    88,
    152,
    216,
    25,
    89,
    153,
    217,
    26,
    90,
    154,
    218,
    27,
    91,
    155,
    219,
    28,
    92,
    156,
    220,
    29,
    93,
    157,
    221,
    30,
    94,
    158,
    222,
    31,
    95,
    159,
    223,
    272,
    336,
    400,
    464,
    273,
    337,
    401,
    465,
    274,
    338,
    402,
    466,
    275,
    339,
    403,
    467,
    276,
    340,
    404,
    468,
    277,
    341,
    405,
    469,
    278,
    342,
    406,
    470,
    279,
    343,
    407,
    471,
    280,
    344,
    408,
    472,
    281,
    345,
    409,
    473,
    282,
    346,
    410,
    474,
    283,
    347,
    411,
    475,
    284,
    348,
    412,
    476,
    285,
    349,
    413,
    477,
    286,
    350,
    414,
    478,
    287,
    351,
    415,
    479,
    528,
    592,
    656,
    720,
    529,
    593,
    657,
    721,
    530,
    594,
    658,
    722,
    531,
    595,
    659,
    723,
    532,
    596,
    660,
    724,
    533,
    597,
    661,
    725,
    534,
    598,
    662,
    726,
    535,
    599,
    663,
    727,
    536,
    600,
    664,
    728,
    537,
    601,
    665,
    729,
    538,
    602,
    666,
    730,
    539,
    603,
    667,
    731,
    540,
    604,
    668,
    732,
    541,
    605,
    669,
    733,
    542,
    606,
    670,
    734,
    543,
    607,
    671,
    735,
    544,
    608,
    672,
    736,
    545,
    609,
    673,
    737,
    546,
    610,
    674,
    738,
    547,
    611,
    675,
    739,
    548,
    612,
    676,
    740,
    549,
    613,
    677,
    741,
    550,
    614,
    678,
    742,
    551,
    615,
    679,
    743,
    552,
    616,
    680,
    744,
    553,
    617,
    681,
    745,
    554,
    618,
    682,
    746,
    555,
    619,
    683,
    747,
    556,
    620,
    684,
    748,
    557,
    621,
    685,
    749,
    558,
    622,
    686,
    750,
    559,
    623,
    687,
    751,
    800,
    864,
    928,
    992,
    801,
    865,
    929,
    993,
    802,
    866,
    930,
    994,
    803,
    867,
    931,
    995,
    804,
    868,
    932,
    996,
    805,
    869,
    933,
    997,
    806,
    870,
    934,
    998,
    807,
    871,
    935,
    999,
    808,
    872,
    936,
    1000,
    809,
    873,
    937,
    1001,
    810,
    874,
    938,
    1002,
    811,
    875,
    939,
    1003,
    812,
    876,
    940,
    1004,
    813,
    877,
    941,
    1005,
    814,
    878,
    942,
    1006,
    815,
    879,
    943,
    1007,
    32,
    96,
    160,
    224,
    33,
    97,
    161,
    225,
    34,
    98,
    162,
    226,
    35,
    99,
    163,
    227,
    36,
    100,
    164,
    228,
    37,
    101,
    165,
    229,
    38,
    102,
    166,
    230,
    39,
    103,
    167,
    231,
    40,
    104,
    168,
    232,
    41,
    105,
    169,
    233,
    42,
    106,
    170,
    234,
    43,
    107,
    171,
    235,
    44,
    108,
    172,
    236,
    45,
    109,
    173,
    237,
    46,
    110,
    174,
    238,
    47,
    111,
    175,
    239,
    288,
    352,
    416,
    480,
    289,
    353,
    417,
    481,
    290,
    354,
    418,
    482,
    291,
    355,
    419,
    483,
    292,
    356,
    420,
    484,
    293,
    357,
    421,
    485,
    294,
    358,
    422,
    486,
    295,
    359,
    423,
    487,
    296,
    360,
    424,
    488,
    297,
    361,
    425,
    489,
    298,
    362,
    426,
    490,
    299,
    363,
    427,
    491,
    300,
    364,
    428,
    492,
    301,
    365,
    429,
    493,
    302,
    366,
    430,
    494,
    303,
    367,
    431,
    495,
    304,
    368,
    432,
    496,
    305,
    369,
    433,
    497,
    306,
    370,
    434,
    498,
    307,
    371,
    435,
    499,
    308,
    372,
    436,
    500,
    309,
    373,
    437,
    501,
    310,
    374,
    438,
    502,
    311,
    375,
    439,
    503,
    312,
    376,
    440,
    504,
    313,
    377,
    441,
    505,
    314,
    378,
    442,
    506,
    315,
    379,
    443,
    507,
    316,
    380,
    444,
    508,
    317,
    381,
    445,
    509,
    318,
    382,
    446,
    510,
    319,
    383,
    447,
    511,
    560,
    624,
    688,
    752,
    561,
    625,
    689,
    753,
    562,
    626,
    690,
    754,
    563,
    627,
    691,
    755,
    564,
    628,
    692,
    756,
    565,
    629,
    693,
    757,
    566,
    630,
    694,
    758,
    567,
    631,
    695,
    759,
    568,
    632,
    696,
    760,
    569,
    633,
    697,
    761,
    570,
    634,
    698,
    762,
    571,
    635,
    699,
    763,
    572,
    636,
    700,
    764,
    573,
    637,
    701,
    765,
    574,
    638,
    702,
    766,
    575,
    639,
    703,
    767,
    816,
    880,
    944,
    1008,
    817,
    881,
    945,
    1009,
    818,
    882,
    946,
    1010,
    819,
    883,
    947,
    1011,
    820,
    884,
    948,
    1012,
    821,
    885,
    949,
    1013,
    822,
    886,
    950,
    1014,
    823,
    887,
    951,
    1015,
    824,
    888,
    952,
    1016,
    825,
    889,
    953,
    1017,
    826,
    890,
    954,
    1018,
    827,
    891,
    955,
    1019,
    828,
    892,
    956,
    1020,
    829,
    893,
    957,
    1021,
    830,
    894,
    958,
    1022,
    831,
    895,
    959,
    1023,
    48,
    112,
    176,
    240,
    49,
    113,
    177,
    241,
    50,
    114,
    178,
    242,
    51,
    115,
    179,
    243,
    52,
    116,
    180,
    244,
    53,
    117,
    181,
    245,
    54,
    118,
    182,
    246,
    55,
    119,
    183,
    247,
    56,
    120,
    184,
    248,
    57,
    121,
    185,
    249,
    58,
    122,
    186,
    250,
    59,
    123,
    187,
    251,
    60,
    124,
    188,
    252,
    61,
    125,
    189,
    253,
    62,
    126,
    190,
    254,
    63,
    127,
    191,
    255,
)


def lut(device):
    key = str(device)
    if key not in _LUT:
        _LUT[key] = torch.tensor(SME_MAPPING, device=device, dtype=torch.int32)
    return _LUT[key]


def prepare_weight(weight, scale):
    n, k = weight.shape
    f = n // 2
    paired = (
        weight.view(2, f // 128, 128, k).permute(1, 0, 2, 3).contiguous().view(n, k)
    )
    ps = scale.view(2, f // 128, 128).permute(1, 0, 2).contiguous().flatten()
    packed = torch.empty_like(weight)
    pack_b8[(n // 16, k // 64)](paired, packed, lut(weight.device), K=k, num_warps=4)
    return packed, ps


def run(q, scale, weight, weight_scale, codes, scales, direct_a=True):
    m, k = q.shape
    f = weight.shape[0] // 2
    if m != 64:
        raise ValueError("E110 native8 producer currently requires M64")
    if direct_a:
        pa = q
    else:
        pa = torch.empty_like(q)
        pack_a[(k // 64, 4)](q, pa, lut(q.device), K=k, num_warps=4)
    return producer[(f // 128,)](
        pa,
        weight,
        scale,
        weight_scale,
        codes,
        scales,
        K=k,
        F=f,
        W8=True,
        DIRECT_A=direct_a,
        num_warps=8,
        num_stages=1,
    )


def run_original(q, scale, weight, weight_scale):
    """Native packed GU plus original FP32 H128/H4/per-row quantization."""
    from . import _mlp_rotated as R

    m, k = q.shape
    f = weight.shape[0] // 2
    if m != 64:
        raise ValueError("native original H512 path requires padded M64")
    pa = torch.empty_like(q)
    y = torch.empty((m, f), device=q.device, dtype=torch.float32)
    codes = torch.empty((m, f), device=q.device, dtype=torch.int8)
    scales = torch.empty((m,), device=q.device, dtype=torch.float32)
    pack_a[(k // 64, 4)](q, pa, lut(q.device), K=k, num_warps=4)
    ker = producer[(f // 128,)](
        pa,
        weight,
        scale,
        weight_scale,
        y,
        scales,
        K=k,
        F=f,
        W8=True,
        RAW_H=True,
        num_warps=8,
        num_stages=1,
    )
    nb = f // 512
    R._quant_h4_kernel[(m,)](
        y,
        codes,
        scales,
        F_=f,
        NB=nb,
        NBP=triton.next_power_of_2(nb),
        R=512**-0.5,
        num_warps=8,
    )
    return codes, scales, ker


def run_dense(q, scale, weight, weight_scale, codes, scales):
    """Native8 direct row-major A and B, no persistent or runtime packing."""
    from .fused_layers import _mark

    _mark(
        "e110_dense_gu",
        "E110 native8 dense SME GU active: directA+colB, no A/weight pack",
    )
    m, k = q.shape
    f = weight.shape[0] // 2
    if m != 64:
        raise ValueError("native dense GU requires padded M64")
    return producer[(f // 128,)](
        q,
        weight,
        scale,
        weight_scale,
        codes,
        scales,
        K=k,
        F=f,
        W8=True,
        DIRECT_A=True,
        DENSE_B=True,
        num_warps=8,
        num_stages=1,
    )
