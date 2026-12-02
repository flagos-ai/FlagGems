"""E111 native-layout int8 hot-window experiment, not dispatched.

Native storage is exactly 8448 bytes per 16-token/two-head page: 8192
code bytes + 256 FP32 scale bytes, equal to the existing ring payload.
The arithmetic loop derives from frozen E098 v14, replacing nibble extraction
with byte extraction and using per-token FP32 K/V scales. First device probe
covers full valid 128-token windows only; partial tags are a later gate.
"""

import triton
import triton.experimental.tle.language.gpu as tleg
import triton.language as tl

from .int4_kv import _hi32, _hw_k, _hw_v, _lo32, _write_kernel, _wstart


@triton.jit
def hot_writer(
    KR,
    VR,
    SLOTMAP,
    CU,
    SEQ,
    ROWS,
    NROWS,
    WPG,
    TAGS,
    s_r0,
    s_r1,
    HAS_WIN: tl.constexpr = True,
    TOKEN: tl.constexpr = False,
):
    if not HAS_WIN:
        return
    i = tl.program_id(0)
    h = tl.program_id(1)
    if tl.load(SLOTMAP + i) < 0:
        return
    d = tl.arange(0, 128)
    k = tl.load(KR + i * s_r0 + h * s_r1 + d).to(tl.float32)
    v = tl.load(VR + i * s_r0 + h * s_r1 + d).to(tl.float32)
    ks = tl.maximum(tl.max(tl.abs(k), axis=0) / 127.0, 1e-8)
    vs = tl.maximum(tl.max(tl.abs(v), axis=0) / 127.0, 1e-8)
    ku = (
        tl.minimum(tl.maximum(tl.floor(k / ks + 0.5), -127.0), 127.0).to(tl.int32) & 255
    ) ^ 128
    vu = (
        tl.minimum(tl.maximum(tl.floor(v / vs + 0.5), -127.0), 127.0).to(tl.int32) & 255
    ) ^ 128
    pl = tl.arange(0, 4)
    kw = tl.sum(tl.reshape(ku, (32, 4)) << (8 * pl[None, :]), axis=1)
    vw = tl.sum(tl.reshape(vu, (32, 4)) << (8 * pl[None, :]), axis=1)
    lo = 0
    hi = NROWS
    while lo < hi:
        mid = (lo + hi) // 2
        c = tl.load(CU + mid) <= i
        lo = tl.where(c, mid + 1, lo)
        hi = tl.where(c, hi, mid)
    row = lo - 1
    start = tl.load(CU + row)
    end = tl.load(SEQ + row)
    pos = end - (tl.load(CU + row + 1) - start) + (i - start)
    slot = tl.load(ROWS + row)
    if slot >= 0 and pos >= end - 128:
        e = tl.arange(0, 32)
        base = WPG + (slot * 8 + (pos % 128) // 16) * 2112
        if TOKEN:
            tl.store(base + (pos % 16) * 64 + h * 32 + e, kw)
            tl.store(base + 1024 + (pos % 16) * 64 + h * 32 + e, vw)
        else:
            tl.store(base + _hw_k(h, e, pos % 16), kw)
            tl.store(base + _hw_v(h, e, pos % 16), vw)
        tl.store(base + 2048 + h * 16 + pos % 16, ks.to(tl.int32, bitcast=True))
        tl.store(base + 2080 + h * 16 + pos % 16, vs.to(tl.int32, bitcast=True))
        if h == 0:
            tl.store(TAGS + slot * 128 + pos % 128, pos)


@triton.jit
def joined_writer(
    KR,
    VR,
    SLOTMAP,
    CU,
    SEQ,
    ROWS,
    NROWS,
    C16,
    C8,
    WPG,
    TAGS,
    s_r0,
    s_r1,
    V2: tl.constexpr,
    HAS_WIN: tl.constexpr = True,
    TOKEN: tl.constexpr = False,
):
    if tl.program_id(2) == 0:
        _write_kernel(
            KR,
            VR,
            SLOTMAP,
            CU,
            SEQ,
            ROWS,
            NROWS,
            C16,
            C8,
            WPG,
            WPG,
            WPG,
            WPG,
            TAGS,
            s_r0,
            s_r1,
            2112,
            4224,
            HAS_WIN=False,
            W=128,
            V2=V2,
            NATIVE_WIN=False,
        )
    else:
        hot_writer(
            KR,
            VR,
            SLOTMAP,
            CU,
            SEQ,
            ROWS,
            NROWS,
            WPG,
            TAGS,
            s_r0,
            s_r1,
            HAS_WIN=HAS_WIN,
            TOKEN=TOKEN,
        )


def _window_asm(slack=6.0, token=False):
    """Text of the page loop of one decode row (one lane block of 64 x 16 x 16). The page image above is the operand
    layout of
    ml_matrix_mad_f32_f16_m16n16k16 (D = A x B + C; A[m, k]: lane k + 16 ((m >> 1) & 3), half m & 1, reg m >> 3;
    B[k, n]: lane
    n + 16 ((k >> 1) & 3), half k & 1, reg k >> 3; D[m, n]: lane n + 16 (m & 3), reg m >> 2), so the loop has no
    layout conversion,
    no shared memory, no shuffle and no barrier. A raw nibble is a valid fp16 denormal (n * 2^-24). Softmax is lazy:
    the running
    max moves only when a score passes it by `slack` (log2 units), in the cold path. E040 attempt 24.
    """
    import struct

    L = []
    e = L.append
    names = [
        "pg_lo",
        "pg_hi",
        "tab_lo",
        "tab_hi",
        "lo",
        "hi",
        "rem",
        "npg",
        "po_lo",
        "po_hi",
        "pm_lo",
        "pm_hi",
        "pl_lo",
        "pl_hi",
        "qk",
        "lane",
        "q_lo",
        "q_hi",
        "q_off",
    ]
    IN = {n: "$%d" % (i + 2) for i, n in enumerate(names)}

    def A(g, p):  # output accumulator tuple
        return 4 * (g * 4 + p)

    R, DA, EA, Z4, REC, KR, VR, AT = 32, (36, 44), (40, 48), 52, 56, 64, 80, 96
    PA, PB, PF, LL, MM, TH, QS0, QS1, T0, T1, T2, T3, ON = (
        98,
        100,
        102,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        112,
        113,
    )
    OFF, ROFF, X1, X2, QR, LANE, LG, NINF, POFF, PMF = (
        115,
        116,
        117,
        118,
        119,
        135,
        136,
        137,
        138,
        139,
    )

    def t2(b):
        return "v[%d:%d]" % (b, b + 1)

    def t4(b):
        return "v[%d:%d]" % (b, b + 3)

    def mad(d, a, b, c):
        e(
            "ml_matrix_mad_f32_f16_m16n16k16 %s, %s, %s, %s"
            % (t4(d), t2(a), t2(b), t4(c))
        )

    def planes(src, use):
        # Four native words store four dimensions as unsigned offset bytes.
        # Two raw words become two fp16 denormal lanes in one operand word.
        for p in range(4):
            for r in range(2):
                e("ml_srl_b32 v%d, v%d, 0x%x" % (T0, src + 2 * r, 8 * p))
                e("ml_and_b32 v%d, v%d, 0xff" % (T0, T0))
                if p < 2:
                    e("ml_shl_b32 v%d, v%d, 0x%x" % (T1, src + 2 * r + 1, 16 - 8 * p))
                elif p == 2:
                    e("ml_mov_b32 v%d, v%d" % (T1, src + 2 * r + 1))
                else:
                    e("ml_srl_b32 v%d, v%d, 0x8" % (T1, src + 2 * r + 1))
                e("ml_and_b32 v%d, v%d, 0xff0000" % (T1, T1))
                e("ml_or_b32 v%d, v%d, v%d" % (AT + r, T0, T1))
            use(p)

    for i, n in enumerate(names[:15]):
        e("ml_mov_v2s_b32 s%d, %s, 0x0" % (16 + i, IN[n]))
    e("ml_mov_v2s_b32 s40, %s, 0x0" % IN["q_lo"])
    e("ml_mov_v2s_b32 s41, %s, 0x0" % IN["q_hi"])
    e("ml_mov_b32 v%d, %s" % (T3, IN["q_off"]))
    e("ml_mov_b32 v%d, %s" % (LANE, IN["lane"]))
    e("sl_add_i32 s23, s23, 0xffffffff")
    e("sl_mov_b64 s[36:37], s[18:19]")
    for r, v in (
        (42, 0x40000000),
        (43, 0xFFFFFFFF),
        (44, 0xFF00FF),
        (45, 0xFF00FF),
        (46, 0x1000),
        (47, 0x400),
        (3, 0x1000504),
        (2, 0x2030001),
        (13, 0x800),
        (12, 0xC00),
    ):
        e("sl_mov_b32 s%d, 0x%x" % (r, v))
    e("ml_srl_b32 v%d, v%d, 0x4" % (LG, LANE))
    e("ml_shl_b32 v%d, v%d, 0x3" % (OFF, LANE))
    e("ml_and_b32 v%d, v%d, 0x8" % (T0, LANE))
    e("ml_shl_b32 v%d, v%d, 0x3" % (T0, T0))
    e("ml_shl_b32 v%d, v%d, 0x2" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (ROFF, T0, T1))
    e("ml_xor_b32 v%d, v%d, 0x10" % (X1, LANE))
    e("ml_xor_b32 v%d, v%d, 0x20" % (X2, LANE))
    # q[col][64 g + p + 4 k], k = x | lg << 1 | r << 3: one dword holds planes 2P and 2P + 1 at half x; bf16 -> fp16 once per program  # noqa: E501
    e("ml_shl_b32 v%d, v%d, 0x4" % (T0, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (T3, T3, T0))
    for g in range(2):
        for P in range(2):
            for r in range(2):
                for x in range(2):
                    e(
                        "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, noreg, #%d, ca"
                        % (
                            QR + 2 * (g * 4 + 2 * P + x) + r,
                            T3,
                            2 * (64 * g + 2 * P + 4 * (8 * r + x)),
                        )
                    )
    e("sl_wait vmcnt(0)")
    for g in range(2):
        for P in range(2):
            for r in range(2):
                d0, d1 = QR + 2 * (g * 4 + 2 * P) + r, QR + 2 * (g * 4 + 2 * P + 1) + r
                e("ml_shl_b32 v%d, v%d, 0x10" % (T0, d0))
                e("ml_shl_b32 v%d, v%d, 0x10" % (T2, d1))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d0, d0))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d1, d1))
                for x in (T0, T2, d0, d1):
                    e("ml_cvt_f16_f32 v%d, v%d" % (x, x))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (T3, d1, d0))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (d0, T2, T0))
                e("ml_mov_b32 v%d, v%d" % (d1, T3))
    e("ml_mov_b32 v%d, 0xff800000" % NINF)
    for i in list(range(36)) + list(range(Z4, Z4 + 4)) + [LL]:
        e("ml_mov_b32 v%d, 0x0" % i)
    e("ml_mov_b32 v%d, 0xff800000" % MM)
    e("ml_mov_b32 v%d, 0xff800000" % TH)
    e("ml_mov_b32 v%d, 0x10001" % ON)
    e("ml_mov_b32 v%d, 0x10001" % (ON + 1))
    for g, d in (
        (0, 36),
        (1, 40),
    ):  # plane sums of q by MMA, A = denormal ones (same unit as the nibbles)
        for p in range(4):
            mad(d, ON, QR + 2 * (g * 4 + p), d if p else Z4)
    e("ml_xor_b32 v%d, v36, 0x80000000" % QS0)
    e("ml_xor_b32 v%d, v40, 0x80000000" % QS1)
    e("ml_mov_b32 v%d, 0x800080" % ON)
    e("ml_mov_b32 v%d, 0x800080" % (ON + 1))
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrz .Lk14_done")
    e(".Lk14_loop:")
    e("sl_mull_u32 s9, s20, 0x4")
    e("sl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca")
    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s8, 0x2100")
    e("sl_add_i64 s[40:41], s[16:17], s[10:11]")
    if token:
        # K native lane owns k=lane&15 and token-pair=lane>>4.
        e("ml_and_b32 v115, v135, 0xf")
        e("ml_shl_b32 v115, v115, 0x2")
        e("ml_shl_b32 v109, v136, 0x9")
        e("ml_add_i32 v115, v115, v109")
        # Invert the V MMA inner-K bit permutation to its physical token.
        e("ml_srl_b32 v109, v135, 0x1")
        e("ml_and_b32 v109, v109, 0x3")
        e("ml_and_b32 v110, v135, 0x1")
        e("ml_shl_b32 v110, v110, 0x2")
        e("ml_or_b32 v109, v109, v110")
        e("ml_and_b32 v110, v135, 0x8")
        e("ml_or_b32 v109, v109, v110")
        e("ml_shl_b32 v109, v109, 0x8")
        e("ml_shl_b32 v110, v136, 0x3")
        e("ml_add_i32 v116, v109, v110")
    for base, bytebase in ((KR, 0), (VR, 4096)):
        for h in range(2):
            for g in range(2):
                for r in range(4):
                    if token:
                        offset = (
                            bytebase
                            + 128 * h
                            + 64 * g
                            + (
                                2048 * (r // 2) + 256 * (r % 2)
                                if base == KR
                                else 32 * (r // 2) + 4 * (r % 2)
                            )
                        )
                        addr = OFF if base == KR else ROFF
                    else:
                        offset = (
                            bytebase
                            + 2048 * h
                            + 1024 * g
                            + 512 * (r // 2)
                            + 4 * (r % 2)
                        )
                        addr = OFF
                    e("ml_add_i32 v%d, v%d, 0x%x" % (T2, addr, offset))
                    e(
                        "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, noreg, #0, ca"
                        % (base + 8 * h + 4 * g + r, T2)
                    )
    if token:
        # The scale headers keep their original native address image.
        e("ml_and_b32 v109, v135, 0x8")
        e("ml_shl_b32 v109, v109, 0x3")
        e("ml_shl_b32 v110, v136, 0x2")
        e("ml_add_i32 v116, v109, v110")
    for i in range(4):
        e("ml_add_i32 v%d, v%d, 0x%x" % (T2, ROFF, 8192 + 16 * i))
        e(
            "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, noreg, #0, ca"
            % (REC + i, T2)
        )
        e("ml_add_i32 v%d, v%d, 0x%x" % (T2, ROFF, 8320 + 16 * i))
        e(
            "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, noreg, #0, ca"
            % (REC + 4 + i, T2)
        )
    e("sl_wait vmcnt(0)")
    for h in range(2):
        for g in range(2):
            d = (DA if g == 0 else EA)[h]
            planes(
                KR + 8 * h + 4 * g,
                lambda p: mad(d, AT, QR + 2 * (g * 4 + p), d if p else Z4),
            )
    e("sl_mov_b64 tcr, s[44:45]")
    for i in range(4):
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, 44 + i))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, 48 + i))
    for i in range(4):
        x0, x1 = 36 + i, 40 + i
        e("ml_mov_b32 v%d, 0x43000000" % T0)  # 128.0
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x0, QS0, T0, x0))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x1, QS1, T0, x1))
        e("ml_add_f32 v%d, v%d, v%d" % (x0, x0, x1))
        e("ml_mul_f32 v%d, v%d, v%d" % (x0, x0, REC + i))
        e("ml_mov_b32 v%d, 0x4b800000" % T0)  # 2^24
        e("ml_mul_f32 v%d, v%d, v%d" % (x0, x0, T0))
        e("ml_mul_f32 v%d, s30, v%d" % (x0, x0))
        e("ml_mov_b32 v%d, v%d" % (x1, REC + 4 + i))
    e("sl_cmp_eq_u32 wcr, s20, s23")
    e("sl_cbr_wcrz .Lk14_nt")
    for i in range(
        4
    ):  # last page: tokens at or past rem are masked (score and V scale)
        e("ml_add_i32 v%d, v%d, 0x%x" % (T0, LG, 4 * i))
        e("ml_cmp_gt_i32 tcr, s22, v%d" % T0)
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, NINF))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, Z4))
    e(".Lk14_nt:")
    e("ml_max_f32 v%d, v36, v37" % T0)
    e("ml_max_f32 v%d, v%d, v38" % (T0, T0))
    e("ml_max_f32 v%d, v%d, v39" % (T0, T0))
    e("ml_cmp_gt_f32 tcr, v%d, v%d" % (T0, TH))
    e("sl_cbr_tcrnz .Lk14_slow, tcr")
    e(".Lk14_back:")
    for i in range(4):
        s, v = 36 + i, 40 + i
        e("ml_sub_f32 v%d, v%d, v%d" % (s, s, MM))
        e("ml_exp_f32 v%d, v%d" % (s, s))
        e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, s))
        e("ml_mul_f32 v%d, v%d, v%d" % (v, v, s))
        e("ml_mul_f32 v%d, v%d, 0x42800000" % (v, v))
        e("ml_cvt_f16_f32 v%d, v%d" % (v, v))
    e("ml_byte_permute_b32 v%d, v41, v40, s3" % PF)
    e("ml_byte_permute_b32 v%d, v43, v42, s3" % (PF + 1))
    mad(R, ON, PF, R)  # offset of the V codes: R = 8 sum P
    e("sl_mov_b64 tcr, s[44:45]")
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA, PF, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA + 1, PF + 1, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB, Z4, PF))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB + 1, Z4, PF + 1))
    for h in range(2):
        for g in range(2):
            planes(
                VR + 8 * h + 4 * g,
                lambda p: mad(A(g, p), AT, PA if h == 0 else PB, A(g, p)),
            )
    e("sl_add_i32 s20, s20, 0x1")
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrnz .Lk14_loop")
    e("sl_jump .Lk14_done")
    e(
        ".Lk14_slow:"
    )  # exact max over the 4 lanes of a column, rescale everything accumulated
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X1))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X2))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_max_f32 v%d, v%d, v%d" % (T1, MM, T0))
    e("ml_sub_f32 v%d, v%d, v%d" % (T2, MM, T1))
    e("ml_exp_f32 v%d, v%d" % (T2, T2))
    e("ml_mov_b32 v%d, v%d" % (MM, T1))
    e("ml_mov_b32 v%d, 0x%x" % (T3, struct.unpack("<I", struct.pack("<f", slack))[0]))
    e("ml_add_f32 v%d, v%d, v%d" % (TH, MM, T3))
    for i in list(range(36)) + [LL]:
        e("ml_mul_f32 v%d, v%d, v%d" % (i, i, T2))
    e("sl_jump .Lk14_back")
    e(".Lk14_done:")
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X1))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X2))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e(
        "ml_and_b32 v%d, v%d, 0xf" % (T0, LANE)
    )  # PO[col][4 c + p + 64 g], c = i << 2 | lg
    e("ml_shl_b32 v%d, v%d, 0x9" % (POFF, T0))
    e("ml_shl_b32 v%d, v%d, 0x4" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (POFF, POFF, T1))
    e("ml_shl_b32 v%d, v%d, 0x2" % (PMF, T0))
    e("sl_mov_b64 s[40:41], s[24:25]")
    e(
        "ml_mov_b32 v%d, 0x48800000" % T3
    )  # 2^18: the nibble unit 2^-24 times the 64 carried by P
    for g in range(2):
        for p in range(4):
            for i in range(4):
                e("ml_sub_f32 v%d, v%d, v%d" % (T1, A(g, p) + i, R + i))
                e("ml_mul_f32 v%d, v%d, v%d" % (T1, T1, T3))
                e(
                    "ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #%d, wb"
                    % (T1, POFF, 256 * g + 64 * i + 4 * p)
                )
    e("sl_mov_b64 s[40:41], s[26:27]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (MM, PMF))
    e("sl_mov_b64 s[40:41], s[28:29]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (LL, PMF))
    return ";\n".join(L) + ";\n"


# Frozen E098 v14 generator, register-renamed to share the window image.
def _cold_remapped(slack=6.0):
    """Text of the page loop of one decode row (one lane block of 64 x 16 x 16). The page image above is the operand
    layout of
    ml_matrix_mad_f32_f16_m16n16k16 (D = A x B + C; A[m, k]: lane k + 16 ((m >> 1) & 3), half m & 1, reg m >> 3;
    B[k, n]: lane
    n + 16 ((k >> 1) & 3), half k & 1, reg k >> 3; D[m, n]: lane n + 16 (m & 3), reg m >> 2), so the loop has no
    layout conversion,
    no shared memory, no shuffle and no barrier. A raw nibble is a valid fp16 denormal (n * 2^-24). Softmax is lazy:
    the running
    max moves only when a score passes it by `slack` (log2 units), in the cold path. E040 attempt 24.
    """
    import struct

    L = []
    e = L.append
    names = [
        "pg_lo",
        "pg_hi",
        "tab_lo",
        "tab_hi",
        "lo",
        "hi",
        "rem",
        "npg",
        "po_lo",
        "po_hi",
        "pm_lo",
        "pm_hi",
        "pl_lo",
        "pl_hi",
        "qk",
        "lane",
        "q_lo",
        "q_hi",
        "q_off",
    ]
    IN = {n: "$%d" % (i + 2) for i, n in enumerate(names)}

    def A(g, p):  # output accumulator tuple
        return 4 * (g * 4 + p)

    R, DA, EA, Z4, REC, KR, VR, AT = 32, (36, 44), (40, 48), 52, 56, 64, 80, 96
    PA, PB, PF, LL, MM, TH, QS0, QS1, T0, T1, T2, T3, ON = (
        98,
        100,
        102,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        112,
        113,
    )
    OFF, ROFF, X1, X2, QR, LANE, LG, NINF, POFF, PMF = (
        115,
        116,
        117,
        118,
        119,
        135,
        136,
        137,
        138,
        139,
    )

    def t2(b):
        return "v[%d:%d]" % (b, b + 1)

    def t4(b):
        return "v[%d:%d]" % (b, b + 3)

    def mad(d, a, b, c):
        e(
            "ml_matrix_mad_f32_f16_m16n16k16 %s, %s, %s, %s"
            % (t4(d), t2(a), t2(b), t4(c))
        )

    def planes(
        src, use
    ):  # nibble planes of a 2-register tile; the byte swap serves planes 1 and 2
        e("ml_byte_permute_b32 v%d, v%d, v%d, s2" % (T0, src, src))
        e("ml_byte_permute_b32 v%d, v%d, v%d, s2" % (T1, src + 1, src + 1))
        for p, (op, x, y, k) in enumerate(
            (
                ("ml_and_b32", src, src + 1, "0xf000f"),
                ("ml_pk_srl_b16", T0, T1, "0xc000c"),
                ("ml_and_b32", T0, T1, "0xf000f"),
                ("ml_pk_srl_b16", src, src + 1, "0xc000c"),
            )
        ):
            e("%s v%d, v%d, %s" % (op, AT, x, k))
            e("%s v%d, v%d, %s" % (op, AT + 1, y, k))
            use(p)

    for i, n in enumerate(names[:15]):
        e("ml_mov_v2s_b32 s%d, %s, 0x0" % (16 + i, IN[n]))
    e("ml_mov_v2s_b32 s40, %s, 0x0" % IN["q_lo"])
    e("ml_mov_v2s_b32 s41, %s, 0x0" % IN["q_hi"])
    e("ml_mov_b32 v%d, %s" % (T3, IN["q_off"]))
    e("ml_mov_b32 v%d, %s" % (LANE, IN["lane"]))
    e("sl_add_i32 s23, s23, 0xffffffff")
    e("sl_mov_b64 s[36:37], s[18:19]")
    for r, v in (
        (42, 0x40000000),
        (43, 0xFFFFFFFF),
        (44, 0xFF00FF),
        (45, 0xFF00FF),
        (46, 0x1000),
        (47, 0x400),
        (3, 0x1000504),
        (2, 0x2030001),
        (13, 0x800),
        (12, 0xC00),
    ):
        e("sl_mov_b32 s%d, 0x%x" % (r, v))
    e("ml_srl_b32 v%d, v%d, 0x4" % (LG, LANE))
    e("ml_shl_b32 v%d, v%d, 0x2" % (OFF, LANE))
    e("ml_and_b32 v%d, v%d, 0x8" % (T0, LANE))
    e("ml_shl_b32 v%d, v%d, 0x3" % (T0, T0))
    e("ml_shl_b32 v%d, v%d, 0x2" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (ROFF, T0, T1))
    e("ml_xor_b32 v%d, v%d, 0x10" % (X1, LANE))
    e("ml_xor_b32 v%d, v%d, 0x20" % (X2, LANE))
    # q[col][64 g + p + 4 k], k = x | lg << 1 | r << 3: one dword holds planes 2P and 2P + 1 at half x; bf16 -> fp16 once per program  # noqa: E501
    e("ml_shl_b32 v%d, v%d, 0x4" % (T0, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (T3, T3, T0))
    for g in range(2):
        for P in range(2):
            for r in range(2):
                for x in range(2):
                    e(
                        "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, noreg, #%d, ca"
                        % (
                            QR + 2 * (g * 4 + 2 * P + x) + r,
                            T3,
                            2 * (64 * g + 2 * P + 4 * (8 * r + x)),
                        )
                    )
    e("sl_wait vmcnt(0)")
    for g in range(2):
        for P in range(2):
            for r in range(2):
                d0, d1 = QR + 2 * (g * 4 + 2 * P) + r, QR + 2 * (g * 4 + 2 * P + 1) + r
                e("ml_shl_b32 v%d, v%d, 0x10" % (T0, d0))
                e("ml_shl_b32 v%d, v%d, 0x10" % (T2, d1))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d0, d0))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d1, d1))
                for x in (T0, T2, d0, d1):
                    e("ml_cvt_f16_f32 v%d, v%d" % (x, x))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (T3, d1, d0))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (d0, T2, T0))
                e("ml_mov_b32 v%d, v%d" % (d1, T3))
    e("ml_mov_b32 v%d, 0xff800000" % NINF)
    for i in list(range(36)) + list(range(Z4, Z4 + 4)) + [LL]:
        e("ml_mov_b32 v%d, 0x0" % i)
    e("ml_mov_b32 v%d, 0xff800000" % MM)
    e("ml_mov_b32 v%d, 0xff800000" % TH)
    e("ml_mov_b32 v%d, 0x10001" % ON)
    e("ml_mov_b32 v%d, 0x10001" % (ON + 1))
    for g, d in (
        (0, 36),
        (1, 40),
    ):  # plane sums of q by MMA, A = denormal ones (same unit as the nibbles)
        for p in range(4):
            mad(d, ON, QR + 2 * (g * 4 + p), d if p else Z4)
    e("ml_xor_b32 v%d, v36, 0x80000000" % QS0)
    e("ml_xor_b32 v%d, v40, 0x80000000" % QS1)
    e("ml_mov_b32 v%d, 0x80008" % ON)
    e("ml_mov_b32 v%d, 0x80008" % (ON + 1))
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrz .Lk14_done")
    e(".Lk14_loop:")
    e("sl_mull_u32 s9, s20, 0x4")
    e("sl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca")
    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s8, 0x1080")
    e("sl_add_i64 s[40:41], s[16:17], s[10:11]")
    SO = ("noreg", "s47", "s13", "s12")
    for i in range(8):
        e(
            "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca"
            % (KR + i, OFF, SO[i // 4], 256 * (i % 4))
        )
    for i in range(8):
        e(
            "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca"
            % (VR + i, OFF, SO[2 + i // 4], 256 * (i % 4))
        )
    for i in range(4):
        e(
            "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s46, #%d, ca"
            % (REC + i, ROFF, 16 * i)
        )
    e("sl_wait vmcnt(0)")
    for h in range(2):
        for g in range(2):
            d = (DA if g == 0 else EA)[h]
            planes(
                KR + 4 * h + 2 * g,
                lambda p: mad(d, AT, QR + 2 * (g * 4 + p), d if p else Z4),
            )
    e("sl_mov_b64 tcr, s[44:45]")
    for i in range(4):
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, 44 + i))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, 48 + i))
    for i in range(4):  # score [t = lg + 4 i, col] and V scale per record dword
        r, x0, x1 = REC + i, 36 + i, 40 + i
        e("ml_bfe2_b32 v%d, v%d, 0x90" % (T0, r))
        e("ml_cvt_f32_u32 v%d, v%d" % (T0, T0))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x0, QS0, T0, x0))
        e("ml_bfe2_b32 v%d, v%d, 0x94" % (T0, r))
        e("ml_cvt_f32_u32 v%d, v%d" % (T0, T0))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x1, QS1, T0, x1))
        e("ml_shl_b32 v%d, v%d, 0x7" % (T0, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (T0, T0))
        e("ml_cvt_f32_f16 v%d, v%d" % (T0, T0))
        e("ml_srl_b32 v%d, v%d, 0x1" % (T1, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (T1, T1))
        e("ml_cvt_f32_f16 v%d, v%d" % (T1, T1))
        e("ml_mul_f32 v%d, v%d, v%d" % (x1, x1, T1))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x0, T0, x0, x1))
        e("ml_mul_f32 v%d, s30, v%d" % (x0, x0))
        e("ml_srl_b32 v%d, v%d, 0x11" % (x1, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (x1, x1))
        e("ml_cvt_f32_f16 v%d, v%d" % (x1, x1))
    e("sl_cmp_eq_u32 wcr, s20, s23")
    e("sl_cbr_wcrz .Lk14_nt")
    for i in range(
        4
    ):  # last page: tokens at or past rem are masked (score and V scale)
        e("ml_add_i32 v%d, v%d, 0x%x" % (T0, LG, 4 * i))
        e("ml_cmp_gt_i32 tcr, s22, v%d" % T0)
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, NINF))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, Z4))
    e(".Lk14_nt:")
    e("ml_max_f32 v%d, v36, v37" % T0)
    e("ml_max_f32 v%d, v%d, v38" % (T0, T0))
    e("ml_max_f32 v%d, v%d, v39" % (T0, T0))
    e("ml_cmp_gt_f32 tcr, v%d, v%d" % (T0, TH))
    e("sl_cbr_tcrnz .Lk14_slow, tcr")
    e(".Lk14_back:")
    for i in range(4):
        s, v = 36 + i, 40 + i
        e("ml_sub_f32 v%d, v%d, v%d" % (s, s, MM))
        e("ml_exp_f32 v%d, v%d" % (s, s))
        e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, s))
        e("ml_mul_f32 v%d, v%d, v%d" % (v, v, s))
        e("ml_mul_f32 v%d, v%d, 0x42800000" % (v, v))
        e("ml_cvt_f16_f32 v%d, v%d" % (v, v))
    e("ml_byte_permute_b32 v%d, v41, v40, s3" % PF)
    e("ml_byte_permute_b32 v%d, v43, v42, s3" % (PF + 1))
    mad(R, ON, PF, R)  # offset of the V codes: R = 8 sum P
    e("sl_mov_b64 tcr, s[44:45]")
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA, PF, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA + 1, PF + 1, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB, Z4, PF))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB + 1, Z4, PF + 1))
    for h in range(2):
        for g in range(2):
            planes(
                VR + 4 * h + 2 * g,
                lambda p: mad(A(g, p), AT, PA if h == 0 else PB, A(g, p)),
            )
    e("sl_add_i32 s20, s20, 0x1")
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrnz .Lk14_loop")
    e("sl_jump .Lk14_done")
    e(
        ".Lk14_slow:"
    )  # exact max over the 4 lanes of a column, rescale everything accumulated
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X1))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X2))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_max_f32 v%d, v%d, v%d" % (T1, MM, T0))
    e("ml_sub_f32 v%d, v%d, v%d" % (T2, MM, T1))
    e("ml_exp_f32 v%d, v%d" % (T2, T2))
    e("ml_mov_b32 v%d, v%d" % (MM, T1))
    e("ml_mov_b32 v%d, 0x%x" % (T3, struct.unpack("<I", struct.pack("<f", slack))[0]))
    e("ml_add_f32 v%d, v%d, v%d" % (TH, MM, T3))
    for i in list(range(36)) + [LL]:
        e("ml_mul_f32 v%d, v%d, v%d" % (i, i, T2))
    e("sl_jump .Lk14_back")
    e(".Lk14_done:")
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X1))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X2))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e(
        "ml_and_b32 v%d, v%d, 0xf" % (T0, LANE)
    )  # PO[col][4 c + p + 64 g], c = i << 2 | lg
    e("ml_shl_b32 v%d, v%d, 0x9" % (POFF, T0))
    e("ml_shl_b32 v%d, v%d, 0x4" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (POFF, POFF, T1))
    e("ml_shl_b32 v%d, v%d, 0x2" % (PMF, T0))
    e("sl_mov_b64 s[40:41], s[24:25]")
    e(
        "ml_mov_b32 v%d, 0x48800000" % T3
    )  # 2^18: the nibble unit 2^-24 times the 64 carried by P
    for g in range(2):
        for p in range(4):
            for i in range(4):
                e("ml_sub_f32 v%d, v%d, v%d" % (T1, A(g, p) + i, R + i))
                e("ml_mul_f32 v%d, v%d, v%d" % (T1, T1, T3))
                e(
                    "ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #%d, wb"
                    % (T1, POFF, 256 * g + 64 * i + 4 * p)
                )
    e("sl_mov_b64 s[40:41], s[26:27]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (MM, PMF))
    e("sl_mov_b64 s[40:41], s[28:29]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (LL, PMF))
    return ";\n".join(L) + ";\n"


# Frozen E098 V2 loop, with the same register renaming.
def _cold_remapped_v2(slack=6.0):
    """Text of the page loop of one decode row (one lane block of 64 x 16 x 16). The page image above is the operand
    layout of
    ml_matrix_mad_f32_f16_m16n16k16 (D = A x B + C; A[m, k]: lane k + 16 ((m >> 1) & 3), half m & 1, reg m >> 3;
    B[k, n]: lane
    n + 16 ((k >> 1) & 3), half k & 1, reg k >> 3; D[m, n]: lane n + 16 (m & 3), reg m >> 2), so the loop has no
    layout conversion,
    no shared memory, no shuffle and no barrier. A raw nibble is a valid fp16 denormal (n * 2^-24). Softmax is lazy:
    the running
    max moves only when a score passes it by `slack` (log2 units), in the cold path. E040 attempt 24.
    """
    import struct

    L = []
    e = L.append
    names = [
        "pg_lo",
        "pg_hi",
        "tab_lo",
        "tab_hi",
        "lo",
        "hi",
        "rem",
        "npg",
        "po_lo",
        "po_hi",
        "pm_lo",
        "pm_hi",
        "pl_lo",
        "pl_hi",
        "qk",
        "lane",
        "q_lo",
        "q_hi",
        "q_off",
    ]
    IN = {n: "$%d" % (i + 2) for i, n in enumerate(names)}

    def A(g, p):  # output accumulator tuple
        return 4 * (g * 4 + p)

    R, DA, EA, Z4, REC, KR, VR, AT = 32, (36, 44), (40, 48), 52, 56, 64, 80, 96
    PA, PB, PF, LL, MM, TH, QS0, QS1, T0, T1, T2, T3, ON = (
        98,
        100,
        102,
        104,
        105,
        106,
        107,
        108,
        109,
        110,
        111,
        112,
        113,
    )
    OFF, ROFF, X1, X2, QR, LANE, LG, NINF, POFF, PMF = (
        115,
        116,
        117,
        118,
        119,
        135,
        136,
        137,
        138,
        139,
    )

    def t2(b):
        return "v[%d:%d]" % (b, b + 1)

    def t4(b):
        return "v[%d:%d]" % (b, b + 3)

    def mad(d, a, b, c):
        e(
            "ml_matrix_mad_f32_f16_m16n16k16 %s, %s, %s, %s"
            % (t4(d), t2(a), t2(b), t4(c))
        )

    def planes(
        src, use
    ):  # nibble planes of a 2-register tile; the byte swap serves planes 1 and 2
        e("ml_byte_permute_b32 v%d, v%d, v%d, s2" % (T0, src, src))
        e("ml_byte_permute_b32 v%d, v%d, v%d, s2" % (T1, src + 1, src + 1))
        for p, (op, x, y, k) in enumerate(
            (
                ("ml_and_b32", src, src + 1, "0xf000f"),
                ("ml_pk_srl_b16", T0, T1, "0xc000c"),
                ("ml_and_b32", T0, T1, "0xf000f"),
                ("ml_pk_srl_b16", src, src + 1, "0xc000c"),
            )
        ):
            e("%s v%d, v%d, %s" % (op, AT, x, k))
            e("%s v%d, v%d, %s" % (op, AT + 1, y, k))
            use(p)

    for i, n in enumerate(names[:15]):
        e("ml_mov_v2s_b32 s%d, %s, 0x0" % (16 + i, IN[n]))
    e("ml_mov_v2s_b32 s40, %s, 0x0" % IN["q_lo"])
    e("ml_mov_v2s_b32 s41, %s, 0x0" % IN["q_hi"])
    e("ml_mov_b32 v%d, %s" % (T3, IN["q_off"]))
    e("ml_mov_b32 v%d, %s" % (LANE, IN["lane"]))
    e("sl_add_i32 s23, s23, 0xffffffff")
    e("sl_mov_b64 s[36:37], s[18:19]")
    for r, v in (
        (42, 0x40000000),
        (43, 0xFFFFFFFF),
        (44, 0xFF00FF),
        (45, 0xFF00FF),
        (46, 0x1000),
        (47, 0x400),
        (3, 0x1000504),
        (2, 0x2030001),
        (13, 0x800),
        (12, 0xC00),
    ):
        e("sl_mov_b32 s%d, 0x%x" % (r, v))
    e("ml_srl_b32 v%d, v%d, 0x4" % (LG, LANE))
    e("ml_shl_b32 v%d, v%d, 0x2" % (OFF, LANE))
    e("ml_and_b32 v%d, v%d, 0x8" % (T0, LANE))
    e("ml_shl_b32 v%d, v%d, 0x3" % (T0, T0))
    e("ml_shl_b32 v%d, v%d, 0x2" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (ROFF, T0, T1))
    e("ml_xor_b32 v%d, v%d, 0x10" % (X1, LANE))
    e("ml_xor_b32 v%d, v%d, 0x20" % (X2, LANE))
    # q[col][64 g + p + 4 k], k = x | lg << 1 | r << 3: one dword holds planes 2P and 2P + 1 at half x; bf16 -> fp16 once per program  # noqa: E501
    e("ml_shl_b32 v%d, v%d, 0x4" % (T0, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (T3, T3, T0))
    for g in range(2):
        for P in range(2):
            for r in range(2):
                for x in range(2):
                    e(
                        "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, noreg, #%d, ca"
                        % (
                            QR + 2 * (g * 4 + 2 * P + x) + r,
                            T3,
                            2 * (64 * g + 2 * P + 4 * (8 * r + x)),
                        )
                    )
    e("sl_wait vmcnt(0)")
    for g in range(2):
        for P in range(2):
            for r in range(2):
                d0, d1 = QR + 2 * (g * 4 + 2 * P) + r, QR + 2 * (g * 4 + 2 * P + 1) + r
                e("ml_shl_b32 v%d, v%d, 0x10" % (T0, d0))
                e("ml_shl_b32 v%d, v%d, 0x10" % (T2, d1))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d0, d0))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d1, d1))
                for x in (T0, T2, d0, d1):
                    e("ml_cvt_f16_f32 v%d, v%d" % (x, x))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (T3, d1, d0))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (d0, T2, T0))
                e("ml_mov_b32 v%d, v%d" % (d1, T3))
    e("ml_mov_b32 v%d, 0xff800000" % NINF)
    for i in list(range(36)) + list(range(Z4, Z4 + 4)) + [LL]:
        e("ml_mov_b32 v%d, 0x0" % i)
    e("ml_mov_b32 v%d, 0xff800000" % MM)
    e("ml_mov_b32 v%d, 0xff800000" % TH)
    e("ml_mov_b32 v%d, 0x10001" % ON)
    e("ml_mov_b32 v%d, 0x10001" % (ON + 1))
    for g, d in (
        (0, 36),
        (1, 40),
    ):  # plane sums of q by MMA, A = denormal ones (same unit as the nibbles)
        for p in range(4):
            mad(d, ON, QR + 2 * (g * 4 + p), d if p else Z4)
    e("ml_xor_b32 v%d, v36, 0x80000000" % QS0)
    e("ml_xor_b32 v%d, v40, 0x80000000" % QS1)
    e("ml_mov_b32 v%d, 0x10001" % ON)
    e("ml_mov_b32 v%d, 0x10001" % (ON + 1))
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrz .Lk14_done")
    e("sl_mull_u32 s9, s20, 0x4")
    e("sl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca")
    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s8, 0x1080")
    e("sl_add_i64 s[32:33], s[16:17], s[10:11]")
    e("sl_mov_b32 s34, 0x40000000")
    e("sl_mov_b32 s35, 0xffffffff")
    SO = ("noreg", "s47", "s13", "s12")
    for i in range(8):
        e(
            "ml_lsa_load_dword v%d, s[32:35], unsigned v%d, %s, #%d, ca"
            % (KR + i, OFF, SO[i // 4], 256 * (i % 4))
        )
    e(".Lk14_loop:")
    e("sl_mov_b64 s[40:41], s[32:33]")
    for i in range(4):
        e(
            "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s46, #%d, ca"
            % (REC + i, ROFF, 16 * i)
        )
    for i in range(4):
        e(
            "ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s13, #%d, ca"
            % (VR + i, OFF, 512 * (i // 2) + 256 * (i % 2))
        )
    e("sl_add_i32 s9, s20, 0x1")
    e("sl_cmp_lt_i32 wcr, s9, s21")
    e("sl_cbr_wcrz .Lk15_nn")
    e("sl_mull_u32 s9, s9, 0x4")
    e("sl_lsa_load_b32x1 s31, s[36:37], s9, #0, ca")
    e("sl_jump .Lk15_nx")
    e(".Lk15_nn:")
    e("sl_mov_b32 s31, s8")
    e(".Lk15_nx:")
    for h in range(2):
        e("sl_wait vmcnt(%d)" % (12 - 4 * h))
        for g in range(2):
            d = (DA if g == 0 else EA)[h]
            planes(
                KR + 4 * h + 2 * g,
                lambda p: mad(d, AT, QR + 2 * (g * 4 + p), d if p else Z4),
            )
    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s31, 0x1080")
    e("sl_add_i64 s[32:33], s[16:17], s[10:11]")
    e("sl_mov_b32 s8, s31")
    for i in range(8):
        e(
            "ml_lsa_load_dword v%d, s[32:35], unsigned v%d, %s, #%d, ca"
            % (KR + i, OFF, SO[i // 4], 256 * (i % 4))
        )
    e("sl_wait vmcnt(12)")
    e("sl_mov_b64 tcr, s[44:45]")
    for i in range(4):
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, 44 + i))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, 48 + i))
    for i in range(4):  # score [t = lg + 4 i, col] and V scale per record dword
        r, x0, x1 = REC + i, 36 + i, 40 + i
        e("ml_bfe2_b32 v%d, v%d, 0x90" % (T0, r))
        e("ml_cvt_f32_u32 v%d, v%d" % (T0, T0))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x0, QS0, T0, x0))
        e("ml_bfe2_b32 v%d, v%d, 0x94" % (T0, r))
        e("ml_cvt_f32_u32 v%d, v%d" % (T0, T0))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x1, QS1, T0, x1))
        e("ml_shl_b32 v%d, v%d, 0x7" % (T0, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (T0, T0))
        e("ml_cvt_f32_f16 v%d, v%d" % (T0, T0))
        e("ml_srl_b32 v%d, v%d, 0x1" % (T1, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (T1, T1))
        e("ml_cvt_f32_f16 v%d, v%d" % (T1, T1))
        e("ml_mul_f32 v%d, v%d, v%d" % (x1, x1, T1))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x0, T0, x0, x1))
        e("ml_mul_f32 v%d, s30, v%d" % (x0, x0))
        e("ml_srl_b32 v%d, v%d, 0x11" % (x1, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (x1, x1))
        e("ml_cvt_f32_f16 v%d, v%d" % (x1, x1))
    e("sl_cmp_eq_u32 wcr, s20, s23")
    e("sl_cbr_wcrz .Lk14_nt")
    for i in range(
        4
    ):  # last page: tokens at or past rem are masked (score and V scale)
        e("ml_add_i32 v%d, v%d, 0x%x" % (T0, LG, 4 * i))
        e("ml_cmp_gt_i32 tcr, s22, v%d" % T0)
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, NINF))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, Z4))
    e(".Lk14_nt:")
    e("ml_max_f32 v%d, v36, v37" % T0)
    e("ml_max_f32 v%d, v%d, v38" % (T0, T0))
    e("ml_max_f32 v%d, v%d, v39" % (T0, T0))
    e("ml_cmp_gt_f32 tcr, v%d, v%d" % (T0, TH))
    e("sl_cbr_tcrnz .Lk14_slow, tcr")
    e(".Lk14_back:")
    for i in range(4):
        s, v = 36 + i, 40 + i
        e("ml_sub_f32 v%d, v%d, v%d" % (s, s, MM))
        e("ml_exp_f32 v%d, v%d" % (s, s))
        e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, s))
        e("ml_mul_f32 v%d, v%d, v%d" % (v, v, s))
        e("ml_mul_f32 v%d, v%d, 0x42800000" % (v, v))
        e("ml_cvt_f16_f32 v%d, v%d" % (v, v))
    e("ml_byte_permute_b32 v%d, v41, v40, s3" % PF)
    e("ml_byte_permute_b32 v%d, v43, v42, s3" % (PF + 1))
    mad(R, ON, PF, R)  # offset of the V codes: R = 8 sum P
    e("sl_mov_b64 tcr, s[44:45]")
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA, PF, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA + 1, PF + 1, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB, Z4, PF))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB + 1, Z4, PF + 1))

    def planes8(
        src, use
    ):  # fields 0..4 sit in the f16 mantissa: and-only, value code * 4^p8 * 2^-24; fields 5..7 are shifted down to bit 0  # noqa: E501
        for p8 in range(8):
            if p8 <= 4:
                k = "0x%x" % (((3 << (2 * p8)) << 16) | (3 << (2 * p8)))
                e("ml_and_b32 v%d, v%d, %s" % (AT, src, k))
                e("ml_and_b32 v%d, v%d, %s" % (AT + 1, src + 1, k))
            else:
                if p8 == 5:
                    e("ml_pk_srl_b16 v%d, v%d, 0xa000a" % (T0, src))
                    e("ml_pk_srl_b16 v%d, v%d, 0xa000a" % (T1, src + 1))
                k = "0x%x" % (((3 << (2 * (p8 - 5))) << 16) | (3 << (2 * (p8 - 5))))
                e("ml_and_b32 v%d, v%d, %s" % (AT, T0, k))
                e("ml_and_b32 v%d, v%d, %s" % (AT + 1, T1, k))
            use(p8)

    for h in range(2):
        e("sl_wait vmcnt(%d)" % (10 - 2 * h))
        planes8(
            VR + 2 * h,
            lambda p8: mad(
                A(p8 // 4, p8 % 4), AT, PA if h == 0 else PB, A(p8 // 4, p8 % 4)
            ),
        )
    e("sl_add_i32 s20, s20, 0x1")
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrnz .Lk14_loop")
    e("sl_jump .Lk14_done")
    e(
        ".Lk14_slow:"
    )  # exact max over the 4 lanes of a column, rescale everything accumulated
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X1))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X2))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_max_f32 v%d, v%d, v%d" % (T1, MM, T0))
    e("ml_sub_f32 v%d, v%d, v%d" % (T2, MM, T1))
    e("ml_exp_f32 v%d, v%d" % (T2, T2))
    e("ml_mov_b32 v%d, v%d" % (MM, T1))
    e("ml_mov_b32 v%d, 0x%x" % (T3, struct.unpack("<I", struct.pack("<f", slack))[0]))
    e("ml_add_f32 v%d, v%d, v%d" % (TH, MM, T3))
    for i in list(range(36)) + [LL]:
        e("ml_mul_f32 v%d, v%d, v%d" % (i, i, T2))
    e("sl_jump .Lk14_back")
    e(".Lk14_done:")
    e("sl_wait vmcnt(0)")
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X1))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X2))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e(
        "ml_and_b32 v%d, v%d, 0xf" % (T0, LANE)
    )  # PO[col][4 c + p + 64 g], c = i << 2 | lg
    e("ml_shl_b32 v%d, v%d, 0x9" % (POFF, T0))
    e("ml_shl_b32 v%d, v%d, 0x4" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (POFF, POFF, T1))
    e("ml_shl_b32 v%d, v%d, 0x2" % (PMF, T0))
    e("sl_mov_b64 s[40:41], s[24:25]")
    e(
        "ml_mov_b32 v%d, 0x48800000" % T3
    )  # 2^18: the nibble unit 2^-24 times the 64 carried by P
    for g in range(2):
        for p in range(4):
            for i in range(4):
                p8 = 4 * g + p
                e(
                    "ml_mul_f32 v%d, v%d, 0x%08x"
                    % (
                        T0,
                        R + i,
                        struct.unpack(
                            "<I",
                            struct.pack("<f", 1.5 * 4.0 ** (p8 if p8 <= 4 else p8 - 5)),
                        )[0],
                    )
                )
                e("ml_sub_f32 v%d, v%d, v%d" % (T1, A(g, p) + i, T0))
                e(
                    "ml_mul_f32 v%d, v%d, 0x%08x"
                    % (
                        T1,
                        T1,
                        struct.unpack(
                            "<I",
                            struct.pack(
                                "<f", 2.0 ** (18 - 2 * (p8 if p8 <= 4 else p8 - 5))
                            ),
                        )[0],
                    )
                )
                e(
                    "ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #%d, wb"
                    % (T1, POFF, 256 * g + 64 * i + 4 * p)
                )
    e("sl_mov_b64 s[40:41], s[26:27]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (MM, PMF))
    e("sl_mov_b64 s[40:41], s[28:29]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (LL, PMF))
    return ";\n".join(L) + ";\n"


def _fused_asm(v2=False, token=False):
    import struct

    cold = _cold_remapped_v2() if v2 else _cold_remapped()
    prefix = cold[: cold.index(".Lk14_done:")] + ".Lk14_done:;\nsl_wait vmcnt(0);\n"
    prefix = prefix.replace(".Lk14_", ".Lc14_")
    saved = "".join(f"ml_mov_v2s_b32 s{48+i}, ${21+i}, 0x0;\n" for i in range(6))
    transition = []
    # Correct the old nibble offset without normalizing or writing O; all O
    # values remain in the common denormal*64 accumulator unit.
    for r in range(32):
        if v2:
            plane = r // 4
            exponent = plane if plane <= 4 else plane - 5
            coefficient = struct.unpack("<I", struct.pack("<f", 1.5 * 4.0**exponent))[0]
            inv = struct.unpack("<I", struct.pack("<f", 4.0 ** (-exponent)))[0]
            transition.append(f"ml_mul_f32 v109, v{32+r%4}, 0x{coefficient:08x}")
            transition.append(f"ml_sub_f32 v{r}, v{r}, v109")
            transition.append(f"ml_mul_f32 v{r}, v{r}, 0x{inv:08x}")
        else:
            transition.append(f"ml_sub_f32 v{r}, v{r}, v{32+r%4}")
    for r in range(32, 36):
        transition.append(f"ml_mov_b32 v{r}, 0x0")
    transition += [
        "sl_mov_b64 s[16:17], s[48:49]",
        "sl_mov_b64 s[36:37], s[50:51]",
        "sl_mov_b32 s20, s52",
        "sl_mov_b32 s21, s53",
        "sl_mov_b32 s22, 0x10",
        "sl_mov_b32 s23, 0x7",
        "ml_mov_b32 v113, 0x800080",
        "ml_mov_b32 v114, 0x800080",
        "ml_mov_b32 v109, s30",
        "ml_mul_f32 v109, v109, 0x33800000",
        "ml_mov_v2s_b32 s30, v109, 0x0",
        "ml_shl_b32 v115, v135, 0x3",
    ]
    window = _window_asm(token=token)
    suffix = window[window.index(".Lk14_loop:") :]
    return saved + prefix + ";\n".join(transition) + ";\n" + suffix


from ._kv_pipeline import pipeline as _pipeline  # noqa: E402

_COLD_CONTROL = _cold_remapped


def _cold_remapped(slack=6.0):
    return _pipeline(_COLD_CONTROL(slack))


_ASM = tl.constexpr(_window_asm())
_CONS = tl.constexpr("={v139},={s47}," + ",".join(["r"] * 19))
_FUSED_ASM = tl.constexpr(_fused_asm())
_FUSED2_ASM = tl.constexpr(_fused_asm(True))
_FUSED_CONS = tl.constexpr("={v139},={s53}," + ",".join(["r"] * 25))


def _tagged_asm(v2=False, token=False, split_meta=False, skip_empty=False):
    text = _fused_asm(v2, token=token)
    where = text.index(".Lk14_loop:")
    prefix, suffix = text[:where], text[where:]
    save = "".join(f"ml_mov_v2s_b32 s{54+i}, ${27+i}, 0x0;\n" for i in range(4))
    setup = (
        "sl_mov_b64 s[48:49], s[54:55];\nsl_mov_b32 s50, 0x40000000;\n"
        "sl_mov_b32 s51, 0xffffffff;\n"
    )
    # Physical ring pages are implicit0..7; no page-table load for hot data.
    old = (
        "sl_mull_u32 s9, s20, 0x4;\nsl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca;\n"
        "sl_wait smcnt(0);\n"
    )
    assert suffix.count(old) == 1
    suffix = suffix.replace(old, "sl_mov_b32 s8, s20;\n")
    point = "sl_add_i64 s[40:41], s[16:17], s[10:11];\n"
    loads = [
        "sl_shl_b32 s54, s20, 0x4",
        "ml_add_i32 v111, s54, v136",
        "ml_shl_b32 v111, v111, 0x2",
    ]
    loads += [
        f"ml_lsa_load_dword v{140+i}, s[48:51], unsigned v111, noreg, #{16*i}, ca"
        for i in range(4)
    ]
    suffix = suffix.replace(point, point + ";\n".join(loads) + ";\n", 1)
    masks = []
    for i in range(4):
        masks += [
            f"ml_cmp_gt_i32 tcr, s56, v{140+i}",
            f"ml_csel_b32 v{36+i}, v137, v{36+i}, tcr",
            f"ml_csel_b32 v{40+i}, v52, v{40+i}, tcr",
            f"ml_cmp_gt_i32 tcr, s57, v{140+i}",
            f"ml_csel_b32 v{36+i}, v{36+i}, v137, tcr",
            f"ml_csel_b32 v{40+i}, v{40+i}, v52, tcr",
        ]
        oldexp = f"ml_sub_f32 v{36+i}, v{36+i}, v105;\nml_exp_f32 v{36+i}, v{36+i};"
        newexp = (
            f"ml_cmp_gt_f32 tcr, v{36+i}, v137;\n"
            + oldexp
            + f"\nml_csel_b32 v{36+i}, v{36+i}, v52, tcr;"
        )
        assert suffix.count(oldexp) == 1
        suffix = suffix.replace(oldexp, newexp)
    suffix = suffix.replace(
        ".Lk14_nt:;\n", ".Lk14_nt:;\n" + ";\n".join(masks) + ";\n", 1
    )
    if split_meta:
        # The former hot-page-table pointer is free in the implicit ring loop.
        # Reuse it as the separate128KiB scale buffer without more operands.
        setup += "sl_mov_b32 s38, 0x40000000;\nsl_mov_b32 s39, 0xffffffff;\n"
        suffix = suffix.replace(
            "sl_mul_i64_i32 s[10:11], s8, 0x2100;",
            "sl_mul_i64_i32 s[10:11], s8, 0x2000;",
        )
        for i in range(4):
            for off, reg in ((8192 + 16 * i, 56 + i), (8320 + 16 * i, 60 + i)):
                old = (
                    f"ml_add_i32 v111, v116, 0x{off:x};\n"
                    f"ml_lsa_load_dword v{reg}, s[40:43], unsigned v111, noreg, #0, ca;"
                )
                assert suffix.count(old) == 1, (off, reg)
                new = (
                    ("sl_shl_b32 s54, s20, 0x8;\n" if off == 8192 else "")
                    + f"ml_add_i32 v111, v116, 0x{off-8192:x};\nml_add_i32 v111, s54, v111;\n"
                    f"ml_lsa_load_dword v{reg}, s[36:39], unsigned v111, noreg, #0, ca;"
                )
                suffix = suffix.replace(old, new)
    if skip_empty:
        setup += "sl_sub_i32 s55, s57, s56;\n"
        guard = [
            "sl_cmp_ge_i32 wcr, s55, 0x80",
            "sl_cbr_wcrnz .Lhot_valid",
            "sl_cmp_ge_i32 wcr, s56, s57",
            "sl_cbr_wcrnz .Lhot_advance",
            "sl_add_i32 s54, s57, 0xffffffff",
            "sl_srl_b32 s54, s54, 0x4",
            "sl_sub_i32 s8, s54, s20",
            "sl_and_b32 s8, s8, 0x7",
            "sl_sub_i32 s8, s54, s8",
            "sl_shl_b32 s8, s8, 0x4",
            "sl_add_i32 s8, s8, 0x10",
            "sl_cmp_le_i32 wcr, s8, s56",
            "sl_cbr_wcrnz .Lhot_advance",
            ".Lhot_valid:",
        ]
        assert suffix.count(".Lk14_loop:;\n") == 1
        suffix = suffix.replace(
            ".Lk14_loop:;\n", ".Lk14_loop:;\n" + ";\n".join(guard) + ";\n", 1
        )
        advance = "sl_add_i32 s20, s20, 0x1;"
        assert suffix.count(advance) == 1
        suffix = suffix.replace(advance, ".Lhot_advance:;\n" + advance, 1)
    return save + prefix + setup + suffix


_TAGGED_ASM = tl.constexpr(_tagged_asm())
_TAGGED2_ASM = tl.constexpr(_tagged_asm(True))
_TAGGED_TOKEN_ASM = tl.constexpr(_tagged_asm(token=True))
_TAGGED_TOKEN2_ASM = tl.constexpr(_tagged_asm(True, token=True))
_TAGGED_META_ASM = tl.constexpr(_tagged_asm(token=True, split_meta=True))
_TAGGED_META2_ASM = tl.constexpr(_tagged_asm(True, token=True, split_meta=True))
_TAGGED_CONS = tl.constexpr("={v143},={s57}," + ",".join(["r"] * 29) + ",~{memory}")


def _recolor_q_lane(text):
    import re

    # Restore the original v14 Q operand's mod4 register-bank alignment.
    # A cyclic permutation keeps the same live set and total register count.
    def reg(x):
        return x + 1 if 119 <= x <= 134 else (119 if x == 135 else x)

    def replace(m):
        if m.group(1) is not None:
            a, b = reg(int(m.group(1))), reg(int(m.group(2)))
            assert b - a == int(m.group(2)) - int(m.group(1)), m.group(0)
            return f"v[{a}:{b}]"
        return "v" + str(reg(int(m.group(3))))

    return re.sub(r"v\[(\d+):(\d+)\]|\bv(\d+)", replace, text)


_TAGGED_COLOR_ASM = tl.constexpr(_recolor_q_lane(_tagged_asm()))
_TAGGED_COLOR2_ASM = tl.constexpr(_recolor_q_lane(_tagged_asm(True)))


@triton.jit
def tagged_recipient(
    Q,
    PG,
    ORIGINAL,
    TAB,
    COUNTS,
    WPG,
    SEQ,
    CU,
    ROWS,
    TAGS,
    PO,
    PM,
    PL,
    qk_scale,
    s_q0,
    s_q1,
    s_original,
    s_tab,
    S: tl.constexpr,
    V2: tl.constexpr = False,
    COLOR: tl.constexpr = 0,
    TOKEN: tl.constexpr = False,
    SPLIT_META: tl.constexpr = False,
    WMETA=None,
):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    qrow = tl.load(CU + row)
    if tl.load(CU + row + 1) - qrow != 1:
        return
    length = tl.load(SEQ + row)
    cold, slot = _wstart(TAGS, ROWS, row, length, 128)
    original_npg = tl.cdiv(cold, 16)
    count = tl.load(COUNTS + row)
    active = count >= 0
    npg = tl.where(active, count, original_npg)
    per = tl.cdiv(npg, S)
    lo = sp * per
    hi = tl.maximum(lo, tl.minimum(lo + per, npg))
    lane = tl.arange(0, 64)
    z = lane * 0
    pg = (PG + z).to(tl.uint64)
    tab = tl.where(
        active,
        (TAB + row * s_tab + z).to(tl.uint64),
        (ORIGINAL + row * s_original + z).to(tl.uint64),
    )
    slot = tl.maximum(slot, 0)
    wpg = (WPG + slot * 8 * (2048 if SPLIT_META else 2112) + z).to(tl.uint64)
    if SPLIT_META:
        wmeta = (WMETA + slot * 8 * 64 + z).to(tl.uint64)
    else:
        wmeta = z.to(tl.uint64)
    tag = (TAGS + slot * 128 + z).to(tl.uint64)
    qp = (Q + qrow * s_q0 + z).to(tl.uint64)
    po = (PO + (row * S + sp) * 16 * 128 + z).to(tl.uint64)
    pm = (PM + (row * S + sp) * 16 + z).to(tl.uint64)
    pl = (PL + (row * S + sp) * 16 + z).to(tl.uint64)
    qk = (z.to(tl.float32) + qk_scale * 16777216.0).to(tl.int32, bitcast=True)
    if SPLIT_META:
        tl.static_assert(TOKEN)
        code: tl.constexpr = _TAGGED_META2_ASM if V2 else _TAGGED_META_ASM
    elif TOKEN:
        code: tl.constexpr = _TAGGED_TOKEN2_ASM if V2 else _TAGGED_TOKEN_ASM
    elif COLOR:
        code: tl.constexpr = _TAGGED_COLOR2_ASM if V2 else _TAGGED_COLOR_ASM
    else:
        code: tl.constexpr = _TAGGED2_ASM if V2 else _TAGGED_ASM
    a, b = tl.inline_asm_elementwise(
        code,
        _TAGGED_CONS,
        [
            _lo32(pg),
            _hi32(pg),
            _lo32(tab),
            _hi32(tab),
            z + lo,
            z + hi,
            z + cold - (original_npg - 1) * 16,
            z + npg,
            _lo32(po),
            _hi32(po),
            _lo32(pm),
            _hi32(pm),
            _lo32(pl),
            _hi32(pl),
            qk,
            lane,
            _lo32(qp),
            _hi32(qp),
            (lane & 15) * s_q1 * 2,
            _lo32(wpg),
            _hi32(wpg),
            _lo32(wmeta),
            _hi32(wmeta),
            z + sp * 2,
            z + (sp + 1) * 2,
            _lo32(tag),
            _hi32(tag),
            z + cold,
            z + length,
        ],
        dtype=(tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )


def _cta_asm(v2=False):
    import re

    text = _fused_asm(v2)
    old = "sl_mov_b64 s[40:41], s[24:25];"
    assert text.count(old) == 1
    text = text.replace(old, old + "\nml_add_i32 v138, s24, v138;")
    # Only O goes through LDS. Return m/l directly in the known lane image,
    # keeping the entire CTA scratch exactly32KiB instead of >32KiB.
    pattern = r"ml_lsa_store_dword v110, s\[40:43\], unsigned v138, noreg, #(\d+), wb"
    text, n = re.subn(
        pattern,
        lambda m: "ml_slb_store_b32x1 v110, v138, noreg, #" + m.group(1) + ", null",
        text,
    )
    assert n == 32, n
    for reg in (105, 104):
        line = f"ml_lsa_store_dword v{reg}, s[40:43], unsigned v139, noreg, #0, wb;"
        assert text.count(line) == 1
        text = text.replace(line, "")
    # This asm is followed by Triton work. Declare EVERY fixed register it
    # overwrites so the compiler cannot keep later pointers in clobbered regs.
    text = re.sub(
        r"\$(\d+)",
        lambda m: "$"
        + str(int(m.group(1)) + 192 if int(m.group(1)) >= 2 else int(m.group(1))),
        text,
    )
    return text + "\nsl_wait lmcnt(0);\n"


_CTA_ASM = tl.constexpr(_cta_asm())
_CTA2_ASM = tl.constexpr(_cta_asm(True))
_CTA_CONS = tl.constexpr(
    ",".join(
        [f"={{v{i}}}" for i in range(140)]
        + [f"={{s{i}}}" for i in range(54)]
        + ["r"] * 25
        + ["~{memory}"]
    )
)


def _register_asm(
    v2=False,
    tagged=False,
    token=False,
    split_meta=False,
    shift_inputs=True,
    skip_empty=False,
):
    import re

    text = (
        _tagged_asm(v2, token=token, split_meta=split_meta, skip_empty=skip_empty)
        if tagged
        else _fused_asm(v2, token=token)
    )
    # Finalized numerator stays in v0..31; no global or shared partial stores.
    for g in range(2):
        for p in range(4):
            for i in range(4):
                r = 4 * (4 * g + p) + i
                old = (
                    f"ml_sub_f32 v110, v{r}, v{32+i};\n"
                    "ml_mul_f32 v110, v110, v112;\n"
                    f"ml_lsa_store_dword v110, s[40:43], unsigned v138, noreg, #{256*g+64*i+4*p}, wb;"
                )
                assert text.count(old) == 1
                text = text.replace(
                    old,
                    f"ml_sub_f32 v{r}, v{r}, v{32+i};\nml_mul_f32 v{r}, v{r}, v112;",
                )
    for r in (105, 104):
        text = text.replace(
            f"ml_lsa_store_dword v{r}, s[40:43], unsigned v139, noreg, #0, wb;", ""
        )
    if not shift_inputs:
        return text
    shift = 200 if tagged else 192
    return re.sub(
        r"\$(\d+)",
        lambda m: "$"
        + str(int(m.group(1)) + shift if int(m.group(1)) >= 2 else int(m.group(1))),
        text,
    )


_REG_ASM = tl.constexpr(_register_asm())
_REG2_ASM = tl.constexpr(_register_asm(True))
_HOT_REG_ASM = tl.constexpr(_register_asm(tagged=True))
_HOT_TOKEN_REG_ASM = tl.constexpr(_register_asm(tagged=True, token=True))
_HOT_META_REG_ASM = tl.constexpr(
    _register_asm(tagged=True, token=True, split_meta=True)
)
_HOT_SKIP_REG_ASM = tl.constexpr(
    _register_asm(tagged=True, token=True, split_meta=True, skip_empty=True)
)
_HOT_REG_CONS = tl.constexpr(
    ",".join(
        [f"={{v{i}}}" for i in range(144)]
        + [f"={{s{i}}}" for i in range(58)]
        + ["r"] * 29
        + ["~{memory}"]
    )
)


@triton.jit
def _quarter_merge(
    values_out,
    ptr,
    sp,
    lane,
    read_offset,
    weights,
    denom,
    QUARTER: tl.constexpr,
    INVERSE: tl.constexpr = True,
):
    tl.store(
        ptr + sp * 512 + 0 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 0],
    )
    tl.store(
        ptr + sp * 512 + 64 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 1],
    )
    tl.store(
        ptr + sp * 512 + 128 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 4],
    )
    tl.store(
        ptr + sp * 512 + 192 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 5],
    )
    tl.store(
        ptr + sp * 512 + 256 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 8],
    )
    tl.store(
        ptr + sp * 512 + 320 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 9],
    )
    tl.store(
        ptr + sp * 512 + 384 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 12],
    )
    tl.store(
        ptr + sp * 512 + 448 + lane,
        values_out[16 * (QUARTER // 2) + 2 * (QUARTER % 2) + 13],
    )
    tl.debug_barrier()
    vals = tl.load(ptr + read_offset)
    x = tl.sum(vals * weights[:, :, None], axis=0) / denom[:, None]
    tl.debug_barrier()
    if INVERSE:
        ds = tl.arange(0, 32)
        for bit in tl.static_range(5):
            index = tl.broadcast_to((ds ^ (1 << bit))[None, :], (16, 32))
            partner = tl.gather(x, index, axis=1)
            x = tl.where((ds[None, :] & (1 << bit)) == 0, x + partner, partner - x)
    return x


@triton.jit(do_not_specialize=["S"])
def native_window_partial(
    Q,
    WPG,
    SEQ,
    CU,
    ROWS,
    TAGS,
    PO,
    PM,
    PL,
    qk_scale,
    s_q0,
    s_q1,
    S,
    TOKEN: tl.constexpr = False,
    SPLIT_META: tl.constexpr = False,
    WMETA=None,
    SKIP_EMPTY: tl.constexpr = False,
):
    row = tl.program_id(0)
    qrow = tl.load(CU + row)
    if tl.load(CU + row + 1) - qrow != 1:
        return
    length = tl.load(SEQ + row)
    cold, slot = _wstart(TAGS, ROWS, row, length, 128)
    slot = tl.maximum(slot, 0)
    tid = tl.arange(0, 256)
    sp = tid // 64
    lane = tid % 64
    z = tid * 0
    wp = (WPG + slot * 8 * (2048 if SPLIT_META else 2112) + z).to(tl.uint64)
    if SPLIT_META:
        wmeta = (WMETA + slot * 8 * 64 + z).to(tl.uint64)
    else:
        wmeta = z.to(tl.uint64)
    tag = (TAGS + slot * 128 + z).to(tl.uint64)
    qp = (Q + qrow * s_q0 + z).to(tl.uint64)
    qk = (z.to(tl.float32) + qk_scale * 16777216.0).to(tl.int32, bitcast=True)
    # Empty cold range reuses the proven tagged hot phase and its exact units.
    if SKIP_EMPTY:
        tl.static_assert(TOKEN and SPLIT_META)
        code: tl.constexpr = _HOT_SKIP_REG_ASM
    else:
        code: tl.constexpr = (
            _HOT_META_REG_ASM
            if SPLIT_META
            else (_HOT_TOKEN_REG_ASM if TOKEN else _HOT_REG_ASM)
        )
    values_out = tl.inline_asm_elementwise(
        code,
        _HOT_REG_CONS,
        [
            z,
            z,
            z,
            z,
            z,
            z,
            z + 16,
            z,
            z,
            z,
            z,
            z,
            z,
            z,
            qk,
            lane,
            _lo32(qp),
            _hi32(qp),
            (lane & 15) * s_q1 * 2,
            _lo32(wp),
            _hi32(wp),
            _lo32(wmeta),
            _hi32(wmeta),
            z + sp * 2,
            z + (sp + 1) * 2,
            _lo32(tag),
            _hi32(tag),
            z + cold,
            z + length,
        ],
        dtype=(tl.float32,) * 144 + (tl.int32,) * 58,
        is_pure=False,
        pack=1,
    )
    m = tl.max(tl.reshape(values_out[105], (4, 4, 16)), axis=1)
    l = tl.max(tl.reshape(values_out[104], (4, 4, 16)), axis=1)  # noqa: E741
    mx = tl.max(m, axis=0)
    mx = tl.where(mx > float("-inf"), mx, 0.0)
    weights = tl.exp2(m - mx[None, :])
    den = tl.sum(l * weights, axis=0)
    buf = tleg.alloc((2048,), tl.float32, scope=tleg.smem, nv_mma_shared_layout=False)
    ptr = tleg.local_ptr(buf, (0,))
    ds = tl.arange(0, 32)
    hs = tl.arange(0, 16)
    ss = tl.arange(0, 4)
    reg = 2 * (ds % 4) + ds // 16
    native_lane = hs[:, None] + 16 * ((ds[None, :] // 4) % 4)
    read_offset = (
        ss[:, None, None] * 512 + reg[None, None, :] * 64 + native_lane[None, :, :]
    )
    x0 = _quarter_merge(
        values_out,
        ptr,
        sp,
        lane,
        read_offset,
        weights,
        den * 0.0 + 1.0,
        QUARTER=0,
        INVERSE=False,
    )
    x1 = _quarter_merge(
        values_out,
        ptr,
        sp,
        lane,
        read_offset,
        weights,
        den * 0.0 + 1.0,
        QUARTER=1,
        INVERSE=False,
    )
    x2 = _quarter_merge(
        values_out,
        ptr,
        sp,
        lane,
        read_offset,
        weights,
        den * 0.0 + 1.0,
        QUARTER=2,
        INVERSE=False,
    )
    x3 = _quarter_merge(
        values_out,
        ptr,
        sp,
        lane,
        read_offset,
        weights,
        den * 0.0 + 1.0,
        QUARTER=3,
        INVERSE=False,
    )
    base = ((row * (S + 1) + S) * 16 + hs) * 128
    tl.store(PO + base[:, None] + ds[None, :], x0)
    tl.store(PO + base[:, None] + 32 + ds[None, :], x1)
    tl.store(PO + base[:, None] + 64 + ds[None, :], x2)
    tl.store(PO + base[:, None] + 96 + ds[None, :], x3)
    tl.store(PM + (row * (S + 1) + S) * 16 + hs, mx)
    tl.store(PL + (row * (S + 1) + S) * 16 + hs, den)


@triton.jit
def quarter_cta_recipient(
    Q,
    PG,
    TAB,
    COUNTS,
    WPG,
    WTAB,
    O,
    SIGN,
    B: tl.constexpr,
    S: tl.constexpr,
    STRIDE: tl.constexpr,
    V2: tl.constexpr = False,
):
    row = tl.program_id(0)
    tid = tl.arange(0, 256)
    sp = tid // 64
    lane = tid % 64
    z = tid * 0
    count = tl.load(COUNTS + row)
    per = tl.cdiv(count, S)
    lo = sp * per
    hi = tl.minimum(lo + per, count)
    pg = (PG + z).to(tl.uint64)
    tab = (TAB + row * STRIDE + z).to(tl.uint64)
    wpg = (WPG + z).to(tl.uint64)
    wtab = (WTAB + row * 8 + z).to(tl.uint64)
    qp = (Q + row * 16 * 128 + z).to(tl.uint64)
    qk = (z.to(tl.float32) + 128**-0.5 * 1.4426950408889634 * 16777216.0).to(
        tl.int32, bitcast=True
    )
    code: tl.constexpr = _REG2_ASM if V2 else _REG_ASM
    values_out = tl.inline_asm_elementwise(
        code,
        _CTA_CONS,
        [
            _lo32(pg),
            _hi32(pg),
            _lo32(tab),
            _hi32(tab),
            z + lo,
            z + hi,
            z + 16,
            z + count,
            z,
            z,
            z,
            z,
            z,
            z,
            qk,
            lane,
            _lo32(qp),
            _hi32(qp),
            (lane & 15) * 256,
            _lo32(wpg),
            _hi32(wpg),
            _lo32(wtab),
            _hi32(wtab),
            z + sp * 2,
            z + (sp + 1) * 2,
        ],
        dtype=(tl.float32,) * 140 + (tl.int32,) * 54,
        is_pure=False,
        pack=1,
    )
    m = tl.max(tl.reshape(values_out[105], (4, 4, 16)), axis=1)
    l = tl.max(tl.reshape(values_out[104], (4, 4, 16)), axis=1)  # noqa: E741
    mx = tl.max(m, axis=0)
    mx = tl.where(mx > float("-inf"), mx, 0.0)
    weights = tl.exp2(m - mx[None, :])
    denom = tl.sum(l * weights, axis=0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    # Quarter-buffer native word planes: contiguous lane words, not head-major
    # rows. Reuse8KiB across four phases, keeping all finalized O in registers.
    buf = tleg.alloc((2048,), tl.float32, scope=tleg.smem, nv_mma_shared_layout=False)
    ptr = tleg.local_ptr(buf, (0,))
    ds = tl.arange(0, 32)
    hs = tl.arange(0, 16)
    ss = tl.arange(0, 4)
    reg = 2 * (ds % 4) + ds // 16
    native_lane = hs[:, None] + 16 * ((ds[None, :] // 4) % 4)
    read_offset = (
        ss[:, None, None] * 512 + reg[None, None, :] * 64 + native_lane[None, :, :]
    )
    x0 = _quarter_merge(
        values_out, ptr, sp, lane, read_offset, weights, denom, QUARTER=0
    )
    x1 = _quarter_merge(
        values_out, ptr, sp, lane, read_offset, weights, denom, QUARTER=1
    )
    x2 = _quarter_merge(
        values_out, ptr, sp, lane, read_offset, weights, denom, QUARTER=2
    )
    x3 = _quarter_merge(
        values_out, ptr, sp, lane, read_offset, weights, denom, QUARTER=3
    )
    a = x0 + x1
    b = x0 - x1
    c = x2 + x3
    d = x2 - x3
    final = (a + c, b + d, a - c, b - d)
    for quarter in tl.static_range(4):
        dim = quarter * 32 + ds
        y = final[quarter] * (128**-0.5) * tl.load(SIGN + dim)[None, :]
        tl.store(
            O + row * 16 * 128 + hs[:, None] * 128 + dim[None, :], y.to(tl.bfloat16)
        )


@triton.jit
def cta_recipient(
    Q,
    PG,
    TAB,
    COUNTS,
    WPG,
    WTAB,
    O,
    SIGN,
    B: tl.constexpr,
    S: tl.constexpr,
    STRIDE: tl.constexpr,
    V2: tl.constexpr = False,
):
    row = tl.program_id(0)
    tid = tl.arange(0, 256)
    sp = tid // 64
    lane = tid % 64
    z = tid * 0
    count = tl.load(COUNTS + row)
    per = tl.cdiv(count, S)
    lo = sp * per
    hi = tl.minimum(lo + per, count)
    buf = tleg.alloc(
        (4, 16, 128), tl.float32, scope=tleg.smem, nv_mma_shared_layout=False
    )
    ptr = tleg.local_ptr(buf, (0, 0, 0))
    tl.store(ptr, 0.0)
    tl.debug_barrier()
    po = ptr.to(tl.uint64) + sp.to(tl.uint64) * 8192
    pg = (PG + z).to(tl.uint64)
    tab = (TAB + row * STRIDE + z).to(tl.uint64)
    wpg = (WPG + z).to(tl.uint64)
    wtab = (WTAB + row * 8 + z).to(tl.uint64)
    qp = (Q + row * 16 * 128 + z).to(tl.uint64)
    qk = (z.to(tl.float32) + 128**-0.5 * 1.4426950408889634 * 16777216.0).to(
        tl.int32, bitcast=True
    )
    code: tl.constexpr = _CTA2_ASM if V2 else _CTA_ASM
    values_out = tl.inline_asm_elementwise(
        code,
        _CTA_CONS,
        [
            _lo32(pg),
            _hi32(pg),
            _lo32(tab),
            _hi32(tab),
            z + lo,
            z + hi,
            z + 16,
            z + count,
            _lo32(po),
            _hi32(po),
            z,
            z,
            z,
            z,
            qk,
            lane,
            _lo32(qp),
            _hi32(qp),
            (lane & 15) * 256,
            _lo32(wpg),
            _hi32(wpg),
            _lo32(wtab),
            _hi32(wtab),
            z + sp * 2,
            z + (sp + 1) * 2,
        ],
        dtype=(tl.float32,) * 140 + (tl.int32,) * 54,
        is_pure=False,
        pack=1,
    )
    mm = values_out[105]
    ll = values_out[104]
    tl.debug_barrier()
    m = tl.max(tl.reshape(mm, (4, 4, 16)), axis=1)
    l = tl.max(tl.reshape(ll, (4, 4, 16)), axis=1)  # noqa: E741
    mx = tl.max(m, axis=0)
    weights = tl.exp2(m - mx[None, :])
    denom = tl.sum(l * weights, axis=0)
    values = tl.load(tleg.local_ptr(buf))
    x = tl.sum(values * weights[:, :, None], axis=0) / denom[:, None]
    d = tl.arange(0, 128)
    for bit in tl.static_range(7):
        index = tl.broadcast_to((d ^ (1 << bit))[None, :], (16, 128))
        partner = tl.gather(x, index, axis=1)
        x = tl.where((d[None, :] & (1 << bit)) == 0, x + partner, partner - x)
    y = x * (128**-0.5) * tl.load(SIGN + d)[None, :]
    head = tl.arange(0, 16)
    tl.store(O + row * 16 * 128 + head[:, None] * 128 + d[None, :], y.to(tl.bfloat16))


@triton.jit
def fused_recipient(
    Q,
    PG,
    TAB,
    COUNTS,
    WPG,
    WTAB,
    PO,
    PM,
    PL,
    B: tl.constexpr,
    S: tl.constexpr,
    STRIDE: tl.constexpr,
    V2: tl.constexpr = False,
):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    count = tl.load(COUNTS + row)
    per = tl.cdiv(count, S)
    lo = sp * per
    hi = tl.minimum(lo + per, count)
    lane = tl.arange(0, 64)
    z = lane * 0
    pg = (PG + z).to(tl.uint64)
    tab = (TAB + row * STRIDE + z).to(tl.uint64)
    wpg = (WPG + z).to(tl.uint64)
    wtab = (WTAB + row * 8 + z).to(tl.uint64)
    po = (PO + (row * S + sp) * 16 * 128 + z).to(tl.uint64)
    pm = (PM + (row * S + sp) * 16 + z).to(tl.uint64)
    pl = (PL + (row * S + sp) * 16 + z).to(tl.uint64)
    qp = (Q + row * 16 * 128 + z).to(tl.uint64)
    qk = (z.to(tl.float32) + 128**-0.5 * 1.4426950408889634 * 16777216.0).to(
        tl.int32, bitcast=True
    )
    code: tl.constexpr = _FUSED2_ASM if V2 else _FUSED_ASM
    x, y = tl.inline_asm_elementwise(
        code,
        _FUSED_CONS,
        [
            _lo32(pg),
            _hi32(pg),
            _lo32(tab),
            _hi32(tab),
            z + lo,
            z + hi,
            z + 16,
            z + count,
            _lo32(po),
            _hi32(po),
            _lo32(pm),
            _hi32(pm),
            _lo32(pl),
            _hi32(pl),
            qk,
            lane,
            _lo32(qp),
            _hi32(qp),
            (lane & 15) * 256,
            _lo32(wpg),
            _hi32(wpg),
            _lo32(wtab),
            _hi32(wtab),
            z + sp * (8 // S),
            z + (sp + 1) * (8 // S),
        ],
        dtype=(tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def pack_window(
    WK,
    WV,
    KS,
    VS,
    PG,
    B: tl.constexpr,
    TOKEN: tl.constexpr = False,
    SPLIT_META: tl.constexpr = False,
    META=None,
):
    row = tl.program_id(0)
    page = tl.program_id(1)
    h = tl.program_id(2)
    t = tl.arange(0, 16)
    e = tl.arange(0, 32)
    src = ((row * 128 + page * 16 + t[:, None]) * 2 + h) * 32 + e[None, :]
    kw = tl.load(WK + src).to(tl.uint32) ^ 0x80808080
    vw = tl.load(WV + src).to(tl.uint32) ^ 0x80808080
    base = PG + (row * 8 + page) * (2048 if SPLIT_META else 2112)
    if TOKEN:
        tl.store(base + t[:, None] * 64 + h * 32 + e[None, :], kw)
        tl.store(base + 1024 + t[:, None] * 64 + h * 32 + e[None, :], vw)
    else:
        tl.store(base + _hw_k(h, e[None, :], t[:, None]), kw)
        tl.store(base + _hw_v(h, e[None, :], t[:, None]), vw)
    meta = (row * 128 + page * 16 + t) * 2 + h
    if SPLIT_META:
        header = (META + (row * 8 + page) * 64).to(tl.pointer_type(tl.int32))
    else:
        header = base + 2048
    tl.store(header + h * 16 + t, tl.load(KS + meta).to(tl.uint32, bitcast=True))
    tl.store(header + 32 + h * 16 + t, tl.load(VS + meta).to(tl.uint32, bitcast=True))


@triton.jit
def window_kernel(Q, PG, TAB, PO, PM, PL, B: tl.constexpr, S: tl.constexpr):
    # Initial P0 primitive: all 128 physical ring positions are valid.
    row = tl.program_id(0)
    sp = tl.program_id(1)
    lane = tl.arange(0, 64)
    z = lane * 0
    pg = (PG + z).to(tl.uint64)
    tab = (TAB + row * 8 + z).to(tl.uint64)
    po = (PO + (row * S + sp) * 16 * 128 + z).to(tl.uint64)
    pm = (PM + (row * S + sp) * 16 + z).to(tl.uint64)
    pl = (PL + (row * S + sp) * 16 + z).to(tl.uint64)
    q = (Q + row * 16 * 128 + z).to(tl.uint64)
    x, y = tl.inline_asm_elementwise(
        _ASM,
        _CONS,
        [
            _lo32(pg),
            _hi32(pg),
            _lo32(tab),
            _hi32(tab),
            z + sp * (8 // S),
            z + (sp + 1) * (8 // S),
            z + 16,
            z + 8,
            _lo32(po),
            _hi32(po),
            _lo32(pm),
            _hi32(pm),
            _lo32(pl),
            _hi32(pl),
            (z.to(tl.float32) + 128**-0.5 * 1.4426950408889634).to(
                tl.int32, bitcast=True
            ),
            lane,
            _lo32(q),
            _hi32(q),
            (lane & 15) * 256,
        ],
        dtype=(tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )


@triton.jit
def merge_window(PO, PM, PL, OUTO, OUTM, OUTL, B: tl.constexpr, S: tl.constexpr):
    row = tl.program_id(0)
    head = tl.program_id(1)
    sp = tl.arange(0, S)
    d = tl.arange(0, 128)
    base = (row * S + sp) * 16 + head
    mm = tl.load(PM + base)
    ll = tl.load(PL + base)
    mx = tl.max(mm, 0)
    weights = tl.exp2(mm - mx)
    values = tl.load(PO + base[:, None] * 128 + d[None, :])
    total = tl.sum(values * weights[:, None], 0)
    den = tl.sum(ll * weights, 0)
    tl.store(OUTO + (row * 16 + head) * 128 + d, total)
    tl.store(OUTM + row * 16 + head, mx)
    tl.store(OUTL + row * 16 + head, den)
