# flake8: noqa
"""E045 L1/L2: V2 (2 bit, g128, mid-rise, offset 1.5) variant of the E043 production decode page loop `_dec14_asm`.
Page V region (4224 B page stride kept; V2 pages use 1024 B of the 2048 V bytes): halfword 1024 + 256 h + 128 r + 2 l + x
(r = c >> 3, x = c & 1, l = k + 16 ((c >> 1) & 3), same (c, k) as v14), eight 2-bit codes, field p8 = 4 g + p is dim 64 g + 4 c + p.
Asm changes against the production text (all asserted below): 4 V loads instead of 8; 8 planes per dword pair (srl 2 p8, and 0x30003);
ON = 1 denormal unit (offset 1.5 applied by scaling R by 1.5 before the store loop). Everything else (K path, scale fold, softmax,
cold path, stores) is untouched. PLUG env: plugin dir with the production int4_kv.py."""

import inspect
import os
import re
import sys

import torch
import triton
import triton.language as tl

from . import int4_kv as I4
from .int4_kv import _LOG2E, WIN, _hi32, _lo32, _wstart


def _pipe14(src):
    vb = """    for i in range(8):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca" % (VR + i, OFF, SO[2 + i // 4], 256 * (i % 4)))
"""
    rb = """    for i in range(4):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s46, #%d, ca" % (REC + i, ROFF, 16 * i))
"""
    w0 = '    e("sl_wait vmcnt(0)")\n'
    assert src.count(vb + rb + w0) == 1
    src = src.replace(vb + rb + w0, rb + vb + '    e("sl_wait vmcnt(%s)")\n' % "8")
    vp = "    for h in range(2):\n        for g in range(2):\n            planes(VR + 4 * h + 2 * g,"
    assert src.count(vp) == 1
    return src.replace(vp, '    e("sl_wait vmcnt(0)")\n' + vp)


def _patched_src(variant="v2"):
    src = inspect.getsource(I4._dec14_asm)
    if None:
        return _pipe14(src.replace("def _dec14_asm(", "def _dec15_asm("))
    # (a) V loads
    old = """    for i in range(8):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca" % (VR + i, OFF, SO[2 + i // 4], 256 * (i % 4)))"""
    new = """    for i in range(4):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s13, #%d, ca" % (VR + i, OFF, 512 * (i // 2) + 256 * (i % 2)))"""
    assert src.count(old) == 1
    src = src.replace(old, new)
    # (b) offset unit
    assert src.count("0x80008") == 2
    src = src.replace("0x80008", "0x10001")
    # (c) V accumulate
    old = """    for h in range(2):
        for g in range(2):
            planes(VR + 4 * h + 2 * g, lambda p: mad(A(g, p), AT, PA if h == 0 else PB, A(g, p)))"""
    new = """    def planes8(src, use):                           # fields 0..4 sit in the f16 mantissa: and-only, value code * 4^p8 * 2^-24; fields 5..7 are shifted down to bit 0
        for p8 in range(8):
            if p8 <= 4:
                k = "0x%x" % (((3 << (2 * p8)) << 16) | (3 << (2 * p8)))
                e("ml_and_b32 v%d, v%d, %s" % (AT, src, k)); e("ml_and_b32 v%d, v%d, %s" % (AT + 1, src + 1, k))
            elif p8 == 7:
                e("ml_pk_srl_b16 v%d, v%d, 0xe000e" % (AT, src)); e("ml_pk_srl_b16 v%d, v%d, 0xe000e" % (AT + 1, src + 1))
            else:
                k = "0x%x" % (((2 * p8) << 16) | (2 * p8))
                e("ml_pk_srl_b16 v%d, v%d, %s" % (T0, src, k)); e("ml_pk_srl_b16 v%d, v%d, %s" % (T1, src + 1, k))
                e("ml_and_b32 v%d, v%d, 0x30003" % (AT, T0)); e("ml_and_b32 v%d, v%d, 0x30003" % (AT + 1, T1))
            use(p8)
    for h in range(2):
        planes8(VR + 2 * h, lambda p8: mad(A(p8 // 4, p8 % 4), AT, PA if h == 0 else PB, A(p8 // 4, p8 % 4)))"""
    assert src.count(old) == 1
    src = src.replace(old, new)
    # (d) per-plane epilogue: acc - 1.5 * 4^p8 * R, times 2^18 / 4^p8
    old = """                e("ml_sub_f32 v%d, v%d, v%d" % (T1, A(g, p) + i, R + i))
                e("ml_mul_f32 v%d, v%d, v%d" % (T1, T1, T3))"""
    new = """                p8 = 4 * g + p
                e("ml_mul_f32 v%d, v%d, 0x%08x" % (T0, R + i, struct.unpack("<I", struct.pack("<f", 1.5 * 4.0 ** min(p8, 4) if p8 <= 4 else 1.5))[0]))
                e("ml_sub_f32 v%d, v%d, v%d" % (T1, A(g, p) + i, T0))
                e("ml_mul_f32 v%d, v%d, 0x%08x" % (T1, T1, struct.unpack("<I", struct.pack("<f", 2.0 ** (18 - 2 * (p8 if p8 <= 4 else 0))))[0]))"""
    assert src.count(old) == 1
    src = src.replace(old, new)
    src = src.replace("def _dec14_asm(", "def _dec15_asm(")
    if (
        "1" == "1"
    ):  # E045 attempt 7: fields 5..7 share one pk_srl 10 (and-only afterwards, weights 4^(p8-5))
        o1 = """            elif p8 == 7:
                e("ml_pk_srl_b16 v%d, v%d, 0xe000e" % (AT, src)); e("ml_pk_srl_b16 v%d, v%d, 0xe000e" % (AT + 1, src + 1))
            else:
                k = "0x%x" % (((2 * p8) << 16) | (2 * p8))
                e("ml_pk_srl_b16 v%d, v%d, %s" % (T0, src, k)); e("ml_pk_srl_b16 v%d, v%d, %s" % (T1, src + 1, k))
                e("ml_and_b32 v%d, v%d, 0x30003" % (AT, T0)); e("ml_and_b32 v%d, v%d, 0x30003" % (AT + 1, T1))
"""
        n1 = """            else:
                if p8 == 5:
                    e("ml_pk_srl_b16 v%d, v%d, 0xa000a" % (T0, src)); e("ml_pk_srl_b16 v%d, v%d, 0xa000a" % (T1, src + 1))
                k = "0x%x" % (((3 << (2 * (p8 - 5))) << 16) | (3 << (2 * (p8 - 5))))
                e("ml_and_b32 v%d, v%d, %s" % (AT, T0, k)); e("ml_and_b32 v%d, v%d, %s" % (AT + 1, T1, k))
"""
        o2 = "1.5 * 4.0 ** min(p8, 4) if p8 <= 4 else 1.5"
        n2 = "1.5 * 4.0 ** (p8 if p8 <= 4 else p8 - 5)"
        o3 = "2.0 ** (18 - 2 * (p8 if p8 <= 4 else 0))"
        n3 = "2.0 ** (18 - 2 * (p8 if p8 <= 4 else p8 - 5))"
        for o, n in ((o1, n1), (o2, n2), (o3, n3)):
            assert src.count(o) == 1, o[:60]
            src = src.replace(o, n)
    if "3" == "3":
        kl8 = """    for i in range(8):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca" % (KR + i, OFF, SO[i // 4], 256 * (i % 4)))
"""
        head = """    e(".Lk14_loop:")
    e("sl_mull_u32 s9, s20, 0x4")
    e("sl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca")
    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s8, 0x1080")
    e("sl_add_i64 s[40:41], s[16:17], s[10:11]")
    SO = ("noreg", "s47", "s13", "s12")
""" + kl8
        assert src.count(head) == 1
        kn = kl8.replace("s[40:43]", "s[32:35]")
        newhead = (
            """    e("sl_mull_u32 s9, s20, 0x4")
    e("sl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca")
    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s8, 0x1080")
    e("sl_add_i64 s[32:33], s[16:17], s[10:11]")
    e("sl_mov_b32 s34, 0x40000000")
    e("sl_mov_b32 s35, 0xffffffff")
    SO = ("noreg", "s47", "s13", "s12")
"""
            + kn
            + """    e(".Lk14_loop:")
    e("sl_mov_b64 s[40:41], s[32:33]")
"""
        )
        src = src.replace(head, newhead)
        vb = """    for i in range(4):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s13, #%d, ca" % (VR + i, OFF, 512 * (i // 2) + 256 * (i % 2)))
"""
        rb = """    for i in range(4):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s46, #%d, ca" % (REC + i, ROFF, 16 * i))
"""
        w0 = '    e("sl_wait vmcnt(0)")\n'
        nxt = """    e("sl_add_i32 s9, s20, 0x1")
    e("sl_cmp_lt_i32 wcr, s9, s21")
    e("sl_cbr_wcrz .Lk15_nn")
    e("sl_mull_u32 s9, s9, 0x4")
    e("sl_lsa_load_b32x1 s31, s[36:37], s9, #0, ca")
    e("sl_jump .Lk15_nx")
    e(".Lk15_nn:")
    e("sl_mov_b32 s31, s8")
    e(".Lk15_nx:")
"""
        assert src.count(vb + rb + w0) == 1
        src = src.replace(vb + rb + w0, rb + vb + nxt)
        kl = "    for h in range(2):\n        for g in range(2):\n            d = (DA if g == 0 else EA)[h]\n"
        assert src.count(kl) == 1
        src = src.replace(
            kl,
            '    for h in range(2):\n        e("sl_wait vmcnt(%d)" % (12 - 4 * h))\n        for g in range(2):\n            d = (DA if g == 0 else EA)[h]\n',
        )
        ks = '    e("sl_mov_b64 tcr, s[44:45]")\n    for i in range(4):\n        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i'
        assert src.count(ks) == 1
        issue = (
            """    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s31, 0x1080")
    e("sl_add_i64 s[32:33], s[16:17], s[10:11]")
    e("sl_mov_b32 s8, s31")
"""
            + kn
            + """    e("sl_wait vmcnt(12)")
"""
        )
        src = src.replace(ks, issue + ks)
        vp = "    for h in range(2):\n        planes8(VR + 2 * h,"
        assert src.count(vp) == 1
        src = src.replace(
            vp,
            '    for h in range(2):\n        e("sl_wait vmcnt(%d)" % (10 - 2 * h))\n        planes8(VR + 2 * h,',
        )
        dn = '    e(".Lk14_done:")\n'
        assert src.count(dn) == 1
        src = src.replace(dn, dn + '    e("sl_wait vmcnt(0)")\n')
        return _abl(src)
    if (
        "3"
    ):  # E045 attempt 4: K and the record first; wait only for them (vmcnt(4) = V loads in flight); V planes wait vmcnt(0)
        vb = """    for i in range(4):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s13, #%d, ca" % (VR + i, OFF, 512 * (i // 2) + 256 * (i % 2)))
"""
        rb = """    for i in range(4):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s46, #%d, ca" % (REC + i, ROFF, 16 * i))
"""
        w0 = '    e("sl_wait vmcnt(0)")\n'
        assert src.count(vb + rb + w0) == 1
        src = src.replace(vb + rb + w0, rb + vb + '    e("sl_wait vmcnt(4)")\n')
        vp = "    for h in range(2):\n        planes8(VR + 2 * h,"
        assert src.count(vp) == 1
        if (
            "3" == "2"
        ):  # finer waits: K h=0 -> vmcnt(12), K h=1 -> 8, record -> 4, V h=0 -> 2, V h=1 -> 0
            src = src.replace('    e("sl_wait vmcnt(4)")\n', "")
            kl = "    for h in range(2):\n        for g in range(2):\n            d = (DA if g == 0 else EA)[h]\n"
            assert src.count(kl) == 1
            src = src.replace(
                kl,
                '    for h in range(2):\n        e("sl_wait vmcnt(%d)" % (12 - 4 * h))\n        for g in range(2):\n            d = (DA if g == 0 else EA)[h]\n',
            )
            ks = '    e("sl_mov_b64 tcr, s[44:45]")\n    for i in range(4):\n        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i'
            assert src.count(ks) == 1
            src = src.replace(ks, '    e("sl_wait vmcnt(4)")\n' + ks)
            src = src.replace(
                vp,
                '    for h in range(2):\n        e("sl_wait vmcnt(%d)" % (2 - 2 * h))\n        planes8(VR + 2 * h,',
            )
        else:
            src = src.replace(vp, '    e("sl_wait vmcnt(0)")\n' + vp)
    return _abl(src)


def _abl(src):
    mode = ""
    if mode == "loadonly":
        old = '    e("sl_wait vmcnt(0)")\n    for h in range(2):\n        for g in range(2):\n            d = (DA'
        assert src.count(old) == 1
        src = src.replace(
            old,
            '    e("sl_wait vmcnt(0)")\n    e("sl_jump .Lk15_inc")\n    for h in range(2):\n        for g in range(2):\n            d = (DA',
        )
        old = '    e("sl_add_i32 s20, s20, 0x1")\n    e("sl_cmp_lt_i32 wcr, s20, s21")\n    e("sl_cbr_wcrnz .Lk14_loop")'
        assert src.count(old) == 1
        src = src.replace(old, '    e(".Lk15_inc:")\n' + old)
    elif mode == "noload":
        for pat in (
            '    for i in range(8):\n        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca" % (KR + i, OFF, SO[i // 4], 256 * (i % 4)))\n',
            '    for i in range(4):\n        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s13, #%d, ca" % (VR + i, OFF, 512 * (i // 2) + 256 * (i % 2)))\n',
            '    for i in range(4):\n        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s46, #%d, ca" % (REC + i, ROFF, 16 * i))\n',
        ):
            assert src.count(pat) == 1, pat
            src = src.replace(pat, "")
    return src


_ns = dict(I4.__dict__)
exec(_patched_src(), _ns)


def _filt(txt):
    m = ""
    if not m:
        return txt
    out = []
    for ln in txt.split("\n"):
        t = ln.strip()
        if m == "nomma" and t.startswith("ml_matrix_mad"):
            continue
        if m == "nounp" and (
            t.startswith("ml_pk_srl_b16")
            or (
                t.startswith("ml_and_b32")
                and (
                    "0x30003" in t
                    or "0x" in t
                    and t.count(",") == 2
                    and "v" in t.split(",")[1]
                )
            )
        ):
            continue
        if m == "nomad_v" and t.startswith("ml_matrix_mad") and "0x" not in t:
            pass
        out.append(ln)
    return "\n".join(out)


_PADV = int("120")
_DEC15_ASM = tl.constexpr(
    _filt(_ns["_dec15_asm"]())
    + (("ml_mov_b32 v%d, 0x0;\n" % _PADV) if _PADV != 120 else "")
)
_DEC15_CONS = tl.constexpr("={v%d},={s47}," % _PADV + ",".join(["r"] * 19))


@triton.jit(do_not_specialize=["S"])
def _dec15_kernel(
    Q,
    PG,
    TABLE,
    SEQ_LENS,
    CU_Q,
    ROWSLOT,
    TAGS,
    PO,
    PM,
    PL,
    qk_scale,
    s_q0,
    s_q1,
    s_tab,
    S,
    W: tl.constexpr,
):
    seq = tl.program_id(1)
    sp = tl.program_id(2)
    qrow = tl.load(CU_Q + seq)
    if tl.load(CU_Q + seq + 1) - qrow != 1:
        return
    L4, _ = _wstart(TAGS, ROWSLOT, seq, tl.load(SEQ_LENS + seq), W)
    npg = tl.cdiv(L4, 16)
    per = tl.cdiv(npg, S)
    lo = sp * per
    hi = tl.maximum(tl.minimum(lo + per, npg), lo)
    lane = tl.arange(0, 64)
    z = lane * 0
    col = lane & 15
    pbase = (seq * (S + 1) + sp) * 16
    pg = (PG + z).to(tl.int64, bitcast=True)
    tab = (TABLE + seq.to(tl.int64) * s_tab + z).to(tl.int64, bitcast=True)
    po = (PO + pbase * 128 + z).to(tl.int64, bitcast=True)
    pm = (PM + pbase + z).to(tl.int64, bitcast=True)
    pl = (PL + pbase + z).to(tl.int64, bitcast=True)
    qp = (Q + qrow.to(tl.int64) * s_q0 + z).to(tl.int64, bitcast=True)
    qk = (z.to(tl.float32) + qk_scale * 16777216.0).to(tl.int32, bitcast=True)
    rem = z + (L4 - (npg - 1) * 16)
    x0, x1 = tl.inline_asm_elementwise(
        _DEC15_ASM,
        _DEC15_CONS,
        [
            _lo32(pg),
            _hi32(pg),
            _lo32(tab),
            _hi32(tab),
            z + lo,
            z + hi,
            rem,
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
            col * s_q1 * 2,
        ],
        dtype=(tl.int32, tl.int32),
        is_pure=False,
        pack=1,
    )
