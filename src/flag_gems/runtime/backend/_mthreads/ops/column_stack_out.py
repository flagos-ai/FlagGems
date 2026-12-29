"""Triton column_stack with out= semantics (aten::column_stack.out)."""

import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


_TLD = {
    torch.float32: tl.float32,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float64: tl.float64,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
    torch.uint8: tl.uint8,
    torch.bool: tl.uint8,  # bool buffers are viewed as uint8
}

_ATEN_NAME = {
    torch.bool: "Bool",
    torch.uint8: "Byte",
    torch.int8: "Char",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.float32: "Float",
    torch.float64: "Double",
}

_TILE = 2048
_BC_MAX = 4096


@triton.jit
def _cs_flat(SRC, DST, TOTAL, BLOCK: tl.constexpr, CD: tl.constexpr, OD: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    m = off < TOTAL
    v = tl.load(SRC + off, mask=m, other=0)
    tl.store(DST + off, v.to(CD).to(OD), mask=m)


@triton.jit
def _cs_flat_sel(
    P0,
    P1,
    P2,
    P3,
    DST,
    M: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    W3: tl.constexpr,
    BLC: tl.constexpr,
    K: tl.constexpr,
    CD: tl.constexpr,
    OD: tl.constexpr,
):
    """Every flat BLC-aligned output block lies in one row and one input window."""
    pid = tl.program_id(0)
    off = pid * BLC
    r = off // M
    cbase = off - r * M
    ar = tl.arange(0, BLC)
    dst = DST + off + ar
    b1 = W0
    b2 = W0 + W1
    b3 = W0 + W1 + W2
    for k in tl.static_range(K):
        if k == 0:
            p = P0
            w = W0
            b = 0
        elif k == 1:
            p = P1
            w = W1
            b = b1
        elif k == 2:
            p = P2
            w = W2
            b = b2
        else:
            p = P3
            w = W3
            b = b3
        c0 = cbase - b
        if (c0 >= 0) & (c0 < w):
            tl.store(dst, tl.load(p + (r * w + c0) + ar).to(CD).to(OD))


@triton.jit
def _cs_fused(
    P0,
    P1,
    P2,
    P3,
    DST,
    R: tl.constexpr,
    M: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    W3: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    K: tl.constexpr,
    MASK: tl.constexpr,
    CD: tl.constexpr,
    OD: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    rows = pid_r * BR + tl.arange(0, BR)
    cols = pid_c * BC + tl.arange(0, BC)
    rv = rows[:, None]
    cv = cols[None, :]
    pm = (rows < R)[:, None] & (cols < M)[None, :]
    b1 = W0
    b2 = W0 + W1
    b3 = W0 + W1 + W2
    acc = tl.zeros([BR, BC], dtype=OD)
    for k in tl.static_range(K):
        if k == 0:
            p = P0
            w = W0
            b = 0
        elif k == 1:
            p = P1
            w = W1
            b = b1
        elif k == 2:
            p = P2
            w = W2
            b = b2
        else:
            p = P3
            w = W3
            b = b3
        c = cv - b
        if MASK:
            wm = (c >= 0) & (c < w) & pm
        else:
            wm = (c >= 0) & (c < w)
        v = tl.load(p + rv * w + c, mask=wm, other=0).to(CD).to(OD)
        acc = tl.where(wm, v, acc)
    dst = DST + rv * M + cv
    if MASK:
        tl.store(dst, acc, mask=pm)
    else:
        tl.store(dst, acc)


@triton.jit
def _cs_copy_2d(
    SRC,
    DST,
    S0,
    S1,
    SI,
    IN,
    O0,
    O1,
    OI,
    R: tl.constexpr,
    WS: tl.constexpr,
    BS: tl.constexpr,
    M: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    CS: tl.constexpr,
    CO: tl.constexpr,
    MASK: tl.constexpr,
    CD: tl.constexpr,
    OD: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    rows = pid_r * BR + tl.arange(0, BR)
    cols = pid_c * BC + tl.arange(0, BC)
    rv = rows[:, None]
    cv = cols[None, :]
    m = (rows < R)[:, None] & (cols < WS)[None, :]
    if CS:
        src = SRC + rv * WS + cv
    else:
        q = cols // IN
        j = cols - q * IN
        src = SRC + rv * S0 + (q * S1 + j * SI)[None, :]
    oc = cv + BS
    if CO:
        dst = DST + rv * M + oc
    else:
        qo = oc // IN
        jo = oc - qo * IN
        dst = DST + rv * O0 + (qo * O1 + jo * OI)
    if MASK:
        v = tl.load(src, mask=m, other=0).to(CD).to(OD)
        tl.store(dst, v, mask=m)
    else:
        v = tl.load(src).to(CD).to(OD)
        tl.store(dst, v)


def _np2(n):
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _p2le(n, cap):
    m = n if n < cap else cap
    if m < 1:
        return 1
    return 1 << (m.bit_length() - 1)


def column_stack_out(tensors, *args, out=None, **kwargs):
    logger.debug("GEMS_MTHREADS COLUMN_STACK_OUT")
    if out is None:
        if args:
            out = args[0]
        else:
            raise TypeError(
                "column_stack() missing 1 required keyword-only argument: 'out'"
            )
    n = len(tensors)
    if n == 0:
        raise RuntimeError("column_stack expects a non-empty TensorList")

    t0 = tensors[0]
    d0 = t0.dim()
    if d0 > 2:
        shp = t0.shape
        R = shp[0]
        inner = 1
        for s in shp[2:]:
            inner *= s
    elif d0 == 2:
        R = t0.shape[0]
        inner = 1
    elif d0 == 1:
        R = t0.shape[0]
        inner = 1
    else:
        R = 1
        inner = 1

    common = t0.dtype
    for i in range(1, n):
        dt = tensors[i].dtype
        if dt != common:
            common = torch.promote_types(common, dt)
    odt = out.dtype
    if not torch.can_cast(common, odt):
        raise TypeError(
            "torch.cat(): input types can't be cast to the desired output type {}".format(
                _ATEN_NAME.get(odt, str(odt))
            )
        )

    srcs = []
    ws = []
    bases = []
    s0s = []
    s1s = []
    sis = []
    css = []
    base = 0
    ncols = 0
    all_cs = True
    for t in tensors:
        d = t.dim()
        if d == 2:
            shp = t.shape
            rd = shp[0]
            c = shp[1]
            st = t.stride()
            a0 = st[0]
            a1 = st[1]
            ai = 1
            cs = a0 == c
        elif d == 1:
            rd = t.shape[0]
            c = 1
            a0 = t.stride(0)
            a1 = 0
            ai = 1
            cs = a0 == 1
        elif d == 0:
            rd = 1
            c = 1
            a0 = 0
            a1 = 0
            ai = 1
            cs = True
        else:
            shp = t.shape
            rd = shp[0]
            c = shp[1]
            if shp[2:] != t0.shape[2:]:
                raise RuntimeError("Sizes of tensors must match except in dimension 1")
            st = t.stride()
            a0 = st[0]
            a1 = st[1]
            ai = 1
            cs = t.is_contiguous()
            if cs:
                a0 = c * inner
                a1 = inner
            else:
                raise RuntimeError(
                    "column_stack: unsupported layout for input of dim %d" % d
                )
        if rd != R or (d < 2 and inner != 1):
            raise RuntimeError("Sizes of tensors must match except in dimension 1")
        w = c * inner
        if t.dtype is torch.bool:
            t = t.view(torch.uint8)
        srcs.append(t)
        ws.append(w)
        bases.append(base)
        s0s.append(a0)
        s1s.append(a1)
        sis.append(ai)
        css.append(cs)
        if not cs:
            all_cs = False
        base += w
        ncols += c

    M = base
    target = (R, ncols) + tuple(t0.shape[2:])
    if out.shape != target:
        out.resize_(target)

    if R == 0 or M == 0:
        return out

    co = out.is_contiguous()
    dst = out.view(torch.uint8) if odt is torch.bool else out
    cd = _TLD[common]
    od = _TLD[odt]

    if n >= 2 and n <= 4 and all_cs and co:
        g = M
        for i in range(n):
            g = math.gcd(g, ws[i])
        blc = _p2le(g, _BC_MAX)
        while blc > 1 and (M % blc or any(w % blc for w in ws)):
            blc >>= 1
        if blc >= 16:
            _cs_flat_sel[((R * M) // blc,)](
                srcs[0],
                srcs[1],
                srcs[2] if n > 2 else srcs[0],
                srcs[3] if n > 3 else srcs[0],
                dst,
                M,
                ws[0],
                ws[1],
                ws[2] if n > 2 else 0,
                ws[3] if n > 3 else 0,
                blc,
                n,
                cd,
                od,
            )
            return out
        bc = min(_np2(M), 1024)
        br = _TILE // bc
        if br < 1:
            br = 1
        while br > 1 and (br > R or R % br):
            br >>= 1
        masked = M % bc != 0
        tile = br * bc
        nw = 1 if tile <= 256 else (2 if tile <= 1024 else 4)
        _cs_fused[((M + bc - 1) // bc, R // br)](
            srcs[0],
            srcs[1],
            srcs[2] if n > 2 else srcs[0],
            srcs[3] if n > 3 else srcs[0],
            dst,
            R,
            M,
            ws[0],
            ws[1],
            ws[2] if n > 2 else 0,
            ws[3] if n > 3 else 0,
            br,
            bc,
            n,
            masked,
            cd,
            od,
            num_warps=nw,
        )
        return out

    if co:
        o0 = M
        o1 = 1
        oi = 1
    else:
        o0 = out.stride(0)
        o1 = out.stride(1) if out.dim() > 1 else 1
        oi = out.stride(-1)

    if n == 1:
        if css[0] and co:
            total = R * M
            blk = min(_np2(total), 4096)
            nw = 1 if blk <= 256 else (2 if blk <= 1024 else 4)
            _cs_flat[((total + blk - 1) // blk,)](
                srcs[0], dst, total, blk, cd, od, num_warps=nw
            )
        else:
            bc = min(_np2(ws[0]), 1024)
            br = _TILE // bc
            if br < 1:
                br = 1
            while br > 1 and (br > R or R % br):
                br >>= 1
            _cs_copy_2d[((ws[0] + bc - 1) // bc, R // br)](
                srcs[0],
                dst,
                s0s[0],
                s1s[0],
                sis[0],
                inner,
                o0,
                o1,
                oi,
                R,
                ws[0],
                0,
                M,
                br,
                bc,
                False,
                co,
                True,
                cd,
                od,
                num_warps=4,
            )
        return out

    for i in range(n):
        w = ws[i]
        if w == 0:
            continue
        bc = min(_np2(w), 1024)
        br = _TILE // bc
        if br < 1:
            br = 1
        while br > 1 and (br > R or R % br):
            br >>= 1
        masked = w % bc != 0
        tile = br * bc
        nw = 1 if tile <= 256 else (2 if tile <= 1024 else 4)
        _cs_copy_2d[((w + bc - 1) // bc, R // br)](
            srcs[i],
            dst,
            s0s[i],
            s1s[i],
            sis[i],
            inner,
            o0,
            o1,
            oi,
            R,
            w,
            bases[i],
            M,
            br,
            bc,
            css[i],
            co,
            masked,
            cd,
            od,
            num_warps=nw,
        )
    return out
