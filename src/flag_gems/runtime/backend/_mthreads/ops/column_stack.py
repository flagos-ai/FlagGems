"""column_stack: stack scalar / 1-D inputs as columns and concatenate higher-rank
inputs along dim 1, mirroring aten::column_stack (promote to rank>=2, then cat dim=1).

Pure permutation/copy with one dtype cast: every output element is read from
exactly one input element.  numel(out) == sum_i numel(in_i), so the whole op is a
single banded copy.  The primary path is ONE kernel launch for up to 4 inputs:
grid = (row blocks, run blocks, slot) and each program copies its slot's column
band with no per-element division (valid whenever the slot's column run is
contiguous in both layouts).  Layouts that need per-element stride decomposition
fall back to the general per-input kernel.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# element budget of one program (~8 KiB per direction: 4 x 16 B per thread)
_BUDGET = 8192


@triton.jit
def _band(
    src, dst, rr, kk, rowm, run, rs, co, ctot, P: tl.constexpr, X64: tl.constexpr
):
    """Copy this slot's [BR, BC] tile: source rows are contiguous runs of `run`
    elements, destination rows are the same run inside column band `co`."""
    m = rowm[:, None] & (kk[None, :] < run)
    if X64:
        src_off = rr.to(tl.int64)[:, None] * rs + kk[None, :]
        dst_off = (rr.to(tl.int64) * ctot + co)[:, None] * P + kk[None, :]
    else:
        src_off = rr[:, None] * rs + kk[None, :]
        dst_off = (rr * ctot + co)[:, None] * P + kk[None, :]
    v = tl.load(src + src_off, mask=m)
    tl.store(dst + dst_off, v.to(dst.dtype.element_ty), mask=m)


@triton.jit
def _colstack_map(
    p0,
    p1,
    p2,
    p3,
    dst,
    R,
    ctot,
    run0,
    run1,
    run2,
    run3,
    rs0,
    rs1,
    rs2,
    rs3,
    co0,
    co1,
    co2,
    co3,
    P: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    X64: tl.constexpr,
):
    """One launch for up to 4 contiguous-run input slots (grid axis 2 = slot)."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_n = tl.program_id(2)
    rr = pid_r * BR + tl.arange(0, BR)
    kk = pid_c * BC + tl.arange(0, BC)
    rowm = rr < R
    if pid_n == 0:
        _band(p0, dst, rr, kk, rowm, run0, rs0, co0, ctot, P, X64)
    elif pid_n == 1:
        _band(p1, dst, rr, kk, rowm, run1, rs1, co1, ctot, P, X64)
    elif pid_n == 2:
        _band(p2, dst, rr, kk, rowm, run2, rs2, co2, ctot, P, X64)
    else:
        _band(p3, dst, rr, kk, rowm, run3, rs3, co3, ctot, P, X64)


@triton.jit
def _colstack_general(
    src,
    dst,
    R,
    run_len,
    row_stride,
    col_stride,
    col_off,
    dst_row_stride,
    P: tl.constexpr,
    D3: tl.constexpr,
    D4: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    X64: tl.constexpr,
):
    """Fallback for arbitrary source layouts: decomposes the flat tail index."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rr = pid_r * BR + tl.arange(0, BR)
    kk = pid_c * BC + tl.arange(0, BC)
    m = (rr[:, None] < R) & (kk[None, :] < run_len)

    c = kk // P
    p = kk % P
    t_off = (p // (D3 * D4)) * S2 + ((p // D4) % D3) * S3 + (p % D4) * S4
    if X64:
        src_off = (
            rr.to(tl.int64)[:, None] * row_stride
            + (c.to(tl.int64) * col_stride + t_off)[None, :]
        )
        dst_off = (rr.to(tl.int64) * dst_row_stride + col_off)[:, None] * P + kk[
            None, :
        ]
    else:
        src_off = rr[:, None] * row_stride + (c * col_stride + t_off)[None, :]
        dst_off = (rr * dst_row_stride + col_off)[:, None] * P + kk[None, :]

    v = tl.load(src + src_off, mask=m)
    tl.store(dst + dst_off, v.to(dst.dtype.element_ty), mask=m)


def _plan(maxrun, esize):
    """Program tile: about _BUDGET bytes per direction, vector friendly."""
    t = _BUDGET // esize
    if t < 64:
        t = 64
    n = max(1, maxrun)
    p2 = 1 << (n - 1).bit_length()
    bc = p2 if p2 < t else t
    br = t // bc
    return (br if br > 1 else 1), bc


def column_stack(*args, **kwargs):
    logger.debug("GEMS_MTHREADS COLUMN_STACK")
    # ---- tolerant argument normalisation (list / tuple / varargs) ----
    if kwargs:
        ts = kwargs.get("tensors", None)
        if ts is None:
            for _v in kwargs.values():
                ts = _v
                break
        if ts is None:
            raise RuntimeError("column_stack expects a non-empty TensorList")
        if isinstance(ts, torch.Tensor):
            ts = (ts,)
        if args:
            ts = tuple(ts) + args
    elif len(args) == 1:
        ts = args[0]
        if isinstance(ts, torch.Tensor):
            ts = (ts,)
    else:
        ts = args

    tensors = list(ts)
    n = len(tensors)
    if n == 0:
        raise RuntimeError("column_stack expects a non-empty TensorList")

    t0 = tensors[0]
    d0 = t0.dim()
    if d0 >= 2:
        shp = t0.shape
        nd = d0
        R = shp[0]
        tail = tuple(shp[2:])
    else:
        nd = 2
        R = t0.numel()
        tail = ()
    T = 1
    for s in tail:
        T *= s

    # ---- validation (cat's checks after the rank<2 promotion) + metadata ----
    out_dtype = t0.dtype
    metas = []
    ctot = 0
    maxrun = 1
    fast = True
    for i, t in enumerate(tensors):
        dt = t.dtype
        if dt != out_dtype:
            out_dtype = torch.promote_types(out_dtype, dt)
        p = t.view(torch.uint8) if dt == torch.bool else t
        d = t.dim()
        if d >= 2:
            if d != nd:
                raise RuntimeError(
                    "Tensors must have same number of dimensions: got %d and %d"
                    % (nd, d)
                )
            st = t.stride()
            sh = t.shape
            if sh[0] != R:
                raise RuntimeError(
                    "Sizes of tensors must match except in dimension 1. "
                    "Expected size %d but got size %d for tensor number %d in the list."
                    % (R, sh[0], i)
                )
            ok = True
            for dd in range(2, nd):
                if sh[dd] != tail[dd - 2]:
                    raise RuntimeError(
                        "Sizes of tensors must match except in dimension 1. "
                        "Expected size %d but got size %d for tensor number %d in the list."
                        % (tail[dd - 2], sh[dd], i)
                    )
                if dd > 2 and st[dd - 1] != st[dd] * sh[dd]:
                    ok = False
            if nd > 2 and st[nd - 1] != 1:
                ok = False
            rs = st[0]
            cs = st[1]
            d1 = sh[1]
        elif d == 1:
            if nd != 2:
                raise RuntimeError(
                    "Tensors must have same number of dimensions: got %d and %d"
                    % (nd, 2)
                )
            if t.shape[0] != R:
                raise RuntimeError(
                    "Sizes of tensors must match except in dimension 1. "
                    "Expected size %d but got size %d for tensor number %d in the list."
                    % (R, t.shape[0], i)
                )
            rs = t.stride(0)
            cs = 0
            d1 = 1
            ok = True
        else:
            if nd != 2:
                raise RuntimeError(
                    "Tensors must have same number of dimensions: got %d and %d"
                    % (nd, 2)
                )
            if R != 1:
                raise RuntimeError(
                    "Sizes of tensors must match except in dimension 1. "
                    "Expected size %d but got size %d for tensor number %d in the list."
                    % (R, 1, i)
                )
            rs = 0
            cs = 0
            d1 = 1
            ok = True
        run_i = d1 * T
        metas.append((p, rs, cs, run_i, ctot, ok))
        if run_i > maxrun:
            maxrun = run_i
        if not ok or not (cs == T or run_i == T):
            fast = False
        ctot += d1

    out = torch.empty((R, ctot) + tail, dtype=out_dtype, device=t0.device)
    dst = out.view(torch.uint8) if out_dtype == torch.bool else out
    BR, BC = _plan(maxrun, out_dtype.itemsize)

    gr = (R + BR - 1) // BR
    if gr < 1:
        gr = 1
    gc = (maxrun + BC - 1) // BC
    if gc < 1:
        gc = 1

    x64 = R * ctot * T >= 2147483000
    if not x64:
        for m in metas:
            if (R - 1) * m[1] + m[3] > 2147483000:
                x64 = True
                break

    if fast:
        # ---- primary path: one launch per group of up to 4 inputs ----
        for base in range(0, n, 4):
            grp = metas[base : base + 4]
            k = len(grp)
            if k < 4:
                pad = (grp[-1][0], 0, 0, 0, 0, True)
                grp = grp + [pad] * (4 - k)
            _colstack_map[(gr, gc, k)](
                grp[0][0],
                grp[1][0],
                grp[2][0],
                grp[3][0],
                dst,
                R,
                ctot,
                grp[0][3],
                grp[1][3],
                grp[2][3],
                grp[3][3],
                grp[0][1],
                grp[1][1],
                grp[2][1],
                grp[3][1],
                grp[0][4],
                grp[1][4],
                grp[2][4],
                grp[3][4],
                T,
                BR,
                BC,
                x64,
            )
        return out

    # ---- fallback: exact per-input stride decomposition ----
    if nd <= 3:
        D3 = 1
        D4 = 1
    elif nd == 4:
        D3 = tail[1]
        D4 = 1
    elif nd == 5:
        D3 = tail[1]
        D4 = tail[2]
    else:
        D3 = 1
        D4 = 1
    for t, rs, cs, run_i, coff, _ok in metas:
        d = t.dim()
        if nd <= 3:
            s2 = t.stride(2) if d >= 3 else 0
            s3 = 0
            s4 = 0
        elif nd == 4:
            s2 = t.stride(2)
            s3 = t.stride(3)
            s4 = 0
        else:
            s2 = t.stride(2)
            s3 = t.stride(3)
            if nd == 5:
                s4 = t.stride(4)
            else:
                good = t.stride(d - 1) == 1
                j = d - 2
                while good and j >= 2:
                    good = t.stride(j) == t.stride(j + 1) * t.shape[j + 1]
                    j -= 1
                if not good:
                    raise RuntimeError(
                        "column_stack: unsupported non-contiguous tail layout"
                    )
                s2 = 1
                s3 = 0
                s4 = 0
        g_i = (run_i + BC - 1) // BC
        if g_i < 1:
            g_i = 1
        _colstack_general[(gr, g_i)](
            t,
            dst,
            R,
            run_i,
            rs,
            cs,
            coff,
            ctot,
            T,
            D3,
            D4,
            s2,
            s3,
            s4,
            BR,
            BC,
            x64,
        )
    return out
