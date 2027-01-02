"""Triton implementation of ``hash_tensor`` (XOR hash reduction).

out[o] = XOR over every element whose kept-dim coordinates equal o of
widen64(bits(x[i])), where widen64 reproduces ATen's widening:

  * float32 / float16 / bfloat16   -> value-converted to float64, then bitcast
  * float64 / int64                -> bitcast of the own 64-bit pattern
  * int32 / int16 / int8           -> sign-extended to int64, then bitcast
  * uint8 / uint16 / uint32 / bool -> zero-extended to uint64

XOR is associative, commutative and bit exact, so any split / ordering /
multi-pass decomposition of the reduction is bit-identical to the reference.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_CODE = {
    torch.float32: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.float64: 3,
    torch.int64: 4,
    torch.int32: 5,
    torch.int16: 6,
    torch.int8: 7,
    torch.uint8: 8,
    torch.bool: 9,
}

_TARGET_PROGS = 256
_MAX_SPLIT = 256
_COMB_BLOCK = 32
_COMB_BS = 16


def _cdiv(a, b):
    return -(-a // b)


@triton.jit
def _xor2(a, b):
    return a ^ b


@triton.jit
def _widen(v, CODE: tl.constexpr):
    if CODE < 3:  # float32 / float16 / bfloat16 -> float64 pattern
        return v.to(tl.float64).to(tl.uint64, bitcast=True)
    elif (CODE == 3) or (CODE == 4):  # own 64-bit pattern
        return v.to(tl.uint64, bitcast=True)
    elif CODE < 8:  # int32 / int16 / int8 -> sign-extended int64 pattern
        return v.to(tl.int64).to(tl.uint64, bitcast=True)
    else:  # uint8 / uint16 / uint32 / bool / uint64 -> zero-extended
        return v.to(tl.uint64)


_CFGS = [
    triton.Config({"BLOCK_O": 1}, num_warps=4),
    triton.Config({"BLOCK_O": 2}, num_warps=4),
    triton.Config({"BLOCK_O": 2}, num_warps=8),
    triton.Config({"BLOCK_O": 4}, num_warps=8),
]


@triton.autotune(configs=_CFGS, key=["rows", "cols", "col_chunk", "out_stride", "dt"])
@triton.jit
def _k_cols(
    x_ptr,
    out_ptr,
    rows,
    cols,
    col_chunk,
    out_stride,
    dt,
    CODE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_O: tl.constexpr,
):
    """XOR-reduce a contiguous ``cols`` run per row (reduce axis stride 1).

    Full tiles are loaded with only the row mask (constant inside a vector, so
    the loads stay vectorized); a single masked tile handles the remainder.
    """
    pid_o = tl.program_id(0)
    pid_s = tl.program_id(1)
    o0 = pid_o * BLOCK_O
    ol = tl.arange(0, BLOCK_O)
    om = (o0 + ol) < rows
    start = pid_s * col_chunk
    stop = tl.minimum(start + col_chunk, cols)
    base = x_ptr + (o0.to(tl.int64) * cols + start)
    offs = ol[:, None] * cols + tl.arange(0, BLOCK_C)[None, :]
    acc = tl.zeros([BLOCK_O, BLOCK_C], dtype=tl.uint64)
    span = stop - start
    full = span // BLOCK_C
    for i in range(0, full):
        v = tl.load(base + i * BLOCK_C + offs, mask=om[:, None], other=0)
        acc ^= _widen(v, CODE)
    if full * BLOCK_C < span:
        cm = (start + full * BLOCK_C + tl.arange(0, BLOCK_C)) < stop
        v = tl.load(
            base + full * BLOCK_C + offs, mask=om[:, None] & cm[None, :], other=0
        )
        acc ^= _widen(v, CODE)
    res = tl.reduce(acc, 1, _xor2)
    tl.store(out_ptr + (o0 + ol) * out_stride + pid_s, res, mask=om)


@triton.jit
def _k_mid(
    x_ptr,
    out_ptr,
    outer,
    n,
    inner,
    j_chunk,
    out_stride,
    CODE: tl.constexpr,
    BLOCK_O: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """XOR-reduce an interior block of extent ``n`` with row stride ``inner``.

    Every (outer, inner) lane keeps its own 64-bit accumulator, so lanes are
    reduced independently and the whole tile is stored.
    """
    pid_o = tl.program_id(0)
    pid_i = tl.program_id(1)
    pid_s = tl.program_id(2)
    o0 = pid_o * BLOCK_O
    ol = tl.arange(0, BLOCK_O)
    om = (o0 + ol) < outer
    i0 = pid_i * BLOCK_I
    il = tl.arange(0, BLOCK_I)
    im = (i0 + il) < inner
    j_start = pid_s * j_chunk
    j_stop = tl.minimum(j_start + j_chunk, n)
    base = x_ptr + ((o0 + ol).to(tl.int64) * (n * inner))[:, None] + (i0 + il)[None, :]
    acc = tl.zeros([BLOCK_O, BLOCK_I], dtype=tl.uint64)
    msk = om[:, None] & im[None, :]
    for j in range(j_start, j_stop):
        v = tl.load(base + j * inner, mask=msk, other=0)
        acc ^= _widen(v, CODE)
    oidx = (((o0 + ol) * inner)[:, None] + (i0 + il)[None, :]) * out_stride + pid_s
    tl.store(out_ptr + oidx, acc, mask=msk)


@triton.jit
def _k_combine(
    p_ptr, out_ptr, total, split, BLOCK: tl.constexpr, BLOCK_S: tl.constexpr
):
    """XOR-combine the ``split`` stage-1 partials of each output element."""
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    m = o < total
    acc = tl.zeros([BLOCK], dtype=tl.uint64)
    s0 = 0
    while s0 < split:
        s = s0 + tl.arange(0, BLOCK_S)
        v = tl.load(
            p_ptr + o[:, None] * split + s[None, :],
            mask=m[:, None] & (s[None, :] < split),
            other=0,
        )
        acc ^= tl.reduce(v, 1, _xor2)
        s0 += BLOCK_S
    tl.store(out_ptr + o, acc, mask=m)


@triton.jit
def _k_copy(src_ptr, dst_ptr, numel, nd, sp_ptr, sz_ptr, st_ptr, BLOCK: tl.constexpr):
    """Materialize a contiguous copy of a strided tensor (element values only)."""
    pid = tl.program_id(0)
    idx = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    m = idx < numel
    off = tl.zeros([BLOCK], dtype=tl.int64)
    for d in range(0, nd):
        sp = tl.load(sp_ptr + d)
        sz = tl.load(sz_ptr + d)
        st = tl.load(st_ptr + d)
        off += ((idx // sp) % sz) * st
    v = tl.load(src_ptr + off, mask=m, other=0)
    tl.store(dst_ptr + idx, v, mask=m)


def _combine(part, dst, total, split):
    _k_combine[(_cdiv(total, _COMB_BLOCK),)](
        part, dst, total, split, BLOCK=_COMB_BLOCK, BLOCK_S=_COMB_BS, num_warps=4
    )


def _warps(tile):
    w = tile // 256
    if w < 1:
        w = 1
    elif w > 8:
        w = 8
    return w


def _run_cols(src, dst, rows, cols, code, device):
    """XOR-reduce a contiguous block (inner == 1) into ``dst``."""
    blk_c = min(triton.next_power_of_2(cols), 1024) if cols > 0 else 32
    if blk_c < 32:
        blk_c = 32
    sppl = 1
    if cols > 0 and rows < _TARGET_PROGS:
        want = _cdiv(_TARGET_PROGS, rows)
        lim = _cdiv(cols, blk_c)
        sppl = want if want < lim else lim
        if sppl > _MAX_SPLIT:
            sppl = _MAX_SPLIT
        if sppl < 1:
            sppl = 1
    chunk = _cdiv(cols, sppl)

    def grid(meta):
        return (_cdiv(rows, meta["BLOCK_O"]), sppl)

    if sppl == 1:
        _k_cols[grid](src, dst, rows, cols, chunk, 1, code, CODE=code, BLOCK_C=blk_c)
    else:
        part = torch.empty(rows * sppl, dtype=torch.uint64, device=device)
        _k_cols[grid](
            src, part, rows, cols, chunk, sppl, code, CODE=code, BLOCK_C=blk_c
        )
        _combine(part, dst, rows, sppl)


def _run_mid(src, dst, outer, n, inner, code, device):
    """XOR-reduce an interior block of extent ``n`` (row stride ``inner``)."""
    blk_i = min(triton.next_power_of_2(inner), 1024)
    if blk_i < 1:
        blk_i = 1
    blk_o = min(2048 // blk_i, triton.next_power_of_2(outer))
    if blk_o < 1:
        blk_o = 1
    sppl = 1
    if n > 0:
        np0 = _cdiv(outer, blk_o) * _cdiv(inner, blk_i)
        if np0 < _TARGET_PROGS:
            want = _cdiv(_TARGET_PROGS, np0)
            sppl = want if want < n else n
            if sppl > _MAX_SPLIT:
                sppl = _MAX_SPLIT
            if sppl < 1:
                sppl = 1
    jchunk = _cdiv(n, sppl)
    grid = (_cdiv(outer, blk_o), _cdiv(inner, blk_i), sppl)
    warps = _warps(blk_o * blk_i)
    if sppl == 1:
        _k_mid[grid](
            src,
            dst,
            outer,
            n,
            inner,
            jchunk,
            1,
            CODE=code,
            BLOCK_O=blk_o,
            BLOCK_I=blk_i,
            num_warps=warps,
        )
    else:
        tot = outer * inner
        part = torch.empty(tot * sppl, dtype=torch.uint64, device=device)
        _k_mid[grid](
            src,
            part,
            outer,
            n,
            inner,
            jchunk,
            sppl,
            CODE=code,
            BLOCK_O=blk_o,
            BLOCK_I=blk_i,
            num_warps=warps,
        )
        _combine(part, dst, tot, sppl)


def hash_tensor(self, dim=[], keepdim=False, mode=0):
    logger.debug("GEMS_MTHREADS HASH_TENSOR")
    x = self
    if mode != 0:
        raise RuntimeError("Unknown hash_tensor mode: {}".format(mode))
    code = _CODE.get(x.dtype)
    if code is None:
        raise NotImplementedError(
            "\"xor_sum\" not implemented for '{}'".format(
                str(x.dtype).replace("torch.", "")
            )
        )
    nd = x.dim()
    if nd == 0:
        flat = torch.empty(1, dtype=torch.uint64, device=x.device)
        _run_cols(x.view(1), flat, 1, 1, code, x.device)
        return flat.view([1] * nd if keepdim else [])

    if dim is None:
        dims = list(range(nd))
        user_dims = False
    elif isinstance(dim, int):
        dims = [dim]
        user_dims = True
    else:
        dims = [int(d) for d in dim]
        user_dims = len(dims) > 0
        if not user_dims:
            dims = list(range(nd))

    red = [False] * nd
    for d in dims:
        if d < -nd or d >= nd:
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -nd, nd - 1, d
                )
            )
        dd = d + nd if d < 0 else d
        if red[dd]:
            raise RuntimeError(
                "dim {} appears multiple times in the list of dims".format(dd)
            )
        red[dd] = True

    device = x.device
    shape = x.shape

    if x.numel() == 0:
        if not user_dims:
            raise RuntimeError(
                "hash_tensor: Expected reduction dim to be specified for "
                "input.numel() == 0. Specify the reduction dim with the 'dim' argument."
            )
        for i in range(nd):
            if red[i] and shape[i] == 0:
                raise IndexError(
                    "hash_tensor: Expected reduction dim {} to have non-zero size.".format(
                        i
                    )
                )

    out_numel = 1
    for i in range(nd):
        if not red[i]:
            out_numel *= shape[i]

    if keepdim:
        out_shape = [1 if red[i] else shape[i] for i in range(nd)]
    else:
        out_shape = [shape[i] for i in range(nd) if not red[i]]

    flat = torch.empty(out_numel, dtype=torch.uint64, device=device)
    if out_numel == 0:
        return flat.view(out_shape)

    cur = x
    if not x.is_contiguous():
        cur = torch.empty(x.numel(), dtype=x.dtype, device=device)
        st = x.stride()
        sp = []
        p = 1
        for v in reversed(shape):
            sp.append(p)
            p *= v
        sp.reverse()
        numel = x.numel()
        _k_copy[(_cdiv(numel, 1024),)](
            x,
            cur,
            numel,
            nd,
            torch.tensor(sp, dtype=torch.int64, device=device),
            torch.tensor(list(shape), dtype=torch.int64, device=device),
            torch.tensor(list(st), dtype=torch.int64, device=device),
            BLOCK=1024,
            num_warps=4,
        )

    # Decompose the contiguous layout into alternating kept / reduced blocks.
    bl = []
    for i in range(nd):
        r = red[i]
        s = shape[i]
        if bl and bl[-1][0] == r:
            bl[-1][1] *= s
        else:
            bl.append([r, s])

    nred = 0
    for b in bl:
        if b[0]:
            nred += 1

    while nred > 0:
        i = len(bl) - 1
        while not bl[i][0]:
            i -= 1
        n = bl[i][1]
        inner = 1
        for k in range(i + 1, len(bl)):
            inner *= bl[k][1]
        outer = 1
        for k in range(i):
            outer *= bl[k][1]
        last = nred == 1
        dst = (
            flat
            if last
            else torch.empty(outer * inner, dtype=torch.uint64, device=device)
        )
        if inner == 1:
            _run_cols(cur, dst, outer, n, code, device)
        else:
            _run_mid(cur, dst, outer, n, inner, code, device)
        bl.pop(i)
        if 0 < i < len(bl) and bl[i - 1][0] == bl[i][0]:
            bl[i - 1][1] *= bl[i][1]
            bl.pop(i)
        nred -= 1
        cur = dst
        code = 12

    return flat.view(out_shape)
