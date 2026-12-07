"""quantized_max_pool1d implemented with Triton kernels.

Reference contract (recovered from the CPU aten kernel of this torch build,
which is the only backend implementing aten::quantized_max_pool1d):

  * view the input as 2-D x[r, l], r in [0, M), M = numel / L_in
  * L_out = div_rtn(L_in + 2p - d(K-1) - 1 + (ceil_mode ? s-1 : 0), s) + 1,
    and for ceil_mode L_out -= 1 when (L_out-1)*s >= L_in + p
  * y[r, o] = max over k of x[r, o*s - p + k*d] over the in-range taps only;
    out-of-range taps are skipped, so an all-out-of-range window yields the
    integer type's lower bound (0 for quint8, -128 for qint8, INT32_MIN for qint32)
  * the output carries the input's per-tensor scale / zero_point / qscheme / dtype
  * a zero *channel* dim raises "input dimensions must be non-zero.", L_out <= 0
    raises "Invalid computed output size", and an empty *batch* (n == 0 with
    non-zero channels and length) returns an empty tensor without pooling

All arithmetic is integer-exact: max over the quantized integer representation.
Storage is reached through zero-copy aliases (uint8 for the byte dtypes, where a
128-xor keeps qint8 order; int32 for qint32) and the output tensor clones the
input's quantizer, so a call is one allocation plus one kernel launch.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024
_NUM_WARPS = 4

_empty_like = torch.empty_like
_empty_quantized = torch._empty_affine_quantized
_contig_format = torch.contiguous_format


@triton.jit
def _qpool_row_kernel(
    x_ptr,
    y_ptr,
    L_in,
    L_out,
    K: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    SENT: tl.constexpr,
    FLIP: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    LO_TAPS: tl.constexpr,
):
    """Packed rows, one program per (row, column block): no index division.

    EVEN means BLOCK divides L_out, so no tail predicate is needed at all.
    LO_TAPS is ceil(padding/dilation): only those leading taps can fall below
    index 0, so every later tap skips the lower bound test.
    """
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ptrs = x_ptr + row * L_in
    out_ptrs = y_ptr + row * L_out + col
    base = col * S - P
    if WIDE:
        acc = tl.full([BLOCK], -2147483648, tl.int32)
    else:
        acc = tl.zeros([BLOCK], tl.int32)
    if EVEN:
        for k in tl.static_range(0, K):
            pos = base + k * D
            if k < LO_TAPS:
                ok = (pos >= 0) & (pos < L_in)
            else:
                ok = pos < L_in
            v = tl.load(ptrs + pos, mask=ok, other=SENT)
            w = v.to(tl.int32)
            if FLIP:
                w = w ^ 128
            acc = tl.maximum(acc, w)
        if WIDE:
            tl.store(out_ptrs, acc)
        else:
            if FLIP:
                acc = acc ^ 128
            tl.store(out_ptrs, acc.to(tl.uint8))
    else:
        mask = col < L_out
        for k in tl.static_range(0, K):
            pos = base + k * D
            if k < LO_TAPS:
                ok = mask & (pos >= 0) & (pos < L_in)
            else:
                ok = mask & (pos < L_in)
            v = tl.load(ptrs + pos, mask=ok, other=SENT)
            w = v.to(tl.int32)
            if FLIP:
                w = w ^ 128
            acc = tl.maximum(acc, w)
        if WIDE:
            tl.store(out_ptrs, acc, mask=mask)
        else:
            if FLIP:
                acc = acc ^ 128
            tl.store(out_ptrs, acc.to(tl.uint8), mask=mask)


@triton.jit
def _qpool_flat_kernel(
    x_ptr,
    y_ptr,
    L_in,
    L_out,
    n_out,
    K: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    SENT: tl.constexpr,
    FLIP: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Packed rows: row r occupies elements [r*L_in, (r+1)*L_in)."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_out
    row = idx // L_out
    col = idx - row * L_out
    ptrs = x_ptr + row * L_in
    base = col * S - P
    if WIDE:
        acc = tl.full([BLOCK], -2147483648, tl.int32)
    else:
        acc = tl.zeros([BLOCK], tl.int32)
    for k in tl.static_range(0, K):
        pos = base + k * D
        ok = mask & (pos >= 0) & (pos < L_in)
        v = tl.load(ptrs + pos, mask=ok, other=SENT)
        w = v.to(tl.int32)
        if FLIP:
            w = w ^ 128
        acc = tl.maximum(acc, w)
    if WIDE:
        tl.store(y_ptr + idx, acc, mask=mask)
    else:
        if FLIP:
            acc = acc ^ 128
        tl.store(y_ptr + idx, acc.to(tl.uint8), mask=mask)


@triton.jit
def _qpool_strided_kernel(
    x_ptr,
    y_ptr,
    L_in,
    L_out,
    n_out,
    rs0,
    rs1,
    sL,
    K: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BATCHED: tl.constexpr,
    SENT: tl.constexpr,
    FLIP: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """General layout: honour arbitrary (n, c, l) strides."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_out
    row = idx // L_out
    col = idx - row * L_out
    if BATCHED:
        n = row // C
        c = row - n * C
        ptrs = x_ptr + n * rs0 + c * rs1
    else:
        ptrs = x_ptr + row * rs0
    base = col * S - P
    if WIDE:
        acc = tl.full([BLOCK], -2147483648, tl.int32)
    else:
        acc = tl.zeros([BLOCK], tl.int32)
    for k in tl.static_range(0, K):
        pos = base + k * D
        ok = mask & (pos >= 0) & (pos < L_in)
        v = tl.load(ptrs + pos * sL, mask=ok, other=SENT)
        w = v.to(tl.int32)
        if FLIP:
            w = w ^ 128
        acc = tl.maximum(acc, w)
    if WIDE:
        tl.store(y_ptr + idx, acc, mask=mask)
    else:
        if FLIP:
            acc = acc ^ 128
        tl.store(y_ptr + idx, acc.to(tl.uint8), mask=mask)


# Exact aten argument-expansion diagnostics (verified against this torch build).
_MSG_KERNEL_SIZE = (
    "max_pool1d() kernel_size must be an int, list of ints or tuple of ints of size 1 "
    "but got size %d"
)
_MSG_STRIDE = (
    "max_pool1d() stride must be None, an int, list of ints, or tuple of ints of size 1 "
    "but got size %d"
)
_MSG_PADDING = (
    "max_pool1d() padding must be an int, list of ints, or tuple of ints of size 1 "
    "but got size %d"
)
_MSG_DILATION = (
    "max_pool1d() dilation must be an int, list of ints or tuple of ints of size 1 "
    "but got size %d"
)


def _param1(v, msg, default, allow_empty=True):
    if isinstance(v, (list, tuple)):
        n = len(v)
        if n == 0 and allow_empty:
            return default
        if n != 1:
            raise RuntimeError(msg % n)
        return int(v[0])
    if v is None:
        return default
    return int(v)


def _geom(kernel_size, stride, padding, dilation):
    if type(kernel_size) is int:
        k = kernel_size
    else:
        k = _param1(kernel_size, _MSG_KERNEL_SIZE, None, False)
        if k is None:
            raise RuntimeError(_MSG_KERNEL_SIZE % 0)
    s = stride if type(stride) is int else _param1(stride, _MSG_STRIDE, k)
    p = padding if type(padding) is int else _param1(padding, _MSG_PADDING, 0)
    d = dilation if type(dilation) is int else _param1(dilation, _MSG_DILATION, 1)

    if k <= 0:
        raise RuntimeError(
            "max_pool1d() kernel_size must be greater than zero, but got %d" % k
        )
    if s <= 0:
        raise RuntimeError(
            "max_pool1d() stride must be greater than zero, but got %d" % s
        )
    if d <= 0:
        raise RuntimeError(
            "max_pool1d() dilation must be greater than zero, but got %d" % d
        )
    if p < 0:
        raise RuntimeError("max_pool1d() padding must be non-negative, but got %d" % p)
    if p * 2 > k:
        raise RuntimeError(
            "max_pool1d() padding should be at most half of kernel size, but got "
            "padding=%d and kernel_size=%d" % (p, k)
        )
    return k, s, p, d


def quantized_max_pool1d(
    self, kernel_size, stride=[], padding=0, dilation=1, ceil_mode=False
):
    logger.debug("GEMS_MTHREADS QUANTIZED_MAX_POOL1D")
    k, s, p, d = _geom(kernel_size, stride, padding, dilation)

    shape = self.shape
    nd = len(shape)
    if nd == 3:
        n, c, l_in = shape
        n_rows = n * c
        batched = True
    elif nd == 2:
        c, l_in = shape
        n_rows = c
        batched = False
    else:
        raise RuntimeError(
            "max_pool1d() Expected 2D or 3D input tensor, but got %s" % (list(shape),)
        )

    if c == 0:
        raise RuntimeError("input dimensions must be non-zero.")

    l_out = (l_in + 2 * p - d * (k - 1) - 1 + (s - 1 if ceil_mode else 0)) // s + 1
    if ceil_mode and (l_out - 1) * s >= l_in + p:
        l_out -= 1
    if l_out <= 0:
        raise RuntimeError("max_pool1d() Invalid computed output size: %d" % l_out)

    # Allocation: cloning the quantizer of an input slice inherits scale,
    # zero_point, qscheme and dtype without any device copy; the fallback is
    # used when the pooled length exceeds the input length.
    if l_out <= l_in:
        try:
            out = _empty_like(self.narrow(-1, 0, l_out), memory_format=_contig_format)
        except Exception:
            out = _empty_quantized(
                tuple(shape[:-1]) + (l_out,),
                scale=self.q_scale(),
                zero_point=self.q_zero_point(),
                dtype=self.dtype,
                device=self.device,
            )
    else:
        out = _empty_quantized(
            tuple(shape[:-1]) + (l_out,),
            scale=self.q_scale(),
            zero_point=self.q_zero_point(),
            dtype=self.dtype,
            device=self.device,
        )

    n_out = n_rows * l_out
    if n_out == 0:
        # empty batch: the reference returns an empty tensor without pooling
        return out

    qdtype = self.dtype
    if qdtype == torch.quint8:
        sent = 0
        flip = False
        wide = False
        x = self.view(torch.uint8)
        y = out.view(torch.uint8)
    elif qdtype == torch.qint8:
        sent = 128
        flip = True
        wide = False
        x = self.view(torch.uint8)
        y = out.view(torch.uint8)
    else:
        sent = -2147483648
        flip = False
        wide = True
        x = self.view(torch.int32)
        y = out.view(torch.int32)

    if self.is_contiguous():
        if n_rows < 65536:
            _qpool_row_kernel[((l_out + _BLOCK - 1) // _BLOCK, n_rows)](
                x,
                y,
                l_in,
                l_out,
                k,
                s,
                p,
                d,
                sent,
                flip,
                wide,
                _BLOCK,
                l_out % _BLOCK == 0,
                (p + d - 1) // d,
                num_warps=_NUM_WARPS,
            )
        else:
            _qpool_flat_kernel[((n_out + _BLOCK - 1) // _BLOCK,)](
                x,
                y,
                l_in,
                l_out,
                n_out,
                k,
                s,
                p,
                d,
                sent,
                flip,
                wide,
                _BLOCK,
                num_warps=_NUM_WARPS,
            )
    else:
        st = self.stride()
        grid = ((n_out + _BLOCK - 1) // _BLOCK,)
        if batched:
            _qpool_strided_kernel[grid](
                x,
                y,
                l_in,
                l_out,
                n_out,
                st[0],
                st[1],
                st[2],
                k,
                s,
                p,
                d,
                c,
                batched,
                sent,
                flip,
                wide,
                _BLOCK,
                num_warps=_NUM_WARPS,
            )
        else:
            _qpool_strided_kernel[grid](
                x,
                y,
                l_in,
                l_out,
                n_out,
                st[0],
                0,
                st[1],
                k,
                s,
                p,
                d,
                1,
                batched,
                sent,
                flip,
                wide,
                _BLOCK,
                num_warps=_NUM_WARPS,
            )
    return out
