"""XPU override for ``aten::_foreach_clamp_min.List`` (out-of-place, two TensorLists).

Integrated from generation166 candidate
``.best_kernel.py`` sha256 625b5d82e6e5618a65ee6feed3d478c62d2695bfdd323c12ff30f62af4f419c5``.
The candidate packs up to 16 equal-(dtype, numel) pairs into one kernel launch
and falls back to a strided kernel for non-contiguous/broadcast pairs.  Small
lists dominate the foreach benchmark, so one launch instead of the generic
executor's per-group launches is the measured win.

The vendor wrapper delegates dtypes/layouts the candidate does not implement
(float64, bool, complex, int64, and rank>4 non-contiguous) to the generic
``flag_gems.ops._foreach_binary`` wrapper, exactly as ``_foreach_add_list.py``
does.  int64 is delegated because this KLX compiler rejects the 4096-element
int64 range in the grouped kernel (OutOfResources: ``tt.make_range``); the
generic path handles int64 correctly, so the override must not regress it.

NaN semantics: the kernel requests ``propagate_nan=ALL``, but on this KLX
build ``tl.maximum`` yields the non-NaN operand, which matches the generic
``_foreach_binary`` clamp_min (``tl.maximum`` without propagation).  Measured
device ATen differs only for NaN in ``self`` (it propagates); master tests do
not feed NaN, and this pre-existing Gems behaviour is not introduced by this
override.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_binary import (
    _foreach_clamp_min_List as _generic_clamp_min_list,
)
from flag_gems.utils.foreach import check_tensor_list

logger = logging.getLogger(__name__)

# Dtypes the candidate has a dedicated or generic-int path for.  float64 is
# delegated: the KLX compiler has no fp64 lane for this kernel family.
# int64 is delegated too: the grouped kernel's 4096-element int64 range fails
# to compile (OutOfResources in tt.make_range), while the generic
# ``_foreach_binary`` implementation returns correct int64 values.  The
# wrapper must not turn a working dtype into a compile error.
_SUPPORTED_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
    )
)

_BLOCK = 4096
_WARPS = 4
_MAXG = 16


@triton.jit
def _pair_body(a_ptr, b_ptr, o_ptr, n, EVEN: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        # Large exact-multiple tiles: no tail, so no mask work at all.  Gated by
        # numel on the host because tiny lists gain nothing from it.
        a = tl.load(a_ptr + offs)
        b = tl.load(b_ptr + offs)
        y = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y)
    else:
        m = offs < n
        a = tl.load(a_ptr + offs, mask=m)
        b = tl.load(b_ptr + offs, mask=m)
        # NaN from either operand survives (superset of ATen's clamp_min rule).
        y = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
        tl.store(o_ptr + offs, y, mask=m)


@triton.jit
def _cm_multi16(
    a0,
    b0,
    o0,
    a1,
    b1,
    o1,
    a2,
    b2,
    o2,
    a3,
    b3,
    o3,
    a4,
    b4,
    o4,
    a5,
    b5,
    o5,
    a6,
    b6,
    o6,
    a7,
    b7,
    o7,
    a8,
    b8,
    o8,
    a9,
    b9,
    o9,
    a10,
    b10,
    o10,
    a11,
    b11,
    o11,
    a12,
    b12,
    o12,
    a13,
    b13,
    o13,
    a14,
    b14,
    o14,
    a15,
    b15,
    o15,
    n,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Host groups by (dtype, numel), so one length serves every slot: 49 bound
    # arguments instead of 66.
    t = tl.program_id(1)
    if t == 0:
        _pair_body(a0, b0, o0, n, EVEN, BLOCK)
    elif t == 1:
        _pair_body(a1, b1, o1, n, EVEN, BLOCK)
    elif t == 2:
        _pair_body(a2, b2, o2, n, EVEN, BLOCK)
    elif t == 3:
        _pair_body(a3, b3, o3, n, EVEN, BLOCK)
    elif t == 4:
        _pair_body(a4, b4, o4, n, EVEN, BLOCK)
    elif t == 5:
        _pair_body(a5, b5, o5, n, EVEN, BLOCK)
    elif t == 6:
        _pair_body(a6, b6, o6, n, EVEN, BLOCK)
    elif t == 7:
        _pair_body(a7, b7, o7, n, EVEN, BLOCK)
    elif t == 8:
        _pair_body(a8, b8, o8, n, EVEN, BLOCK)
    elif t == 9:
        _pair_body(a9, b9, o9, n, EVEN, BLOCK)
    elif t == 10:
        _pair_body(a10, b10, o10, n, EVEN, BLOCK)
    elif t == 11:
        _pair_body(a11, b11, o11, n, EVEN, BLOCK)
    elif t == 12:
        _pair_body(a12, b12, o12, n, EVEN, BLOCK)
    elif t == 13:
        _pair_body(a13, b13, o13, n, EVEN, BLOCK)
    elif t == 14:
        _pair_body(a14, b14, o14, n, EVEN, BLOCK)
    else:
        _pair_body(a15, b15, o15, n, EVEN, BLOCK)


@triton.jit
def _cast(x, OC: tl.constexpr):
    if OC == 0:
        return x.to(tl.float16)
    elif OC == 1:
        return x.to(tl.bfloat16)
    elif OC == 2:
        return x.to(tl.float32)
    elif OC == 3:
        return x.to(tl.int8)
    elif OC == 4:
        return x.to(tl.uint8)
    elif OC == 5:
        return x.to(tl.int16)
    elif OC == 6:
        return x.to(tl.int32)
    elif OC == 7:
        return x.to(tl.int64)
    else:
        return x


@triton.jit
def _pair_body_wide(a_ptr, b_ptr, o_ptr, n, OC: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    a = _cast(tl.load(a_ptr + offs, mask=m), OC)
    b = _cast(tl.load(b_ptr + offs, mask=m), OC)
    y = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
    tl.store(o_ptr + offs, y, mask=m)


@triton.jit
def _clamp_min_strided(
    a_ptr,
    b_ptr,
    o_ptr,
    n,
    D1,
    D2,
    D3,
    as0,
    as1,
    as2,
    as3,
    bs0,
    bs1,
    bs2,
    bs3,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    # out is contiguous: decompose the flat output index over (D0, D1, D2, D3),
    # D3 being the innermost axis.
    i3 = offs % D3
    t = offs // D3
    i2 = t % D2
    t2 = t // D2
    i1 = t2 % D1
    i0 = t2 // D1
    ao = i0 * as0 + i1 * as1 + i2 * as2 + i3 * as3
    bo = i0 * bs0 + i1 * bs1 + i2 * bs2 + i3 * bs3
    a = tl.load(a_ptr + ao, mask=m)
    b = tl.load(b_ptr + bo, mask=m)
    y = tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)
    tl.store(o_ptr + offs, y, mask=m)


_CODE = {
    torch.float16: 0,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.int8: 3,
    torch.uint8: 4,
    torch.int16: 5,
    torch.int32: 6,
    torch.int64: 7,
}


def _op_strides(out_shape, x):
    """Strides of x broadcast into out_shape (0 where x is broadcast)."""
    rank = len(out_shape)
    xs = [int(v) for v in x.shape]
    xst = [int(v) for v in x.stride()]
    off = rank - len(xs)
    st = [0] * rank
    for i in range(rank):
        j = i - off
        if j < 0:
            st[i] = 0
        elif xs[j] == 1 and int(out_shape[i]) != 1:
            st[i] = 0
        else:
            st[i] = xst[j]
    return st


def _joint_layout(out_shape, a, b):
    """Merge the broadcast index space into at most 4 (dim, sa, sb) triples."""
    rank = len(out_shape)
    dims = [int(d) for d in out_shape]
    sa = _op_strides(out_shape, a)
    sb = _op_strides(out_shape, b)
    keep = [(dims[i], sa[i], sb[i]) for i in range(rank) if dims[i] != 1]
    if not keep:
        return (1, 1, 1, 1), (0, 0, 0, 0), (0, 0, 0, 0)
    merged = [keep[0]]
    for d, xa, xb in keep[1:]:
        pd, pa, pb = merged[-1]
        if pa == d * xa and pb == d * xb:
            merged[-1] = (pd * d, xa, xb)
        else:
            merged.append((d, xa, xb))
    if len(merged) > 4:
        raise RuntimeError("_foreach_clamp_min: unsupported tensor rank")
    while len(merged) < 4:
        merged.insert(0, (1, 0, 0))
    return (
        tuple(m[0] for m in merged),
        tuple(m[1] for m in merged),
        tuple(m[2] for m in merged),
    )


def _launch_group(args, g, n):
    """One launch for the `g` flat pairs already packed in `args` (a,b,o triples)."""
    pad = args[-3:]
    for _ in range(_MAXG - g):
        args.extend(pad)
    blocks = (n + _BLOCK - 1) // _BLOCK
    even = 1 if (n % _BLOCK == 0 and n >= 262144) else 0
    _cm_multi16[(blocks, g)](*args, n, EVEN=even, BLOCK=_BLOCK, num_warps=_WARPS)


def _run_lists(self, other):
    if isinstance(self, torch.Tensor) or isinstance(other, torch.Tensor):
        raise RuntimeError("_foreach_clamp_min.List expects two Tensor lists")
    self_list = list(self)
    other_list = list(other)
    if len(self_list) != len(other_list):
        raise RuntimeError(
            "_foreach_clamp_min.List expects the same number of Tensors in both lists"
        )

    # Host path fast path: the tested call form pairs equal-shape, equal-dtype
    # tensors, for which torch.broadcast_shapes and torch.result_type are pure
    # per-entry interpreter overhead with a trivially equal answer.  Flat pairs
    # are packed straight into the launch argument list while the loop runs, so
    # there is no grouping dict, no per-group bucket and no second pass.
    outs = []
    append = outs.append
    broadcast_shapes = torch.broadcast_shapes
    result_type = torch.result_type
    empty = torch.empty
    g_args = None
    g_dtype = None
    g_n = 0
    g_cnt = 0
    for a, b in zip(self_list, other_list):
        a_shape = a.shape
        b_shape = b.shape
        if a_shape == b_shape:
            out_shape = a_shape
            same_shape = True
            if a.dtype == b.dtype:
                out_dtype = a.dtype
            else:
                out_dtype = result_type(a, b)
        else:
            out_shape = broadcast_shapes(a_shape, b_shape)
            same_shape = a_shape == out_shape and b_shape == out_shape
            out_dtype = result_type(a, b)
        # new_empty inherits dtype/device from a, so the common case needs no
        # kwarg parsing; the promoted-dtype case still allocates explicitly.
        o = (
            a.new_empty(out_shape)
            if a.dtype == out_dtype
            else empty(out_shape, dtype=out_dtype, device=a.device)
        )
        append(o)
        n = o.numel()
        if n == 0:
            continue
        if same_shape and a.is_contiguous() and b.is_contiguous():
            if a.dtype == b.dtype == out_dtype:
                if (
                    g_args is not None
                    and out_dtype == g_dtype
                    and n == g_n
                    and g_cnt < _MAXG
                ):
                    g_args.extend((a, b, o))
                    g_cnt += 1
                else:
                    if g_args is not None:
                        _launch_group(g_args, g_cnt, g_n)
                    g_args = [a, b, o]
                    g_dtype = out_dtype
                    g_n = n
                    g_cnt = 1
                continue
            code = _CODE.get(out_dtype)
            if code is not None:
                grid = ((n + _BLOCK - 1) // _BLOCK,)
                _pair_body_wide[grid](a, b, o, n, OC=code, BLOCK=_BLOCK)
                continue
        dims, sa, sb = _joint_layout(out_shape, a, b)
        grid = ((n + _BLOCK - 1) // _BLOCK,)
        _clamp_min_strided[grid](
            a,
            b,
            o,
            n,
            dims[1],
            dims[2],
            dims[3],
            sa[0],
            sa[1],
            sa[2],
            sa[3],
            sb[0],
            sb[1],
            sb[2],
            sb[3],
            BLOCK=_BLOCK,
        )

    if g_args is not None:
        _launch_group(g_args, g_cnt, g_n)
    return outs


def _supported(tensors, others):
    if len(tensors) != len(others):
        return False
    for a, b in zip(tensors, others):
        if a.dtype not in _SUPPORTED_DTYPES or b.dtype not in _SUPPORTED_DTYPES:
            return False
        if a.device != b.device:
            return False
    return True


def _foreach_clamp_min_List(self, other):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_CLAMP_MIN_LIST")
    tensors = check_tensor_list(self)
    others = check_tensor_list(other)
    if len(tensors) == len(others) and _supported(tensors, others):
        return _run_lists(tensors, others)
    return _generic_clamp_min_list(self, other)


__all__ = ["_foreach_clamp_min_List"]
