import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_REDUCTIONS = {"prod": 0, "mean": 1, "amax": 2, "amin": 3}
_BLOCK = 256


@libentry()
@triton.jit
def _index_reduce_scan_kernel(
    inp,
    index,
    source,
    output,
    outer,
    dim_size,
    inner,
    S,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
):
    # One program per output element; scans the whole source dim. No atomics
    # (required for prod and for duplicate indices, whose same-address atomics
    # are unreliable on this backend).
    pid = tl.program_id(0)
    inner_o = pid % inner
    t = pid // inner
    dim_o = t % dim_size
    outer_o = t // dim_size

    self_val = tl.load(inp + pid).to(ACC_DTYPE)

    if REDUCE == 0:
        acc = self_val if INCLUDE_SELF else 1.0
    elif REDUCE == 1:
        acc = self_val if INCLUDE_SELF else 0.0
    elif REDUCE == 2:
        acc = self_val if INCLUDE_SELF else float("-inf")
    else:
        acc = self_val if INCLUDE_SELF else float("inf")
    count = 1 if INCLUDE_SELF else 0

    for s in range(0, S):
        src_off = (outer_o * S + s) * inner + inner_o
        v = tl.load(source + src_off).to(ACC_DTYPE)
        idx = tl.load(index + s).to(tl.int32)
        if idx == dim_o:
            if REDUCE == 0:
                acc = acc * v
            elif REDUCE == 1:
                acc = acc + v
            elif REDUCE == 2:
                acc = tl.maximum(acc, v)
            else:
                acc = tl.minimum(acc, v)
            count = count + 1

    if REDUCE == 1:
        denom = tl.maximum(count, 1)
        acc = acc / denom.to(ACC_DTYPE)
    if not INCLUDE_SELF:
        if count == 0:
            acc = self_val

    tl.store(output + pid, acc)


@libentry()
@triton.jit
def _index_reduce_scatter_kernel(
    out,
    index,
    src,
    count,
    touched,
    outer,
    dim_size,
    inner,
    S,
    REDUCE: tl.constexpr,
    USE_COUNT: tl.constexpr,
    USE_TOUCHED: tl.constexpr,
    ATOMIC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Scatter each source element to its destination slot. The caller only
    # uses this kernel for unique indices, so the destinations within a
    # program (and across programs) are distinct: with ATOMIC=False a plain
    # read-modify-write is contention-free and much cheaper than the
    # software-simulated atomics on this backend. ATOMIC=True keeps the
    # atomic path for any future non-unique caller.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = outer * S * inner
    mask = offs < total
    inner_o = offs % inner
    t = offs // inner
    s = t % S
    outer_o = t // S
    idx = tl.load(index + s, mask=mask, other=0).to(tl.int32)
    dst = (outer_o * dim_size + idx) * inner + inner_o
    v = tl.load(src + offs, mask=mask, other=0.0)

    if ATOMIC:
        if REDUCE == 1:
            tl.atomic_add(out + dst, v, mask=mask, sem="relaxed")
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.atomic_add(count + dst, ones, mask=mask, sem="relaxed")
        elif REDUCE == 2:
            tl.atomic_max(out + dst, v, mask=mask, sem="relaxed")
        elif REDUCE == 3:
            tl.atomic_min(out + dst, v, mask=mask, sem="relaxed")
    else:
        cur = tl.load(out + dst, mask=mask, other=0.0)
        if REDUCE == 0:
            nv = cur * v
        elif REDUCE == 1:
            nv = cur + v
        elif REDUCE == 2:
            nv = tl.maximum(cur, v)
        else:
            nv = tl.minimum(cur, v)
        tl.store(out + dst, nv, mask=mask)
        if REDUCE == 1:
            ones = tl.full((BLOCK,), 1, dtype=tl.int32)
            tl.store(count + dst, ones, mask=mask)

    if USE_TOUCHED:
        ones = tl.full((BLOCK,), 1, dtype=tl.int32)
        if ATOMIC:
            tl.atomic_add(touched + dst, ones, mask=mask, sem="relaxed")
        else:
            tl.store(touched + dst, ones, mask=mask)


@libentry()
@triton.jit
def _index_reduce_mean_finalize_kernel(
    out,
    acc,
    orig,
    count,
    TOTAL,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    cnt = tl.load(count + offs, mask=mask, other=0).to(tl.float32)
    av = tl.load(acc + offs, mask=mask, other=0.0).to(tl.float32)
    if INCLUDE_SELF:
        res = av / (cnt + 1.0)
    else:
        res = av / tl.maximum(cnt, 1.0)
        ov = tl.load(orig + offs, mask=mask, other=0.0)
        res = tl.where(cnt > 0, res, ov)
    tl.store(out + offs, res, mask=mask)


@libentry()
@triton.jit
def _index_reduce_select_finalize_kernel(
    out,
    val,
    orig,
    touched,
    TOTAL,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    t = tl.load(touched + offs, mask=mask, other=0)
    v = tl.load(val + offs, mask=mask, other=0.0)
    o = tl.load(orig + offs, mask=mask, other=0.0)
    tl.store(out + offs, tl.where(t > 0, v, o), mask=mask)


def _validate_args(inp, dim, index, source, reduce):
    assert reduce in _REDUCTIONS, f"Unsupported reduce: {reduce}"
    assert inp.ndim > 0, "Expected self to have at least one dimension"
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.ndim == 1, "Index is supposed to be a vector"
    assert index.dtype in (
        torch.int32,
        torch.int64,
    ), "Expected dtype int32/int64 for index"
    assert (
        inp.is_floating_point()
    ), "index_reduce_(): Expected self to be floating point"
    assert (
        source.dtype == inp.dtype
    ), "index_reduce_(): Expected self and source to have same dtype"
    assert (
        inp.ndim == source.ndim
    ), "Self and source should have the same number of dimensions"
    assert index.numel() == source.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert all(
        inp.size(i) == source.size(i) for i in range(inp.ndim) if i != dim
    ), "source.size(d) == self.size(d) for all dimensions d != dim"


def _index_is_unique(index, out_dim):
    if index.numel() > out_dim:
        return False
    if index.numel() <= 1:
        return True
    return index.unique().numel() == index.numel()


def _compute_scan(inp_c, dim, index_c, source_c, reduce, include_self):
    outer = 1
    for d in range(dim):
        outer *= inp_c.shape[d]
    dim_size = inp_c.shape[dim]
    inner = 1
    for d in range(dim + 1, inp_c.ndim):
        inner *= inp_c.shape[d]
    S = index_c.numel()
    result = torch.empty_like(inp_c)
    acc_dtype = tl.float64 if inp_c.dtype == torch.float64 else tl.float32
    total = inp_c.numel()
    with torch_device_fn.device(inp_c.device):
        _index_reduce_scan_kernel[(total,)](
            inp_c,
            index_c,
            source_c,
            result,
            outer,
            dim_size,
            inner,
            S,
            REDUCE=_REDUCTIONS[reduce],
            INCLUDE_SELF=include_self,
            ACC_DTYPE=acc_dtype,
        )
    return result


def _compute_atomic(inp_c, dim, index_c, source_c, reduce, include_self):
    outer = 1
    for d in range(dim):
        outer *= inp_c.shape[d]
    dim_size = inp_c.shape[dim]
    inner = 1
    for d in range(dim + 1, inp_c.ndim):
        inner *= inp_c.shape[d]
    S = index_c.numel()

    # amax/amin have no native fp16/bf16 atomic on this backend: upcast to fp32.
    # prod accumulates a product, so it is upcast too to avoid fp16/bf16
    # accumulation error in the read-modify-write path.
    use_fp32_ws = reduce in ("amax", "amin", "prod") and inp_c.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    ws_dtype = torch.float32 if use_fp32_ws else inp_c.dtype

    inp_w = inp_c.to(ws_dtype)
    src_w = source_c.to(ws_dtype)

    # ``count`` is only used for mean (denominator). It always starts at zero:
    # the finalize kernel adds +1 for ``include_self`` explicitly.
    count = (
        torch.zeros_like(inp_c, dtype=torch.int32)
        if reduce == "mean"
        else torch.empty(1, dtype=torch.int32, device=inp_c.device)
    )
    touched = (
        torch.zeros_like(inp_c, dtype=torch.int32)
        if reduce != "mean" and not include_self
        else torch.empty(1, dtype=torch.int32, device=inp_c.device)
    )

    if include_self:
        out_w = inp_w.clone()
    else:
        if reduce == "mean":
            out_w = torch.zeros_like(inp_w)
        elif reduce == "amax":
            out_w = torch.full_like(inp_w, float("-inf"))
        elif reduce == "amin":
            out_w = torch.full_like(inp_w, float("inf"))
        else:  # prod
            out_w = torch.ones_like(inp_w)

    total = outer * S * inner
    grid = (triton.cdiv(total, _BLOCK),)
    with torch_device_fn.device(inp_c.device):
        _index_reduce_scatter_kernel[grid](
            out_w,
            index_c,
            src_w,
            count,
            touched,
            outer,
            dim_size,
            inner,
            S,
            REDUCE=_REDUCTIONS[reduce],
            USE_COUNT=(reduce == "mean"),
            USE_TOUCHED=(reduce != "mean" and not include_self),
            ATOMIC=False,
            BLOCK=_BLOCK,
        )

    result = torch.empty_like(inp_w)
    with torch_device_fn.device(inp_c.device):
        if reduce == "mean":
            _index_reduce_mean_finalize_kernel[
                (lambda meta: (triton.cdiv(inp_w.numel(), meta["BLOCK"]),))
            ](
                result,
                out_w,
                inp_w,
                count,
                inp_w.numel(),
                include_self,
                BLOCK=_BLOCK,
            )
        elif not include_self:
            _index_reduce_select_finalize_kernel[
                (lambda meta: (triton.cdiv(inp_w.numel(), meta["BLOCK"]),))
            ](
                result,
                out_w,
                inp_w,
                touched,
                inp_w.numel(),
                BLOCK=_BLOCK,
            )
        else:
            result.copy_(out_w)

    return result.to(inp_c.dtype)


def _compute(inp_c, dim, index_c, source_c, reduce, include_self):
    dim_size = inp_c.shape[dim]
    if _index_is_unique(index_c, dim_size):
        return _compute_atomic(inp_c, dim, index_c, source_c, reduce, include_self)
    return _compute_scan(inp_c, dim, index_c, source_c, reduce, include_self)


# --- In-place candidate backend (formal _kunlunxin integration) ---

_MODE_PROD = 0
_MODE_MEAN = 1
_MODE_AMAX = 2
_MODE_AMIN = 3

_REDUCE_MAP = {
    "prod": _MODE_PROD,
    "mean": _MODE_MEAN,
    "amax": _MODE_AMAX,
    "amin": _MODE_AMIN,
}

_IDENTITY = {
    _MODE_PROD: 1.0,
    _MODE_MEAN: 0.0,
    _MODE_AMAX: float("-inf"),
    _MODE_AMIN: float("inf"),
}


@triton.jit
def _index_range_kernel(
    idx_ptr,
    err_ptr,
    N,
    K,
    idx_ss,
    BLOCK: tl.constexpr,
):
    """Set ``err_ptr`` when any index entry is outside [-K, K).

    ATen raises ``IndexError: index out of range in self`` for such entries.
    The candidate scatter masks them instead, which would silently drop source
    contributions, so the range is checked before any mutation.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    kv = tl.load(idx_ptr + offs.to(tl.int64) * idx_ss, mask=mask, other=0).to(tl.int64)
    bad = mask & ((kv < 0) | (kv >= K))
    n_bad = tl.sum(bad.to(tl.int32), axis=0)
    if n_bad > 0:
        tl.store(err_ptr, 1)


def _check_index_range(index, K):
    n = index.numel()
    if n == 0:
        return
    err = torch.zeros(1, dtype=torch.int32, device=index.device)
    block = 256
    with torch_device_fn.device(index.device):
        _index_range_kernel[(triton.cdiv(n, block),)](
            index,
            err,
            n,
            K,
            index.stride(0),
            BLOCK=block,
            num_warps=1,
        )
    if int(err.item()) != 0:
        raise IndexError("index out of range in self")


@triton.jit
def _flags_kernel(
    idx_ptr,
    first_ptr,
    aux_ptr,
    N,
    idx_ss,
    NEED_FIRST: tl.constexpr,
    NEED_AUX: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BN: tl.constexpr,
):
    """Duplicate scan over the index, producing what the scatter loop needs.

    first[n] = 1 iff no m < n has index[m] == index[n]; aux[2n] = scale applied to
    the accumulator, aux[2n+1] = 1/(number of contributions to that destination,
    plus one for self when include_self) for reduce='mean'. With that pair the
    mean inner loop is cur*scale + sval*recip: no division, no select, no second
    scalar load.

    The XPU backend drops the result of an atomic that is read back, and rejects
    axis-0 reductions on 2D tensors, so duplicates are counted with a scalar
    sequential scan over the index instead. The count is per index entry rather
    than a K-length histogram, which keeps mean at two launches and needs no
    zeroed buffer.
    """
    pid = tl.program_id(0)
    n = pid * BN + tl.arange(0, BN)
    mn = n < N
    kn = tl.load(idx_ptr + n.to(tl.int64) * idx_ss, mask=mn, other=-1)
    dup = tl.zeros([BN], dtype=tl.int1)
    hits = tl.zeros([BN], dtype=tl.int32)
    for m in range(0, N):
        km = tl.load(idx_ptr + m * idx_ss)
        same = km == kn
        dup |= same & (m < n)
        if NEED_AUX:
            hits += same.to(tl.int32)
    is_first = mn & (~dup)
    if NEED_FIRST:
        tl.store(first_ptr + n, is_first.to(first_ptr.dtype.element_ty), mask=mn)
    if NEED_AUX:
        denom = (hits + 1) if INCLUDE_SELF else hits
        recip = 1.0 / denom.to(tl.float32)
        scale = tl.where(is_first, 0.0 if not INCLUDE_SELF else recip, 1.0)
        tl.store(aux_ptr + 2 * n, scale, mask=mn)
        tl.store(aux_ptr + 2 * n + 1, recip, mask=mn)


@triton.jit
def _scatter_kernel(
    self_ptr,
    idx_ptr,
    src_ptr,
    first_ptr,
    aux_ptr,
    N,
    K,
    I,
    O,
    REST,
    so_s,
    sk_s,
    si_s,
    so_t,
    sk_t,
    si_t,
    idx_ss,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    USE_FIRST: tl.constexpr,
    PIPE: tl.constexpr,
    SWAP_ORDER: tl.constexpr,
    IDENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program owns a tile of rest positions (o, i) and walks every index entry
    serially, applying an in-place read-modify-write to the destination slot.

    Programs write disjoint addresses, so duplicates are handled by the serial
    order inside one program. Scalars loaded inside the loop are splatted to the
    tile shape before they take part in a mask or a select: this backend silently
    drops scalar-typed mask/select operands.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    rid = pid * BLOCK + lane
    m = rid < REST
    if SWAP_ORDER:
        # Lanes span the outer axis first. The strided shape measured a clearly
        # lower per-lane-iteration cost than the contiguous one at identical work,
        # so the mapping that puts consecutive lanes in different outer positions
        # is used whenever there is more than one inner position to choose from.
        i = rid // O
        o = rid - i * O
    else:
        o = rid // I
        i = rid - o * I
    base_s = o.to(tl.int64) * so_s + i.to(tl.int64) * si_s
    base_t = o.to(tl.int64) * so_t + i.to(tl.int64) * si_t
    zero64 = tl.zeros([BLOCK], dtype=tl.int64)
    zero32 = tl.zeros([BLOCK], dtype=tl.int32)
    zeroF = tl.zeros([BLOCK], dtype=tl.float32)
    fv = zero32
    dst_ty = self_ptr.dtype.element_ty

    # Nothing the body reads except self depends on the previous iteration, so
    # every such load is carried one entry ahead: the source element plus the
    # index value (and, for mean, its precomputed scale/recip pair). The
    # index-dependent destination value is ALSO carried one entry ahead and its
    # load is issued before the current store, so a lane has two memory
    # operations in flight instead of serialising one dependent load per entry;
    # when the two entries share a destination the carried value is replaced by
    # the value just computed, which keeps duplicate index runs exact.
    # Carried buffers use explicit fp32/int64 (the XPU dtype-convert pass
    # otherwise gives a loop iter_arg a different type than its init), addresses
    # are clamped so prologue and steady-state loads stay in bounds, and PIPE is
    # false for an empty index (nothing is read, the loop never runs).
    sv = zeroF
    kc = zero64
    av = zeroF
    rv = zeroF
    cur0 = zeroF
    if PIPE:
        sv = tl.load(src_ptr + base_t, mask=m, other=0).to(tl.float32)
        kc = tl.load(idx_ptr).to(tl.int64)
        if REDUCE == 1:
            av = zeroF + tl.load(aux_ptr)
            rv = zeroF + tl.load(aux_ptr + 1)
        kv0 = zero64 + kc
        ok0 = m & (kv0 >= 0) & (kv0 < K)
        cur0 = tl.load(self_ptr + base_s + kv0 * sk_s, mask=ok0, other=IDENT).to(
            tl.float32
        )

    for n in range(0, N):
        sval = sv
        k = kc
        avn = av
        rvn = rv
        curf = cur0
        if PIPE:
            nxt = tl.minimum(n + 1, N - 1)
            sv = tl.load(src_ptr + base_t + nxt * sk_t, mask=m, other=0).to(tl.float32)
            kc = tl.load(idx_ptr + nxt * idx_ss).to(tl.int64)
            if REDUCE == 1:
                av = zeroF + tl.load(aux_ptr + 2 * nxt)
                rv = zeroF + tl.load(aux_ptr + 2 * nxt + 1)
        kv = zero64 + k
        ok = m & (kv >= 0) & (kv < K)
        cur = curf.to(dst_ty)
        if USE_FIRST:
            fv = zero32 + tl.load(first_ptr + n).to(tl.int32)
            if not INCLUDE_SELF:
                cur = tl.where(fv != 0, tl.full([BLOCK], IDENT, dtype=cur.dtype), cur)
        if REDUCE == 1:
            acc = curf * avn + sval * rvn
            new = acc.to(dst_ty)
        else:
            sval_n = sval.to(dst_ty)
            if REDUCE == 0:
                new = cur * sval_n
            elif REDUCE == 2:
                new = tl.maximum(cur, sval_n)
            else:
                new = tl.minimum(cur, sval_n)
        dst = self_ptr + base_s + kv * sk_s
        if PIPE:
            # Load the next entry's destination value before this store so the two
            # memory operations overlap. If the next entry reuses this destination
            # the loaded value predates the store, so carry the value just computed
            # instead; that is exactly the accumulator the next entry must see.
            kvn = zero64 + kc
            okn = m & (kvn >= 0) & (kvn < K)
            raw = tl.load(self_ptr + base_s + kvn * sk_s, mask=okn, other=IDENT).to(
                tl.float32
            )
            cur0 = tl.where(kvn == kv, new.to(tl.float32), raw)
        tl.store(dst, new, mask=ok)


def _block_stride(shape, strides, lo, hi):
    """Single stride of the row-major linearisation of dims [lo, hi). None if illegal."""
    inner = -1
    for j in range(hi - 1, lo - 1, -1):
        if shape[j] != 1 and shape[j] != 0:
            inner = j
            break
    if inner < 0:
        return 0
    base = strides[inner]
    expected = strides[inner] * shape[inner]
    for j in range(inner - 1, lo - 1, -1):
        if shape[j] == 1 or shape[j] == 0:
            continue
        if strides[j] != expected:
            return None
        expected = strides[j] * shape[j]
    return base


def _collapse(shape, strides, d):
    """Express a tensor as (O, K, I) with strides (so, sk, si). None if illegal."""
    nd = len(shape)
    so = _block_stride(shape, strides, 0, d)
    if so is None:
        return None
    si = _block_stride(shape, strides, d + 1, nd)
    if si is None:
        return None
    return so, si


def _run_inplace_legacy(self, d, index, source, reduce, include_self):
    """Existing FlagGems implementation for cases the tiled candidate cannot
    represent faithfully: fp64 (its carry buffers are fp32 and would downcast)
    and non-collapsible layouts.  This is the exact sequence the previous
    in-place path used."""
    if index.numel() == 0:
        return self
    inp_c = self.contiguous()
    source_c = source.contiguous()
    index_c = index.contiguous()
    result = _compute(inp_c, d, index_c, source_c, reduce, include_self)
    self.copy_(result)
    return self


def _pick_block(rest):
    """Tile of rest positions: a multiple of 64, because a smaller tile makes the
    XPU core tiling replicate a program's serial read-modify-write work.

    Capped at 128: measured per-lane-iteration cost grows with tile width
    (1.32 ns at 128 lanes vs 3.52 ns at 1024 lanes), so more, narrower programs
    hide the dependent read-modify-write chain better.
    """
    if rest <= 64:
        return 64
    want = triton.next_power_of_2(triton.cdiv(rest, 32))
    block = 64 if want < 64 else want
    if block > 128:
        block = 128
    return block


def _run_inplace_candidate(self, dim, index, source, reduce, include_self=True):
    # Keep the original FlagGems validation contract (assertions and messages)
    # instead of the candidate's separate RuntimeError checks.
    _validate_args(self, dim, index, source, reduce)
    mode = _REDUCE_MAP[reduce]
    nd = self.dim()
    d = dim % nd
    _check_index_range(index, self.shape[d])

    if self.dtype == torch.float64:
        return _run_inplace_legacy(self, d, index, source, reduce, include_self)

    shape = self.shape
    K = shape[d]
    O = 1  # noqa: E741
    for j in range(d):
        O *= shape[j]
    I = 1  # noqa: E741
    for j in range(d + 1, nd):
        I *= shape[j]
    rest = O * I
    N = index.numel()

    cs = _collapse(shape, self.stride(), d)
    ct = _collapse(source.shape, source.stride(), d)
    if cs is None or ct is None:
        return _run_inplace_legacy(self, d, index, source, reduce, include_self)
    so_s, si_s = cs
    so_t, si_t = ct
    sk_s = self.stride(d)
    sk_t = source.stride(d)

    device = self.device
    is_mean = mode == _MODE_MEAN
    need_first = (not include_self) and not is_mean
    need_flags = is_mean or need_first

    first = None
    aux = None
    if need_flags:
        if need_first:
            first = torch.empty(N, dtype=torch.int8, device=device)
        if is_mean:
            aux = torch.empty(2 * N, dtype=torch.float32, device=device)
        bn = 64
        _flags_kernel[(max(1, triton.cdiv(N, bn)),)](
            index,
            first if need_first else index,
            aux if is_mean else index,
            N,
            index.stride(0),
            NEED_FIRST=need_first,
            NEED_AUX=is_mean,
            INCLUDE_SELF=bool(include_self),
            BN=bn,
            num_warps=1,
        )

    block = _pick_block(rest)
    _scatter_kernel[(max(1, triton.cdiv(rest, block)),)](
        self,
        index,
        source,
        first if need_first else index,
        aux if is_mean else index,
        N,
        K,
        I,
        O,
        rest,
        so_s,
        sk_s,
        si_s,
        so_t,
        sk_t,
        si_t,
        index.stride(0),
        REDUCE=mode,
        INCLUDE_SELF=bool(include_self),
        USE_FIRST=need_first,
        PIPE=N > 0,
        SWAP_ORDER=I > 1,
        IDENT=_IDENTITY[mode],
        BLOCK=block,
        num_warps=block // 64,
    )
    return self


def index_reduce_(inp, dim, index, source, reduce, *, include_self=True):
    logger.debug("GEMS_KUNLUNXIN INDEX_REDUCE_")
    return _run_inplace_candidate(
        inp, dim, index, source, reduce, include_self=include_self
    )


def index_reduce(inp, dim, index, source, reduce, *, include_self=True):
    logger.debug("GEMS_KUNLUNXIN INDEX_REDUCE")
    _validate_args(inp, dim, index, source, reduce)
    dim %= inp.ndim
    out = inp.clone(memory_format=torch.contiguous_format)
    if index.numel() == 0:
        return out
    source_c = source.contiguous()
    index_c = index.contiguous()
    return _compute(out, dim, index_c, source_c, reduce, include_self)


def index_reduce_out(inp, dim, index, source, reduce, *, include_self=True, out=None):
    logger.debug("GEMS_KUNLUNXIN INDEX_REDUCE_OUT")
    _validate_args(inp, dim, index, source, reduce)
    if out is None:
        return index_reduce(inp, dim, index, source, reduce, include_self=include_self)
    if out.dtype != inp.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {inp.dtype}, but got {out.dtype} instead"
        )
    if out.device != inp.device:
        raise RuntimeError(
            f"Expected out tensor to be on device {inp.device}, but got {out.device} instead"
        )
    if tuple(out.shape) != tuple(inp.shape):
        out.resize_(inp.shape)
    dim %= inp.ndim
    if out.data_ptr() != inp.data_ptr() or out.stride() != inp.stride():
        out.copy_(inp)
    if index.numel() == 0:
        return out
    out_c = out.contiguous()
    source_c = source.contiguous()
    index_c = index.contiguous()
    result = _compute(out_c, dim, index_c, source_c, reduce, include_self)
    if result is not out:
        out.copy_(result)
    return out
