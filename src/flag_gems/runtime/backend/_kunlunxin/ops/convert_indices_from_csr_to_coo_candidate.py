"""CSR -> COO index conversion (Kunlunxin P800 / Triton 3.6).

Contract measured from the reference on the evaluation target: for
``crow_indices`` of shape ``lead + (nrows + 1,)`` and ``col_indices`` of shape
``lead + (nnz,)`` the result is a **2-D** tensor of shape
``(len(lead) + 2, batch_numel * nnz)`` laid out as

    row 0 .. len(lead)-1   : the batch coordinate along each leading extent
    row len(lead)          : the COO row index (swapped with the next row when
                             ``transpose`` is set)
    row len(lead) + 1      : the stored column index (or the row index when
                             ``transpose`` is set)

so a stored entry ``i`` of flat batch block ``b`` lands in column
``j = b * nnz + i``.  The row index is the CSR run that owns ``i``:

    row(b, i) = #{r in [0, nrows) : crow[b, r] <= i} - 1

computed by branchless binary lifting over the monotone pointer array.

Backend constraints that shape the code:

* ``TritonXPUUnrollControl`` cannot verify arithmetic mixing a tiled tensor with
  a runtime-scalar splat (tensor+tensor adds, tensor/splat divisions abort
  compilation), so the search is fully unrolled with ``tl.static_range`` and the
  batch index is a per-program scalar from the grid, keeping all div/mod
  coordinate math scalar.
* ``tt.histogram`` is not legalized, so the row index cannot be turned into a
  count/cumsum formulation.
* The write streams dominate and are only vectorized when the backend can prove
  unit stride and alignment, so the contiguous fast path (``CONTIG``) builds each
  destination address as ``scalar_base + arange(BN)``, ``NOMASK`` drops the tail
  predicate when BN divides nnz, and every shape/stride scalar is a
  ``tl.constexpr`` so the launch carries only pointers plus the two batch
  strides and all bounds/addresses fold at compile time.
"""

import torch
import triton
import triton.language as tl

_INT32_MAX = 2**31 - 1
_N_STEPS_MAX = 32


def _n_steps(nrows):
    # 2**n - 1 >= nrows is required for the greedy lifting to reach any count.
    return min(_N_STEPS_MAX, max(1, nrows.bit_length()))


def _pow2_at_least(n):
    p = 1
    while p < n:
        p <<= 1
    return p


@triton.jit(
    do_not_specialize=[
        "crow_sb",
        "col_sb",
    ]
)
def _csr2coo_kernel(
    crow_ptr,
    col_ptr,
    out_ptr,
    crow_sb,
    col_sb,
    CROW_SI: tl.constexpr,
    COL_SI: tl.constexpr,
    NNZ: tl.constexpr,
    NROWS: tl.constexpr,
    OUT_SR: tl.constexpr,
    OUT_SJ: tl.constexpr,
    DST_B: tl.constexpr,
    R_OFF: tl.constexpr,
    C_OFF: tl.constexpr,
    CE0: tl.constexpr,
    CS0: tl.constexpr,
    CE1: tl.constexpr,
    CS1: tl.constexpr,
    CE2: tl.constexpr,
    CS2: tl.constexpr,
    CE3: tl.constexpr,
    CS3: tl.constexpr,
    N_STEPS: tl.constexpr,
    BN: tl.constexpr,
    ND: tl.constexpr,
    CONTIG: tl.constexpr,
    NOMASK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    oi = pid_n * BN + tl.arange(0, BN)

    # row = count(crow <= i) - 1, count found by greedy binary lifting
    crow_base = b * crow_sb
    pos = tl.zeros((BN,), dtype=tl.int32)
    for k in tl.static_range(N_STEPS):
        cand = pos + (1 << (N_STEPS - 1 - k))
        ok = cand <= NROWS
        v = tl.load(crow_ptr + crow_base + (cand - 1) * CROW_SI, mask=ok, other=0).to(
            tl.int32
        )
        pos = tl.where(ok & (v <= oi), cand, pos)

    rmax = tl.maximum(NROWS - 1, 0)
    row = tl.minimum(tl.maximum(pos - 1, 0), rmax)

    et = out_ptr.dtype.element_ty
    if CONTIG:
        eo = tl.arange(0, BN)
        sbase = b * DST_B + pid_n * BN
        rbase = R_OFF + sbase
        cbase = C_OFF + sbase
        if NOMASK:
            colv = tl.load(col_ptr + (b * col_sb + pid_n * BN) + eo)
            tl.store(out_ptr + rbase + eo, row.to(et))
            tl.store(out_ptr + cbase + eo, colv.to(et))
            if ND >= 1:
                tl.store(out_ptr + sbase + eo, ((b // CS0) % CE0).to(et))
            if ND >= 2:
                tl.store(out_ptr + (OUT_SR + sbase) + eo, ((b // CS1) % CE1).to(et))
            if ND >= 3:
                tl.store(out_ptr + (2 * OUT_SR + sbase) + eo, ((b // CS2) % CE2).to(et))
            if ND >= 4:
                tl.store(out_ptr + (3 * OUT_SR + sbase) + eo, ((b // CS3) % CE3).to(et))
        else:
            m = oi < NNZ
            colv = tl.load(col_ptr + (b * col_sb + pid_n * BN) + eo, mask=m, other=0)
            tl.store(out_ptr + rbase + eo, row.to(et), mask=m)
            tl.store(out_ptr + cbase + eo, colv.to(et), mask=m)
            if ND >= 1:
                tl.store(out_ptr + sbase + eo, ((b // CS0) % CE0).to(et), mask=m)
            if ND >= 2:
                tl.store(
                    out_ptr + (OUT_SR + sbase) + eo, ((b // CS1) % CE1).to(et), mask=m
                )
            if ND >= 3:
                tl.store(
                    out_ptr + (2 * OUT_SR + sbase) + eo,
                    ((b // CS2) % CE2).to(et),
                    mask=m,
                )
            if ND >= 4:
                tl.store(
                    out_ptr + (3 * OUT_SR + sbase) + eo,
                    ((b // CS3) % CE3).to(et),
                    mask=m,
                )
    else:
        m = oi < NNZ
        colv = tl.load(col_ptr + b * col_sb + oi * COL_SI, mask=m, other=0)
        dst = b * DST_B + oi * OUT_SJ
        tl.store(out_ptr + R_OFF + dst, row.to(et), mask=m)
        tl.store(out_ptr + C_OFF + dst, colv.to(et), mask=m)
        if ND >= 1:
            tl.store(out_ptr + dst, ((b // CS0) % CE0).to(et), mask=m)
        if ND >= 2:
            tl.store(out_ptr + OUT_SR + dst, ((b // CS1) % CE1).to(et), mask=m)
        if ND >= 3:
            tl.store(out_ptr + 2 * OUT_SR + dst, ((b // CS2) % CE2).to(et), mask=m)
        if ND >= 4:
            tl.store(out_ptr + 3 * OUT_SR + dst, ((b // CS3) % CE3).to(et), mask=m)


def run(crow_indices, col_indices, *, out_int32=False, transpose=False, out=None):
    if not isinstance(out_int32, bool):
        raise TypeError("out_int32 must be a bool")
    if not isinstance(transpose, bool):
        raise TypeError("transpose must be a bool")

    crow = crow_indices
    col = col_indices

    dim = crow.dim()
    if dim == 0 or dim != col.dim():
        raise RuntimeError(
            "_convert_indices_from_csr_to_coo: crow_indices and col_indices "
            "must be non-zero-dimensional tensors of the same dimensionality"
        )
    lead = crow.shape[:-1]
    if lead != col.shape[:-1]:
        raise RuntimeError(
            "_convert_indices_from_csr_to_coo: leading batch dimensions of "
            "crow_indices and col_indices must match"
        )

    nnz = col.shape[-1]
    nrows = crow.shape[-1] - 1
    if nrows < 0:
        raise RuntimeError(
            "_convert_indices_from_csr_to_coo: crow_indices must hold at least "
            "one pointer"
        )

    B = 1
    for extent in lead:
        B *= extent
    total = B * nnz

    out_dtype = torch.int32 if out_int32 else torch.int64
    out_shape = (dim + 1, total)
    if out is None:
        result = torch.empty(out_shape, dtype=out_dtype, device=crow.device)
    else:
        result = out
        if result.dtype != out_dtype:
            raise RuntimeError(
                "_convert_indices_from_csr_to_coo: expected out tensor to have "
                f"dtype {out_dtype} but got {result.dtype}"
            )
        # The out overload resizes a buffer whose shape does not match.
        if result.shape != out_shape:
            result.resize_(out_shape)

    if total == 0 or nrows == 0:
        return result

    if max(total, crow.numel(), col.numel()) > _INT32_MAX:
        raise RuntimeError(
            "_convert_indices_from_csr_to_coo: index tensors exceed int32 " "addressing"
        )

    nd = dim - 1
    out_sr = result.stride(0)
    out_sj = result.stride(1)
    if transpose:
        r_off = (nd + 1) * out_sr
        c_off = nd * out_sr
    else:
        r_off = nd * out_sr
        c_off = (nd + 1) * out_sr

    # coordinate k of flat batch index b is (b // prod(lead[k+1:])) % lead[k]
    c_info = []
    for k in range(min(nd, 4)):
        stride_k = 1
        for extent in lead[k + 1 :]:
            stride_k *= extent
        c_info.append((lead[k], stride_k))
    while len(c_info) < 4:
        c_info.append((1, 1))

    BN = 1024 if nnz >= 1024 else _pow2_at_least(nnz)
    # A program carries a serial chain of dependent pointer gathers, so a very
    # low program count exposes that latency: for the cheapest output layout
    # (no leading batch coordinate rows) shrink the tile (256 floor) until the
    # grid has enough programs to overlap, which also selects the cheaper
    # single-warp schedule.  Shapes that also write batch coordinate rows keep
    # the wider tile, which amortizes those extra stores better.
    if nd == 0:
        while BN > 256 and triton.cdiv(nnz, BN) * B < 256:
            BN >>= 1
    batched = dim > 1
    col_si = col.stride(-1)
    _csr2coo_kernel[(triton.cdiv(nnz, BN), B)](
        crow,
        col,
        result,
        crow.stride(-2) if batched else 0,
        col.stride(-2) if batched else 0,
        CROW_SI=crow.stride(-1),
        COL_SI=col_si,
        NNZ=nnz,
        NROWS=nrows,
        OUT_SR=out_sr,
        OUT_SJ=out_sj,
        DST_B=nnz * out_sj,
        R_OFF=r_off,
        C_OFF=c_off,
        CE0=c_info[0][0],
        CS0=c_info[0][1],
        CE1=c_info[1][0],
        CS1=c_info[1][1],
        CE2=c_info[2][0],
        CS2=c_info[2][1],
        CE3=c_info[3][0],
        CS3=c_info[3][1],
        N_STEPS=_n_steps(nrows),
        BN=BN,
        ND=min(nd, 4),
        CONTIG=BN >= 256 and out_sj == 1 and col_si == 1,
        NOMASK=BN >= 256 and nnz % BN == 0,
        num_warps=4 if BN >= 256 else 1,
    )
    return result
