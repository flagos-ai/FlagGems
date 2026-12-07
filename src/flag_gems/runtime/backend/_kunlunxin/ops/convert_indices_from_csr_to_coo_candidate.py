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
  ``tl.constexpr`` so the launch carries only pointers and all bounds/addresses
  fold at compile time.

The fast path emits up to four leading-coordinate planes from scalar per-dim
extents and strides.  Ranks with more than four leading dimensions, and any
other layout the scalar path cannot express, are forwarded to this backend's
existing per-dim-stride implementation (``convert_indices_from_csr_to_coo``);
the contract (shape, dtype, ``IndexError`` on rank 0) is validated before
either path runs.
"""

import torch
import triton
import triton.language as tl

_INT32_MAX = 2**31 - 1
_N_STEPS_MAX = 32
# Index dtypes native accepts; float, bool and complex have no integer kernel.
_ALLOWED_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


def _n_steps(nrows):
    # 2**n - 1 >= nrows is required for the greedy lifting to reach any count.
    return min(_N_STEPS_MAX, max(1, nrows.bit_length()))


def _pow2_at_least(n):
    p = 1
    while p < n:
        p <<= 1
    return p


@triton.jit
def _csr2coo_kernel(
    crow_ptr,
    col_ptr,
    out_ptr,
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
    CROW_S0: tl.constexpr,
    CROW_S1: tl.constexpr,
    CROW_S2: tl.constexpr,
    CROW_S3: tl.constexpr,
    COL_S0: tl.constexpr,
    COL_S1: tl.constexpr,
    COL_S2: tl.constexpr,
    COL_S3: tl.constexpr,
    N_STEPS: tl.constexpr,
    BN: tl.constexpr,
    ND: tl.constexpr,
    CONTIG: tl.constexpr,
    NOMASK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    b = tl.program_id(1)
    oi = pid_n * BN + tl.arange(0, BN)

    # Row-major coordinate of flat batch block ``b`` along each leading dim.
    # Missing dims use extent 1, so their coordinate is always 0.
    c0 = (b // CS0) % CE0
    c1 = (b // CS1) % CE1
    c2 = (b // CS2) % CE2
    c3 = (b // CS3) % CE3
    # The batch base comes from the declared per-dim leading strides, so a
    # permuted / non-dense leading view reads the right CSR block.
    crow_base = c0 * CROW_S0 + c1 * CROW_S1 + c2 * CROW_S2 + c3 * CROW_S3
    col_base = c0 * COL_S0 + c1 * COL_S1 + c2 * COL_S2 + c3 * COL_S3

    # row = count(crow <= i) - 1, count found by greedy binary lifting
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
            colv = tl.load(col_ptr + (col_base + pid_n * BN) + eo)
            tl.store(out_ptr + rbase + eo, row.to(et))
            tl.store(out_ptr + cbase + eo, colv.to(et))
            if ND >= 1:
                tl.store(out_ptr + sbase + eo, c0.to(et))
            if ND >= 2:
                tl.store(out_ptr + (OUT_SR + sbase) + eo, c1.to(et))
            if ND >= 3:
                tl.store(out_ptr + (2 * OUT_SR + sbase) + eo, c2.to(et))
            if ND >= 4:
                tl.store(out_ptr + (3 * OUT_SR + sbase) + eo, c3.to(et))
        else:
            m = oi < NNZ
            colv = tl.load(col_ptr + (col_base + pid_n * BN) + eo, mask=m, other=0)
            tl.store(out_ptr + rbase + eo, row.to(et), mask=m)
            tl.store(out_ptr + cbase + eo, colv.to(et), mask=m)
            if ND >= 1:
                tl.store(out_ptr + sbase + eo, c0.to(et), mask=m)
            if ND >= 2:
                tl.store(out_ptr + (OUT_SR + sbase) + eo, c1.to(et), mask=m)
            if ND >= 3:
                tl.store(
                    out_ptr + (2 * OUT_SR + sbase) + eo,
                    c2.to(et),
                    mask=m,
                )
            if ND >= 4:
                tl.store(
                    out_ptr + (3 * OUT_SR + sbase) + eo,
                    c3.to(et),
                    mask=m,
                )
    else:
        m = oi < NNZ
        colv = tl.load(col_ptr + col_base + oi * COL_SI, mask=m, other=0)
        dst = b * DST_B + oi * OUT_SJ
        tl.store(out_ptr + R_OFF + dst, row.to(et), mask=m)
        tl.store(out_ptr + C_OFF + dst, colv.to(et), mask=m)
        if ND >= 1:
            tl.store(out_ptr + dst, c0.to(et), mask=m)
        if ND >= 2:
            tl.store(out_ptr + OUT_SR + dst, c1.to(et), mask=m)
        if ND >= 3:
            tl.store(out_ptr + 2 * OUT_SR + dst, c2.to(et), mask=m)
        if ND >= 4:
            tl.store(out_ptr + 3 * OUT_SR + dst, c3.to(et), mask=m)


def run(crow_indices, col_indices, *, out_int32=False, transpose=False, out=None):
    if not isinstance(out_int32, bool):
        raise TypeError("out_int32 must be a bool")
    if not isinstance(transpose, bool):
        raise TypeError("transpose must be a bool")

    crow = crow_indices
    col = col_indices

    for name, t in (("crow_indices", crow), ("col_indices", col)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(
                f"_convert_indices_from_csr_to_coo: {name} must be a Tensor, "
                f"got {type(t).__name__}"
            )
        if t.dtype not in _ALLOWED_DTYPES:
            raise NotImplementedError(
                '"convert_indices_from_csr_to_coo_cuda" not implemented for '
                f"'{str(t.dtype).replace('torch.', '')}'"
            )
    if crow.dim() == 0 or col.dim() == 0:
        raise IndexError("Dimension specified as -1 but tensor has no dimensions")
    if crow.dim() != col.dim():
        raise RuntimeError(
            "crow_indices and col_indices are supposed to have the same "
            "dimensionality, but got %d and %d dimensional tensors, "
            "respectively." % (crow.dim(), col.dim())
        )

    dim = crow.dim()
    nd = dim - 1
    if nd > 4:
        # The scalar fast path writes four coordinate planes; higher-rank
        # leading layouts use the existing per-dim leading-stride kernel.
        from .convert_indices_from_csr_to_coo import (
            _convert_indices_from_csr_to_coo_out as _legacy_out,
        )

        return _legacy_out(
            crow_indices,
            col_indices,
            out_int32=out_int32,
            transpose=transpose,
            out=out,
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
    if nrows == 0 and nnz > 0:
        raise RuntimeError(
            "_convert_indices_from_csr_to_coo: crow_indices must hold at least "
            "two pointers when col_indices is non-empty"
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

    if total == 0:
        return result

    if max(total, crow.numel(), col.numel()) > _INT32_MAX:
        raise RuntimeError(
            "_convert_indices_from_csr_to_coo: index tensors exceed int32 " "addressing"
        )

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
    crow_strides = []
    col_strides = []
    for k in range(nd):
        stride_k = 1
        for extent in lead[k + 1 :]:
            stride_k *= extent
        c_info.append((int(lead[k]), stride_k))
        crow_strides.append(int(crow.stride(k)))
        col_strides.append(int(col.stride(k)))
    while len(c_info) < 4:
        c_info.append((1, 1))
    while len(crow_strides) < 4:
        crow_strides.append(0)
    while len(col_strides) < 4:
        col_strides.append(0)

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
    col_si = col.stride(-1)
    _csr2coo_kernel[(triton.cdiv(nnz, BN), B)](
        crow,
        col,
        result,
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
        CROW_S0=crow_strides[0],
        CROW_S1=crow_strides[1],
        CROW_S2=crow_strides[2],
        CROW_S3=crow_strides[3],
        COL_S0=col_strides[0],
        COL_S1=col_strides[1],
        COL_S2=col_strides[2],
        COL_S3=col_strides[3],
        N_STEPS=_n_steps(nrows),
        BN=BN,
        ND=nd,
        CONTIG=BN >= 256 and out_sj == 1 and col_si == 1,
        NOMASK=BN >= 256 and nnz % BN == 0,
        num_warps=4 if BN >= 256 else 1,
    )
    return result
