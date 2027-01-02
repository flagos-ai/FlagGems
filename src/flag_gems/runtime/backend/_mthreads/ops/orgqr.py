"""Triton implementation of orgqr (build explicit Q from Householder reflectors).

Q = H_0 H_1 ... H_{k-1} @ I_{m x n},  H_i = I - tau_i v_i v_i^T
with v_i[r] = 0 (r < i), 1 (r == i, the stored diagonal is ignored), self[r, i] (r > i).

One program owns one output column and keeps it in registers, so the suffix
reduction sum_{r>=i} v_i[r] X[r, c] is a short intra-warp reduction and the grid
is B*n programs.  Because H_i leaves e_c untouched for i > c, column c depends
only on the reflectors i <= min(c, k-1), which bounds each program's sweep.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _orgqr_kernel(
    inp_ptr,
    tau_ptr,
    out_ptr,
    M,
    N,
    K,
    in_b,
    in_r,
    in_c,
    tau_b,
    out_b,
    out_c,
    UNIT_ROW: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // N
    c = pid - b * N

    rows = tl.arange(0, BLOCK_M)
    rmask = rows < M
    in_base = inp_ptr + b * in_b
    tau_base = tau_ptr + b * tau_b
    ty = inp_ptr.dtype.element_ty

    # column c of the identity
    x = (rows == c).to(ty)

    # H_i e_c == e_c for i > c, so the sweep can stop at min(c, k-1)
    hi = tl.minimum(K - 1, c)
    for idx in range(0, hi + 1):
        i = hi - idx
        if UNIT_ROW:
            v = tl.load(in_base + rows + i * in_c, mask=rmask & (rows > i), other=0.0)
        else:
            v = tl.load(
                in_base + rows * in_r + i * in_c, mask=rmask & (rows > i), other=0.0
            )
        v += (rows == i).to(ty)
        s = tl.sum(v * x)
        x = x - (tl.load(tau_base + i) * s) * v

    tl.store(out_ptr + b * out_b + rows + c * out_c, x, mask=rmask)


def _flat_stride(t, tail):
    """Element stride between consecutive flattened batch matrices, or None.

    ``tail`` is the number of trailing (non-batch) dimensions: 2 for a matrix
    shaped argument, 1 for the reflector-factor vector.
    """
    nd = t.dim()
    if nd <= tail:
        return 0
    st = t.stride()
    shape = t.shape
    last = nd - tail - 1
    for d in range(last - 1, -1, -1):
        if st[d] != st[d + 1] * shape[d + 1]:
            return None
    return st[last]


def _flattenable(t, tail):
    return t if _flat_stride(t, tail) is not None else t.contiguous()


def _validate(inp, tau):
    if inp.dim() < 2:
        raise RuntimeError("orgqr: input must have at least 2 dimensions")
    if tau.dim() != inp.dim() - 1 or tau.shape[:-1] != inp.shape[:-2]:
        raise RuntimeError("orgqr: tau batch dimensions must match input")
    if inp.shape[-2] < inp.shape[-1]:
        raise RuntimeError(
            "orgqr: input.shape[-2] must be greater than or equal to input.shape[-1]"
        )
    if tau.shape[-1] > inp.shape[-1]:
        raise RuntimeError(
            "orgqr: input.shape[-1] must be greater than or equal to tau.shape[-1]"
        )
    if inp.dtype != tau.dtype or inp.device != tau.device:
        raise RuntimeError("orgqr: input and tau must have the same dtype and device")
    if inp.is_complex():
        raise RuntimeError("orgqr: complex dtypes are not supported")
    if inp.dtype is not torch.float32 and inp.dtype is not torch.float64:
        raise RuntimeError("orgqr: only float32 and float64 inputs are supported")


_PLAN = {}


def _launch(inp, tau, dest):
    m = inp.shape[-2]
    n = inp.shape[-1]
    k = tau.shape[-1]
    in_b = _flat_stride(inp, 2)
    tau_b = _flat_stride(tau, 1)
    out_b = _flat_stride(dest, 2)
    in_r = inp.stride(-2)
    in_c = inp.stride(-1)
    cols = dest.numel() // m

    key = (m, n, k, in_r, in_c, in_b, tau_b, cols)
    plan = _PLAN.get(key)
    if plan is None:
        plan = (triton.next_power_of_2(m), (cols,), in_r == 1)
        _PLAN[key] = plan
    block_m, grid, unit_row = plan

    _orgqr_kernel[grid](
        inp,
        tau,
        dest,
        m,
        n,
        k,
        in_b,
        in_r,
        in_c,
        tau_b,
        out_b,
        m,
        UNIT_ROW=unit_row,
        BLOCK_M=block_m,
        num_warps=1 if block_m <= 128 else min(8, (block_m + 127) // 128),
    )


def _allocate(inp):
    """Column-major (unit row stride) output buffer of inp's shape."""
    shape = inp.shape
    nd = inp.dim()
    m = shape[-2]
    strides = [0] * nd
    strides[-2] = 1
    strides[-1] = m
    size = m * shape[-1]
    for d in range(nd - 3, -1, -1):
        strides[d] = size
        size *= shape[d]
    return torch.empty_strided(
        shape, tuple(strides), dtype=inp.dtype, device=inp.device
    )


def orgqr(self, input2, out=None):
    logger.debug("GEMS_MTHREADS ORGQR")
    """Build the explicit orthogonal matrix Q from Householder reflectors."""
    inp = self
    tau = input2
    _validate(inp, tau)

    if out is None:
        dest = _allocate(inp)
        if inp.numel() != 0:
            _launch(_flattenable(inp, 2), _flattenable(tau, 1), dest)
        return dest

    if out.device != inp.device:
        raise RuntimeError("orgqr: input and out must be on the same device")
    if not torch.can_cast(inp.dtype, out.dtype):
        raise RuntimeError(
            "orgqr: result dtype %s cannot be safely cast to %s"
            % (inp.dtype, out.dtype)
        )
    if out.shape != inp.shape:
        out.resize_(inp.shape)
    if out.numel() == 0:
        return out
    # Compute in input precision into a buffer we do not read, so only the
    # final result is cast into ``out`` (also safe when out aliases the input).
    tmp = _allocate(inp)
    _launch(_flattenable(inp, 2), _flattenable(tau, 1), tmp)
    out.copy_(tmp)
    return out
