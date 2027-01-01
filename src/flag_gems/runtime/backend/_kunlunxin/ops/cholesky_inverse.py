# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Kunlunxin backend override for cholesky_inverse.

The generic implementation pins one program per batch element and walks the
whole matrix with scalar loads/stores in triply nested loops (O(N^3) scalar
ops in a single program), which is unusable on TritonXPU. This override keeps
every stage on the device with Triton kernels that stay within what the
TritonXPU backend can lower:

  - no tl.gather: tt.gather is explicitly illegal on this backend;
  - tl.dot lowers correctly with input_precision="ieee"; dot operands are
    loaded from memory (comparisons/where feeding a dot fail to lower);
  - every sub-64-wide vector/2D load and store carries an explicit mask: the
    XPU vector lowering pads short vectors to the hardware width and would
    otherwise write/read past the tile (probed at 16/32 lanes);
  - 16x16 diagonal blocks are inverted column-wise in registers with the
    one-hot row-select recurrence used by cholesky_solve; no kernel reads
    values it wrote earlier in the same launch;
  - off-diagonal blocks are produced one block-row per launch:
      X_ir = -X_ii @ sum_{k=r..i-1} L_ik @ X_kr
    so every input block was committed by an earlier launch;
  - X and X^T are both written by the kernels themselves (transposed stores
    of register tiles are accurate; transposed loads into a dot operand are
    not), then Out = X^T X is a tiled tl.dot;
  - once compiled, launches go through the bound CompiledKernel runner
    (~5us) instead of re-running the JIT dispatcher (~15us) per call.

dtype: only float32/float64 are legal per ATen; on the Kunlunxin xpu backend
fp64 inputs never reach the kernels (torch.linalg.cholesky silently returns
fp32 for fp64 requests), the kernels are dtype-generic.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_CBLK = 64  # max vector lanes for the serial fallback kernels
_BS = 16  # blocked-path block size
_RUNNER_CACHE = {}
_RUNNER_CACHE_LIMIT = 256


def _launch_cached(
    kernel,
    key,
    grid,
    full_args,
    tensors,
    num_warps,
    num_stages,
):
    """Replay a compiled Triton kernel through its flat C runner."""
    for tensor in tensors:
        if tensor.data_ptr() & 15:
            return False
    device_index = tensors[0].device.index or 0
    cache_key = (
        id(kernel),
        device_index,
        tuple(tensor.dtype for tensor in tensors),
        *key,
    )
    entry = _RUNNER_CACHE.get(cache_key)
    if entry is None:
        try:
            compiled = kernel.warmup(
                *full_args,
                grid=grid,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        except Exception:
            return False
        gx = grid[0]
        gy = grid[1] if len(grid) > 1 else 1
        gz = grid[2] if len(grid) > 2 else 1
        entry = (
            compiled.run,
            compiled.function,
            compiled.packed_metadata,
            gx,
            gy,
            gz,
        )
        if len(_RUNNER_CACHE) >= _RUNNER_CACHE_LIMIT:
            _RUNNER_CACHE.clear()
        _RUNNER_CACHE[cache_key] = entry
    run, fn, packed, gx, gy, gz = entry
    stream = driver.active.get_current_stream(device_index)
    run(gx, gy, gz, stream, fn, packed, None, None, None, *full_args)
    return True


@triton.jit
def _ci_tri_serial_kernel(
    A_ptr,
    X_ptr,
    N: tl.constexpr,
    CBLK: tl.constexpr,
    batch_stride,
    row_stride,
    col_stride,
):
    """Serial triangular inverse used for very small and unaligned shapes."""
    b = tl.program_id(0)
    blk = tl.program_id(1)
    base = b * batch_stride
    js = blk * CBLK + tl.arange(0, CBLK)
    jmask = js < N
    dtype = A_ptr.dtype.element_ty

    for i in range(N):
        diag = tl.load(A_ptr + base + i * row_stride + i * col_stride)
        inv_d = 1.0 / diag
        acc = tl.zeros((CBLK,), dtype=dtype)
        for k in range(i):
            f = tl.load(A_ptr + base + i * row_stride + k * col_stride)
            pk = tl.load(
                X_ptr + base + k * row_stride + js * col_stride,
                mask=jmask,
                other=0.0,
            )
            acc += f * pk
        val = tl.where(js == i, inv_d, tl.where(js < i, -acc * inv_d, 0.0))
        tl.store(
            X_ptr + base + i * row_stride + js * col_stride,
            val,
            mask=jmask,
        )


@triton.jit
def _ci_mm_serial_kernel(
    A_ptr,
    Out_ptr,
    N: tl.constexpr,
    CBLK: tl.constexpr,
    batch_stride,
    a_row_stride,
    a_col_stride,
    o_row_stride,
    o_col_stride,
):
    """Symmetric product Out = A^T A for lower-triangular A (serial path)."""
    b = tl.program_id(0)
    blk = tl.program_id(1)
    base = b * batch_stride
    js = blk * CBLK + tl.arange(0, CBLK)
    jmask = js < N
    dtype = A_ptr.dtype.element_ty

    for i in range(N):
        acc = tl.zeros((CBLK,), dtype=dtype)
        for k in range(i, N):
            f = tl.load(A_ptr + base + k * a_row_stride + i * a_col_stride)
            pk = tl.load(
                A_ptr + base + k * a_row_stride + js * a_col_stride,
                mask=jmask,
                other=0.0,
            )
            acc += f * pk
        tl.store(
            Out_ptr + base + i * o_row_stride + js * o_col_stride,
            acc,
            mask=(js <= i) & jmask,
        )
        tl.store(
            Out_ptr + base + js * o_row_stride + i * o_col_stride,
            acc,
            mask=(js < i) & jmask,
        )


@triton.jit
def _ci_zero_dual_kernel(X, XT, M, BLOCK: tl.constexpr):
    """Zero both work buffers with a Triton kernel (stream-ordered)."""
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < M
    z = tl.zeros((BLOCK,), dtype=X.dtype.element_ty)
    tl.store(X + off, z, mask=mask)
    tl.store(XT + off, z, mask=mask)


@triton.jit
def _ci_tri_col_kernel(A, X, XT, N: tl.constexpr, BLOCK: tl.constexpr):
    """Full triangular inverse for one 16x16 matrix (N == 16).

    Grid = (batch, N); each program solves column ``col`` of L X = I with the
    in-place rank-1 row update, keeping the column in registers, and writes
    both X[:, col] and X^T[col, :].
    """
    b = tl.program_id(0)
    col = tl.program_id(1)
    base = b * N * N
    r = tl.arange(0, BLOCK)
    rm = r < N
    diag = tl.load(A + base + r * N + r, mask=rm, other=1.0)
    inv = 1.0 / diag
    w = tl.where(r == col, inv, 0.0)
    for i in range(N):
        wi = tl.sum(tl.where(r == i, w, 0.0), axis=0)
        colv = tl.load(A + base + r * N + i, mask=rm, other=0.0)
        df = (r - i).to(tl.float32)
        fac = tl.maximum(tl.minimum(df, 1.0), 0.0)
        w = w - fac * (colv * inv) * wi
    tl.store(X + base + r * N + col, w, mask=rm)
    tl.store(XT + base + col * N + r, w, mask=rm)


@triton.jit
def _ci_diag_col_kernel(
    A,
    X,
    XT,
    N: tl.constexpr,
    BS: tl.constexpr,
):
    """Invert every BS x BS diagonal block of L (N % BS == 0).

    Grid = (batch, NB, BS); program (b, rb, col) solves one column of the
    diagonal block ``rb``, keeping the solved column in registers.
    """
    b = tl.program_id(0)
    rb = tl.program_id(1)
    col = tl.program_id(2)
    base = b * N * N
    r0 = rb * BS
    r = tl.arange(0, BS)
    rm = r < BS
    diag = tl.load(A + base + (r0 + r) * N + (r0 + r), mask=rm, other=1.0)
    inv = 1.0 / diag
    w = tl.where(r == col, inv, 0.0)
    for i in range(BS):
        wi = tl.sum(tl.where(r == i, w, 0.0), axis=0)
        colv = tl.load(A + base + (r0 + r) * N + (r0 + i), mask=rm, other=0.0)
        df = (r - i).to(tl.float32)
        fac = tl.maximum(tl.minimum(df, 1.0), 0.0)
        w = w - fac * (colv * inv) * wi
    tl.store(X + base + (r0 + r) * N + (r0 + col), w, mask=rm)
    tl.store(XT + base + (r0 + col) * N + (r0 + r), w, mask=rm)


@triton.jit
def _ci_offdiag_row_kernel(
    A,
    X,
    XT,
    N: tl.constexpr,
    BS: tl.constexpr,
    I,
):
    """Compute off-diagonal block row I for all r < I in X and X^T.

    Grid = (batch, I). Each program owns one (batch, r) block and reads only
    blocks committed by the diagonal kernel or previous block-row launches.
    """
    b = tl.program_id(0)
    r = tl.program_id(1)
    base = b * N * N
    r0 = r * BS
    i0 = I * BS
    rows = tl.arange(0, BS)
    cols = tl.arange(0, BS)
    m2 = (rows[:, None] < BS) & (cols[None, :] < BS)
    dtype = A.dtype.element_ty

    acc = tl.zeros((BS, BS), dtype=dtype)
    for k in range(r, I):
        k0 = k * BS
        a = tl.load(
            A + base + (i0 + rows)[:, None] * N + (k0 + cols)[None, :],
            mask=m2,
            other=0.0,
        )
        x = tl.load(
            X + base + (k0 + rows)[:, None] * N + (r0 + cols)[None, :],
            mask=m2,
            other=0.0,
        )
        acc = tl.dot(a, x, acc, input_precision="ieee")
    xdiag = tl.load(
        X + base + (i0 + rows)[:, None] * N + (i0 + cols)[None, :],
        mask=m2,
        other=0.0,
    )
    s = tl.dot(xdiag, acc, input_precision="ieee")
    v = -s
    tl.store(
        X + base + (i0 + rows)[:, None] * N + (r0 + cols)[None, :],
        v,
        mask=m2,
    )
    tl.store(
        XT + base + (r0 + cols)[None, :] * N + (i0 + rows)[:, None],
        v,
        mask=m2,
    )


@triton.jit
def _ci_mm_dot_kernel(
    AT_ptr,
    A_ptr,
    Out_ptr,
    N: tl.constexpr,
    TM: tl.constexpr,
    batch_stride,
    MASKED: tl.constexpr,
):
    """Out = AT @ A (full matrix; N % TM == 0 by wrapper gate)."""
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    offm = pm * TM + tl.arange(0, TM)
    offn = pn * TM + tl.arange(0, TM)
    base = b * batch_stride
    acc = tl.zeros((TM, TM), dtype=A_ptr.dtype.element_ty)
    for k in range(0, N, TM):
        kk = k + tl.arange(0, TM)
        if MASKED:
            a = tl.load(
                AT_ptr + base + offm[:, None] * N + kk[None, :],
                mask=(offm[:, None] < N) & (kk[None, :] < N),
                other=0.0,
            )
            bx = tl.load(
                A_ptr + base + kk[:, None] * N + offn[None, :],
                mask=(kk[:, None] < N) & (offn[None, :] < N),
                other=0.0,
            )
        else:
            a = tl.load(AT_ptr + base + offm[:, None] * N + kk[None, :])
            bx = tl.load(A_ptr + base + kk[:, None] * N + offn[None, :])
        acc = tl.dot(a, bx, acc, input_precision="ieee")
    if MASKED:
        tl.store(
            Out_ptr + base + offm[:, None] * N + offn[None, :],
            acc,
            mask=(offm[:, None] < N) & (offn[None, :] < N),
        )
    else:
        tl.store(Out_ptr + base + offm[:, None] * N + offn[None, :], acc)


@triton.jit
def _ci_bwd_small_kernel(
    L_ptr,
    INV_ptr,
    G_ptr,
    GT_ptr,
    OUT_ptr,
    N: tl.constexpr,
    TILE: tl.constexpr,
    UPPER: tl.constexpr,
):
    """Fused VJP for N <= 64: dL = -(X (G + G^T) X) L (or -L (...) for upper)."""
    b = tl.program_id(0)
    r = tl.arange(0, TILE)
    ii = r[:, None]
    jj = r[None, :]
    mask = (ii < N) & (jj < N)
    base = b * N * N
    factor = tl.load(L_ptr + base + ii * N + jj, mask=mask, other=0.0)
    inverse = tl.load(INV_ptr + base + ii * N + jj, mask=mask, other=0.0)
    grad = tl.load(G_ptr + base + ii * N + jj, mask=mask, other=0.0)
    grad_t = tl.load(GT_ptr + base + ii * N + jj, mask=mask, other=0.0)
    sym = grad + grad_t
    right = tl.dot(sym, inverse, input_precision="ieee")
    common = tl.dot(inverse, right, input_precision="ieee")
    if UPPER:
        result = -tl.dot(factor, common, input_precision="ieee")
    else:
        result = -tl.dot(common, factor, input_precision="ieee")
    tl.store(OUT_ptr + base + ii * N + jj, result, mask=mask)


@triton.jit
def _ci_add_kernel(A, B, C, M, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < M
    a = tl.load(A + off, mask=mask, other=0.0)
    b = tl.load(B + off, mask=mask, other=0.0)
    tl.store(C + off, a + b, mask=mask)


@triton.jit
def _ci_bmm_tiled_kernel(
    A,
    B,
    C,
    N: tl.constexpr,
    NEG: tl.constexpr,
    TM: tl.constexpr,
):
    b = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    rows = pm * TM + tl.arange(0, TM)
    cols = pn * TM + tl.arange(0, TM)
    rm = rows < N
    cn = cols < N
    base = b * N * N
    acc = tl.zeros((TM, TM), dtype=A.dtype.element_ty)
    for k in range(0, N, TM):
        kk = k + tl.arange(0, TM)
        km = kk < N
        a = tl.load(
            A + base + rows[:, None] * N + kk[None, :],
            mask=rm[:, None] & km[None, :],
            other=0.0,
        )
        bx = tl.load(
            B + base + kk[:, None] * N + cols[None, :],
            mask=km[:, None] & cn[None, :],
            other=0.0,
        )
        acc = tl.dot(a, bx, acc, input_precision="ieee")
    if NEG:
        acc = -acc
    tl.store(
        C + base + rows[:, None] * N + cols[None, :],
        acc,
        mask=rm[:, None] & cn[None, :],
    )


def _launch_serial_tri(A, A_inv, n, cblk, batch_size, num_bands):
    grid = (batch_size, num_bands)
    stride0 = A.stride(0)
    s1, s2 = A.stride(1), A.stride(2)
    batch_stride = stride0 if batch_size > 1 else 0
    nw = 4 if cblk > 32 else 1
    full = (A, A_inv, n, cblk, batch_stride, s1, s2)
    key = (n, cblk, batch_stride, s1, s2, batch_size)
    if not _launch_cached(
        _ci_tri_serial_kernel,
        key,
        grid,
        full,
        (A, A_inv),
        nw,
        1,
    ):
        _ci_tri_serial_kernel[grid](*full, num_warps=nw, num_stages=1)


def _launch_serial_mm(A_inv, output, n, cblk, batch_size, num_bands):
    grid = (batch_size, num_bands)
    stride0 = A_inv.stride(0)
    batch_stride = stride0 if batch_size > 1 else 0
    a1, a2 = A_inv.stride(1), A_inv.stride(2)
    o1, o2 = output.stride(1), output.stride(2)
    nw = 4 if cblk > 32 else 1
    full = (A_inv, output, n, cblk, batch_stride, a1, a2, o1, o2)
    key = (n, cblk, batch_stride, a1, a2, o1, o2, batch_size)
    if not _launch_cached(
        _ci_mm_serial_kernel,
        key,
        grid,
        full,
        (A_inv, output),
        nw,
        1,
    ):
        _ci_mm_serial_kernel[grid](*full, num_warps=nw, num_stages=1)


def _run_serial(A):
    """Serial path: triangular inverse + symmetric product (any N)."""
    batch_size = A.shape[0]
    n = A.shape[1]
    cblk = min(_CBLK, triton.next_power_of_2(n))
    num_bands = triton.cdiv(n, cblk)
    A_inv = torch.empty_like(A)
    _launch_serial_tri(A, A_inv, n, cblk, batch_size, num_bands)
    output = torch.empty_like(A)
    _launch_serial_mm(A_inv, output, n, cblk, batch_size, num_bands)
    return output


def _run_tri_col16(A):
    """16x16 path: column-solve inverse + 16x16 dot product."""
    batch_size, n, _ = A.shape
    X = torch.empty_like(A)
    X_T = torch.empty_like(A)
    grid = (batch_size, n)
    full = (A, X, X_T, n, 16)
    key = (n, 16, batch_size)
    if not _launch_cached(
        _ci_tri_col_kernel,
        key,
        grid,
        full,
        (A, X, X_T),
        1,
        1,
    ):
        _ci_tri_col_kernel[grid](*full, num_warps=1, num_stages=1)
    output = torch.empty_like(A)
    grid = (batch_size, 1, 1)
    full = (X_T, X, output, n, 16, n * n, True)
    key = (n, 16, n * n, True, batch_size)
    if not _launch_cached(
        _ci_mm_dot_kernel,
        key,
        grid,
        full,
        (X_T, X, output),
        4,
        1,
    ):
        _ci_mm_dot_kernel[grid](*full, num_warps=4, num_stages=1)
    return output


def _run_blocked(A):
    """Blocked path for N == 32 or N >= 64 with N % 64 == 0."""
    batch_size, n, _ = A.shape
    NB = n // _BS
    X = torch.empty_like(A)
    X_T = torch.empty_like(A)
    total = A.numel()
    grid = (triton.cdiv(total, 256),)
    full = (X, X_T, total, 256)
    key = (total, 256)
    if not _launch_cached(
        _ci_zero_dual_kernel,
        key,
        grid,
        full,
        (X, X_T),
        4,
        1,
    ):
        _ci_zero_dual_kernel[grid](*full, num_warps=4, num_stages=1)
    grid = (batch_size, NB, _BS)
    full = (A, X, X_T, n, _BS)
    key = (n, _BS, batch_size)
    if not _launch_cached(
        _ci_diag_col_kernel,
        key,
        grid,
        full,
        (A, X, X_T),
        1,
        1,
    ):
        _ci_diag_col_kernel[grid](*full, num_warps=1, num_stages=1)
    for ib in range(1, NB):
        grid = (batch_size, ib)
        full = (A, X, X_T, n, _BS, ib)
        key = (n, _BS, ib, batch_size)
        if not _launch_cached(
            _ci_offdiag_row_kernel,
            key,
            grid,
            full,
            (A, X, X_T),
            4,
            1,
        ):
            _ci_offdiag_row_kernel[grid](*full, num_warps=4, num_stages=1)
    output = torch.empty_like(A)
    if n >= 64 and n % 64 == 0:
        TM = 64
    elif n == 32:
        TM = 32
    else:
        TM = 16
    nt = n // TM
    grid = (batch_size, nt, nt)
    masked = TM < 64
    full = (X_T, X, output, n, TM, n * n, masked)
    key = (n, TM, n * n, masked, batch_size)
    if not _launch_cached(
        _ci_mm_dot_kernel,
        key,
        grid,
        full,
        (X_T, X, output),
        4,
        1,
    ):
        _ci_mm_dot_kernel[grid](*full, num_warps=4, num_stages=1)
    return output


def _cholesky_inverse_forward(a, upper=False):
    assert a.dtype in (
        torch.float32,
        torch.float64,
    ), "cholesky_inverse only supports float32 and float64"

    if a.numel() == 0:
        return a

    shape = a.shape
    if len(shape) < 2:
        raise ValueError("Input must be at least 2D")

    n = shape[-1]
    m = shape[-2]
    if n != m:
        raise ValueError("Input must be a square matrix")

    batch_size = 1
    for dim in shape[:-2]:
        batch_size *= dim

    if upper:
        A = a.transpose(-2, -1).contiguous().reshape(batch_size, n, n)
    else:
        A = a.reshape(batch_size, n, n)
        if not A.is_contiguous():
            A = A.contiguous()

    with torch_device_fn.device(a.device):
        if n == 16:
            output = _run_tri_col16(A)
        elif n == 32 or (n >= 64 and n % 64 == 0):
            output = _run_blocked(A)
        else:
            output = _run_serial(A)

    return output.reshape(shape)


def _bwd_small(factor, inverse, g, n, upper):
    batch_size = factor.shape[0]
    gt = g.transpose(-2, -1).contiguous()
    output = torch.empty_like(factor)
    if n <= 16:
        TILE = 16
    elif n <= 32:
        TILE = 32
    else:
        TILE = 64
    grid = (batch_size,)
    full = (factor, inverse, g, gt, output, n, TILE, bool(upper))
    key = (n, TILE, bool(upper), batch_size)
    if not _launch_cached(
        _ci_bwd_small_kernel,
        key,
        grid,
        full,
        (factor, inverse, g, gt, output),
        4,
        1,
    ):
        _ci_bwd_small_kernel[grid](*full, num_warps=4, num_stages=1)
    return output


def _bwd_large(factor, inverse, g, n, upper):
    batch_size = factor.shape[0]
    gt = g.transpose(-2, -1).contiguous()
    sym = torch.empty_like(g)
    total = g.numel()
    grid = (triton.cdiv(total, 256),)
    full = (g, gt, sym, total, 256)
    key = (total, 256)
    if not _launch_cached(
        _ci_add_kernel,
        key,
        grid,
        full,
        (g, gt, sym),
        4,
        1,
    ):
        _ci_add_kernel[grid](*full, num_warps=4, num_stages=1)
    tm = 64
    nt = triton.cdiv(n, tm)
    grid = (batch_size, nt, nt)
    t1 = torch.empty_like(g)
    full = (sym, inverse, t1, n, False, tm)
    key = (n, False, tm, batch_size)
    if not _launch_cached(
        _ci_bmm_tiled_kernel,
        key,
        grid,
        full,
        (sym, inverse, t1),
        4,
        1,
    ):
        _ci_bmm_tiled_kernel[grid](*full, num_warps=4, num_stages=1)
    t2 = torch.empty_like(g)
    full = (inverse, t1, t2, n, False, tm)
    if not _launch_cached(
        _ci_bmm_tiled_kernel,
        key,
        grid,
        full,
        (inverse, t1, t2),
        4,
        1,
    ):
        _ci_bmm_tiled_kernel[grid](*full, num_warps=4, num_stages=1)
    output = torch.empty_like(factor)
    neg = True
    key = (n, neg, tm, batch_size)
    if upper:
        full = (factor, t2, output, n, neg, tm)
        tensors = (factor, t2, output)
    else:
        full = (t2, factor, output, n, neg, tm)
        tensors = (t2, factor, output)
    if not _launch_cached(
        _ci_bmm_tiled_kernel,
        key,
        grid,
        full,
        tensors,
        4,
        1,
    ):
        _ci_bmm_tiled_kernel[grid](*full, num_warps=4, num_stages=1)
    return output


class CholeskyInverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, upper):
        output = _cholesky_inverse_forward(a, upper)
        ctx.save_for_backward(a, output)
        ctx.upper = upper
        return output

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        L, inverse = ctx.saved_tensors
        return cholesky_inverse_backward(grad, L, inverse, ctx.upper), None


def cholesky_inverse_backward(grad, L, inverse, upper=False):
    if L.numel() == 0:
        return torch.empty_like(L)
    if grad.is_neg():
        grad = grad.resolve_neg()
    shape = L.shape
    n = shape[-1]
    batch_size = L.numel() // (n * n)
    factor = L if L.is_contiguous() else L.contiguous()
    factor = factor.view(batch_size, n, n)
    g = grad if grad.is_contiguous() else grad.contiguous()
    g = g.view(batch_size, n, n)
    inv = inverse if inverse.is_contiguous() else inverse.contiguous()
    inv = inv.view(batch_size, n, n)
    if n <= 64:
        output = _bwd_small(factor, inv, g, n, upper)
    else:
        output = _bwd_large(factor, inv, g, n, upper)
    return output.view(shape)


def cholesky_inverse(a, upper=False):
    logger.debug("GEMS_KUNLUNXIN CHOLESKY_INVERSE")
    if torch.is_grad_enabled() and a.requires_grad:
        return CholeskyInverseFunction.apply(a, upper)
    return _cholesky_inverse_forward(a, upper)


cholesky_inverse.attaches_autograd = True
