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

import logging
import math

import torch
import triton
import triton.language as tl

from .mm import mm

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tuned XPU kernels for the linear-backward pieces.
#
# The straightforward composition (vendor ``mm`` + a materialised
# ``grad_output^T`` + a separate ``sum_dim`` for the bias) loses 2-10x to the
# vendor's own backward on this backend, for three reasons:
#
# * ``grad_weight = grad_output^T @ input`` needs a row-major ``grad_output^T``
#   lhs.  The kunlunxin ``mm`` pads K up to its BLOCK_K and copies into a
#   strided destination slice (``ap[:, :K]``); that native ``_copy_from`` call
#   is host-synchronous and costs ~250 us per call on the small benchmark
#   shapes -- 10x the GEMM itself.  ``_gw_bias_kernel`` keeps the transpose in
#   registers instead, so no padding or strided copy is ever needed.
# * ``sum_dim(dim=0)`` runs at 0.21-0.63x of the vendor reduction (64-82 us on
#   the largest shape), and the fp16 path adds a full fp32 upcast copy.  The
#   bias is the column sum of ``grad_output``; the kernels below accumulate it
#   while the tile is already in registers, removing the extra pass.
# * The generic ``sum_dim`` reduction also faults the device ("unspecified
#   launch failure") for the tiny 2-D shapes the accuracy suite covers
#   (e.g. (4, 32) fp32), so the bias has its own 1-D reduction kernel.
#
# The GEMM kernels are launched only on tile-aligned shapes (the host picks
# tiles that divide M/N/K).  Masked loads/stores whose addresses leave the
# allocation are mis-lowered by TritonXPU, and the block-DMA hints used here
# are only truthful when every tile is complete, so ragged shapes keep the
# generic ``mm`` path.
# ---------------------------------------------------------------------------


@triton.jit
def _gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    sa0,
    sa1,
    sb0,
    sb1,
    sc0,
    sc1,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Row-major C = A @ B for tile-aligned shapes.

    The kunlunxin ``mm`` heuristics pick BLOCK_M=128 for every M<=512, which
    leaves only 4-16 programs for the skinny-batch backward shapes and reaches
    just 0.55-0.85x of the vendor matmul on the largest one.  The tiles here
    are chosen by the caller from a measured per-regime table.
    """
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    # Complete tiles: the %-wrap is the identity, so the contiguity hints stay
    # truthful and the loads become block DMAs.
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BN), BN)
    rk = tl.arange(0, BK)
    a_ptrs = a_ptr + (ram[:, None] * sa0 + rk[None, :] * sa1)
    b_ptrs = b_ptr + (rk[:, None] * sb0 + rbn[None, :] * sb1)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BK)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BK * sa1
        b_ptrs += BK * sb0
    tl.store(
        c_ptr + (rm[:, None] * sc0 + rn[None, :] * sc1),
        acc.to(c_ptr.dtype.element_ty),
    )


@triton.jit
def _gw_bias_kernel(
    g_ptr,
    x_ptr,
    gw_ptr,
    bias_ptr,
    n_out,
    n_in,
    B,
    sg0,
    sg1,
    sx0,
    sx1,
    sw0,
    sw1,
    BO: tl.constexpr,
    BI: tl.constexpr,
    BK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """grad_weight = grad_output^T @ input (+ grad_bias) in one launch.

    Both operands are read in their natural row-major layout -- G as
    (BK, BO) and X as (BK, BI) -- and G is transposed in-register for the
    dot.  The bias is the column sum of G, accumulated while the tile is
    already in registers; the per-stripe duplicates are discarded by the
    pid_i == 0 store guard.  (A runtime guard around the in-loop reduction
    itself trips an scf.if layout bug in TritonSDNNOptimizeRcLayout.)
    """
    pid_o = tl.program_id(0)
    pid_i = tl.program_id(1)
    ro = pid_o * BO + tl.arange(0, BO)
    ri = pid_i * BI + tl.arange(0, BI)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BO, BI), dtype=tl.float32)
    bacc = tl.zeros((BO,), dtype=tl.float32)
    for k0 in range(0, B, BK):
        kb = k0 + rk
        gt = tl.load(g_ptr + kb[:, None] * sg0 + ro[None, :] * sg1)
        xt = tl.load(x_ptr + kb[:, None] * sx0 + ri[None, :] * sx1)
        acc += tl.dot(tl.trans(gt), xt, out_dtype=tl.float32, allow_tf32=False)
        if HAS_BIAS:
            bacc += tl.sum(gt.to(tl.float32), axis=0)
    tl.store(
        gw_ptr + ro[:, None] * sw0 + ri[None, :] * sw1,
        acc.to(gw_ptr.dtype.element_ty),
    )
    if HAS_BIAS:
        if pid_i == 0:
            tl.store(bias_ptr + ro, bacc.to(bias_ptr.dtype.element_ty))


# Measured tile tables (P800, do_bench medians).  ``GROUP_M`` = 1 keeps the
# program order N-major; the grouped order only matters for the largest
# shapes and was within noise there.
_GI_TILES = {
    # (max_batch, dtype): (BM, BN, BK, GROUP_M, num_warps, num_stages)
    (64, torch.float32): (64, 128, 128, 1, 8, 2),
    (64, torch.float16): (64, 128, 128, 1, 8, 2),
    (128, torch.float32): (128, 128, 128, 1, 8, 2),
    (128, torch.float16): (128, 128, 128, 1, 8, 2),
    (256, torch.float32): (256, 256, 128, 4, 8, 2),
    (256, torch.float16): (256, 256, 256, 4, 8, 2),
    (None, torch.float32): (256, 256, 128, 1, 8, 3),
    (None, torch.float16): (256, 256, 128, 1, 8, 3),
}

_GW_TILES = {
    # (max_batch, dtype): (BO, BI, BK, num_warps)
    (64, torch.float32): (128, 128, 64, 4),
    (64, torch.float16): (128, 128, 64, 4),
    (128, torch.float32): (256, 256, 64, 8),
    (128, torch.float16): (128, 256, 128, 8),
    (256, torch.float32): (256, 256, 64, 8),
    (256, torch.float16): (128, 256, 128, 8),
}


def _lookup(tiles, batch, dtype):
    for max_batch in (64, 128, 256, None):
        cfg = tiles.get((max_batch, dtype))
        if cfg is not None and (max_batch is None or batch <= max_batch):
            return cfg
    return None


def _gemm_launch(a, b, M, N, K, cfg):
    BM, BN, BK, group_m, num_warps, num_stages = cfg
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _gemm_kernel[grid](
        a,
        b,
        c,
        M,
        N,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BM,
        BN,
        BK,
        group_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return c


def _gemm_or_mm(a, b, dtype):
    """C = a @ b through the tuned kernel when the tiles divide the shape."""
    M, K = a.shape
    N = b.shape[1]
    cfg = _lookup(_GI_TILES, M, dtype)
    if (
        cfg is not None
        and a.stride(1) == 1
        and b.stride(1) == 1
        and M % cfg[0] == 0
        and N % cfg[1] == 0
        and K % cfg[2] == 0
    ):
        return _gemm_launch(a, b, M, N, K, cfg)
    return mm(a, b)


def _gw_bias_launch(g, x, cfg, has_bias):
    B, n_out = g.shape
    n_in = x.shape[1]
    BO, BI, BK, num_warps = cfg
    gw = torch.empty((n_out, n_in), device=g.device, dtype=g.dtype)
    # The bias kernel branch stores through this pointer only when
    # HAS_BIAS; reuse the input when it is not needed.
    bias = torch.empty((n_out,), device=g.device, dtype=g.dtype) if has_bias else g
    grid = (triton.cdiv(n_out, BO), triton.cdiv(n_in, BI))
    _gw_bias_kernel[grid](
        g,
        x,
        gw,
        bias,
        n_out,
        n_in,
        B,
        g.stride(0),
        g.stride(1),
        x.stride(0),
        x.stride(1),
        gw.stride(0),
        gw.stride(1),
        BO,
        BI,
        BK,
        has_bias,
        num_warps=num_warps,
    )
    return gw, (bias if has_bias else None)


@triton.jit
def _bias_kernel(
    g_ptr,
    out_ptr,
    B,
    n_out,
    sg0,
    sg1,
    so,
    BLOCK: tl.constexpr,
):
    """grad_bias = column sum of grad_output, one program per output column.

    A 1-D column reduction is deliberate: TritonXPU's TritonXPULegalize pass
    rejects ``tl.sum(axis=0)`` on a 2-D tile unless the value was already
    transposed ("axis must not be 0 for 2D+ shapes"), and the masked 2-D
    variants of this reduction either fail the same way or mis-lower.  This
    is the fallback for shapes the GEMM-based reduction below cannot tile.
    """
    o = tl.program_id(0)
    rk = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k0 in range(0, B, BLOCK):
        rows = k0 + rk
        mk = rows < B
        rows = tl.where(mk, rows, 0)
        v = tl.load(g_ptr + rows * sg0 + o * sg1, mask=mk, other=0.0)
        acc += v.to(tl.float32)
    tl.store(out_ptr + o, tl.sum(acc, axis=0).to(out_ptr.dtype.element_ty))


_T_COPY = None


def _t_copy(g):
    """Transposed copy through the backend's t_copy kernel (cached import)."""
    global _T_COPY
    if _T_COPY is None:
        from .t_copy import t_copy  # local to avoid the ops/__init__ import cycle

        _T_COPY = t_copy
    return _T_COPY(g)


def _bias(g):
    """Column sum of a row-major 2-D tensor.

    The 2-D reduction is formed as a GEMM against a 16-row ones matrix: every
    output row then equals the column sum, and only row 0 is returned.  This
    is ~8-12 us on every size (the vendor reduction is 7-18 us) and avoids
    both the 1-D kernel's strided reads and the device fault the generic
    ``sum_dim`` hits on small shapes.  Shapes whose batch/width has no
    power-of-two divisor keep the 1-D kernel.
    """
    B, n_out = g.shape
    bn = next((c for c in (256, 128, 64, 32, 16) if n_out % c == 0), None)
    bk = next((c for c in (256, 128, 64, 32, 16) if B % c == 0), None)
    if bn is not None and bk is not None and g.stride(1) == 1:
        ones = torch.ones((16, B), device=g.device, dtype=g.dtype)
        out = _gemm_launch(ones, g, 16, n_out, B, (16, bn, bk, 1, 4, 2))
        return out[0]
    out = torch.empty((n_out,), device=g.device, dtype=g.dtype)
    block = max(16, min(1024, triton.next_power_of_2(B)))
    _bias_kernel[(n_out,)](
        g,
        out,
        B,
        n_out,
        g.stride(0),
        g.stride(1),
        out.stride(0),
        BLOCK=block,
        num_warps=1,
    )
    return out


def _gw_bias_or_generic(g, x, dtype, need_weight, need_bias):
    """(grad_weight, grad_bias) through the tuned kernels, else the generic path."""
    B, n_out = g.shape
    n_in = x.shape[1]
    cfg = _lookup(_GW_TILES, B, dtype)
    if (
        cfg is not None
        and need_weight
        and g.stride(1) == 1
        and x.stride(1) == 1
        and n_out % cfg[0] == 0
        and n_in % cfg[1] == 0
        and B % cfg[2] == 0
    ):
        return _gw_bias_launch(g, x, cfg, need_bias)

    if (
        need_weight
        and B >= 512
        and B % 256 == 0
        and n_out % 256 == 0
        and n_in % 256 == 0
    ):
        # Large batch: t_copy + the tuned NN GEMM is the fastest combination on
        # this backend.  (Fusing the transpose with the bias reduction into one
        # kernel does not compile: TritonXPU cannot lower tl.trans into a
        # transposed store on the generic pipeline.)
        return mm(_t_copy(g), x), (_bias(g) if need_bias else None)

    gw = None
    if need_weight:
        gw = mm(_t_copy(g), x)
    bias = _bias(g) if need_bias else None
    return gw, bias


def _linear_backward_gemm(input_flat, grad_output_flat, weight, output_mask):
    """fp16/fp32 path: tuned kernels with a per-piece generic fallback."""
    dtype = input_flat.dtype

    grad_input = None
    if output_mask[0]:
        grad_input = _gemm_or_mm(grad_output_flat, weight, dtype)

    grad_weight = None
    grad_bias = None
    need_weight = bool(output_mask[1])
    need_bias = bool(output_mask[2])
    if need_weight or need_bias:
        grad_weight, grad_bias = _gw_bias_or_generic(
            grad_output_flat, input_flat, dtype, need_weight, need_bias
        )
        if not need_weight:
            grad_weight = None
        if not need_bias:
            grad_bias = None

    return grad_input, grad_weight, grad_bias


def linear_backward(input, grad_output, weight, output_mask):
    logger.debug("GEMS_KUNLUNXIN LINEAR_BACKWARD")
    batch_dims = input.shape[:-1]
    # numel() // in_features divides by zero for zero-width inputs
    # (e.g. input (batch, 0), weight (out_features, 0)); derive the batch
    # size from the leading dims instead.
    batch_size = math.prod(batch_dims)
    in_features = input.shape[-1]
    out_features = weight.shape[0]
    input_flat = input.reshape(batch_size, in_features)
    grad_output_flat = grad_output.reshape(batch_size, out_features)
    if not input_flat.is_contiguous():
        input_flat = input_flat.contiguous()
    if not grad_output_flat.is_contiguous():
        grad_output_flat = grad_output_flat.contiguous()

    if not isinstance(output_mask, (tuple, list)):
        output_mask = (output_mask[0], output_mask[1], output_mask[2])

    grad_input = grad_weight = grad_bias = None
    if (
        input_flat.dtype in (torch.float16, torch.float32)
        and batch_size > 0
        and in_features > 0
        and out_features > 0
    ):
        grad_input, grad_weight, grad_bias = _linear_backward_gemm(
            input_flat, grad_output_flat, weight, output_mask
        )
    else:
        # bf16 (tl.trans miscompiles there) and degenerate shapes keep the
        # pre-existing generic composition.
        if output_mask[0]:
            # The backend mm kernel always accumulates in fp32 (dot_out_dtype=
            # tl.float32), so fp16/bf16 inputs need no host-side upcast: running
            # the GEMM in the native 16-bit matrix engine is both faster and as
            # accurate as an fp32 upcast.
            grad_input = mm(grad_output_flat, weight)
        if output_mask[1]:
            grad_weight = mm(_t_copy(grad_output_flat), input_flat)
        if output_mask[2]:
            grad_bias = _bias(grad_output_flat)

    if grad_input is not None:
        grad_input = grad_input.reshape(*batch_dims, in_features)
    return grad_input, grad_weight, grad_bias
