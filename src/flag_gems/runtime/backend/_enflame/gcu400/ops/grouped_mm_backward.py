# Copyright 2026, The FlagOS Contributors.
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
import weakref

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Semantics (matching ATen's ``_grouped_mm`` backward, i.e. the row-major fast
# paths of the ``_grouped_mm_mat1_backward`` / ``_grouped_mm_mat2_backward``
# autograd helpers):
#
#   group i covers rows [offs[i - 1], offs[i]) of the leading (token) dim of
#   ``mat1`` / ``grad_output``, with ``offs`` an int32 tensor of cumulative
#   group ends.
#
#   grad_mat1[rows_i, :] = grad_output[rows_i, :] @ mat2[i]^T   # (m_i, n) @ (n, k)
#   grad_mat2[i, :, :]   = mat1[rows_i, :]^T @ grad_output[rows_i, :]
#                                                        # (k, m_i) @ (m_i, n)
#
# The pinned Torch build has no standalone ``aten::_grouped_mm_backward``
# schema: ATen derives the two input gradients from those helpers, and this
# module reproduces both with grouped-GEMM kernels.  The kernels accumulate
# in float32 and cast to the input dtype (bf16 only, like the forward op).

_GRID = 48

# Memoize the offs-tail check so repeated calls avoid a device-to-host sync.
_OFFS_TAIL_CHECK = (None, -1, -1)


def _pow2_ceil(value):
    return 1 << max(0, int(value) - 1).bit_length()


def _check_offs_tail(offs, M):
    global _OFFS_TAIL_CHECK
    cached_ref, cached_version, cached_m = _OFFS_TAIL_CHECK
    if cached_ref is not None:
        cached = cached_ref()
        if cached is offs and cached_version == offs._version and cached_m == M:
            return
    if offs.numel() > 0:
        tail = int(offs[-1])
        if tail != M:
            raise ValueError(
                f"grouped_mm_backward offs[-1] ({tail}) must equal "
                f"the number of rows in mat1 ({M})"
            )
    _OFFS_TAIL_CHECK = (weakref.ref(offs), offs._version, M)


@triton.jit
def _dmat1_prep_kernel(
    offs_ptr,
    tbl_ptr,
    G,
    maxT,
    K,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BG: tl.constexpr,
):
    g = tl.program_id(0)
    gidx = tl.arange(0, BG)
    ends = tl.load(offs_ptr + gidx, mask=gidx < G, other=0)
    starts = tl.load(offs_ptr + gidx - 1, mask=(gidx < G) & (gidx > 0), other=0)
    tpg = (ends - starts + BM - 1) // BM
    k_tiles = tl.cdiv(K, BK)
    tpgk = tpg * k_tiles
    base = tl.sum(tl.where(gidx < g, tpgk, 0), axis=0)
    start = tl.load(offs_ptr + g - 1, mask=g > 0, other=0)
    end = tl.load(offs_ptr + g)
    gt = ((end - start + BM - 1) // BM) * k_tiles
    for off in range(0, gt, 64):
        rel = off + tl.arange(0, 64)
        m = rel < gt
        mt = rel // k_tiles
        kt = rel - mt * k_tiles
        row0 = start + mt * BM
        idx = base + rel + 1
        tl.store(tbl_ptr + idx, g + 0 * rel, mask=m)
        tl.store(tbl_ptr + maxT + idx, kt, mask=m)
        tl.store(tbl_ptr + 2 * maxT + idx, row0, mask=m)
        tl.store(tbl_ptr + 3 * maxT + idx, end + 0 * rel, mask=m)


@triton.jit
def _dmat1_kernel(
    go_ptr,
    m2_ptr,
    d1_ptr,
    offs_ptr,
    tbl_ptr,
    M,
    N,
    K,
    G,
    maxT,
    stride_gm,
    stride_gn,
    stride_gk,
    stride_mk,
    stride_mn,
    stride_om,
    stride_ok,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BG: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
    SPREAD: tl.constexpr,
):
    gidx = tl.arange(0, BG)
    ends = tl.load(offs_ptr + gidx, mask=gidx < G, other=0)
    starts = tl.load(offs_ptr + gidx - 1, mask=(gidx < G) & (gidx > 0), other=0)
    tpg = (ends - starts + BM - 1) // BM
    k_tiles = tl.cdiv(K, BK)
    if SPREAD:
        total = G * tl.max(tpg, axis=0) * k_tiles
    else:
        total = tl.sum(tpg, axis=0) * k_tiles
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    for tile in tl.range(pid, total, nprog):
        if SPREAD:
            rest = tile // G
            mt = rest // k_tiles
            kt = rest - mt * k_tiles
            gid = (tile % G + mt + kt) % G
            row0 = tl.load(offs_ptr + gid - 1, mask=gid > 0, other=0) + mt * BM
            end = tl.load(offs_ptr + gid)
        else:
            idx = tile + 1
            gid = tl.load(tbl_ptr + idx)
            kt = tl.load(tbl_ptr + maxT + idx)
            row0 = tl.load(tbl_ptr + 2 * maxT + idx)
            end = tl.load(tbl_ptr + 3 * maxT + idx)
        k0 = kt * BK
        a_bp = tl.make_block_ptr(
            base=go_ptr,
            shape=(end, N),
            strides=(stride_gm, stride_gn),
            offsets=(row0, 0),
            block_shape=(BM, BN),
            order=(1, 0),
        )
        b_bp = tl.make_block_ptr(
            base=m2_ptr + gid * stride_gk,
            shape=(N, K),
            strides=(stride_mn, stride_mk),
            offsets=(0, k0),
            block_shape=(BN, BK),
            order=(0, 1),
        )
        acc = tl.zeros((BM, BK), dtype=tl.float32)
        if EVEN_K and EVEN_N:
            for _ in range(0, tl.cdiv(N, BN)):
                a = tl.load(a_bp, boundary_check=(0,), padding_option="zero")
                b = tl.load(b_bp)
                acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BN))
                b_bp = tl.advance(b_bp, (BN, 0))
        else:
            for _ in range(0, tl.cdiv(N, BN)):
                a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
                b = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
                acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BN))
                b_bp = tl.advance(b_bp, (BN, 0))
        c = acc.to(d1_ptr.dtype.element_ty)
        offs_m = row0 + tl.arange(0, BM)
        offs_k = k0 + tl.arange(0, BK)
        c_ptrs = d1_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok
        m_mask = offs_m < end
        if EVEN_K:
            tl.store(c_ptrs, c, mask=m_mask[:, None])
        else:
            tl.store(c_ptrs, c, mask=m_mask[:, None] & (offs_k[None, :] < K))


@triton.jit
def _dmat2_kernel(
    m1_ptr,
    go_ptr,
    d2_ptr,
    offs_ptr,
    M,
    N,
    K,
    G,
    stride_m1m,
    stride_m1k,
    stride_gm,
    stride_gn,
    stride_og,
    stride_ok,
    stride_on,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BM: tl.constexpr,
    EVEN_K: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    k_tiles = tl.cdiv(K, BK)
    n_tiles = tl.cdiv(N, BN)
    tiles_per_g = k_tiles * n_tiles
    total = G * tiles_per_g
    for tile in tl.range(pid, total, tl.num_programs(0)):
        gid = tile // tiles_per_g
        rem = tile - gid * tiles_per_g
        kt = rem // n_tiles
        nt = rem - kt * n_tiles
        start = tl.load(offs_ptr + gid - 1, mask=gid > 0, other=0)
        end = tl.load(offs_ptr + gid)
        k0 = kt * BK
        n0 = nt * BN
        a_bp = tl.make_block_ptr(
            base=m1_ptr,
            shape=(K, end),
            strides=(stride_m1k, stride_m1m),
            offsets=(k0, start),
            block_shape=(BK, BM),
            order=(0, 1),
        )
        b_bp = tl.make_block_ptr(
            base=go_ptr,
            shape=(end, N),
            strides=(stride_gm, stride_gn),
            offsets=(start, n0),
            block_shape=(BM, BN),
            order=(1, 0),
        )
        acc = tl.zeros((BK, BN), dtype=tl.float32)
        if EVEN_K and EVEN_N:
            for _ in range(0, tl.cdiv(end - start, BM)):
                a = tl.load(a_bp, boundary_check=(1,), padding_option="zero")
                b = tl.load(b_bp, boundary_check=(0,), padding_option="zero")
                acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BM))
                b_bp = tl.advance(b_bp, (BM, 0))
        else:
            for _ in range(0, tl.cdiv(end - start, BM)):
                a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
                b = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
                acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
                a_bp = tl.advance(a_bp, (0, BM))
                b_bp = tl.advance(b_bp, (BM, 0))
        c = acc.to(d2_ptr.dtype.element_ty)
        offs_k = k0 + tl.arange(0, BK)
        offs_n = n0 + tl.arange(0, BN)
        c_ptrs = (
            d2_ptr
            + gid * stride_og
            + offs_k[:, None] * stride_ok
            + offs_n[None, :] * stride_on
        )
        if EVEN_K and EVEN_N:
            tl.store(c_ptrs, c)
        else:
            tl.store(c_ptrs, c, mask=(offs_k[:, None] < K) & (offs_n[None, :] < N))


def grouped_mm_backward(grad_output, mat1, mat2, offs=None):
    """Input gradients of ``aten::_grouped_mm``.

    Args:
        grad_output: Gradient w.r.t. the ``_grouped_mm`` output, ``(M, N)``.
        mat1: Forward operand, 2-D ``(M, K)`` (rows partitioned by ``offs``).
        mat2: Forward operand, 3-D ``(G, K, N)``.
        offs: Optional int32 tensor of cumulative group ends over ``mat1``
            rows.  ``None`` means uniform groups (3-D ``mat1``).

    Returns:
        ``(grad_mat1, grad_mat2)`` with the shapes of ``mat1`` / ``mat2``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 GROUPED_MM_BACKWARD")
    if grad_output.dtype != torch.bfloat16:
        raise ValueError("grouped_mm_backward only supports bfloat16 inputs")
    if offs is None:
        if mat1.dim() != 3:
            raise ValueError("grouped_mm_backward without offs requires a 3-D mat1")
        # Uniform groups: collapse the group dim into the row dim.
        g_dim, m_dim, k_dim = mat1.shape
        grad_out3 = grad_output.reshape(g_dim * m_dim, grad_output.shape[-1])
        grad_mat1_flat, grad_mat2 = grouped_mm_backward(
            grad_out3,
            mat1.reshape(g_dim * m_dim, k_dim),
            mat2,
            _uniform_offs(g_dim, m_dim, grad_output.device),
        )
        return grad_mat1_flat.view(g_dim, m_dim, k_dim), grad_mat2

    if offs.dtype != torch.int32:
        raise ValueError("grouped_mm_backward offs must be int32")
    if mat1.dim() != 2 or mat2.dim() != 3:
        raise ValueError("grouped_mm_backward expects 2-D mat1 and 3-D mat2 with offs")

    M, N = grad_output.shape
    K = mat1.shape[1]
    G = mat2.shape[0]

    if offs.numel() != G:
        raise ValueError(
            f"grouped_mm_backward offs length ({offs.numel()}) must equal "
            f"the number of groups in mat2 ({G})"
        )
    if offs.numel() > 0:
        _check_offs_tail(offs, M)

    grad_output = grad_output.contiguous()
    mat1 = mat1.contiguous()
    mat2 = mat2.contiguous()
    offs = offs.contiguous()

    grad_mat1 = torch.empty_like(mat1)
    grad_mat2 = torch.empty_like(mat2)
    BG = triton.next_power_of_2(max(G, 1))

    with torch_device_fn.device(grad_output.device):
        if G > 0:
            bk1 = 512 if K >= 512 else max(16, _pow2_ceil(K))
            bn1 = 512 if bk1 <= 128 else 256
            bm1 = 64
            k_tiles1 = triton.cdiv(K, bk1)
            spread = M <= G * bm1 and K % bk1 == 0 and N % bn1 == 0
            if spread:
                max_tiles1 = 0
                table = offs
                grid1 = (min(_GRID, G * triton.cdiv(M, bm1) * k_tiles1),)
            else:
                max_tiles1 = (triton.cdiv(M, bm1) + G) * k_tiles1
                grid1 = (min(_GRID, max_tiles1),)
            if grid1[0] > 0:
                if not spread:
                    table = torch.empty(
                        1 + 4 * max_tiles1,
                        dtype=torch.int32,
                        device=grad_output.device,
                    )
                    _dmat1_prep_kernel[(G,)](
                        offs,
                        table,
                        G,
                        max_tiles1,
                        K,
                        BM=bm1,
                        BK=bk1,
                        BG=BG,
                        num_warps=1,
                    )
                _dmat1_kernel[grid1](
                    grad_output,
                    mat2,
                    grad_mat1,
                    offs,
                    table,
                    M,
                    N,
                    K,
                    G,
                    max_tiles1,
                    grad_output.stride(0),
                    grad_output.stride(1),
                    mat2.stride(0),
                    mat2.stride(1),
                    mat2.stride(2),
                    grad_mat1.stride(0),
                    grad_mat1.stride(1),
                    BM=bm1,
                    BK=bk1,
                    BN=bn1,
                    BG=BG,
                    EVEN_K=(K % bk1 == 0),
                    EVEN_N=(N % bn1 == 0),
                    SPREAD=spread,
                    num_warps=4,
                    num_stages=2,
                )
            avg_rows = M // G
            bm2 = 64 if avg_rows <= 64 else 128
            bk2 = 128 if K >= 128 else max(16, _pow2_ceil(K))
            bn2 = 256
            grid2 = (min(_GRID, G * triton.cdiv(K, bk2) * triton.cdiv(N, bn2)),)
            if grid2[0] > 0:
                _dmat2_kernel[grid2](
                    mat1,
                    grad_output,
                    grad_mat2,
                    offs,
                    M,
                    N,
                    K,
                    G,
                    mat1.stride(0),
                    mat1.stride(1),
                    grad_output.stride(0),
                    grad_output.stride(1),
                    grad_mat2.stride(0),
                    grad_mat2.stride(1),
                    grad_mat2.stride(2),
                    BK=bk2,
                    BN=bn2,
                    BM=bm2,
                    EVEN_K=(K % bk2 == 0),
                    EVEN_N=(N % bn2 == 0),
                    num_warps=2,
                    num_stages=3,
                )
    return grad_mat1, grad_mat2


def _uniform_offs(g, m, device):
    ends = torch.arange(1, g + 1, device=device, dtype=torch.int32)
    return ends * m
