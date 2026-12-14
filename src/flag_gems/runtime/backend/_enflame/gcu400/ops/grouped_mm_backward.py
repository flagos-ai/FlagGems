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

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TMA = True
except Exception:  # pragma: no cover
    TensorDescriptor = None
    _HAS_TMA = False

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


@triton.jit
def _dmat1_tma_kernel(
    go_desc,
    m2_desc,
    d1_ptr,
    offs_ptr,
    M,
    N,
    K,
    G,
    stride_om,
    stride_ok,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    BG: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    # C[rows, k] = sum_n grad_out[rows, n] * mat2[gid, k, n]   (TMA load variant)
    # Descriptor load coordinates are runtime values; TMA zero-fills
    # out-of-tensor rows, and rows of the next group fetched by the last tile
    # of a shorter group are discarded by the masked store.
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)

    gidx = tl.arange(0, BG)
    ends = tl.load(offs_ptr + gidx, mask=gidx < G, other=0)
    starts = tl.load(offs_ptr + gidx - 1, mask=(gidx < G) & (gidx > 0), other=0)
    tpg = (ends - starts + BM - 1) // BM
    tcum = tl.cumsum(tpg, axis=0)
    total = tl.sum(tpg, axis=0)
    if pid >= total:
        return
    gid = tl.sum((tcum <= pid).to(tl.int32), axis=0)
    is_g = gidx == gid
    start = tl.sum(tl.where(is_g, starts, 0), axis=0)
    end = tl.sum(tl.where(is_g, ends, 0), axis=0)
    tloc = pid - tl.sum(tl.where(is_g, tcum - tpg, 0), axis=0)

    row0 = start + tloc * BM
    offs_m = row0 + tl.arange(0, BM)
    offs_k = pid_k * BK + tl.arange(0, BK)
    m_mask = offs_m < end

    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for n0 in range(0, N, BN):
        a = go_desc.load([row0, n0])  # (BM, BN) grad_output tile
        b = m2_desc.load([gid * K + pid_k * BK, n0])  # (BK, BN) mat2[gid] k/n tile
        acc = tl.dot(a, tl.trans(b), acc)

    c = acc.to(d1_ptr.dtype.element_ty)
    c_ptrs = d1_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok
    if EVEN_K:
        tl.store(c_ptrs, c, mask=m_mask[:, None])
    else:
        tl.store(c_ptrs, c, mask=m_mask[:, None] & (offs_k[None, :] < K))


@triton.jit
def _dmat1_kernel(
    go_ptr,
    m2_ptr,
    d1_ptr,
    offs_ptr,
    M,
    N,
    K,
    G,
    stride_gm,
    stride_gn,
    stride_g,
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
):
    # C[rows, k] = sum_n grad_out[rows, n] * mat2[gid, k, n]
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)

    # flat tile -> (group, local tile) resolution, entirely on-device
    gidx = tl.arange(0, BG)
    ends = tl.load(offs_ptr + gidx, mask=gidx < G, other=0)
    starts = tl.load(offs_ptr + gidx - 1, mask=(gidx < G) & (gidx > 0), other=0)
    tpg = (ends - starts + BM - 1) // BM  # tiles per group
    tcum = tl.cumsum(tpg, axis=0)  # inclusive cumsum
    total = tl.sum(tpg, axis=0)
    if pid >= total:
        return
    gid = tl.sum((tcum <= pid).to(tl.int32), axis=0)
    is_g = gidx == gid
    start = tl.sum(tl.where(is_g, starts, 0), axis=0)
    end = tl.sum(tl.where(is_g, ends, 0), axis=0)
    tloc = pid - tl.sum(tl.where(is_g, tcum - tpg, 0), axis=0)

    offs_m = start + tloc * BM + tl.arange(0, BM)
    m_mask = offs_m < end
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_n = tl.arange(0, BN)

    a_ptrs = go_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn
    b_ptrs = (
        m2_ptr
        + gid * stride_g
        + offs_n[:, None] * stride_mn
        + offs_k[None, :] * stride_mk
    )

    acc = tl.zeros((BM, BK), dtype=tl.float32)
    for n0 in range(0, N, BN):
        if EVEN_N:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        else:
            a = tl.load(
                a_ptrs, mask=m_mask[:, None] & (offs_n[None, :] < N - n0), other=0.0
            )
        if EVEN_N and EVEN_K:
            b = tl.load(b_ptrs)
        elif EVEN_N:
            b = tl.load(b_ptrs, mask=(offs_k[None, :] < K), other=0.0)
        elif EVEN_K:
            b = tl.load(b_ptrs, mask=(offs_n[:, None] < N - n0), other=0.0)
        else:
            b = tl.load(
                b_ptrs,
                mask=(offs_n[:, None] < N - n0) & (offs_k[None, :] < K),
                other=0.0,
            )
        acc = tl.dot(a, b, acc)
        a_ptrs += BN * stride_gn
        b_ptrs += BN * stride_mn

    c = acc.to(d1_ptr.dtype.element_ty)
    c_ptrs = d1_ptr + offs_m[:, None] * stride_om + offs_k[None, :] * stride_ok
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
    # C[gid, k, n] = sum_r mat1[start+r, k] * grad_out[start+r, n],
    #                r in [0, end - start)
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    gid = tl.program_id(2)

    start = tl.load(offs_ptr + gid - 1, mask=gid > 0, other=0)
    end = tl.load(offs_ptr + gid)
    rows_total = end - start

    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_r = tl.arange(0, BM)

    a_ptrs = (
        m1_ptr + offs_k[:, None] * stride_m1k + (start + offs_r)[None, :] * stride_m1m
    )
    b_ptrs = (
        go_ptr + (start + offs_r)[:, None] * stride_gm + offs_n[None, :] * stride_gn
    )

    acc = tl.zeros((BK, BN), dtype=tl.float32)
    for r0 in range(0, rows_total, BM):
        r_mask = offs_r < rows_total - r0
        if EVEN_K:
            a = tl.load(a_ptrs, mask=r_mask[None, :], other=0.0)
        else:
            a = tl.load(a_ptrs, mask=r_mask[None, :] & (offs_k[:, None] < K), other=0.0)
        if EVEN_N:
            b = tl.load(b_ptrs, mask=r_mask[:, None], other=0.0)
        else:
            b = tl.load(b_ptrs, mask=r_mask[:, None] & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BM * stride_m1m
        b_ptrs += BM * stride_gm

    c = acc.to(d2_ptr.dtype.element_ty)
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
    if offs.numel() > 0 and int(offs[-1]) != M:
        raise ValueError(
            f"grouped_mm_backward offs[-1] ({int(offs[-1])}) must equal "
            f"the number of rows in mat1 ({M})"
        )

    grad_output = grad_output.contiguous()
    mat1 = mat1.contiguous()
    mat2 = mat2.contiguous()
    offs = offs.contiguous()

    grad_mat1 = torch.empty_like(mat1)
    grad_mat2 = torch.empty_like(mat2)
    BG = triton.next_power_of_2(max(G, 1))

    # Config selection from shape scalars only (measured on H20-3e):
    # - large output (M*K big): TMA descriptor loads when tensors are
    #   contiguous and 16B-aligned (hardware zero-fill covers N/K/M edges;
    #   masked stores preserve group boundaries); otherwise the 128x128x64 s5
    #   fallback
    # - medium output: small tiles with 4 warps give the best occupancy
    # - small output: keep the conservative 128x128x64 config
    with torch_device_fn.device(grad_output.device):
        use_tma_d1 = (
            _HAS_TMA
            and M * K > 3_000_000
            and grad_output.stride(1) == 1
            and grad_output.stride(0) == N
            and N % 8 == 0
            and mat2.stride(2) == 1
            and mat2.stride(1) == N
            and mat2.stride(0) == K * N
            and grad_output.data_ptr() % 16 == 0
            and mat2.data_ptr() % 16 == 0
            and grad_mat1.data_ptr() % 16 == 0
        )
        if use_tma_d1:
            go_desc = TensorDescriptor.from_tensor(grad_output, [128, 64])
            m2_desc = TensorDescriptor.from_tensor(mat2.view(G * K, N), [128, 64])
            grid1 = (triton.cdiv(M, 128) + G, triton.cdiv(K, 128))
            _dmat1_tma_kernel[grid1](
                go_desc,
                m2_desc,
                grad_mat1,
                offs,
                M,
                N,
                K,
                G,
                grad_mat1.stride(0),
                grad_mat1.stride(1),
                BM=128,
                BK=128,
                BN=64,
                BG=BG,
                EVEN_K=(K % 128 == 0),
                num_warps=8,
                num_stages=3,
            )
        else:
            if M * K > 16_000_000:
                bm1, bk1, bn1, w1, s1 = 128, 128, 64, 8, 5
            elif M * K > 3_000_000:
                bm1, bk1, bn1, w1, s1 = 64, 128, 64, 4, 4
            else:
                bm1, bk1, bn1, w1, s1 = 128, 128, 64, 8, 3
            # grad_mat1: C tiles (BM rows x BK k-cols), contraction over n in
            # blocks of BN
            grid1 = (triton.cdiv(M, bm1) + G, triton.cdiv(K, bk1))
            _dmat1_kernel[grid1](
                grad_output,
                mat2,
                grad_mat1,
                offs,
                M,
                N,
                K,
                G,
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
                num_warps=w1,
                num_stages=s1,
            )

        # Config selection for grad_mat2: large per-group output (K*N*G big)
        # favors many small output tiles (64x128) with 32-row contraction
        # chunks for higher occupancy; otherwise small tiles with 4 warps win.
        if K * N * G > 32_000_000:
            bk2, bn2, bm2, w2, s2 = 64, 128, 32, 4, 4
        else:
            bk2, bn2, bm2, w2, s2 = 64, 128, 64, 4, 4

        # grad_mat2: C tiles (BK k-rows x BN n-cols), contraction over group
        # rows in blocks of BM
        grid2 = (triton.cdiv(K, bk2), triton.cdiv(N, bn2), G)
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
            num_warps=w2,
            num_stages=s2,
        )
    return grad_mat1, grad_mat2


def _uniform_offs(g, m, device):
    ends = torch.arange(1, g + 1, device=device, dtype=torch.int32)
    return ends * m
