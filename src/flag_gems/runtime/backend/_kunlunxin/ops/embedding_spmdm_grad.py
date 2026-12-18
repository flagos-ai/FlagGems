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

"""Kunlunxin XCPU block-atomic-free embedding_spmdm backward.

Table gradient is computed as a dense coefficient GEMM:
    C[v, b] = sum_{s: indices[b, s] == v} (w[b, s] or 1)
    grad_table = C[V, B] @ grad_output[B, D]
C is materialised without atomics by comparing each bag's padded index vector
with itself (one small 2D reduction per (bag-block, position) program), and the
dense GEMM is launched with the backend-local ``mm_kernel_aligned`` directly.

Per-sample weight gradient is obtained from the small dense matrix
    H[v, b] = <table[v, :], grad_output[b, :]> = table @ grad_output.T
followed by a flat scalar gather at (indices[b, s], b).  Both GEMMs reuse the
XPU matrix engine path already present in this backend (``from .mm import ...``).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .mm import _launch_kernel, mm_kernel_aligned

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)

_COEFF_BB = 64
_OUT_BLOCK = 256
_COPY_BLOCK = 4096


def _validate_embedding_spmdm_grad_inputs(
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    per_sample_weights: torch.Tensor | None,
) -> tuple[int, int, int, int]:
    if not isinstance(embedding_table, torch.Tensor):
        raise TypeError("embedding_table must be a torch.Tensor")
    if not isinstance(indices, torch.Tensor):
        raise TypeError("indices must be a torch.Tensor")
    if embedding_table.ndim != 2:
        raise ValueError("embedding_table must be 2-dimensional with shape [V, D]")
    if indices.ndim != 2:
        raise ValueError("indices must be 2-dimensional with shape [B, bag_size]")
    if embedding_table.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            "embedding_table supports only torch.float16, torch.bfloat16, "
            f"and torch.float32, got {embedding_table.dtype}"
        )
    if indices.dtype not in _SUPPORTED_INDEX_DTYPES:
        raise TypeError(
            f"indices must have dtype torch.int32 or torch.int64, got {indices.dtype}"
        )
    if embedding_table.device != indices.device:
        raise ValueError("embedding_table and indices must be on the same device")

    num_embeddings, embedding_dim = embedding_table.shape
    batch_size, bag_size = indices.shape
    if min(num_embeddings, embedding_dim, batch_size, bag_size) <= 0:
        raise ValueError("V, D, B, and bag_size must all be positive")

    if per_sample_weights is not None:
        if not isinstance(per_sample_weights, torch.Tensor):
            raise TypeError("per_sample_weights must be a torch.Tensor or None")
        if per_sample_weights.device != embedding_table.device:
            raise ValueError("per_sample_weights must be on the same device")
        if per_sample_weights.dtype != embedding_table.dtype:
            raise TypeError(
                "per_sample_weights must have the same dtype as embedding_table"
            )
        if tuple(per_sample_weights.shape) != tuple(indices.shape):
            raise ValueError(
                "per_sample_weights must have exactly the same shape as indices"
            )

    return num_embeddings, embedding_dim, batch_size, bag_size


def _validate_grad_output(
    grad_output: torch.Tensor,
    embedding_table: torch.Tensor,
    batch_size: int,
    embedding_dim: int,
) -> None:
    if not isinstance(grad_output, torch.Tensor):
        raise TypeError("grad_output must be a torch.Tensor")
    if grad_output.ndim != 2 or tuple(grad_output.shape) != (
        batch_size,
        embedding_dim,
    ):
        raise ValueError(f"grad_output must have shape [{batch_size}, {embedding_dim}]")
    if grad_output.device != embedding_table.device:
        raise ValueError("grad_output must be on the same device as embedding_table")
    if grad_output.dtype != embedding_table.dtype:
        raise TypeError("grad_output must have the same dtype as embedding_table")


@triton.jit
def _pad_copy_kernel(
    src,
    dst,
    B,
    S,
    sb,
    ss,
    IS_W: tl.constexpr,
    SPAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    p = off % SPAD
    b = off // SPAD
    bc = tl.minimum(b, B - 1)
    pc = tl.minimum(p, S - 1)
    v = tl.load(src + bc * sb + pc * ss)
    valid = (b < B) & (p < S)
    if IS_W:
        v = tl.where(valid, v.to(tl.float32), 0.0).to(dst.dtype.element_ty)
    else:
        v = tl.where(valid, v.to(tl.int32), -1)
    tl.store(dst + off, v)


@triton.jit
def _coeff_kernel(
    idx_in,
    w_in,
    C,
    V,
    K,
    M_pad,
    sb_i,
    sb_w,
    HAS_W: tl.constexpr,
    BB: tl.constexpr,
    SPAD: tl.constexpr,
    NQ: tl.constexpr,
):
    pid_b = tl.program_id(0)
    p = tl.program_id(1)
    b = pid_b * BB + tl.arange(0, BB)
    q = tl.arange(0, SPAD)
    ptr_base_b = b

    if NQ == 1:
        ptr_off = ptr_base_b[:, None] * sb_i + q[None, :]
        idx_tile = tl.load(idx_in + ptr_off).to(tl.int32)
        ivp = tl.load(idx_in + ptr_base_b * sb_i + p).to(tl.int32)
        valid_idx = (idx_tile >= 0) & (idx_tile < V)
        eq = (idx_tile == ivp[:, None]) & valid_idx
        if HAS_W:
            w_tile = tl.load(w_in + ptr_base_b[:, None] * sb_w + q[None, :]).to(
                tl.float32
            )
            prod = tl.where(eq, w_tile, 0.0)
        else:
            prod = tl.where(eq, 1.0, 0.0)
        acc = tl.sum(prod, axis=1)
    else:
        acc = tl.zeros((BB,), dtype=tl.float32)
        for qb in tl.range(0, NQ):
            qq = qb * SPAD + q
            ptr_off = ptr_base_b[:, None] * sb_i + qq[None, :]
            idx_tile = tl.load(idx_in + ptr_off).to(tl.int32)
            ivp = tl.load(idx_in + ptr_base_b * sb_i + p).to(tl.int32)
            valid_idx = (idx_tile >= 0) & (idx_tile < V)
            eq = (idx_tile == ivp[:, None]) & valid_idx
            if HAS_W:
                w_tile = tl.load(w_in + ptr_base_b[:, None] * sb_w + qq[None, :]).to(
                    tl.float32
                )
                prod = tl.where(eq, w_tile, 0.0)
            else:
                prod = tl.where(eq, 1.0, 0.0)
            acc += tl.sum(prod, axis=1)
        ivp = tl.load(idx_in + ptr_base_b * sb_i + p).to(tl.int32)

    valid = (ivp >= 0) & (ivp < V)
    trow = tl.where(valid, ivp, M_pad + p)
    val = tl.where(valid, acc, 0.0)
    tl.store(C + trow * K + ptr_base_b, val.to(C.dtype.element_ty))


@triton.jit
def _pad2d_kernel(
    src,
    dst,
    rows,
    cols,
    Mp,
    Np,
    sb,
    ss,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = Mp * Np
    o = tl.minimum(off, total - 1)
    r = o // Np
    c = o - r * Np
    rc = tl.minimum(r, rows - 1)
    cc = tl.minimum(c, cols - 1)
    v = tl.load(src + rc * sb + cc * ss)
    valid = (r < rows) & (c < cols)
    v = tl.where(valid, v.to(tl.float32), 0.0).to(dst.dtype.element_ty)
    tl.store(dst + off, v)


@triton.jit
def _copy_cast_out_kernel(
    src,
    dst,
    V,
    src_stride,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = V * D
    o = tl.minimum(off, total - 1)
    r = o // D
    c = o - r * D
    v = tl.load(src + r * src_stride + c)
    tl.store(dst + off, v.to(dst.dtype.element_ty))


@triton.jit
def _gather_weights_kernel(
    idx_in,
    H,
    out,
    V,
    M,
    S_C: tl.constexpr,
    H_stride,
    sb,
    ss,
    BLOCK: tl.constexpr,
):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    o = tl.minimum(off, M - 1)
    b = o // S_C
    p = o - b * S_C
    iv = tl.load(idx_in + b * sb + p * ss).to(tl.int32)
    valid = (iv >= 0) & (iv < V)
    ivc = tl.minimum(tl.maximum(iv, 0), V - 1)
    val = tl.load(H + ivc * H_stride + b)
    val = tl.where(valid, val.to(tl.float32), 0.0).to(out.dtype.element_ty)
    tl.store(out + off, val)


def _pad2d(src, Mp, Np, rows, cols, sb, ss, device, dtype):
    total = Mp * Np
    buf = torch.empty(
        ((total + _OUT_BLOCK - 1) // _OUT_BLOCK) * _OUT_BLOCK,
        device=device,
        dtype=dtype,
    )
    with torch_device_fn.device(device):
        _pad2d_kernel[(buf.numel() // _OUT_BLOCK,)](
            src,
            buf,
            rows,
            cols,
            Mp,
            Np,
            sb,
            ss,
            BLOCK=_OUT_BLOCK,
        )
    return buf[:total].view(Mp, Np)


def _pad_rows(src, B, S, B_pad, PADW, sb, ss, device, dtype, is_w):
    total = B_pad * PADW
    buf = torch.empty(total, device=device, dtype=dtype)
    with torch_device_fn.device(device):
        _pad_copy_kernel[(total // 512,)](
            src,
            buf,
            B,
            S,
            sb,
            ss,
            IS_W=is_w,
            SPAD=PADW,
            BLOCK=512,
        )
    return buf.view(B_pad, PADW)


def _next_pow2(n):
    return 1 << (n - 1).bit_length()


def _largest_divisor_pow2(n, hi, lo=16):
    p = 1 << (n.bit_length() - 1)
    while p > hi:
        p >>= 1
    while p > lo and n % p != 0:
        p >>= 1
    return max(p, 1)


def _launch_aligned_mm(a, b, c, M, N, K, bm, bn, bk, device):
    with torch_device_fn.device(device):
        _launch_kernel(
            mm_kernel_aligned,
            a,
            b,
            c,
            M,
            N,
            K,
            tl.float32,
            device,
            (bm, bn, bk),
        )


def embedding_spmdm_grad(
    grad_output: torch.Tensor,
    embedding_table: torch.Tensor,
    indices: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    logger.debug("GEMS_KUNLUNXIN EMBEDDING_SPMDM_GRAD")
    num_embeddings, embedding_dim, batch_size, bag_size = (
        _validate_embedding_spmdm_grad_inputs(
            embedding_table, indices, per_sample_weights
        )
    )
    _validate_grad_output(grad_output, embedding_table, batch_size, embedding_dim)

    V = num_embeddings
    D = embedding_dim
    B = batch_size
    S = bag_size
    device = embedding_table.device
    in_dtype = grad_output.dtype
    has_w = per_sample_weights is not None

    # ---------------- coefficient matrix C[V, B] ----------------
    SPAD = 32 if S <= 32 else 64
    NQ = 1 if S <= SPAD else (S + SPAD - 1) // SPAD
    PADW = SPAD if NQ == 1 else NQ * SPAD
    B_pad = ((B + _COEFF_BB - 1) // _COEFF_BB) * _COEFF_BB

    # table mm blocks
    bm_t = 256
    bn_t = max(16, min(128, _next_pow2(D)))
    bk_t = _largest_divisor_pow2(B_pad, 256, 64)
    M_pad_t = ((V + bm_t - 1) // bm_t) * bm_t
    N_pad_t = ((D + bn_t - 1) // bn_t) * bn_t
    K_pad_t = B_pad  # divisible by bk_t by construction

    use_fp32_c = (
        in_dtype == torch.float32
        or (in_dtype == torch.bfloat16 and S > 255)
        or (in_dtype == torch.float16 and S > 2047)
    )
    c_dtype = torch.float32 if use_fp32_c else in_dtype

    C = torch.zeros((M_pad_t + S, K_pad_t), dtype=c_dtype, device=device)

    # indices argument for coeff kernel (padded only when needed)
    idx_direct = indices.is_contiguous() and PADW == S and B_pad == B
    if idx_direct:
        idx_arg = indices
        sb_i = S
    else:
        idx_arg = _pad_rows(
            indices,
            B,
            S,
            B_pad,
            PADW,
            indices.stride(0),
            indices.stride(1),
            device,
            torch.int32,
            False,
        )
        sb_i = PADW

    if has_w:
        w_direct = per_sample_weights.is_contiguous() and PADW == S and B_pad == B
        if w_direct:
            w_arg = per_sample_weights
            sb_w = S
        else:
            w_arg = _pad_rows(
                per_sample_weights,
                B,
                S,
                B_pad,
                PADW,
                per_sample_weights.stride(0),
                per_sample_weights.stride(1),
                device,
                in_dtype,
                True,
            )
            sb_w = PADW
    else:
        w_arg = idx_arg
        sb_w = sb_i

    with torch_device_fn.device(device):
        _coeff_kernel[(B_pad // _COEFF_BB, S)](
            idx_arg,
            w_arg,
            C,
            V,
            K_pad_t,
            M_pad_t,
            sb_i,
            sb_w,
            HAS_W=has_w,
            BB=_COEFF_BB,
            SPAD=SPAD,
            NQ=NQ,
        )

    # ---------------- table GEMM C[V, B] @ grad_output[B, D] ----------------
    g_direct = (
        grad_output.is_contiguous()
        and B_pad == B
        and N_pad_t == D
        and grad_output.stride(0) == D
        and grad_output.stride(1) == 1
    )
    if g_direct:
        G_arg = grad_output
    else:
        G_arg = _pad2d(
            grad_output,
            K_pad_t,
            N_pad_t,
            B,
            D,
            grad_output.stride(0),
            grad_output.stride(1),
            device,
            in_dtype,
        )

    need_cast = c_dtype != in_dtype
    exact_t = M_pad_t == V and N_pad_t == D and not need_cast
    if exact_t:
        grad_table = torch.empty((V, D), dtype=in_dtype, device=device)
        out_c = grad_table
    else:
        out_c = torch.empty((M_pad_t, N_pad_t), dtype=c_dtype, device=device)

    _launch_aligned_mm(
        C, G_arg, out_c, M_pad_t, N_pad_t, K_pad_t, bm_t, bn_t, bk_t, device
    )

    if not exact_t:
        total = V * D
        flat = torch.empty(
            ((total + _COPY_BLOCK - 1) // _COPY_BLOCK) * _COPY_BLOCK,
            dtype=in_dtype,
            device=device,
        )
        with torch_device_fn.device(device):
            _copy_cast_out_kernel[(flat.numel() // _COPY_BLOCK,)](
                out_c, flat, V, N_pad_t, D=D, BLOCK=_COPY_BLOCK
            )
        grad_table = flat[:total].view(V, D)

    if not has_w:
        return grad_table, None

    # ---------------- weight gradient ----------------
    # H[V, B] = table[V, D] @ grad_output.T[D, B]
    bm_h = 256
    bn_h = max(16, min(128, _next_pow2(B)))
    bk_h = max(16, min(128, _next_pow2(D)))
    M_pad_h = ((V + bm_h - 1) // bm_h) * bm_h
    N_pad_h = ((B + bn_h - 1) // bn_h) * bn_h
    K_pad_h = ((D + bk_h - 1) // bk_h) * bk_h

    h_direct = (
        embedding_table.is_contiguous()
        and grad_output.is_contiguous()
        and M_pad_h == V
        and N_pad_h == B
        and K_pad_h == D
        and embedding_table.stride(0) == D
        and embedding_table.stride(1) == 1
    )
    if h_direct:
        A_h = embedding_table
        B_h = grad_output.t()
    else:
        A_h = _pad2d(
            embedding_table,
            M_pad_h,
            K_pad_h,
            V,
            D,
            embedding_table.stride(0),
            embedding_table.stride(1),
            device,
            in_dtype,
        )
        gt = grad_output.t()
        B_h = _pad2d(
            gt,
            K_pad_h,
            N_pad_h,
            D,
            B,
            gt.stride(0),
            gt.stride(1),
            device,
            in_dtype,
        )
    H = torch.empty((M_pad_h, N_pad_h), dtype=in_dtype, device=device)
    _launch_aligned_mm(A_h, B_h, H, M_pad_h, N_pad_h, K_pad_h, bm_h, bn_h, bk_h, device)

    M = B * S
    w_buf = torch.empty(
        ((M + _OUT_BLOCK - 1) // _OUT_BLOCK) * _OUT_BLOCK,
        dtype=in_dtype,
        device=device,
    )
    with torch_device_fn.device(device):
        _gather_weights_kernel[(w_buf.numel() // _OUT_BLOCK,)](
            indices,
            H,
            w_buf,
            V,
            M,
            S_C=S,
            H_stride=N_pad_h,
            sb=indices.stride(0),
            ss=indices.stride(1),
            BLOCK=_OUT_BLOCK,
        )
    grad_weights = w_buf[:M].view(B, S)
    return grad_table, grad_weights


__all__ = ["embedding_spmdm_grad"]
