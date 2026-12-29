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

"""Ascend implementation of ``convolution_backward_overrideable``.

The generic implementation computes grad_weight with the pixel-loop
``conv2d_backward_kernel_weight`` kernel, which streams the input once per
spatial position (3.4s on the 32x64x128x128 benchmark shape).  The kernels
below compute the same gradients as GeMMs with explicit im2col/col2im
materialization, following the Ascend ``mm``/``im2col``/``col2im`` kernels
inlined here so the operator does not depend on other FlagGems operators:

* ``grad_weight[oc, ci, kh, kw] = sum_{n,oh,ow} GO[n,oc,oh,ow] * col[n, ci*kh*kw, oh*ow]``
* ``grad_input``  = col2im(weight^T @ GO)
* ``grad_bias[c] = sum_{n,oh,ow} GO[n,c,oh,ow]``
"""

import logging

import torch
import triton
import triton.language as tl
import triton.runtime

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def _max_grid(device):
    idx = device.index if device.index is not None else 0
    props = triton.runtime.driver.active.utils.get_device_properties(idx)
    return int(props.get("num_vectorcore", 65535))


# ---------------------------------------------------------------------------
# im2col: x (N, C, H, W) -> col (N, C*KH*KW, OH*OW)
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _im2col_kernel(
    x_ptr,
    out_ptr,
    N,
    C,
    H,
    W,
    out_h,
    out_w,
    rows_total,
    L,
    num_row_tiles,
    KH: tl.constexpr,
    KW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    num_col_tiles = tl.cdiv(L, BLOCK_N)
    total = N * num_row_tiles * num_col_tiles
    for pid in range(tl.program_id(0), total, tl.num_programs(0)):
        n = pid // (num_row_tiles * num_col_tiles)
        rem = pid - n * (num_row_tiles * num_col_tiles)
        row_tile = rem // num_col_tiles
        col_tile = rem - row_tile * num_col_tiles

        row_offsets = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        col_offsets = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_rows = row_offsets < rows_total
        mask_cols = col_offsets < L

        k_area: tl.constexpr = KH * KW
        c_idx = row_offsets // k_area
        krem = row_offsets - c_idx * k_area
        kh = (krem // KW)[:, None]
        kw = (krem - (krem // KW) * KW)[:, None]
        oh = (col_offsets // out_w)[None, :]
        ow = (col_offsets - (col_offsets // out_w) * out_w)[None, :]

        ih = oh * SH - PH + kh * DH
        iw = ow * SW - PW + kw * DW
        in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)

        base_in = n.to(tl.int64) * C * H * W
        base_out = n.to(tl.int64) * rows_total * L
        src = (
            x_ptr
            + base_in
            + (
                (c_idx[:, None].to(tl.int64) * H + ih.to(tl.int64)) * W
                + iw.to(tl.int64)
            )
        )
        dst = (
            out_ptr
            + base_out
            + (
                row_offsets[:, None].to(tl.int64) * L
                + col_offsets[None, :].to(tl.int64)
            )
        )
        mask = mask_rows[:, None] & mask_cols[None, :] & in_bounds
        vals = tl.load(src, mask=mask, other=0.0)
        tl.store(
            dst,
            vals.to(out_ptr.dtype.element_ty),
            mask=mask_rows[:, None] & mask_cols[None, :],
        )


def _im2col(x, kh, kw, dh, dw, ph, pw, sh, sw, out_h, out_w):
    x = x.contiguous()
    n, c, h, w = x.shape
    rows_total = c * kh * kw
    L = out_h * out_w
    out = torch.empty((n, rows_total, L), dtype=x.dtype, device=x.device)
    if out.numel() == 0:
        return out
    BLOCK_M = 64
    BLOCK_N = 128
    num_row_tiles = triton.cdiv(rows_total, BLOCK_M)
    num_col_tiles = triton.cdiv(L, BLOCK_N)
    total = n * num_row_tiles * num_col_tiles
    grid = (min(total, _max_grid(x.device)),)
    with torch_device_fn.device(x.device):
        _im2col_kernel[grid](
            x,
            out,
            n,
            c,
            h,
            w,
            out_h,
            out_w,
            rows_total,
            L,
            num_row_tiles,
            KH=kh,
            KW=kw,
            DH=dh,
            DW=dw,
            PH=ph,
            PW=pw,
            SH=sh,
            SW=sw,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# GEMM helpers
# ---------------------------------------------------------------------------
# grad_weight += sum_n GO_n[OC, L] @ col_n[K, L]^T   (K = C * KH * KW)
@libentry()
@triton.jit
def _gemm_nt_batched_kernel(
    a_ptr,  # (N, OC, L) contiguous
    b_ptr,  # (N, K, L) contiguous
    c_ptr,  # (OC, K)
    OC,
    K,
    L,
    N,
    BLOCK_OC: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    num_m = tl.cdiv(OC, BLOCK_OC)
    num_n = tl.cdiv(K, BLOCK_K)
    for pid in range(tl.program_id(0), num_m * num_n, tl.num_programs(0)):
        pm = pid // num_n
        pn = pid - pm * num_n
        rm = pm * BLOCK_OC + tl.arange(0, BLOCK_OC)
        rn = pn * BLOCK_K + tl.arange(0, BLOCK_K)
        m_mask = rm < OC
        n_mask = rn < K
        acc = tl.zeros((BLOCK_OC, BLOCK_K), dtype=tl.float32)
        num_l = tl.cdiv(L, BLOCK_L)
        for b in range(0, N * num_l):
            bi = b // num_l
            l_tile = b - bi * num_l
            rl = l_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            l_mask = rl < L
            a_off = (
                bi.to(tl.int64) * OC * L
                + rm[:, None].to(tl.int64) * L
                + rl[None, :].to(tl.int64)
            )
            b_off = (
                bi.to(tl.int64) * K * L
                + rn[:, None].to(tl.int64) * L
                + rl[None, :].to(tl.int64)
            )
            a = tl.load(
                a_ptr + a_off, mask=m_mask[:, None] & l_mask[None, :], other=0.0
            )
            bb = tl.load(
                b_ptr + b_off, mask=n_mask[:, None] & l_mask[None, :], other=0.0
            )
            if a.dtype != tl.float32:
                a = a.to(tl.float32)
                bb = bb.to(tl.float32)
            acc += tl.dot(a, tl.trans(bb), allow_tf32=False)
        out_off = rm[:, None].to(tl.int64) * K + rn[None, :].to(tl.int64)
        tl.store(
            c_ptr + out_off,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


# grad_col[n] = weight_flat[K, OC] @ go[n, OC, L]  -> per-batch chunk
@libentry()
@triton.jit
def _gemm_nn_batched_kernel(
    a_ptr,  # (K, OC) contiguous weight_flat
    b_ptr,  # (B, OC, L) contiguous grad_output chunk
    c_ptr,  # (B, K, L) contiguous output chunk
    K,
    OC,
    L,
    B,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    num_m = tl.cdiv(K, BLOCK_M)
    num_n = tl.cdiv(L, BLOCK_N)
    total = B * num_m * num_n
    for pid in range(tl.program_id(0), total, tl.num_programs(0)):
        bi = pid // (num_m * num_n)
        rem = pid - bi * (num_m * num_n)
        pm = rem // num_n
        pn = rem - pm * num_n
        rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = rm < K
        n_mask = rn < L
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, OC, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            k_mask = rk < OC
            a = tl.load(
                a_ptr + rm[:, None].to(tl.int64) * OC + rk[None, :].to(tl.int64),
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            bb = tl.load(
                b_ptr
                + bi.to(tl.int64) * OC * L
                + rk[:, None].to(tl.int64) * L
                + rn[None, :].to(tl.int64),
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            if a.dtype != tl.float32:
                a = a.to(tl.float32)
                bb = bb.to(tl.float32)
            acc += tl.dot(a, bb, allow_tf32=False)
        out_off = (
            bi.to(tl.int64) * K * L
            + rm[:, None].to(tl.int64) * L
            + rn[None, :].to(tl.int64)
        )
        tl.store(
            c_ptr + out_off,
            acc.to(c_ptr.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


# ---------------------------------------------------------------------------
# col2im: col (N, C*KH*KW, OH*OW) -> x (N, C, H, W)
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _col2im_kernel(
    input_ptr,
    output_ptr,
    in_stride_n,
    in_stride_ck,
    in_stride_l,
    out_stride_n,
    out_stride_c,
    out_stride_h,
    out_stride_w,
    batch_size,
    channels,
    out_h,
    out_w,
    L_h,
    L_w,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    num_w_blocks = tl.cdiv(out_w, BLOCK_W)
    num_h_blocks = tl.cdiv(out_h, BLOCK_H)
    num_hw = num_w_blocks * num_h_blocks
    total = batch_size * channels * num_hw
    for work in range(tl.program_id(0), total, tl.num_programs(0)):
        pid_nc = work // num_hw
        pid_hw = work - pid_nc * num_hw
        h_block_idx = pid_hw // num_w_blocks
        w_block_idx = pid_hw - h_block_idx * num_w_blocks
        n_idx = pid_nc // channels
        c_idx = pid_nc - n_idx * channels

        h_off = h_block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
        w_off = w_block_idx * BLOCK_W + tl.arange(0, BLOCK_W)
        acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)
        input_base = input_ptr + n_idx.to(tl.int64) * in_stride_n
        for kh in tl.static_range(0, KH):
            for kw in tl.static_range(0, KW):
                h_num = h_off[:, None] + PH - kh * DH
                w_num = w_off[None, :] + PW - kw * DW
                h_ok = (h_num % SH) == 0
                w_ok = (w_num % SW) == 0
                l_h = h_num // SH
                l_w = w_num // SW
                valid = (
                    h_ok & w_ok & (l_h >= 0) & (l_h < L_h) & (l_w >= 0) & (l_w < L_w)
                )
                c_k = c_idx * KH * KW + kh * KW + kw
                l_idx = l_h * L_w + l_w
                val = tl.load(
                    input_base
                    + c_k.to(tl.int64) * in_stride_ck
                    + l_idx.to(tl.int64) * in_stride_l,
                    mask=valid,
                    other=0.0,
                )
                acc += val
        out_base = (
            output_ptr
            + n_idx.to(tl.int64) * out_stride_n
            + c_idx.to(tl.int64) * out_stride_c
        )
        out_offsets = (
            h_off[:, None].to(tl.int64) * out_stride_h
            + w_off[None, :].to(tl.int64) * out_stride_w
        )
        out_mask = (h_off[:, None] < out_h) & (w_off[None, :] < out_w)
        tl.store(
            out_base + out_offsets, acc.to(output_ptr.dtype.element_ty), mask=out_mask
        )


def _col2im(col, out_h, out_w, kh, kw, dh, dw, ph, pw, sh, sw, out_dtype=None):
    n, ck, L = col.shape
    L_h = (out_h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    L_w = (out_w + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    channels = ck // (kh * kw)
    out = torch.empty(
        (n, channels, out_h, out_w),
        dtype=col.dtype if out_dtype is None else out_dtype,
        device=col.device,
    )
    if out.numel() == 0:
        return out
    BLOCK_H = 16
    BLOCK_W = 16
    total = n * channels * triton.cdiv(out_h, BLOCK_H) * triton.cdiv(out_w, BLOCK_W)
    grid = (min(total, _max_grid(col.device)),)
    with torch_device_fn.device(col.device):
        _col2im_kernel[grid](
            col,
            out,
            col.stride(0),
            col.stride(1),
            col.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            n,
            channels,
            out_h,
            out_w,
            L_h,
            L_w,
            KH=kh,
            KW=kw,
            SH=sh,
            SW=sw,
            PH=ph,
            PW=pw,
            DH=dh,
            DW=dw,
            BLOCK_H=BLOCK_H,
            BLOCK_W=BLOCK_W,
            num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# bias gradient: sum over (n, h, w)
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _bias_grad_kernel(
    g_ptr,
    out_ptr,
    C,
    H,
    W,
    N,
    BLOCK_C: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    hw = H * W
    num_c = tl.cdiv(C, BLOCK_C)
    for pid in range(tl.program_id(0), num_c, tl.num_programs(0)):
        rc = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for n in range(0, N):
            base = n.to(tl.int64) * C * hw
            for hw0 in range(0, hw, BLOCK_HW):
                idx = hw0 + tl.arange(0, BLOCK_HW)
                m = (rc[:, None] < C) & (idx[None, :] < hw)
                v = tl.load(
                    g_ptr
                    + base
                    + rc[:, None].to(tl.int64) * hw
                    + idx[None, :].to(tl.int64),
                    mask=m,
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(v, axis=1)
        tl.store(out_ptr + rc, acc.to(out_ptr.dtype.element_ty), mask=rc < C)


# ---------------------------------------------------------------------------
# host wrappers
# ---------------------------------------------------------------------------
def _compute_bias_grad(out_grad, dtype):
    n, c, h, w = out_grad.shape
    grad_bias = torch.empty((c,), dtype=dtype, device=out_grad.device)
    if grad_bias.numel() == 0:
        return grad_bias
    if n == 0 or h == 0 or w == 0:
        grad_bias.zero_()
        return grad_bias
    BLOCK_C = 64
    grid = (min(triton.cdiv(c, BLOCK_C), _max_grid(out_grad.device)),)
    with torch_device_fn.device(out_grad.device):
        _bias_grad_kernel[grid](
            out_grad.contiguous(),
            grad_bias,
            c,
            h,
            w,
            n,
            BLOCK_C=BLOCK_C,
            BLOCK_HW=256,
            num_warps=4,
        )
    return grad_bias


def _conv2d_grad_weight_group(out_grad, input, weight_shape, stride, padding, dilation):
    """One group: out_grad (N, OC, OH, OW), input (N, CI, H, W)."""
    oc, ci, kh, kw = weight_shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    out_h, out_w = out_grad.shape[2], out_grad.shape[3]
    col = _im2col(input, kh, kw, dh, dw, ph, pw, sh, sw, out_h, out_w)
    n = input.shape[0]
    L = out_h * out_w
    k = ci * kh * kw
    grad_weight = torch.zeros((oc, k), dtype=input.dtype, device=input.device)
    if grad_weight.numel() == 0 or n == 0 or L == 0:
        return grad_weight.view(oc, ci, kh, kw)
    num_m = triton.cdiv(oc, 32)
    num_n = triton.cdiv(k, 64)
    grid = (min(num_m * num_n, _max_grid(input.device)),)
    with torch_device_fn.device(input.device):
        _gemm_nt_batched_kernel[grid](
            out_grad.contiguous().view(n, oc, L),
            col,
            grad_weight,
            oc,
            k,
            L,
            n,
            BLOCK_OC=32,
            BLOCK_K=64,
            BLOCK_L=64,
            num_warps=4,
        )
    return grad_weight.view(oc, ci, kh, kw)


def _conv2d_grad_weight(
    out_grad, input, weight_shape, stride, padding, dilation, groups
):
    oc, wc, kh, kw = weight_shape
    if groups == 1:
        return _conv2d_grad_weight_group(
            out_grad, input, weight_shape, stride, padding, dilation
        )
    out_c_per_group = oc // groups
    in_per_group = wc
    grads = []
    for g in range(groups):
        x_g = input[:, g * in_per_group : (g + 1) * in_per_group].contiguous()
        go_g = out_grad[:, g * out_c_per_group : (g + 1) * out_c_per_group].contiguous()
        grads.append(
            _conv2d_grad_weight_group(
                go_g,
                x_g,
                (out_c_per_group, wc, kh, kw),
                stride,
                padding,
                dilation,
            )
        )
    return torch.cat(grads, dim=0)


def _conv2d_grad_input_group(
    out_grad, weight, input_h, input_w, stride, padding, dilation
):
    """grad_input for one group: weight (OC, CI, KH, KW) -> (N, CI, IH, IW)."""
    oc, ci, kh, kw = weight.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    n = out_grad.shape[0]
    out_h, out_w = out_grad.shape[2], out_grad.shape[3]
    L = out_h * out_w
    k = ci * kh * kw
    weight_flat = (
        weight.contiguous().view(oc, k).transpose(0, 1).contiguous()
    )  # (k, oc)
    # Process batches in chunks so the (B, CI*kh*kw, OH*OW) column buffer stays bounded.
    max_elems = 64 * 1024 * 1024
    chunk = max(1, max_elems // max(1, k * L))
    grad_input = torch.empty(
        (n, ci, input_h, input_w), dtype=weight.dtype, device=weight.device
    )
    if grad_input.numel() == 0:
        return grad_input
    if oc == 0 or L == 0 or k == 0:
        grad_input.zero_()
        return grad_input
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        b = end - start
        go_chunk = out_grad[start:end].contiguous()
        # Keep the intermediate column buffer in fp32: rounding it to the
        # narrow dtype before col2im accumulates the kernel taps would add a
        # second rounding and miss the fp16 tolerance.
        grad_col = torch.empty((b, k, L), dtype=torch.float32, device=weight.device)
        num_m = triton.cdiv(k, 64)
        num_n = triton.cdiv(L, 128)
        grid = (min(b * num_m * num_n, _max_grid(out_grad.device)),)
        with torch_device_fn.device(out_grad.device):
            _gemm_nn_batched_kernel[grid](
                weight_flat,
                go_chunk.view(b, oc, L),
                grad_col,
                k,
                oc,
                L,
                b,
                BLOCK_M=64,
                BLOCK_N=128,
                BLOCK_K=32,
                num_warps=4,
            )
        grad_input[start:end] = _col2im(
            grad_col,
            input_h,
            input_w,
            kh,
            kw,
            dh,
            dw,
            ph,
            pw,
            sh,
            sw,
            out_dtype=weight.dtype,
        )
    return grad_input


def _conv2d_grad_input(
    out_grad, weight, input_shape, stride, padding, dilation, groups
):
    input_h, input_w = input_shape[2], input_shape[3]
    if groups == 1:
        return _conv2d_grad_input_group(
            out_grad, weight, input_h, input_w, stride, padding, dilation
        )
    oc, wc, kh, kw = weight.shape
    out_c_per_group = oc // groups
    in_groups = []
    for g in range(groups):
        w_g = weight[g * out_c_per_group : (g + 1) * out_c_per_group].contiguous()
        go_g = out_grad[:, g * out_c_per_group : (g + 1) * out_c_per_group].contiguous()
        in_groups.append(
            _conv2d_grad_input_group(
                go_g, w_g, input_h, input_w, stride, padding, dilation
            )
        )
    return torch.cat(in_groups, dim=1)


def _normalize_pair(value):
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return (int(value[0]), int(value[0]))
        return (int(value[0]), int(value[1]))
    return (int(value), int(value))


def convolution_backward_overrideable(
    grad_output,
    input,
    weight,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    logger.debug("GEMS_ASCEND CONVOLUTION_BACKWARD_OVERRIDEABLE")
    if transposed:
        raise RuntimeError(
            "convolution_backward_overrideable: transposed not supported"
        )
    if input.ndim != 4 or weight.ndim != 4:
        raise RuntimeError(
            "convolution_backward_overrideable currently supports 2D convolution only"
        )
    stride = _normalize_pair(stride)
    padding = _normalize_pair(padding)
    dilation = _normalize_pair(dilation)
    groups = int(groups)
    if (
        groups <= 0
        or weight.shape[0] % groups
        or grad_output.shape[1] != weight.shape[0]
    ):
        raise RuntimeError("convolution_backward_overrideable: invalid groups")

    grad_input = None
    grad_weight = None
    grad_bias = None
    if output_mask[0]:
        grad_input = _conv2d_grad_input(
            grad_output, weight, input.shape, stride, padding, dilation, groups
        ).to(input.dtype)
    if output_mask[1]:
        grad_weight = _conv2d_grad_weight(
            grad_output, input, weight.shape, stride, padding, dilation, groups
        ).to(weight.dtype)
    if output_mask[2]:
        grad_bias = _compute_bias_grad(grad_output, grad_output.dtype)
    return grad_input, grad_weight, grad_bias


def convolution_backward_overrideable_out(
    grad_output,
    input,
    weight,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
    out0,
    out1,
    out2,
):
    logger.debug("GEMS_ASCEND CONVOLUTION_BACKWARD_OVERRIDEABLE_OUT")
    grad_input, grad_weight, grad_bias = convolution_backward_overrideable(
        grad_output,
        input,
        weight,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    )
    if grad_input is not None:
        out0.copy_(grad_input)
    if grad_weight is not None:
        out1.copy_(grad_weight)
    if grad_bias is not None:
        out2.copy_(grad_bias)
    return out0, out1, out2
