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

"""Kunlunxin implementation of the legacy THNN 2-D convolution.

The generic implicit-GEMM kernel builds its dot operands from ``tl.load(...,
mask=..., other=0.0)`` 2-D tiles whose indices are derived per lane.  On this
backend that form is rejected by the lowering or silently miscomputes
(masked loads also ignore ``other=``), and the fp32 path selects
``input_precision="tf32x3"``, which the dot lowering does not accept.  Kernel
names avoid the substring ``conv`` to stay clear of a backend toolchain
limitation.

This implementation therefore keeps every dot operand *mask-free, clamp-free
and affine*, which is the only form the matrix engine handles here:

* ``x`` is staged into a zero-padded, channels-last halo buffer
  ``(N, HP, WP, C_K)`` with ``HP = H + 2*PH``, ``WP >= W + 2*PW`` and ``C_K`` a
  power of two ``>= 16`` (channels padded with zeros).  A tap's input tile is
  then ``[BLOCK_M, BLOCK_K]`` with a unit stride along ``C_K`` and a constant
  row stride, i.e. a plain GEMM operand.
* the weight is staged as ``(KH*KW, C_K, C_OUT_PAD)`` so the ``[BLOCK_K,
  BLOCK_N]`` operand is contiguous along the output-channel axis, and the bias
  is zero-padded to ``C_OUT_PAD``.
* one dot per kernel tap, accumulated in fp32; ``fp32`` inputs use
  ``input_precision="ieee"`` (``tf32x3`` is not an accepted precision here).
* the output tile is a single row segment of one image, so the store address is
  affine as well; the tail of the last segment is dropped by the (predicated)
  store mask.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["N", "C_IN", "C_K", "H", "W", "PH", "PW", "HP", "WP"])
def _thnn_pad_x_kernel(
    x_ptr, xp_ptr, N, C_IN, C_K, H, W, HP, WP, PH, PW, BLOCK: tl.constexpr
):
    # Write the whole channels-last halo buffer: (N, HP, WP, C_K).
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = N * C_K * HP * WP
    ok = idx < total
    c = idx % C_K
    t = idx // C_K
    iw = t % WP
    t = t // WP
    ih = t % HP
    n = t // HP
    ihx = ih - PH
    iwx = iw - PW
    inside = ok & (c < C_IN) & (ihx >= 0) & (ihx < H) & (iwx >= 0) & (iwx < W)
    src = (n * C_IN + c) * (H * W) + ihx * W + iwx
    # ``other=`` is not honoured by this backend, so zero the padding lanes
    # explicitly (this is a plain elementwise kernel, not a dot operand).
    v = tl.load(x_ptr + src, mask=inside, other=0.0)
    v = tl.where(inside, v, 0.0)
    tl.store(xp_ptr + idx, v, mask=ok)


@triton.jit(do_not_specialize=["C_OUT_PAD", "C_OUT", "C_IN", "C_K", "KHW"])
def _thnn_pad_w_kernel(
    w_ptr, wp_ptr, C_OUT_PAD, C_OUT, C_IN, C_K, KHW, BLOCK: tl.constexpr
):
    # (KHW, C_K, C_OUT_PAD) from the (C_OUT, C_IN, KH*KW) weight.
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = C_OUT_PAD * KHW * C_K
    ok = idx < total
    c = idx % C_OUT_PAD
    t = idx // C_OUT_PAD
    ci = t % C_K
    tap = t // C_K
    m = ok & (c < C_OUT) & (ci < C_IN)
    src = (c * C_IN + ci) * KHW + tap
    v = tl.load(w_ptr + src, mask=m, other=0.0)
    v = tl.where(m, v, 0.0)
    tl.store(wp_ptr + idx, v, mask=ok)


@triton.jit(do_not_specialize=["C_OUT", "C_OUT_PAD"])
def _thnn_pad_b_kernel(b_ptr, bb_ptr, C_OUT, C_OUT_PAD, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = idx < C_OUT_PAD
    m = ok & (idx < C_OUT)
    v = tl.load(b_ptr + idx, mask=m, other=0.0)
    v = tl.where(m, v, 0.0)
    tl.store(bb_ptr + idx, v, mask=ok)


@triton.jit(
    do_not_specialize=[
        "N",
        "C_OUT",
        "C_K",
        "H_OUT",
        "W_OUT",
        "KHW",
        "KW",
        "SH",
        "SW",
        "WP",
        "PLANE",
        "H_OUT_W_OUT",
    ]
)
def _thnn_img2gemm_kernel(
    xp_ptr,
    wp_ptr,
    bb_ptr,
    out_ptr,
    N,
    C_OUT,
    C_K,
    H_OUT,
    W_OUT,
    KHW,
    KW,
    SH,
    SW,
    WP,
    PLANE,
    H_OUT_W_OUT,
    HAS_BIAS: tl.constexpr,
    MODE: tl.constexpr,
    PRECISION: tl.constexpr,
    MASK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_n = tl.program_id(1)
    nblk = tl.cdiv(W_OUT, BLOCK_M)
    q = pid // nblk
    pb = pid % nblk
    n = q // H_OUT
    oh = q % H_OUT

    ow = pb * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)

    x_base = n * (C_K * PLANE) + oh * (SH * WP * C_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for tap in range(0, KHW):
        tap_off = ((tap // KW) * WP + (tap % KW)) * C_K
        a_off = x_base + tap_off + ow[:, None] * (SW * C_K) + k[None, :]
        a = tl.load(xp_ptr + a_off)
        b_off = tap * (C_K * BLOCK_N) + k[:, None] * BLOCK_N + offs_n[None, :]
        b = tl.load(wp_ptr + b_off)
        if MODE == 1:
            acc = tl.dot(a, b, acc, input_precision=PRECISION)
        else:
            acc = tl.dot(a, b, acc)

    if HAS_BIAS:
        bv = tl.load(bb_ptr + offs_n)
        acc = acc + bv[None, :]

    out_off = (
        n * (C_OUT * H_OUT_W_OUT)
        + offs_n[None, :] * H_OUT_W_OUT
        + oh * W_OUT
        + ow[:, None]
    )
    if MASK_N:
        ok = (ow < W_OUT)[:, None] & (offs_n < C_OUT)[None, :]
    else:
        ok = (ow < W_OUT)[:, None]
    # Store lanes are predicated on this backend, so the clamped address only
    # guards the descriptor computation.
    safe = tl.where(ok, out_off, 0)
    tl.store(out_ptr + safe, acc.to(out_ptr.dtype.element_ty), mask=ok)


def _pow2_at_least16(value):
    size = 16
    while size < value:
        size *= 2
    return size


def thnn_conv2d(self, weight, kernel_size, bias=None, stride=1, padding=0):
    logger.debug("GEMS_KUNLUNXIN THNN_CONV2D")
    x = self
    # The staged buffers are addressed with packed linear indices, so every
    # operand has to be materialised in logical order first.
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    if weight.dim() != 4:
        raise RuntimeError(
            f"thnn_conv2d(): non-empty 4D weight tensor expected, but got: "
            f"{list(weight.shape)}"
        )
    N, C_in, H, W = x.shape
    if weight.shape[1] != C_in:
        raise RuntimeError(
            f"thnn_conv2d(): Expected input tensor to have channel dimension "
            f"{weight.shape[1]} at index 1, but got channel dimension {C_in} instead"
        )
    C_out = weight.shape[0]

    if isinstance(kernel_size, (tuple, list)):
        KH, KW = int(kernel_size[0]), int(kernel_size[1])
    else:
        KH = KW = int(kernel_size)
    if isinstance(stride, (tuple, list)):
        SH, SW = int(stride[0]), int(stride[1])
    else:
        SH = SW = int(stride)
    if isinstance(padding, (tuple, list)):
        PH, PW = int(padding[0]), int(padding[1])
    else:
        PH = PW = int(padding)

    H_out = (H + 2 * PH - KH) // SH + 1
    W_out = (W + 2 * PW - KW) // SW + 1
    if H_out <= 0 or W_out <= 0:
        return torch.empty(
            (N, C_out, max(H_out, 0), max(W_out, 0)), device=x.device, dtype=x.dtype
        )

    out = torch.empty((N, C_out, H_out, W_out), device=x.device, dtype=x.dtype)
    if N == 0 or C_out == 0:
        return out

    dt = x.dtype
    if dt in (torch.float16, torch.bfloat16):
        MODE = 0
    elif dt == torch.float32:
        MODE = 1
    else:
        raise TypeError("thnn_conv2d: unsupported dtype %s" % dt)

    KHW = KH * KW
    # Dot tiles: K along the (padded) channel axis, N along the output
    # channels, M along one output row.  tl.dot needs K, N, M >= 16.
    BLOCK_K = _pow2_at_least16(C_in)
    BLOCK_N = _pow2_at_least16(C_out)
    BLOCK_M = 16 if W_out <= 16 else 32
    HP = H + 2 * PH
    # Extra columns so the masked tail of the last M segment stays in-bounds.
    WP = max(W + 2 * PW, (BLOCK_M - 1) * SW + KW)
    PLANE = HP * WP
    BLOCK = 1024

    xp = torch.empty((N * BLOCK_K * PLANE,), device=x.device, dtype=dt)
    wp = torch.empty((BLOCK_N * KHW * BLOCK_K,), device=x.device, dtype=dt)
    bb = torch.empty((BLOCK_N,), device=x.device, dtype=dt)
    _thnn_pad_x_kernel[(triton.cdiv(N * BLOCK_K * PLANE, BLOCK),)](
        x, xp, N, C_in, BLOCK_K, H, W, HP, WP, PH, PW, BLOCK=BLOCK
    )
    _thnn_pad_w_kernel[(triton.cdiv(BLOCK_N * KHW * BLOCK_K, BLOCK),)](
        weight, wp, BLOCK_N, C_out, C_in, BLOCK_K, KHW, BLOCK=BLOCK
    )
    _thnn_pad_b_kernel[(triton.cdiv(BLOCK_N, BLOCK),)](
        bias if bias is not None else x, bb, C_out, BLOCK_N, BLOCK=BLOCK
    )

    grid = (N * H_out * triton.cdiv(W_out, BLOCK_M), triton.cdiv(C_out, BLOCK_N))
    _thnn_img2gemm_kernel[grid](
        xp,
        wp,
        bb,
        out,
        N,
        C_out,
        BLOCK_K,
        H_out,
        W_out,
        KHW,
        KW,
        SH,
        SW,
        WP,
        PLANE,
        H_out * W_out,
        HAS_BIAS=bias is not None,
        MODE=MODE,
        PRECISION="ieee",
        MASK_N=(C_out % BLOCK_N != 0),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return out
