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
import os

import torch
import triton
import triton.language as tl

from flag_gems.ops.bmm import BmmFunction
from flag_gems.ops.bmm import bmm as _generic_bmm
from flag_gems.ops.bmm import bmm_out as _generic_bmm_out
from flag_gems.ops.bmm import matrix_plan
from flag_gems.runtime import torch_device_fn

from .._layout import _eligible

logger = logging.getLogger(__name__)


@triton.jit
def _round_input(x):
    # Older TMA descriptors cannot request rounding. Keep all exponent
    # bits, use round-to-nearest-even and preserve Inf and NaN.
    v = x.to(tl.uint32, bitcast=True)
    rounded = (v + 4095 + ((v >> 13) & 1)) & 0xFFFFE000
    return tl.where((v & 0x7F800000) == 0x7F800000, v, rounded).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _prepare(
    X, W, A, B, M: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NT: tl.constexpr
):
    p = tl.program_id(0)
    left: tl.constexpr = M * K // 1024
    if p < left:
        r = p * 1024 + tl.arange(0, 1024)
        tl.store(A + r, _round_input(tl.load(X + r)))
    else:
        j = p - left
        if NT:
            r = j * 1024 + tl.arange(0, 1024)
            tl.store(B + r, _round_input(tl.load(W + r)))
        else:
            k = j // (N // 32) * 32 + tl.arange(0, 32)
            n = j % (N // 32) * 32 + tl.arange(0, 32)
            x = tl.load(W + k[:, None] * N + n[None, :])
            tl.store(B + n[:, None] * K + k[None, :], tl.trans(_round_input(x)))


@triton.jit
def _transpose(X, Y, M: tl.constexpr, N: tl.constexpr):
    i = tl.program_id(0)
    r = i // (N // 32) * 32 + tl.arange(0, 32)
    c = i % (N // 32) * 32 + tl.arange(0, 32)
    v = tl.load(X + r[:, None] * N + c[None, :])
    tl.store(Y + c[:, None] * M + r[None, :], tl.trans(v))


def _packed_transpose(w):
    m, n = w.shape
    out = w.new_empty((n, m))
    _transpose[(m * n // 1024,)](w, out, m, n)
    return out


@triton.jit
def _shared_bmm(
    X,
    W,
    Z,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PERM: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TF32: tl.constexpr,
    ROUND: tl.constexpr = False,
):
    pid = tl.program_id(0)
    width: tl.constexpr = N // BN
    group = pid // (8 * width) * 8
    rows = tl.minimum(8, M // BM - group)
    off = pid % (8 * width)
    i = (group + off % rows) * BM
    j = off // rows * BN
    row = i + tl.arange(0, BM)
    col = j + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for step in range(K // BK):
        if TF32:
            lhs = X.load([i, step * BK])
            rhs = W.load([j, step * BK])
            acc = tl.dot(lhs, tl.trans(rhs), acc, input_precision="tf32")
        else:
            k = step * BK + tl.arange(0, BK)
            lhs = tl.load(X + row[:, None] * K + k[None, :])
            rhs = tl.load(W + k[:, None] * N + col[None, :])
            if ROUND:
                acc = tl.dot(
                    _round_input(lhs), _round_input(rhs), acc, input_precision="tf32"
                )
            else:
                acc = tl.dot(lhs, rhs, acc, input_precision="ieee")
    # Restore [batch, tokens, channels] directly in the epilogue.
    if PERM:
        row = row % (M // PERM) * PERM + row // (M // PERM)
    tl.store(Z + row[:, None] * N + col[None, :], acc)


def _project(a, b):
    batch, tokens, k = a.shape
    m = batch * tokens
    n = b.size(2)
    perm = 0 if a.is_contiguous() else tokens
    nt = b.stride(1) == 1
    out = a.new_empty((batch, tokens, n))
    fast = (
        torch.backends.cuda.matmul.allow_tf32
        and os.getenv("NVIDIA_TF32_OVERRIDE") != "0"
    )
    # The current device is checked on entry. Keep the guard on backward.
    TensorDescriptor = None
    if fast:
        try:
            from triton.tools.tensor_descriptor import TensorDescriptor
        except ImportError:
            pass
    if TensorDescriptor is None:
        x = (a.transpose(0, 1) if perm else a).view(m, k)
        w = b.select(0, 0)
        if nt:
            w = _packed_transpose(w.mT)
        _shared_bmm[(m // 128 * (n // 64),)](
            x,
            w,
            out,
            m,
            n,
            k,
            perm,
            128,
            64,
            32,
            False,
            ROUND=fast,
            num_warps=4,
            num_stages=3,
        )
        return out

    # The 3.7 compiler can round on transfer. Otherwise stage a bounded
    # contiguous stripe of dY and round the shared matrix only once.
    opt = {}
    hardware = hasattr(TensorDescriptor, "round_f32_to_tf32")
    stripe = m
    x, w = a, b
    if hardware:
        x = (a.transpose(0, 1) if perm else a).view(m, k)
        w = b.select(0, 0)
        opt["round_f32_to_tf32"] = True
        lhs = x
        rhs = w.mT if nt else _packed_transpose(w)
    else:
        if not perm and m * k > 24 * 1024**2:
            stripe = ((m + 255) // 256) * 128
        lhs = a.new_empty((stripe, k))
        rhs = a.new_empty((n, k))
    tx = TensorDescriptor(lhs, (stripe, k), (k, 1), [128, 32], **opt)
    tw = TensorDescriptor(rhs, (n, k), (k, 1), [256, 32], **opt)
    for pos in range(0, m, stripe):
        count = min(m - pos, stripe)
        if not hardware:
            blocks = (count + (n if pos == 0 else 0)) * k // 1024
            _prepare[(blocks,)](
                x if pos == 0 else x.view(m, k)[pos:],
                w,
                lhs,
                rhs,
                count,
                k,
                n,
                nt,
                num_warps=4,
            )
        _shared_bmm[(count // 128 * (n // 256),)](
            tx,
            tw,
            out if pos == 0 else out.view(m, n)[pos:],
            count,
            n,
            k,
            perm,
            128,
            256,
            32,
            True,
            num_warps=8,
            num_stages=4,
        )
    return out


class _FrozenProjection(BmmFunction):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _project(a, b)

    @staticmethod
    def backward(ctx, grad):
        a, b = ctx.saved_tensors
        if (
            torch.is_grad_enabled()
            or grad.is_neg()
            or not grad.is_contiguous()
            or grad.data_ptr() % 16
        ):
            ctx.matrix_plan = matrix_plan(a, b, ctx.needs_input_grad)
            return BmmFunction.backward(ctx, grad)
        with torch_device_fn.device(a.device):
            return _project(grad, b.mT), None


def try_shared_projection(A, B):
    if (
        not _eligible(A, B)
        or A.ndim != 3
        or B.ndim != 3
        or B.shape[:2] != (A.size(0), A.size(2))
        or B.dtype != A.dtype
    ):
        return None
    batch, m, k = A.shape
    n = B.size(2)
    grad = torch.is_grad_enabled()
    if (
        B.stride(0) == 0
        and not (grad and B.requires_grad)
        and A.dtype == torch.float32
        and A.device.type in ("cuda", "flagos")
        and 1 <= m <= 32
        and 1024 <= batch * m <= 16384
        and batch * m % 128 == 0
        and (k, n) in ((1024, 3072), (3072, 1024))
        and (A.is_contiguous() or A.transpose(0, 1).is_contiguous())
        and B.stride()[1:] in ((1, k), (n, 1))
        and A.data_ptr() % 16 == B.data_ptr() % 16 == 0
    ):
        if grad and A.requires_grad:
            return _FrozenProjection.apply(A, B)
        return _project(A, B)
    return None


@triton.jit
def _score_tiles(Q, K, Out, S: tl.constexpr):
    head = tl.program_id(2)
    m = tl.program_id(1) * 64 + tl.arange(0, 64)
    n = tl.program_id(0) * 128 + tl.arange(0, 128)
    d = tl.arange(0, 64)
    q = tl.load(Q + (head * S + tl.minimum(m, S - 1))[:, None] * 64 + d[None, :])
    k = tl.load(K + (head * S + tl.minimum(n, S - 1))[:, None] * 64 + d[None, :])
    a = tl.dot(_round_input(q), tl.trans(_round_input(k)), input_precision="tf32")
    dst = Out + (head * S + m[:, None]) * S + n[None, :]
    tl.store(dst, a, (m[:, None] < S) & (n[None, :] < S))


@triton.jit
def _value_tiles(A, V, Out, S: tl.constexpr):
    # Process the single trailing K value with a rank-one update.
    head = tl.program_id(1)
    m = tl.program_id(0) * 64 + tl.arange(0, 64)
    r = tl.minimum(m, S - 1)
    d = tl.arange(0, 64)
    x = A + head * S * S
    y = V + head * S * 64
    acc = tl.full((64, 64), 0.0, tl.float32)
    for it in tl.range(0, S // 16, num_stages=3, loop_unroll_factor=2):
        k = it * 16 + tl.arange(0, 16)
        a = tl.load(x + r[:, None] * S + k[None, :])
        b = tl.load(y + k[:, None] * 64 + d[None, :])
        acc = tl.dot(_round_input(a), _round_input(b), acc, input_precision="tf32")
    a0 = _round_input(tl.load(x + r * S + S - 1))
    b0 = _round_input(tl.load(y + (S - 1) * 64 + d))
    z = tl.fma(a0[:, None], b0[None, :], acc)
    tl.store(Out + (head * S + m[:, None]) * 64 + d[None, :], z, m[:, None] < S)


def try_attention_product(a, b, *, out=None):
    if (
        not _eligible(a, b)
        or a.ndim != 3
        or b.ndim != 3
        or b.shape[:2] != (a.size(0), a.size(2))
        or b.dtype != a.dtype
        or (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
    ):
        return None
    batch, rows, k = a.shape
    cols = b.size(2)
    scores = k == 64 and cols == rows
    values = k == rows and cols == 64
    if not (
        (scores or values)
        and 1025 <= rows <= 4097
        and rows % 64 == 1
        and 8 <= batch <= 32
        and a.dtype == torch.float32
        and a.is_contiguous()
        and (b.stride() == (rows * 64, 1, 64) if scores else b.is_contiguous())
        and torch.backends.cuda.matmul.allow_tf32
        and os.getenv("NVIDIA_TF32_OVERRIDE") != "0"
    ):
        return None
    supplied = out is not None
    if supplied:
        # Only contiguous, same-device, non-overlapping storage may be written.
        if (
            type(out) is not torch.Tensor
            or out.device != a.device
            or out.dtype != a.dtype
            or out.shape != (batch, rows, cols)
            or out.layout != torch.strided
            or not out.is_contiguous()
            or out.is_neg()
            or out.is_inference()
            or not out.data_ptr()
            or (torch.is_grad_enabled() and out.requires_grad)
        ):
            return None
        start = out.data_ptr()
        end = start + out.numel() * 4
        for src in (a, b):
            if start < src.data_ptr() + src.numel() * 4 and src.data_ptr() < end:
                return None
    else:
        out = a.new_empty((batch, rows, cols))
    if scores:
        _score_tiles[((rows + 127) // 128, (rows + 63) // 64, batch)](
            a, b, out, rows, num_warps=4, num_stages=1
        )
    else:
        _value_tiles[((rows + 63) // 64, batch)](a, b, out, rows, num_warps=2)
    if supplied and not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    ):
        torch.autograd.graph.increment_version(out)  # allow-torch-compute: version only
    return out


@triton.jit
def _prod(
    A,
    B,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    sa: tl.constexpr,
    ma: tl.constexpr,
    ka: tl.constexpr,
    sb: tl.constexpr,
    kb: tl.constexpr,
    nb: tl.constexpr,
    X: tl.constexpr,
    Y: tl.constexpr,
    Z: tl.constexpr,
    SWAP: tl.constexpr,
):
    b = tl.program_id(1)
    p = tl.program_id(0)
    m = (p // (N // Y)) * X + tl.arange(0, X)
    n = (p % (N // Y)) * Y + tl.arange(0, Y)
    acc = tl.full((X, Y), 0.0, tl.float32)
    for i in tl.range(0, K, Z):
        z = i + tl.arange(0, Z)
        x = tl.load(A + b * sa + m[:, None] * ma + z[None, :] * ka)
        y = tl.load(B + b * sb + z[:, None] * kb + n[None, :] * nb)
        x = _round_input(x)
        y = _round_input(y)
        acc = tl.dot(x, y, acc, input_precision="tf32")
    if SWAP:
        tl.store(O + b * M * N + n[:, None] * M + m[None, :], tl.trans(acc))
    else:
        tl.store(O + b * M * N + m[:, None] * N + n[None, :], acc)


def _aligned_product(a, b, swap=False):
    batch, m, k = a.shape
    n = b.shape[2]
    out = a.new_empty((batch, m, n))
    if swap:
        a, b, m, n = b.mT, a.mT, n, m
    x, y = (64, 128) if m == 64 else (128, 64)
    _prod[(m // x * (n // y), batch)](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        x,
        y,
        16 if swap else 32,
        swap,
        num_warps=4,
        num_stages=5 if swap else 3,
    )
    return out


def _try_aligned_product(a, b):
    # Dense matrices with interleaved heads. Do not fold a broadcast batch.
    h, m, k = a.shape
    n = b.shape[2]
    if not (
        8 <= h <= 256
        and m == 1024
        and (k, n) in ((64, 1024), (1024, 64))
        and b.shape[:2] == (h, k)
        and b.dtype == a.dtype
        and _eligible(a, b)
        and torch.backends.cuda.matmul.allow_tf32
        and os.getenv("NVIDIA_TF32_OVERRIDE") != "0"
        and not (torch.is_grad_enabled() and (a.requires_grad or b.requires_grad))
    ):
        return None
    stride = (64, h * 64, 1)
    if k == 64 and a.stride() == stride and b.mT.stride() == stride:
        return _aligned_product(a, b)
    if k == 1024 and b.stride() == stride:
        if a.mT.is_contiguous():
            return _aligned_product(a, b)
        if a.is_contiguous():
            return _aligned_product(a, b, True)
    return None


def bmm(A, B):
    logger.debug("GEMS_NVIDIA_HOPPER BMM")
    if A.dtype == torch.float32 and A.ndim == B.ndim == 3:
        if B.stride(0) == 0 and A.size(1) <= 32:
            result = try_shared_projection(A, B)
            if result is not None:
                return result
        elif A.size(1) == 1024:
            result = _try_aligned_product(A, B)
            if result is not None:
                return result
        elif A.size(1) >= 1025 and (A.size(2) == 64 or B.size(2) == 64):
            result = try_attention_product(A, B)
            if result is not None:
                return result
    return _generic_bmm(A, B)


def bmm_out(A, B, out):
    logger.debug("GEMS_NVIDIA_HOPPER BMM_OUT")
    if (
        A.dtype == torch.float32
        and A.ndim == 3
        and A.size(1) >= 1025
        and hasattr(torch._C, "_dispatch_tls_is_dispatch_key_excluded")
    ):
        result = try_attention_product(A, B, out=out)
        if result is not None:
            return result
    return _generic_bmm_out(A, B, out=out)
