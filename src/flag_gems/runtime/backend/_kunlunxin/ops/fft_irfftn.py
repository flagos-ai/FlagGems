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

import torch
import triton
import triton.language as tl

from flag_gems.ops.fft_irfftn import fft_irfftn as _generic_fft_irfftn
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _irfft_last_kernel(
    src,
    dst,
    OUTER: tl.constexpr,
    N: tl.constexpr,
    NIN: tl.constexpr,
    SCALE: tl.constexpr,
    BO: tl.constexpr,
    BK: tl.constexpr,
    SROW: tl.constexpr,
    SK: tl.constexpr,
):
    outer_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    k = tl.arange(0, BK)
    k_mask = k < NIN
    offs = (outer_idx * SROW + k * SK) * 2
    re = tl.load(src + offs, mask=k_mask, other=0.0)
    im = tl.load(src + offs + 1, mask=k_mask, other=0.0)
    re = tl.where(k_mask, re, 0.0)
    im = tl.where(k_mask, im, 0.0)
    if N % 2 == 0:
        w = tl.where((k == 0) | (k == N // 2), 1.0, 2.0)
    else:
        w = tl.where(k == 0, 1.0, 2.0)
    w = tl.where(k_mask, w, 0.0)
    for d in tl.static_range(0, BO):
        out_idx = block_idx * BO + d
        idx = (k * out_idx) % N
        angle = 6.283185307179586 * idx.to(tl.float32) / N
        c = tl.cos(angle)
        s = tl.sin(angle)
        value = tl.sum((re * c - im * s) * w) * SCALE
        tl.store(dst + outer_idx * N + out_idx, value, mask=out_idx < N)


@triton.jit
def _ifft_axis_inner_kernel(
    src,
    dst,
    N: tl.constexpr,
    INNER: tl.constexpr,
    SCALE: tl.constexpr,
    BI: tl.constexpr,
    SO: tl.constexpr,
    SK: tl.constexpr,
    SI: tl.constexpr,
):
    outer_idx = tl.program_id(0)
    out_idx = tl.program_id(1)
    ib = tl.program_id(2)
    iv = ib * BI + tl.arange(0, BI)
    i_mask = iv < INNER
    base = outer_idx * SO
    acc_re = tl.zeros((BI,), dtype=tl.float32)
    acc_im = tl.zeros((BI,), dtype=tl.float32)
    for k in tl.static_range(0, N):
        offs = (base + k * SK + iv * SI) * 2
        re = tl.load(src + offs, mask=i_mask, other=0.0)
        im = tl.load(src + offs + 1, mask=i_mask, other=0.0)
        ang = 6.283185307179586 * (k * out_idx) / N
        c = tl.cos(ang)
        s = tl.sin(ang)
        acc_re += re * c - im * s
        acc_im += re * s + im * c
    dst_off = (outer_idx * N * INNER + out_idx * INNER + iv) * 2
    tl.store(dst + dst_off, acc_re * SCALE, mask=i_mask)
    tl.store(dst + dst_off + 1, acc_im * SCALE, mask=i_mask)


@triton.jit
def _ifft_axis_kernel(
    src,
    dst,
    OUTER: tl.constexpr,
    N: tl.constexpr,
    INNER: tl.constexpr,
    SCALE: tl.constexpr,
    BK: tl.constexpr,
    SO: tl.constexpr,
    SK: tl.constexpr,
    SI: tl.constexpr,
):
    outer_idx = tl.program_id(0)
    out_idx = tl.program_id(1)
    inner_idx = tl.program_id(2)
    k = tl.arange(0, BK)
    k_mask = k < N
    offs = (outer_idx * SO + k * SK + inner_idx * SI) * 2
    re = tl.load(src + offs, mask=k_mask, other=0.0)
    im = tl.load(src + offs + 1, mask=k_mask, other=0.0)
    re = tl.where(k_mask, re, 0.0)
    im = tl.where(k_mask, im, 0.0)
    idx = (k * out_idx) % N
    angle = 6.283185307179586 * idx.to(tl.float32) / N
    c = tl.cos(angle)
    s = tl.sin(angle)
    dst_off = (outer_idx * N * INNER + out_idx * INNER + inner_idx) * 2
    tl.store(dst + dst_off, tl.sum(re * c - im * s) * SCALE)
    tl.store(dst + dst_off + 1, tl.sum(re * s + im * c) * SCALE)


def _scales(n, norm):
    if norm == "backward":
        return 1.0 / n
    if norm == "forward":
        return 1.0
    if norm == "ortho":
        return 1.0 / (n**0.5)
    raise ValueError(f"Invalid norm: {norm}")


def fft_irfftn(input: torch.Tensor, s=None, dim=None, norm="backward"):
    logger.debug("GEMS_KUNLUNXIN FFT_IRFFTN")

    if (
        input.dtype != torch.complex64
        or input.device.type != "cuda"
        or not input.is_contiguous()
    ):
        return _generic_fft_irfftn(input, s=s, dim=dim, norm=norm)

    if not input.is_complex():
        raise ValueError("Input must be a complex tensor")

    if dim is None:
        if s is not None:
            dim = tuple(range(-len(s), 0))
        else:
            dim = tuple(range(-input.ndim, 0))
    if isinstance(dim, int):
        dim = (dim,)
    dim = tuple(d % input.ndim for d in dim)

    if s is None:
        s = tuple(
            2 * (input.shape[d] - 1) if d == dim[-1] else input.shape[d] for d in dim
        )
    if isinstance(s, int):
        s = (s,)
    if len(s) != len(dim):
        raise ValueError(f"s length {len(s)} != dim length {len(dim)}")

    s_map = {dim[i]: s[i] for i in range(len(dim))}
    real_dim = dim[-1]
    cplx_dims = list(dim[:-1])
    n_real = s_map[real_dim]
    shape = list(input.shape)

    work = input
    src = work.real
    with torch_device_fn.device(input.device):
        for d in cplx_dims:
            n = s_map[d]
            if n != work.shape[d]:
                raise NotImplementedError(
                    "fft_irfftn: s truncation/padding along non-real dims not supported; "
                    "input length along dim must equal s"
                )
            outer = 1
            for v in shape[:d]:
                outer *= v
            inner = 1
            for v in shape[d + 1 :]:
                inner *= v
            out = torch.empty(work.shape, device=input.device, dtype=torch.complex64)
            if inner >= 16:
                bi = min(triton.next_power_of_2(inner), 256)
                _ifft_axis_inner_kernel[(outer, n, triton.cdiv(inner, bi))](
                    src,
                    out.real,
                    n,
                    inner,
                    _scales(n, norm),
                    BI=bi,
                    SO=n * inner if outer > 1 else 0,
                    SK=inner,
                    SI=1,
                )
            else:
                _ifft_axis_kernel[(outer, n, inner)](
                    src,
                    out.real,
                    outer,
                    n,
                    inner,
                    _scales(n, norm),
                    BK=triton.next_power_of_2(n),
                    SO=n * inner if outer > 1 else 0,
                    SK=inner,
                    SI=1,
                )
            work = out
            src = out.real

        n_in = n_real // 2 + 1
        if work.shape[real_dim] != n_in:
            raise ValueError(
                f"Input shape at dim {real_dim} is {work.shape[real_dim]}, "
                f"expected {n_in} for n_real={n_real}"
            )
        outer = 1
        for v in shape[:real_dim]:
            outer *= v
        inner = 1
        for v in shape[real_dim + 1 :]:
            inner *= v
        if inner != 1:
            raise NotImplementedError(
                "fft_irfftn: real dim must be the innermost transformed axis"
            )
        out_shape = tuple(shape[:real_dim]) + (n_real,) + tuple(shape[real_dim + 1 :])
        out = torch.empty(out_shape, device=input.device, dtype=torch.float32)
        total = outer * n_real
        bo = min(16, max(1, triton.next_power_of_2(max(1, total // 64))))
        _irfft_last_kernel[(outer, triton.cdiv(n_real, bo))](
            work.real,
            out,
            outer,
            n_real,
            n_in,
            _scales(n_real, norm),
            BO=bo,
            BK=triton.next_power_of_2(n_in),
            SROW=n_in if outer > 1 else 0,
            SK=1,
        )
    return out
