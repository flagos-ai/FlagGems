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

from flag_gems.ops.max_pool2d_with_indices import (
    max_pool2d_with_indices_backward as default_max_pool2d_with_indices_backward,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def _pair(v, default=None):
    if v is None:
        return default
    if isinstance(v, torch.Tensor):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        if len(v) == 0:
            return default
        if len(v) == 1:
            return int(v[0]), int(v[0])
        return int(v[0]), int(v[1])
    return int(v), int(v)


@libentry()
@triton.jit
def _mp_bwd_gather_kernel(
    go_ptr,
    idx_ptr,
    out_ptr,
    go_sn,
    go_sc,
    go_sh,
    go_sw,
    idx_sn,
    idx_sc,
    idx_sh,
    idx_sw,
    C: tl.constexpr,
    Hin: tl.constexpr,
    Win: tl.constexpr,
    Hout: tl.constexpr,
    Wout: tl.constexpr,
    in_plane: tl.constexpr,
    kh: tl.constexpr,
    kw: tl.constexpr,
    sh: tl.constexpr,
    sw: tl.constexpr,
    ph: tl.constexpr,
    pw: tl.constexpr,
    dh: tl.constexpr,
    dw: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0)
    NW: tl.constexpr = (Win + BW - 1) // BW
    NH: tl.constexpr = (Hin + BH - 1) // BH

    wb = pid % NW
    t = pid // NW
    hb = t % NH
    plane = t // NH

    n = plane // C
    c = plane - n * C
    go_base = go_ptr + n * go_sn + c * go_sc
    idx_base = idx_ptr + n * idx_sn + c * idx_sc
    out_base = out_ptr + plane * in_plane

    ih = hb * BH + tl.arange(0, BH)
    iw = wb * BW + tl.arange(0, BW)
    hok0 = ih < Hin
    wok0 = iw < Win

    rem = ih[:, None] * Win + iw[None, :]
    keep = hok0[:, None] & wok0[None, :]

    acc = tl.zeros([BH, BW], dtype=tl.float32)
    for a in tl.static_range(0, kh):
        nh = ih + (ph - a * dh)
        oh = nh // sh
        hok = hok0 & (nh >= 0) & (nh % sh == 0) & (oh < Hout)
        for b in tl.static_range(0, kw):
            nw = iw + (pw - b * dw)
            ow = nw // sw
            v = (
                keep
                & hok[:, None]
                & ((nw >= 0) & (nw % sw == 0) & (ow < Wout))[None, :]
            )
            addr = oh[:, None] * go_sh + ow[None, :] * go_sw
            iaddr = oh[:, None] * idx_sh + ow[None, :] * idx_sw
            idx = tl.load(idx_base + tl.where(v, iaddr, 0), mask=v, other=-1)
            hit = v & (idx.to(tl.int32) == rem)
            acc += tl.load(go_base + tl.where(hit, addr, 0), mask=hit, other=0.0)

    tl.store(out_base + rem, acc.to(out_ptr.dtype.element_ty), mask=keep)


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"CK": 4}, num_warps=4),
        triton.Config({"CK": 8}, num_warps=4),
        triton.Config({"CK": 8}, num_warps=8),
        triton.Config({"CK": 16}, num_warps=8),
    ],
    key=["in_plane", "Win", "Hout", "Wout"],
)
@triton.jit
def _mp_bwd_gather_mp_kernel(
    go_ptr,
    idx_ptr,
    out_ptr,
    n_planes,
    go_sn,
    go_sc,
    go_sh,
    go_sw,
    idx_sn,
    idx_sc,
    idx_sh,
    idx_sw,
    C: tl.constexpr,
    Win: tl.constexpr,
    in_plane: tl.constexpr,
    Hout: tl.constexpr,
    Wout: tl.constexpr,
    kh: tl.constexpr,
    kw: tl.constexpr,
    sh: tl.constexpr,
    sw: tl.constexpr,
    ph: tl.constexpr,
    pw: tl.constexpr,
    dh: tl.constexpr,
    dw: tl.constexpr,
    CE: tl.constexpr,
    CK: tl.constexpr,
):
    pid = tl.program_id(0)
    rr = tl.arange(0, CK)
    cc = tl.arange(0, CE)
    plane = pid * CK + rr
    pok = plane < n_planes
    pl = tl.where(pok, plane, 0)

    ih = cc // Win
    iw = cc - ih * Win
    wok0 = cc < in_plane

    n = pl // C
    c = pl - n * C
    go_row = n * go_sn + c * go_sc
    idx_row = n * idx_sn + c * idx_sc
    out_row = pl * in_plane

    acc = tl.zeros([CK, CE], dtype=tl.float32)
    for a in tl.static_range(0, kh):
        nh = ih + (ph - a * dh)
        oh = nh // sh
        hok = wok0 & (nh >= 0) & (nh % sh == 0) & (oh < Hout)
        for b in tl.static_range(0, kw):
            nw = iw + (pw - b * dw)
            ow = nw // sw
            wok = hok & (nw >= 0) & (nw % sw == 0) & (ow < Wout)
            v = pok[:, None] & wok[None, :]
            addr = go_row[:, None] + oh[None, :] * go_sh + ow[None, :] * go_sw
            iaddr = idx_row[:, None] + oh[None, :] * idx_sh + ow[None, :] * idx_sw
            idx = tl.load(idx_ptr + tl.where(v, iaddr, 0), mask=v, other=-1)
            hit = v & (idx.to(tl.int32) == cc[None, :])
            acc += tl.load(go_ptr + tl.where(hit, addr, 0), mask=hit, other=0.0)

    tl.store(
        out_ptr + tl.where(pok, out_row, 0)[:, None] + cc[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=pok[:, None] & wok0[None, :],
    )


@libentry()
@triton.jit
def _mp_bwd_bcast_kernel(
    go_ptr,
    idx_ptr,
    out_ptr,
    n_planes,
    go_sn,
    go_sc,
    go_sh,
    go_sw,
    idx_sn,
    idx_sc,
    idx_sh,
    idx_sw,
    C: tl.constexpr,
    in_plane: tl.constexpr,
    Win: tl.constexpr,
    Hout: tl.constexpr,
    Wout: tl.constexpr,
    out_plane: tl.constexpr,
    CK: tl.constexpr,
    CE: tl.constexpr,
    OUTC: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, CK * CE)
    rp = rows // CE
    rm = rows - rp * CE
    plane = pid * CK + rp
    pok = plane < n_planes
    pl = tl.where(pok, plane, 0)

    n = pl // C
    c = pl - n * C
    go_row = n * go_sn + c * go_sc
    idx_row = n * idx_sn + c * idx_sc

    t = tl.arange(0, OUTC)
    tmask = t < out_plane
    oh = t // Wout
    ow = t - oh * Wout
    isrc = oh * idx_sh + ow * idx_sw
    gsrc = oh * go_sh + ow * go_sw
    idx = tl.load(
        idx_ptr + tl.where(tmask, idx_row[:, None] + isrc[None, :], 0),
        mask=tmask[None, :],
        other=-1,
    ).to(tl.int32)
    g = tl.load(
        go_ptr + tl.where(tmask, go_row[:, None] + gsrc[None, :], 0),
        mask=tmask[None, :],
        other=0.0,
    ).to(tl.float32)

    hitm = (idx == rm[:, None]) & tmask[None, :]
    acc = tl.sum(tl.where(hitm, g, 0.0), axis=1)
    tl.store(
        out_ptr + pl * in_plane + rm,
        acc.to(out_ptr.dtype.element_ty),
        mask=pok & (rm < in_plane),
    )


def _specialized_max_pool2d_with_indices_backward(
    grad_output,
    self,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
    indices,
):
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(stride, (kh, kw))
    ph, pw = _pair(padding, (0, 0))
    dh, dw = _pair(dilation, (1, 1))

    Hin = int(self.shape[-2])
    Win = int(self.shape[-1])
    in_plane = Hin * Win
    total = self.numel()

    out = torch.empty(self.shape, dtype=grad_output.dtype, device=grad_output.device)
    if total == 0:
        return out

    Hout = int(indices.shape[-2])
    Wout = int(indices.shape[-1])

    go_sh = grad_output.stride(-2)
    go_sw = grad_output.stride(-1)
    idx_sh = indices.stride(-2)
    idx_sw = indices.stride(-1)
    if grad_output.dim() == 4:
        C = int(self.shape[1])
        go_sn = grad_output.stride(0)
        go_sc = grad_output.stride(1)
        idx_sn = indices.stride(0)
        idx_sc = indices.stride(1)
    else:
        C = int(self.shape[0])
        go_sn = 0
        go_sc = grad_output.stride(0)
        idx_sn = 0
        idx_sc = indices.stride(0)

    planes = total // in_plane

    out_plane = Hout * Wout
    if in_plane <= 64 and out_plane <= 32:
        CE = triton.next_power_of_2(in_plane)
        OUTC = triton.next_power_of_2(out_plane)
        CK = triton.next_power_of_2(max(1, min(4, planes)))
        _mp_bwd_bcast_kernel[((planes + CK - 1) // CK,)](
            grad_output,
            indices,
            out,
            planes,
            go_sn,
            go_sc,
            go_sh,
            go_sw,
            idx_sn,
            idx_sc,
            idx_sh,
            idx_sw,
            C,
            in_plane,
            Win,
            Hout,
            Wout,
            out_plane,
            CK,
            CE,
            OUTC,
            num_warps=8,
        )
        return out

    if in_plane <= 64:
        CE = triton.next_power_of_2(in_plane)
        grid = lambda meta: ((planes + meta["CK"] - 1) // meta["CK"],)
        _mp_bwd_gather_mp_kernel[grid](
            grad_output,
            indices,
            out,
            planes,
            go_sn,
            go_sc,
            go_sh,
            go_sw,
            idx_sn,
            idx_sc,
            idx_sh,
            idx_sw,
            C,
            Win,
            in_plane,
            Hout,
            Wout,
            kh,
            kw,
            sh,
            sw,
            ph,
            pw,
            dh,
            dw,
            CE,
        )
        return out

    # A 256-element spatial tile bounds gather register use.
    BW = min(64, triton.next_power_of_2(Win))
    BH = min(256 // BW, triton.next_power_of_2(Hin))
    if BH < 1:
        BH = 1
    nwarp = (BH * BW) // 64
    if nwarp < 1:
        nwarp = 1
    elif nwarp > 8:
        nwarp = 8

    NH = (Hin + BH - 1) // BH
    NW = (Win + BW - 1) // BW
    grid = (planes * NH * NW,)
    _mp_bwd_gather_kernel[grid](
        grad_output,
        indices,
        out,
        go_sn,
        go_sc,
        go_sh,
        go_sw,
        idx_sn,
        idx_sc,
        idx_sh,
        idx_sw,
        C,
        Hin,
        Win,
        Hout,
        Wout,
        in_plane,
        kh,
        kw,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        BH,
        BW,
        num_warps=nwarp,
    )
    return out


def max_pool2d_with_indices_backward(
    grad_output, self, kernel_size, stride, padding, dilation, ceil_mode, indices
):
    logger.debug("GEMS_MTHREADS MAX_POOL2D_WITH_INDICES_BACKWARD")
    if (
        self.device.type != "musa"
        or self.dtype not in _SUPPORTED_DTYPES
        or grad_output.dtype != self.dtype
        or grad_output.device != self.device
        or indices.device != self.device
        or indices.dtype not in (torch.int32, torch.int64)
        or self.ndim not in (3, 4)
        or grad_output.ndim != self.ndim
        or indices.shape != grad_output.shape
        or self.numel() == 0
        or grad_output.numel() == 0
    ):
        return default_max_pool2d_with_indices_backward(
            grad_output,
            self,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            indices,
        )
    with torch_device_fn.device(self.device):
        return _specialized_max_pool2d_with_indices_backward(
            grad_output,
            self,
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            indices,
        )
