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
"""Kunlunxin override for ``aten::_adaptive_avg_pool3d`` and its out forms.

The generic kernels produced wrong results on this XPU backend:

* the tiled kernel reads its tile through a masked ``tl.load(..., mask,
  other=0.0)``; combined with the axis-1 reduction the masked-lane handling is
  miscompiled and most lanes come back zero;
* the lane kernel has the same masked-load issue.

The override keeps the generic host contract (4-D input promotion, output-size
normalisation, ``out`` validation) and uses a single tiled kernel whose loads
are unmasked from clamped in-window addresses with an explicit arithmetic
select (the vendor adaptive_avg_pool2d pattern). The tile metadata also avoids
a square BO == BR tile, which trips TritonXPU's index-encoding legalisation
for some shapes.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._adaptive_avg_pool3d import (
    _INT32_MAX,
    _normalize_output_size_3d,
    _prepare_5d_input,
    _window_bound,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .adaptive_avg_pool3d_backward import _adaptive_avg_pool3d_backward

logger = logging.getLogger(__name__)

__all__ = ["_adaptive_avg_pool3d", "adaptive_avg_pool3d", "adaptive_avg_pool3d_out"]


@libentry()
@triton.jit
def _adaptive_avg_pool3d_tile_kernel(
    in_ptr,
    out_ptr,
    stride_in_n,
    stride_in_c,
    stride_in_d,
    stride_in_h,
    stride_in_w,
    stride_out_n,
    stride_out_c,
    stride_out_d,
    stride_out_h,
    stride_out_w,
    SPEC: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    USE_I64: tl.constexpr,
):
    TOTAL: tl.constexpr = SPEC[0]
    C: tl.constexpr = SPEC[1]
    D_in: tl.constexpr = SPEC[2]
    H_in: tl.constexpr = SPEC[3]
    W_in: tl.constexpr = SPEC[4]
    D_out: tl.constexpr = SPEC[5]
    H_out: tl.constexpr = SPEC[6]
    W_out: tl.constexpr = SPEC[7]
    K_D: tl.constexpr = SPEC[8]
    K_H: tl.constexpr = SPEC[9]
    K_W: tl.constexpr = SPEC[10]
    BO: tl.constexpr = SPEC[11]
    BR: tl.constexpr = SPEC[12]

    out = tl.program_id(0) * BO + tl.arange(0, BO)
    IDX: tl.constexpr = tl.int64 if USE_I64 else tl.int32
    out64 = out.to(IDX)
    w_o = out64 % W_out
    h_o = out64 // W_out % H_out
    d_o = out64 // (W_out * H_out) % D_out
    nc = out64 // (W_out * H_out * D_out)
    n = nc // C
    c = nc % C

    w0 = w_o * W_in // W_out
    h0 = h_o * H_in // H_out
    d0 = d_o * D_in // D_out
    w1 = ((w_o + 1) * W_in + W_out - 1) // W_out
    h1 = ((h_o + 1) * H_in + H_out - 1) // H_out
    d1 = ((d_o + 1) * D_in + D_out - 1) // D_out

    s_in_n = tl.full((), stride_in_n, IDX)
    s_in_c = tl.full((), stride_in_c, IDX)
    s_in_d = tl.full((), stride_in_d, IDX)
    s_in_h = tl.full((), stride_in_h, IDX)
    s_in_w = tl.full((), stride_in_w, IDX)
    s_out_n = tl.full((), stride_out_n, IDX)
    s_out_c = tl.full((), stride_out_c, IDX)
    s_out_d = tl.full((), stride_out_d, IDX)
    s_out_h = tl.full((), stride_out_h, IDX)
    s_out_w = tl.full((), stride_out_w, IDX)

    base = n * s_in_n + c * s_in_c
    acc = tl.zeros((BO, BR), dtype=ACC_DTYPE)
    K_VOL: tl.constexpr = K_D * K_H * K_W
    for start in range(tl.cdiv(K_VOL, BR)):
        r = start * BR + tl.arange(0, BR)
        kd = (r // (K_H * K_W)).to(IDX)
        kh = (r // K_W % K_H).to(IDX)
        kw = (r % K_W).to(IDX)
        di = d0[:, None] + kd[None, :]
        hi = h0[:, None] + kh[None, :]
        wi = w0[:, None] + kw[None, :]
        mask = (
            (out[:, None] < TOTAL)
            & (r[None, :] < K_VOL)
            & (di < d1[:, None])
            & (hi < h1[:, None])
            & (wi < w1[:, None])
        )
        safe_di = tl.minimum(di, d1[:, None] - 1)
        safe_hi = tl.minimum(hi, h1[:, None] - 1)
        safe_wi = tl.minimum(wi, w1[:, None] - 1)
        in_idx = base[:, None] + safe_di * s_in_d + safe_hi * s_in_h + safe_wi * s_in_w
        val = tl.load(in_ptr + in_idx).to(ACC_DTYPE)
        acc += tl.where(mask, val, 0.0)

    denom = ((d1 - d0) * (h1 - h0) * (w1 - w0)).to(ACC_DTYPE)
    out_val = tl.sum(acc, 1) / denom
    out_idx = n * s_out_n + c * s_out_c + d_o * s_out_d + h_o * s_out_h + w_o * s_out_w
    tl.store(out_ptr + out_idx, out_val.to(out_ptr.dtype.element_ty), mask=out < TOTAL)


def _tile_meta(k_d, k_h, k_w):
    br = min(triton.next_power_of_2(k_d * k_h * k_w), 1024)
    bo = min(64, max(1, 4096 // br))
    # A square BO == BR tile trips TritonXPU's index-encoding legalisation
    # ("'arith.remsi' op requires the same encoding") for some shapes.
    if bo == br:
        bo = max(1, bo // 2)
    return bo, br


def _launch_adaptive_avg_pool3d_kernel(x, out):
    N, C, D_in, H_in, W_in = x.shape
    D_out, H_out, W_out = out.shape[-3], out.shape[-2], out.shape[-1]

    stride_in_n, stride_in_c, stride_in_d, stride_in_h, stride_in_w = x.stride()
    stride_out_n, stride_out_c, stride_out_d, stride_out_h, stride_out_w = out.stride()

    total = N * C * D_out * H_out * W_out
    if total == 0:
        return

    max_d = _window_bound(D_in, D_out)
    max_h = _window_bound(H_in, H_out)
    max_w = _window_bound(W_in, W_out)
    bo, br = _tile_meta(max_d, max_h, max_w)
    use_i64 = max(x.numel(), out.numel()) > _INT32_MAX
    spec = (
        total,
        C,
        D_in,
        H_in,
        W_in,
        D_out,
        H_out,
        W_out,
        max_d,
        max_h,
        max_w,
        bo,
        br,
    )
    with torch_device_fn.device(x.device):
        _adaptive_avg_pool3d_tile_kernel[(triton.cdiv(total, bo),)](
            x,
            out,
            stride_in_n,
            stride_in_c,
            stride_in_d,
            stride_in_h,
            stride_in_w,
            stride_out_n,
            stride_out_c,
            stride_out_d,
            stride_out_h,
            stride_out_w,
            spec,
            ACC_DTYPE=tl.float64 if x.dtype == torch.float64 else tl.float32,
            USE_I64=use_i64,
            num_warps=4,
        )
    return


def _adaptive_avg_pool3d(input: torch.Tensor, output_size):
    logger.debug("GEMS_KUNLUNXIN _ADAPTIVE_AVG_POOL3D")
    x5d, squeezed = _prepare_5d_input(input)
    D_out, H_out, W_out = _normalize_output_size_3d(output_size)

    N, C, D_in, H_in, W_in = x5d.shape
    out_shape_5d = (N, C, D_out, H_out, W_out)
    out5d = torch.empty(
        out_shape_5d, device=x5d.device, dtype=x5d.dtype, layout=x5d.layout
    )

    _launch_adaptive_avg_pool3d_kernel(x5d, out5d)

    if squeezed:
        return out5d.squeeze(0)
    return out5d


def adaptive_avg_pool3d_out(input: torch.Tensor, output_size, out: torch.Tensor):
    logger.debug("GEMS_KUNLUNXIN ADAPTIVE_AVG_POOL3D_OUT")
    x5d, squeezed = _prepare_5d_input(input)
    D_out, H_out, W_out = _normalize_output_size_3d(output_size)

    if squeezed:
        if out.dim() == 4:
            out5d = out.unsqueeze(0)
        elif out.dim() == 5 and out.size(0) == 1:
            out5d = out
        else:
            raise ValueError("Provided 'out' must be 4D (C,D,H,W) when input is 4D")
    else:
        out5d = out
        if out5d.dim() != 5:
            raise ValueError("Provided 'out' must be 5D (N,C,D,H,W) when input is 5D")

    expected_shape = (x5d.size(0), x5d.size(1), D_out, H_out, W_out)
    if tuple(out5d.shape) != expected_shape:
        raise ValueError(
            f"out has incorrect shape. Expected {expected_shape}, got {tuple(out5d.shape)}"
        )

    if out5d.device != x5d.device or out5d.dtype != x5d.dtype:
        raise ValueError(
            "out must be on the same device and have the same dtype as input"
        )

    _launch_adaptive_avg_pool3d_kernel(x5d, out5d)

    return out


class _AdaptiveAvgPool3dFunction(torch.autograd.Function):
    """Autograd wrapper for the plain ``aten::adaptive_avg_pool3d`` overload.

    ATen implements this overload as CompositeImplicitAutograd only, so
    overriding its CUDA device key without supplying a backward would silently
    drop gradients. The backward delegates to the vendor
    ``_adaptive_avg_pool3d_backward`` kernel.
    """

    @staticmethod
    def forward(ctx, input, output_size):
        ctx.input_was_4d = input.dim() == 4
        ctx.save_for_backward(input)
        return _adaptive_avg_pool3d(input, output_size)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        if ctx.input_was_4d:
            grad_input = _adaptive_avg_pool3d_backward(
                grad_output.unsqueeze(0), input.unsqueeze(0)
            ).squeeze(0)
        else:
            grad_input = _adaptive_avg_pool3d_backward(grad_output, input)
        return grad_input, None


def adaptive_avg_pool3d(input: torch.Tensor, output_size):
    logger.debug("GEMS_KUNLUNXIN ADAPTIVE_AVG_POOL3D")
    return _AdaptiveAvgPool3dFunction.apply(input, output_size)


# Route ``torch.ops.aten.adaptive_avg_pool3d`` on CUDA to the vendor
# implementation as well: outside a ``use_gems()`` scope the plain overload
# falls through to the native XPU kernel, which rejects bfloat16
# (XDNN_UNIMPLEMENTED in adaptive_avg_pool3d.cpp). The Autograd fallthrough
# keeps the wrapper above in charge of the differentiable path.
_adaptive_avg_pool3d_aten_lib = torch.library.Library("aten", "IMPL")
_adaptive_avg_pool3d_aten_lib.impl(
    "adaptive_avg_pool3d", adaptive_avg_pool3d, "CUDA", allow_override=True
)
_adaptive_avg_pool3d_aten_lib.impl(
    "adaptive_avg_pool3d",
    torch.library.fallthrough_kernel,
    "Autograd",
    allow_override=True,
)

# Route ``torch.ops.aten.adaptive_avg_pool3d.out`` on CUDA to the vendor
# implementation.  The FlagGems registration only takes effect inside a
# ``use_gems()`` scope, so outside one the call fell through to the native XPU
# kernel, whose bfloat16 output drifts from the CPU/float64 reference; the
# vendor kernel above is exact for all three float dtypes.  The registration
# is process-global (the Library handle is kept alive in this module), like
# the other import-time ATen patches in this backend; ``use_gems()``
# re-registers the same function for the same key, so there is no conflict.
_adaptive_avg_pool3d_out_aten_lib = torch.library.Library("aten", "IMPL")
_adaptive_avg_pool3d_out_aten_lib.impl(
    "adaptive_avg_pool3d.out", adaptive_avg_pool3d_out, "CUDA", allow_override=True
)
