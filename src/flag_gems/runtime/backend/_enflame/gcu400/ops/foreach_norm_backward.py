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
"""GCU400 specialization of the ``_foreach_norm.Scalar`` backward.

Two GCU400 constraints drive this copy:

* The GCU LLVM backend cannot lower ``select_cc`` on fp16/bf16 operands
  (``LLVM ERROR: Cannot select: v256i1 = select_cc <f16> ... setoeq``).
  Every comparison that decides a branch or a ``tl.where`` therefore runs on
  the ``AW`` working type (fp32 for the half types), which is an exact
  widening for the equality tests the formulas need.
* The common launch computes one program per ``BLOCK`` tile, so ``grid.x``
  exceeds the 65535 hard limit once a tensor has more than 65535 * BLOCK
  elements.  The tile dimension here is a clamped grid-stride loop instead.

The elementwise math and the ATen rounding order are unchanged; only the
comparison operand type and the launch shape differ from the shared kernel.
"""

import logging
import math
from typing import List, Sequence

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_reduction import _foreach_norm
from flag_gems.ops.foreach_norm_backward import _aten_pow_scalar as _common_pow
from flag_gems.ops.foreach_norm_backward import _f64_norms
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.foreach import check_dtype_supported, check_tensor_list, tl_dtype

logger = logging.getLogger(__name__)

_GRAD_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
)

_BLOCK = 1024
_NUM_WARPS = 4
_MAX_GRID_X = 65535


@triton.jit
def _aten_pow_scalar(
    base,
    e: tl.constexpr,
    IS32: tl.constexpr,
    IS64: tl.constexpr,
    IS16: tl.constexpr,
    DT: tl.constexpr,
):
    # The shared helper widens the generic exponent case to fp64 for accuracy,
    # but GCU400 has no fp64 arithmetic.  Keep the exact special-exponent
    # branches; evaluate other exponents with the fp32 libdevice powf.
    if e == 0.5 or e == -0.5 or e == 1.0 or e == -1.0:
        return _common_pow(base, e, IS32, IS64, IS16, DT)
    if e == 2.0 or e == 3.0 or e == -2.0:
        return _common_pow(base, e, IS32, IS64, IS16, DT)
    r = tl_extra_shim.pow(base.to(tl.float32), tl.full((), e, dtype=tl.float32))
    return r.to(base.dtype)


@triton.jit
def foreach_norm_backward_kernel(
    meta_ptr,
    NT: tl.constexpr,
    DT: tl.constexpr,
    AW: tl.constexpr,
    SD: tl.constexpr,
    IS32: tl.constexpr,
    IS64: tl.constexpr,
    IS16: tl.constexpr,
    ORD: tl.constexpr,
    IS_INF: tl.constexpr,
    IS_NEGINF: tl.constexpr,
    TIE_COUNT,
    N_TILES,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(1)
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    grad_raw = tl.load(meta_ptr + t)
    self_raw = tl.load(meta_ptr + NT + t)
    out_raw = tl.load(meta_ptr + 2 * NT + t)
    norm_raw = tl.load(meta_ptr + 3 * NT + t)
    n_elements = tl.load(meta_ptr + 4 * NT + t)

    grad_ptr = grad_raw.to(tl.pointer_type(SD))
    self_ptr = self_raw.to(tl.pointer_type(DT))
    out_ptr = out_raw.to(tl.pointer_type(DT))
    norm_ptr = norm_raw.to(tl.pointer_type(SD))

    norm_val = tl.load(norm_ptr)
    g = tl.load(grad_ptr)
    # The numeric scalars are staged in fp32 on the host for the half dtypes,
    # so these loads and every branch comparison stay fp32; comparing an f16
    # scalar folds back into an unselectable f16 select_cc on this backend.
    nw = norm_val.to(AW)

    for tile in tl.range(pid, N_TILES, num_prog):
        offset = tile * BLOCK
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements

        x = tl.load(self_ptr + idx, mask=mask, other=0.0)
        xw = x.to(AW)

        if IS_INF or IS_NEGINF:
            axw = tl.abs(xw)
            m = (axw == nw) | tl_extra_shim.isnan(axw)
            g_over = tl.where(m, g / TIE_COUNT, 0.0)
            sgn = tl.where(xw > 0, 1.0, tl.where(xw < 0, -1.0, 0.0))
            out = g_over * sgn
        elif ORD == 1.0:
            sgn = tl.where(xw > 0, 1.0, tl.where(xw < 0, -1.0, 0.0))
            out = sgn * g
        elif ORD == 2.0:
            ratio = (x / norm_val).to(DT).to(tl.float32)
            ratio = tl.where(nw == 0.0, 0.0, ratio)
            out = (ratio * g).to(DT)
        else:
            p = ORD
            if p < 1.0:
                sgn = tl.where(xw > 0, 1.0, tl.where(xw < 0, -1.0, 0.0))
                mag = tl.abs(x).to(AW)
                self_scaled = (
                    (sgn * _aten_pow_scalar(mag, ORD - 1.0, IS32, IS64, IS16, DT))
                    .to(DT)
                    .to(AW)
                )
                self_scaled = tl.where(xw == 0.0, 0.0, self_scaled)
                root = (
                    _aten_pow_scalar(tl.abs(norm_val), 1.0 - ORD, IS32, IS64, IS16, DT)
                    .to(DT)
                    .to(AW)
                )
                t1 = (self_scaled * g).to(DT).to(AW)
                out = (t1 * root).to(DT)
            elif p < 2.0:
                sgn = tl.where(xw > 0, 1.0, tl.where(xw < 0, -1.0, 0.0))
                mag = tl.abs(x).to(AW)
                self_scaled = (
                    (sgn * _aten_pow_scalar(mag, ORD - 1.0, IS32, IS64, IS16, DT))
                    .to(DT)
                    .to(AW)
                )
                scale_v = (
                    (
                        g
                        / _aten_pow_scalar(
                            tl.abs(norm_val), ORD - 1.0, IS32, IS64, IS16, DT
                        )
                        .to(DT)
                        .to(AW)
                    )
                    .to(DT)
                    .to(AW)
                )
                scale_v = tl.where(nw == 0.0, 0.0, scale_v)
                out = (self_scaled * scale_v).to(DT)
            else:
                mag = tl.abs(x).to(AW)
                mag_pow = (
                    _aten_pow_scalar(mag, ORD - 2.0, IS32, IS64, IS16, DT).to(DT).to(AW)
                )
                self_scaled = (x.to(AW) * mag_pow).to(DT).to(AW)
                scale_v = (
                    (
                        g
                        / _aten_pow_scalar(
                            tl.abs(norm_val), ORD - 1.0, IS32, IS64, IS16, DT
                        )
                        .to(DT)
                        .to(AW)
                    )
                    .to(DT)
                    .to(AW)
                )
                scale_v = tl.where(nw == 0.0, 0.0, scale_v)
                out = (self_scaled * scale_v).to(DT)

        tl.store(out_ptr + idx, out.to(DT), mask=mask)


@triton.jit
def _inf_tie_count_kernel(
    meta_ptr,
    count_ptr,
    NT: tl.constexpr,
    DT: tl.constexpr,
    AW: tl.constexpr,
    SD: tl.constexpr,
    N_TILES,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(1)
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    self_raw = tl.load(meta_ptr + NT + t)
    norm_raw = tl.load(meta_ptr + 3 * NT + t)
    n_elements = tl.load(meta_ptr + 4 * NT + t)

    self_ptr = self_raw.to(tl.pointer_type(DT))
    norm_ptr = norm_raw.to(tl.pointer_type(SD))

    nw = tl.load(norm_ptr).to(AW)

    for tile in tl.range(pid, N_TILES, num_prog):
        offset = tile * BLOCK
        idx = offset + tl.arange(0, BLOCK)
        mask = idx < n_elements

        x = tl.load(self_ptr + idx, mask=mask, other=0.0)
        axw = tl.abs(x.to(AW))
        m = mask & ((axw == nw) | tl_extra_shim.isnan(axw))
        cnt = tl.sum(m.to(tl.int32), axis=0)
        tl.store(count_ptr + t * N_TILES + tile, cnt)
        tl.atomic_add(count_ptr + NT * N_TILES, cnt)


def foreach_norm_backward(
    grad_output: Sequence[torch.Tensor],
    self_: Sequence[torch.Tensor],
    ord=2,
) -> List[torch.Tensor]:
    """Gradients of ``torch.ops.aten._foreach_norm.Scalar(self, ord)``."""
    logger.debug("GEMS_ENFLAME_GCU400 FOREACH_NORM_BACKWARD")
    grad_list = list(check_tensor_list(grad_output))
    self_list = list(check_tensor_list(self_))
    if len(grad_list) != len(self_list):
        raise RuntimeError(
            "Tensor list must have same number of elements as grad_output, "
            f"got {len(self_list)} and {len(grad_list)}"
        )
    for t in self_list:
        check_dtype_supported(t.dtype, _GRAD_DTYPES)

    ord_f = float(ord)
    if ord_f == 0.0:
        raise RuntimeError(
            "foreach_norm_backward: ord=0 has no derivative (ATen returns an "
            "undefined gradient for the 0-norm)."
        )

    if any(t.dtype == torch.float64 for t in self_list):
        norms = _f64_norms(self_list, ord_f)
        missing = [i for i, n in enumerate(norms) if n is None]
        if missing:
            rest = _foreach_norm([self_list[i] for i in missing], ord=ord_f, dtype=None)
            for i, n in zip(missing, rest):
                norms[i] = n
    else:
        norms = _foreach_norm(self_list, ord=ord_f, dtype=None)

    grad_self_out: List[torch.Tensor] = [None] * len(self_list)

    groups: dict = {}
    for i, x in enumerate(self_list):
        groups.setdefault((x.device, x.dtype), []).append(i)

    for (device, dtype), indices in groups.items():
        nt = len(indices)
        numels = [self_list[i].numel() for i in indices]
        max_numel = max(numels)
        if max_numel == 0:
            for pos, i in enumerate(indices):
                grad_self_out[i] = torch.empty(
                    self_list[i].shape, dtype=dtype, device=device
                )
            continue

        grads_run: List[int] = []
        selves_run: List[int] = []
        outs_run: List[int] = []
        norm_run: List[int] = []
        out_bufs: List[torch.Tensor] = [None] * nt
        # fp16/bf16 numeric scalars are staged in fp32 so the kernel never loads
        # or compares them at 16-bit width; the copies must outlive the launch.
        scalar_keepalive: List[torch.Tensor] = []
        scalar_fp32 = dtype.itemsize < 4
        for pos, i in enumerate(indices):
            g = grad_list[i].reshape(())
            a = self_list[i].contiguous()
            o = torch.empty(a.shape, dtype=dtype, device=device)
            out_bufs[pos] = o
            n = norms[i].reshape(())
            if scalar_fp32:
                g = g.to(torch.float32)
                n = n.to(torch.float32)
                scalar_keepalive.append(g)
                scalar_keepalive.append(n)
            grads_run.append(g.data_ptr())
            selves_run.append(a.data_ptr())
            outs_run.append(o.data_ptr())
            norm_run.append(n.data_ptr())

        values = grads_run + selves_run + outs_run + norm_run + numels
        meta = torch.tensor(values, dtype=torch.int64, device=device)

        block = _BLOCK
        for candidate in (1024, 2048, 4096, 8192, 16384):
            block = candidate
            if nt * ((max_numel + candidate - 1) // candidate) <= (1 << 18):
                break
        n_tiles = triton.cdiv(max_numel, block)
        grid = (min(n_tiles, _MAX_GRID_X), nt)

        kernel_dt = tl_dtype(dtype)
        is_inf = math.isinf(ord_f) and ord_f > 0
        is_neginf = math.isinf(ord_f) and ord_f < 0
        aw_dt = tl_dtype(torch.float32) if dtype.itemsize < 4 else kernel_dt
        sd_dt = tl_dtype(torch.float32) if dtype.itemsize < 4 else kernel_dt

        tie_counts = None
        if is_inf or is_neginf:
            tie_counts = torch.zeros(
                (nt * n_tiles + 1,), dtype=torch.int32, device=device
            )
            with torch_device_fn.device(device):
                _inf_tie_count_kernel[(min(n_tiles, _MAX_GRID_X), nt)](
                    meta,
                    tie_counts,
                    nt,
                    kernel_dt,
                    aw_dt,
                    sd_dt,
                    n_tiles,
                    block,
                    num_warps=_NUM_WARPS,
                )
            tie_count = int(tie_counts[-1].item())
            if tie_count <= 0:
                tie_count = 1

        with torch_device_fn.device(device):
            foreach_norm_backward_kernel[grid](
                meta,
                nt,
                kernel_dt,
                aw_dt,
                sd_dt,
                dtype == torch.float32,
                dtype == torch.float64,
                dtype.itemsize == 2,
                ord_f,
                is_inf,
                is_neginf,
                tie_count if (is_inf or is_neginf) else 0,
                n_tiles,
                block,
                num_warps=_NUM_WARPS,
            )
        for pos, i in enumerate(indices):
            grad_self_out[i] = out_bufs[pos]

    return grad_self_out


__all__ = ["foreach_norm_backward"]
