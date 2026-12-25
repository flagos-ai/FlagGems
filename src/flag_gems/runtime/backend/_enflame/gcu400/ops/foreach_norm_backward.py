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

from flag_gems.ops.foreach_norm_backward import _aten_pow_scalar as _common_pow
from flag_gems.ops.foreach_norm_backward import _f64_norms
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.foreach import (
    _device_meta,
    check_dtype_supported,
    check_tensor_list,
    tl_dtype,
)

from ._foreach_reduction import (
    _NORM_STAGE1_BLOCK,
    _NORM_STAGE1_BLOCK_FP32,
    _foreach_norm,
    _norm_stage1_kernel,
    _reduction_chunks,
)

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
_BLOCK_MAX = 8192
_FUSED_BLOCK_MAX = 16384
_FUSED_MAX_NUMEL = 1 << 16
_NUM_WARPS = 4
_FIXED_GRID_X = 48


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
    MODE: tl.constexpr,
    G_PART: tl.constexpr,
    G_BLOCK: tl.constexpr,
):
    t = tl.program_id(1)
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)

    grad_raw = tl.load(meta_ptr + t)
    self_raw = tl.load(meta_ptr + NT + t)
    out_raw = tl.load(meta_ptr + 2 * NT + t)
    n_elements = tl.load(meta_ptr + 4 * NT + t)

    grad_ptr = grad_raw.to(tl.pointer_type(DT))
    self_ptr = self_raw.to(tl.pointer_type(DT))
    out_ptr = out_raw.to(tl.pointer_type(DT))
    g = tl.load(grad_ptr).to(AW)

    if MODE == 1:
        # Recompute the ord-2 norm inside one program so the small single-launch
        # case needs one kernel; BLOCK matches the standalone reduction.
        n_blocks = tl.cdiv(n_elements, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for b in tl.range(0, n_blocks):
            idx = b * BLOCK + tl.arange(0, BLOCK)
            mask = idx < n_elements
            x = tl.load(self_ptr + idx, mask=mask, other=0.0)
            mag = tl.abs(x.to(AW))
            acc += mag * mag
        norm_f32 = tl.sqrt(tl.sum(acc))
        norm_f32 = tl.where(n_elements == 0, 0.0, norm_f32)
        nw = norm_f32.to(DT).to(AW)
        if IS16:
            inv = tl.where(nw == 0.0, 0.0, 1.0 / nw)
        for tile in tl.range(0, n_blocks):
            idx = tile * BLOCK + tl.arange(0, BLOCK)
            mask = idx < n_elements
            x = tl.load(self_ptr + idx, mask=mask, other=0.0)
            if IS16:
                ratio = (x.to(AW) * inv).to(DT).to(tl.float32)
            else:
                ratio = (x / nw).to(DT).to(tl.float32)
                ratio = tl.where(nw == 0.0, 0.0, ratio)
            out = (ratio * g).to(DT)
            tl.store(out_ptr + idx, out.to(DT), mask=mask)
    else:
        norm_raw = tl.load(meta_ptr + 3 * NT + t)
        norm_ptr = norm_raw.to(tl.pointer_type(SD))
        if MODE == 2:
            pidx = tl.arange(0, G_BLOCK)
            partial = tl.load(norm_ptr + pidx, mask=pidx < G_PART, other=0.0)
            norm_f32 = tl.sqrt(tl.sum(partial))
            norm_f32 = tl.where(n_elements == 0, 0.0, norm_f32)
            nw = norm_f32.to(DT).to(AW)
        else:
            # The norm is staged in fp32 on the host: widening it here lets LLVM fold
            # the zero test back to a 16-bit select_cc, which this backend cannot select.
            nw = tl.load(norm_ptr).to(AW)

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
                if IS16:
                    inv = tl.where(nw == 0.0, 0.0, 1.0 / nw)
                    ratio = (x.to(AW) * inv).to(DT).to(tl.float32)
                else:
                    ratio = (x / nw).to(DT).to(tl.float32)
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
                        _aten_pow_scalar(tl.abs(nw), 1.0 - ORD, IS32, IS64, IS16, DT)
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
                                tl.abs(nw), ORD - 1.0, IS32, IS64, IS16, DT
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
                        _aten_pow_scalar(mag, ORD - 2.0, IS32, IS64, IS16, DT)
                        .to(DT)
                        .to(AW)
                    )
                    self_scaled = (x.to(AW) * mag_pow).to(DT).to(AW)
                    scale_v = (
                        (
                            g
                            / _aten_pow_scalar(
                                tl.abs(nw), ORD - 1.0, IS32, IS64, IS16, DT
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

    grad_self_out: List[torch.Tensor] = [None] * len(self_list)

    groups: dict = {}
    for i, x in enumerate(self_list):
        groups.setdefault((x.device, x.dtype), []).append(i)

    fused = ord_f == 2.0 and all(
        dtype != torch.float64
        and max(self_list[i].numel() for i in indices) <= _FUSED_MAX_NUMEL
        for (_, dtype), indices in groups.items()
    )

    fold = (
        not fused
        and ord_f == 2.0
        and all(
            dtype != torch.float64
            and max(self_list[i].numel() for i in indices) > _FUSED_MAX_NUMEL
            for (_, dtype), indices in groups.items()
        )
    )

    norms = None
    if not fused and not fold:
        if any(t.dtype == torch.float64 for t in self_list):
            norms = _f64_norms(self_list, ord_f)
            missing = [i for i, n in enumerate(norms) if n is None]
            if missing:
                rest = _foreach_norm(
                    [self_list[i] for i in missing], ord=ord_f, dtype=None
                )
                for i, n in zip(missing, rest):
                    norms[i] = n
        else:
            norms = _foreach_norm(self_list, ord=ord_f, dtype=None)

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
        scalar_keepalive: List[torch.Tensor] = []
        scalar_fp32 = dtype.itemsize < 4
        for pos, i in enumerate(indices):
            g = grad_list[i].reshape(())
            a = self_list[i].contiguous()
            o = torch.empty(a.shape, dtype=dtype, device=device)
            out_bufs[pos] = o
            if fused:
                n = o
            elif fold:
                n = None
            else:
                n = norms[i].reshape(())
                if scalar_fp32:
                    n = n.to(torch.float32)
                    scalar_keepalive.append(n)
            grads_run.append(g.data_ptr())
            selves_run.append(a.data_ptr())
            outs_run.append(o.data_ptr())
            if not fold:
                norm_run.append(n.data_ptr())

        g_chunks = 1
        if fold:
            stage1_block = (
                _NORM_STAGE1_BLOCK_FP32
                if dtype == torch.float32
                else _NORM_STAGE1_BLOCK
            )
            g_chunks = _reduction_chunks(nt, max_numel, device, stage1_block)
            partial = torch.empty(nt * g_chunks, dtype=torch.float32, device=device)
            meta_norm = _device_meta(selves_run + numels, device)
            with torch_device_fn.device(device):
                _norm_stage1_kernel[(nt, g_chunks)](
                    meta_norm,
                    partial,
                    partial,
                    2,
                    True,
                    0,
                    tl_dtype(dtype),
                    tl_dtype(dtype),
                    g_chunks,
                    stage1_block,
                    max_numel < (1 << 31),
                    num_warps=_NUM_WARPS,
                )
            base_norm = partial.data_ptr()
            norm_run = [base_norm + pos * g_chunks * 4 for pos in range(nt)]

        values = grads_run + selves_run + outs_run + norm_run + numels
        meta = _device_meta(values, device)

        if fused:
            block = min(
                _FUSED_BLOCK_MAX, max(_BLOCK, triton.next_power_of_2(max_numel))
            )
            n_tiles = triton.cdiv(max_numel, block)
            grid = (1, nt)
        else:
            block = min(_BLOCK_MAX, max(_BLOCK, triton.next_power_of_2(max_numel)))
            n_tiles = triton.cdiv(max_numel, block)
            grid = (min(n_tiles, _FIXED_GRID_X), nt)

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
                _inf_tie_count_kernel[(min(n_tiles, _FIXED_GRID_X), nt)](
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
                1 if fused else (2 if fold else 0),
                g_chunks,
                triton.next_power_of_2(g_chunks),
                num_warps=_NUM_WARPS,
            )
        for pos, i in enumerate(indices):
            grad_self_out[i] = out_bufs[pos]

    return grad_self_out


__all__ = ["foreach_norm_backward"]
