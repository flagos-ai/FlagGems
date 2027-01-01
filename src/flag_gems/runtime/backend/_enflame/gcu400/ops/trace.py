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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# --- TUNING PARAMS START ---
# Single-CTA path covers short diagonals; longer diagonals are split over several
# CTAs whose partial sums are folded by a second, tiny launch.
TRACE_BLOCK = 1024
TRACE_WARPS = 4
TRACE_SPLIT_MIN_DIAG = 2048
TRACE_SPLIT_BLOCK = 1024
TRACE_SPLIT_WARPS = 4
TRACE_REDUCE_BLOCK = 1024
TRACE_REDUCE_WARPS = 1
# --- TUNING PARAMS END ---


# ---------------------------------------------------------------------------
# torch.trace non-floating-on-gcu shim (torch_gcu P21 defect workaround)
#
# torch_gcu's native topsaten trace aborts the whole process for every
# non-floating dtype: uint8/int8/int16/int32/int64/bool/complex64 inputs die
# with SIGABRT + core dump at the call site (even for a 1x1 tensor), while
# float16/float32/float64 work.  That kills any caller of torch.trace on an
# integral gcu tensor before FlagGems code runs: tests/test_trace.py computes
# its reference via torch.trace(ref_inp) and dies at the first int32/bool
# case, and the benchmark's native arm cannot run its int16/int32 shapes at
# all.  The ENFLAME_PT_OP_DEBUG_CONFIG=fallback_cpu=all_ops route rescues
# the integer cases but not bool, because CPU aten::trace itself does not
# implement Bool ("NotImplementedError: \"trace\" not implemented for
# 'Bool'").
#
# Route non-floating gcu tensors through an all-device composition instead of
# a host round-trip: torch.sum(torch.diagonal(x), dtype=torch.int64) (the
# exact formula the upstream test already uses for its bool reference).  Both
# torch.diagonal and torch.sum launch native device kernels on GCU for every
# integral/bool dtype, so the result is computed on device and the *baseline*
# arm of the benchmark measures a real device path.  An earlier version of
# this shim used x.cpu() -> torch.trace(cpu) -> .to(gcu), which injected two
# large Memcpy transfers plus host compute into latency_base and inflated the
# reported speedup of big integral tensors by ~1000x (int32 4096x4096: 34ms
# baseline vs 15us on float32).  Floating-point dtypes, non-gcu tensors and
# every other call shape pass through to the original implementation
# untouched, so float behavior (including the benchmark's native arm) is
# unchanged.  The rescue is also skipped while a FlagGems registrar has
# aten::trace registered (flag_gems.enable() / use_gems() context, e.g. the
# benchmark's candidate arm): the dispatcher then routes to the FlagGems
# Triton kernel, which handles every integral dtype and bool correctly, so
# callers keep the fast path.  Only the functional form is shimmed, mirroring
# the complex isclose shim in add.py; torch.Tensor.trace keeps native
# behavior.  Narrow, value-preserving, and safe to drop once topsaten trace
# supports non-floating dtypes.
# ---------------------------------------------------------------------------
def _gems_trace_dispatch_active():
    try:
        import flag_gems

        return "trace" in flag_gems.all_registered_keys()
    except Exception:
        return False


def _install_native_trace_shim():
    current = torch.trace
    if getattr(current, "_flaggems_gcu_trace_safe", False):
        return

    def _gcu_safe_trace(x, *args, **kwargs):
        if (
            isinstance(x, torch.Tensor)
            and x.device.type == "gcu"
            and not x.dtype.is_floating_point
            and not _gems_trace_dispatch_active()
        ):
            # Stay on device: a host round-trip (x.cpu() -> CPU op -> .to(gcu))
            # turned the *baseline* arm of the benchmark into two large Memcpy
            # transfers plus host compute, inflating latency_base by ~1000x on
            # big integral tensors (e.g. int32 4096x4096: 34ms vs 15us).  The
            # diagonal-sum composition launches native device kernels for every
            # integral/bool dtype, so the baseline measures a real device path.
            if x.dtype == torch.bool:
                out = torch.sum(  # allow-torch-compute: device-side shim
                    torch.diagonal(x)
                ).to(torch.int64)
            else:
                out = torch.sum(  # allow-torch-compute: device-side shim
                    torch.diagonal(x), dtype=torch.int64
                )
            return out.to(device=x.device)
        return current(x, *args, **kwargs)

    _gcu_safe_trace._flaggems_gcu_trace_safe = True
    torch.trace = _gcu_safe_trace


_install_native_trace_shim()


@libentry()
@triton.jit
def trace_kernel(
    inp_ptr,
    out_ptr,
    num_diag,
    stride0,
    stride1,
    BLOCK_SIZE: tl.constexpr,
):
    inp_dtype = inp_ptr.type.element_ty
    if inp_dtype.is_int():
        acc_dtype = tl.int64
        other_val = 0
    elif inp_dtype == tl.float64:
        acc_dtype = tl.float64
        other_val = 0.0
    else:
        acc_dtype = tl.float32
        other_val = 0.0

    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)

    diag_stride = stride0 + stride1

    for i in range(0, tl.cdiv(num_diag, BLOCK_SIZE)):
        block_start = i * BLOCK_SIZE
        current_indices = block_start + tl.arange(0, BLOCK_SIZE)

        mask = current_indices < num_diag

        ptr_offsets = current_indices * diag_stride
        current_ptrs = inp_ptr + ptr_offsets

        vals = tl.load(current_ptrs, mask=mask, other=other_val)

        acc += vals.to(acc_dtype)

    final_sum = tl.sum(acc, axis=0)
    tl.store(out_ptr, final_sum.to(out_ptr.type.element_ty))


@libentry()
@triton.jit
def trace_partial_kernel(
    inp_ptr,
    part_ptr,
    num_diag,
    stride0,
    stride1,
    BLOCK_SIZE: tl.constexpr,
):
    # One program reduces one contiguous block of the diagonal; the diagonal
    # stride is huge for tall/wide inputs, so spreading blocks over CTAs is what
    # hides the gather latency.
    inp_dtype = inp_ptr.type.element_ty
    if inp_dtype.is_int():
        acc_dtype = tl.int64
        other_val = 0
    elif inp_dtype == tl.float64:
        acc_dtype = tl.float64
        other_val = 0.0
    else:
        acc_dtype = tl.float32
        other_val = 0.0

    diag_stride = stride0 + stride1
    indices = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = indices < num_diag
    vals = tl.load(inp_ptr + indices * diag_stride, mask=mask, other=other_val)
    tl.store(part_ptr + tl.program_id(0), tl.sum(vals.to(acc_dtype), axis=0))


@libentry()
@triton.jit
def trace_reduce_kernel(
    part_ptr,
    out_ptr,
    n_parts,
    BLOCK_SIZE: tl.constexpr,
):
    acc_dtype = part_ptr.type.element_ty
    if acc_dtype == tl.int64:
        # tl.sum on int64 emits tops_redsum_v2_si64 which fails to link on GCU;
        # sum four 16-bit limbs in int32 instead (1024 lanes stay in int32 range).
        indices = tl.arange(0, 1024)
        vals = tl.load(part_ptr + indices, mask=indices < n_parts, other=0).to(tl.int64)
        l0 = tl.sum((vals & 0xFFFF).to(tl.int32), axis=0)
        l1 = tl.sum(((vals >> 16) & 0xFFFF).to(tl.int32), axis=0)
        l2 = tl.sum(((vals >> 32) & 0xFFFF).to(tl.int32), axis=0)
        l3 = tl.sum(((vals >> 48) & 0xFFFF).to(tl.int32), axis=0)
        total = (
            l0.to(tl.int64)
            + (l1.to(tl.int64) << 16)
            + (l2.to(tl.int64) << 32)
            + (l3.to(tl.int64) << 48)
        )
        for start in range(1024, n_parts, 1024):
            indices = start + tl.arange(0, 1024)
            vals = tl.load(part_ptr + indices, mask=indices < n_parts, other=0).to(
                tl.int64
            )
            l0 = tl.sum((vals & 0xFFFF).to(tl.int32), axis=0)
            l1 = tl.sum(((vals >> 16) & 0xFFFF).to(tl.int32), axis=0)
            l2 = tl.sum(((vals >> 32) & 0xFFFF).to(tl.int32), axis=0)
            l3 = tl.sum(((vals >> 48) & 0xFFFF).to(tl.int32), axis=0)
            total += (
                l0.to(tl.int64)
                + (l1.to(tl.int64) << 16)
                + (l2.to(tl.int64) << 32)
                + (l3.to(tl.int64) << 48)
            )
        tl.store(out_ptr, total.to(out_ptr.type.element_ty))
    else:
        indices = tl.arange(0, BLOCK_SIZE)
        vals = tl.load(part_ptr + indices, mask=indices < n_parts, other=0)
        tl.store(
            out_ptr, tl.sum(vals.to(acc_dtype), axis=0).to(out_ptr.type.element_ty)
        )


def trace(self):
    logger.debug("GEMS_ENFLAME_GCU400 TRACE")

    if self.ndim != 2:
        raise RuntimeError(
            f"trace: expected a 2D tensor, but got a {self.ndim}D tensor"
        )

    M, N = self.shape
    stride0, stride1 = self.stride()
    num_diag = min(M, N)
    if num_diag == 0:
        if self.dtype.is_floating_point:
            return torch.tensor(0.0, dtype=self.dtype, device=self.device)
        else:
            return torch.tensor(0, dtype=torch.int64, device=self.device)

    if self.dtype.is_floating_point:
        output_dtype = self.dtype
    else:
        output_dtype = torch.int64
    out = torch.empty((), dtype=output_dtype, device=self.device)

    # The kernel addresses diagonal elements with 32-bit element offsets, so a
    # diagonal spanning more than 2^31 bytes cannot be reached by it (the offsets
    # wrap).  Reduce the diagonal view with aten instead: its kernels handle the
    # 64-bit addressing and only touch num_diag elements.
    if (num_diag - 1) * (stride0 + stride1) * self.element_size() > 2**31 - 1:
        return torch.sum(self.diagonal(), dtype=output_dtype)

    if num_diag > TRACE_SPLIT_MIN_DIAG:
        if self.dtype.is_floating_point:
            acc_dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
        else:
            acc_dtype = torch.int64
        n_parts = triton.cdiv(num_diag, TRACE_SPLIT_BLOCK)
        partials = torch.empty(n_parts, dtype=acc_dtype, device=self.device)
        with torch_device_fn.device(self.device):
            trace_partial_kernel[(n_parts,)](
                self,
                partials,
                num_diag,
                stride0,
                stride1,
                BLOCK_SIZE=TRACE_SPLIT_BLOCK,
                num_warps=TRACE_SPLIT_WARPS,
            )
            trace_reduce_kernel[(1,)](
                partials,
                out,
                n_parts,
                BLOCK_SIZE=max(TRACE_REDUCE_BLOCK, triton.next_power_of_2(n_parts)),
                num_warps=TRACE_REDUCE_WARPS,
            )
        return out

    grid = (1,)
    BLOCK_SIZE = TRACE_BLOCK
    if num_diag < BLOCK_SIZE:
        BLOCK_SIZE = triton.next_power_of_2(num_diag)
        if BLOCK_SIZE == 0:
            BLOCK_SIZE = 1

    with torch_device_fn.device(self.device):
        trace_kernel[grid](
            self,
            out,
            num_diag,
            stride0,
            stride1,
            BLOCK_SIZE=BLOCK_SIZE,
            num_warps=TRACE_WARPS,
        )

    return out
