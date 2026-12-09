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
"""Kunlunxin (XPU) override for aten::multi_margin_loss.

Two XPU-specific constraints:

1. The master kernels guard the indirect target access with
   ``tl.device_assert``, which lowers to a ``__assert_fail`` call. The XPU
   linker does not provide that symbol, so every launch fails with

       ld.lld: error: undefined symbol: __assert_fail

   before any kernel runs. The shared implementation already has a backend
   escape hatch for exactly this situation:
   ``_REQUIRES_SYNCHRONOUS_TARGET_CHECK`` validates the target range in a
   separate pre-launch kernel (and raises from the host) instead of emitting a
   device assertion.

2. The FlagTree XPU3 compiler used by CI does not legalize a ``tt.reduce`` that
   sits inside a nested runtime loop. The master kernels accumulate
   ``loss_sum += tl.sum(term, axis=0)`` inside the row loop *and* the class
   loop, so lowering fails with

       failed to legalize operation 'tt.reduce' that was explicitly marked
       illegal

   at ``convert-triton-xpu-to-llvm``. The kernels below keep the same launch
   contract (one program walks rows with stride ``grid``) but accumulate the
   per-class terms into a vector and reduce it once, after the class loop.
   That leaves the only ``tl.sum`` at the top level of the row loop, which the
   XPU pipeline lowers correctly, and removes one reduction per class tile.

Both overrides are installed on the shared module so that entry points which
call ``flag_gems.ops.multi_margin_loss`` directly (bypassing the vendor
dispatch) also pick them up.
"""

import importlib

import triton
import triton.language as tl

from flag_gems.utils import libentry

_generic = importlib.import_module(
    "flag_gems.ops.multi_margin_loss"
)  # the module, not the kernel

# The entry points read these flags on every call, so this reuses the existing
# synchronous-validation path without touching the shared implementation.
_generic._REQUIRES_SYNCHRONOUS_TARGET_CHECK = True
_generic._USE_DEVICE_ASSERT = False


@libentry()
@triton.jit(do_not_specialize=["N", "C", "margin"])
def _multi_margin_loss_kernel(
    input_ptr,
    target_ptr,
    weight_ptr,
    output_ptr,
    N,
    C,
    margin,
    P: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    USE_DEVICE_ASSERT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    acc_dtype = tl.float64 if input_ptr.type.element_ty == tl.float64 else tl.float32
    margin = margin.to(acc_dtype)
    pid = tl.program_id(0)
    program_count = tl.num_programs(0)

    for row in range(pid, N, program_count):
        target = tl.load(target_ptr + row)
        valid_target = (target >= 0) & (target < C)

        # Keep every indirect access in range; the range itself is validated
        # synchronously before launch.
        safe_target = tl.where(valid_target, target, 0)
        row_offset = row * C
        target_value = tl.load(
            input_ptr + row_offset + safe_target,
            mask=valid_target,
            other=0.0,
        ).to(acc_dtype)

        loss_vec = tl.zeros([BLOCK_C], dtype=acc_dtype)
        for class_start in range(0, C, BLOCK_C):
            classes = class_start + tl.arange(0, BLOCK_C)
            class_mask = classes < C
            values = tl.load(
                input_ptr + row_offset + classes,
                mask=class_mask,
                other=0.0,
            ).to(acc_dtype)
            z = margin - target_value + values
            active = class_mask & valid_target & (classes != safe_target) & (z > 0)
            term = tl.where(active, z, 0.0)
            if P == 2:
                term = term * term
            loss_vec += term
        # Single reduce, after the class loop: XPU3 cannot legalize a
        # ``tt.reduce`` nested inside two runtime loops.
        loss_sum = tl.sum(loss_vec, axis=0)

        if HAS_WEIGHT:
            target_weight = tl.load(
                weight_ptr + safe_target,
                mask=valid_target,
                other=0.0,
            ).to(acc_dtype)
        else:
            target_weight = tl.full((), 1.0, acc_dtype)

        loss = target_weight * loss_sum / C.to(acc_dtype)
        tl.store(output_ptr + row, loss)


@libentry()
@triton.jit(do_not_specialize=["N", "C", "margin"])
def _multi_margin_loss_backward_kernel(
    grad_output_ptr,
    input_ptr,
    target_ptr,
    weight_ptr,
    grad_input_ptr,
    N,
    C,
    margin,
    P: tl.constexpr,
    REDUCTION: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    USE_DEVICE_ASSERT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    acc_dtype = tl.float64 if input_ptr.type.element_ty == tl.float64 else tl.float32
    margin = margin.to(acc_dtype)
    pid = tl.program_id(0)
    program_count = tl.num_programs(0)

    for row in range(pid, N, program_count):
        target = tl.load(target_ptr + row)
        valid_target = (target >= 0) & (target < C)

        safe_target = tl.where(valid_target, target, 0)
        row_offset = row * C
        target_value = tl.load(
            input_ptr + row_offset + safe_target,
            mask=valid_target,
            other=0.0,
        ).to(acc_dtype)

        if HAS_WEIGHT:
            target_weight = tl.load(
                weight_ptr + safe_target,
                mask=valid_target,
                other=0.0,
            ).to(acc_dtype)
        else:
            target_weight = tl.full((), 1.0, acc_dtype)

        if REDUCTION == 0:
            grad_output = tl.load(grad_output_ptr + row).to(acc_dtype)
        else:
            grad_output = tl.load(grad_output_ptr).to(acc_dtype)

        scale = grad_output * target_weight / C.to(acc_dtype)
        if REDUCTION == 1:
            scale /= N.to(acc_dtype)

        target_grad_vec = tl.zeros([BLOCK_C], dtype=acc_dtype)
        for class_start in range(0, C, BLOCK_C):
            classes = class_start + tl.arange(0, BLOCK_C)
            class_mask = classes < C
            values = tl.load(
                input_ptr + row_offset + classes,
                mask=class_mask,
                other=0.0,
            ).to(acc_dtype)
            z = margin - target_value + values
            active = class_mask & valid_target & (classes != safe_target) & (z > 0)
            if P == 1:
                grad = tl.where(active, scale, 0.0)
            else:
                grad = tl.where(active, 2.0 * z * scale, 0.0)
            target_grad_vec += grad
            tl.store(
                grad_input_ptr + row_offset + classes,
                grad,
                mask=class_mask,
            )

        tl.store(
            grad_input_ptr + row_offset + safe_target,
            -tl.sum(target_grad_vec, axis=0),
            mask=valid_target,
        )


# The entry points resolve both kernels through the shared module's globals, so
# replacing them here swaps the kernels for every caller, including
# ``flag_gems.ops.multi_margin_loss`` (which bypasses vendor dispatch).
_generic._multi_margin_loss_kernel = _multi_margin_loss_kernel
_generic._multi_margin_loss_backward_kernel = _multi_margin_loss_backward_kernel

multi_margin_loss = _generic.multi_margin_loss
multi_margin_loss_out = _generic.multi_margin_loss_out
multi_margin_loss_backward = _generic.multi_margin_loss_backward
multi_margin_loss_backward_out = _generic.multi_margin_loss_backward_out
