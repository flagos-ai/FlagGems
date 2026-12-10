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

"""XPU override for ``aten::_fused_sgd_`` and ``aten::_fused_sgd_.tensor_lr``.

The generic implementation packs every parameter, gradient and momentum-buffer
pointer into a device-side metadata buffer, finds the owning tensor with a
device-side ``while`` binary search, and masks every load/store with a runtime
predicate.  Two of those constructs do not lower on this backend:

* the ``while`` search plus a conditionally redefined ``grad_load`` makes
  ``TritonXPUUnrollControl`` abort with "operand #0 does not dominate this
  use" -- exactly the AMP (``grad_scale``) path;
* the device-side ``if found_inf == 1: return`` lowers to a ``cf.cond_br``
  around an early ``tt.return``, which ``TritonXPUMask`` destroys while
  rewriting ("'arith.cmpf' op operation destroyed but still has uses").

Even when it compiles, the every-lane masked memory path defeats the block-DMA
lowering: the sibling ``_foreach_add_list_`` override measures the masked path
at ~30x the unmasked cost on this backend, and the same gap is visible here
(1024x1024 bf16 is slower than the native optimizer).

This override keeps the generic implementation's validation and semantics and
adds two unmasked fast paths that the accelerator lowers to block-DMA:

* a homogeneous list (one dtype, one element count, count divisible by the
  tile) becomes a single 2D-grid launch whose axis 0 selects the tensor and
  axis 1 the chunk, with the tensor pointers passed as scalar arguments and
  selected by a ``tl.where`` chain -- the recipe from ``_foreach_direct``;
* any other accepted list is stepped one tensor at a time; tensors whose size
  divides the tile use an unmasked kernel, the rest a masked tail kernel.

The AMP skip is a device-side ``tl.where`` gate instead of an early return, so
``grad_scale``/``found_inf`` stay on device and graph capture keeps working.
Anything the fast paths do not cover -- fp64, non-contiguous or unbacked
tensors, zero-sized parameters, an empty list, ``momentum == 0`` -- is passed
to the generic implementation unchanged, including its error messages.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._fused_sgd_ import _fused_sgd_ as _generic_fused_sgd_
from flag_gems.ops._fused_sgd_ import _fused_sgd__tensor_lr as _generic_tensor_lr
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.foreach import tl_dtype

from ._foreach_direct import MAX_DIRECT, _pick_block, _select_ptr

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# XPU launch options shared by the sibling foreach kernels.  ``unroll_num`` and
# ``buffer_size_limit`` size the unroll/on-chip buffer passes and
# ``isCloseMemoryAsync`` keeps the async-load scheduler out of the memory-bound
# step; all three are compile-time hints only.
_LAUNCH_OPTS = dict(unroll_num=16, buffer_size_limit=8192, isCloseMemoryAsync=False)


@triton.jit
def _fused_sgd_kernel(
    p0,
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    p8,
    p9,
    p10,
    p11,
    p12,
    p13,
    p14,
    p15,
    g0,
    g1,
    g2,
    g3,
    g4,
    g5,
    g6,
    g7,
    g8,
    g9,
    g10,
    g11,
    g12,
    g13,
    g14,
    g15,
    m0,
    m1,
    m2,
    m3,
    m4,
    m5,
    m6,
    m7,
    m8,
    m9,
    m10,
    m11,
    m12,
    m13,
    m14,
    m15,
    grad_scale_ptr,
    found_inf_ptr,
    lr_ptr,
    NG: tl.constexpr,
    DT: tl.constexpr,
    LR_IS_TENSOR: tl.constexpr,
    lr_scalar: tl.float64,
    WEIGHT_DECAY: tl.constexpr,
    MOMENTUM: tl.constexpr,
    DAMPENING: tl.constexpr,
    NESTEROV: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_FOUND_INF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Unmasked homogeneous-list step: grid ``(NG, numel // BLOCK)``.

    Every tensor of the list has the same element count and that count is a
    multiple of ``BLOCK``, so no lane predicate is needed anywhere.  The
    pointers arrive as scalar int64 arguments (see ``_select_ptr``); casting
    the selected scalar back to a pointer keeps the address compile-time
    analysable, which is what lets the backend lower the accesses to DMA.
    """
    t = tl.program_id(0)
    chunk = tl.program_id(1)
    param_ptr = _select_ptr(
        t, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14, p15
    ).to(tl.pointer_type(DT))
    grad_ptr = _select_ptr(
        t, g0, g1, g2, g3, g4, g5, g6, g7, g8, g9, g10, g11, g12, g13, g14, g15
    ).to(tl.pointer_type(DT))
    mbuf_ptr = _select_ptr(
        t, m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15
    ).to(tl.pointer_type(DT))

    offsets = chunk * BLOCK + tl.arange(0, BLOCK)
    # Device-side AMP skip gate.  ATen compares ``found_inf`` against 1 exactly
    # (2.0 still applies the step), so this must stay a data-dependent select
    # rather than a host-side branch; keeping it as a vector predicate instead
    # of an early ``return`` avoids the ``cf.cond_br`` shape that crashes
    # ``TritonXPUMask``.
    if HAS_FOUND_INF:
        skip = (tl.load(found_inf_ptr) == 1) & (offsets >= 0)

    # All three buffers are read before anything is written.  ``TritonXPUUnrollControl``
    # miscompiles ("operand #0 does not dominate this use") when a load follows a
    # store in a multi-buffer kernel even though the buffers are disjoint, so the
    # reads are grouped up front and the stores kept at the end.
    param = tl.load(param_ptr + offsets).to(tl.float32)
    grad = tl.load(grad_ptr + offsets).to(tl.float32)
    mbuf = tl.load(mbuf_ptr + offsets).to(tl.float32)

    if HAS_GRAD_SCALE:
        # Native writes the unscaled gradient back into the grad tensor.  The
        # original value is kept so the skip gate can store it back unchanged.
        grad_orig = grad
        grad = grad / tl.load(grad_scale_ptr).to(tl.float32)
        grad_scaled = grad
    else:
        grad_scaled = grad

    if MAXIMIZE:
        grad = -grad
    if WEIGHT_DECAY > 0:
        grad = grad + WEIGHT_DECAY * param

    if IS_FIRST_STEP:
        mbuf_new = grad
    else:
        mbuf_new = MOMENTUM * mbuf + (1.0 - DAMPENING) * grad

    if NESTEROV:
        update = grad + MOMENTUM * mbuf_new
    else:
        update = mbuf_new

    if LR_IS_TENSOR:
        lr = tl.load(lr_ptr).to(tl.float32)
    else:
        lr = lr_scalar.to(tl.float32)
    param_new = param - lr * update

    if HAS_GRAD_SCALE:
        if HAS_FOUND_INF:
            tl.store(grad_ptr + offsets, tl.where(skip, grad_orig, grad_scaled).to(DT))
        else:
            tl.store(grad_ptr + offsets, grad_scaled.to(DT))
    if HAS_FOUND_INF:
        tl.store(mbuf_ptr + offsets, tl.where(skip, mbuf, mbuf_new).to(DT))
        tl.store(param_ptr + offsets, tl.where(skip, param, param_new).to(DT))
    else:
        tl.store(mbuf_ptr + offsets, mbuf_new.to(DT))
        tl.store(param_ptr + offsets, param_new.to(DT))


@triton.jit
def _fused_sgd_tensor_kernel(
    param_ptr,
    grad_ptr,
    mbuf_ptr,
    grad_scale_ptr,
    found_inf_ptr,
    lr_ptr,
    n_elements,
    DT: tl.constexpr,
    LR_IS_TENSOR: tl.constexpr,
    lr_scalar: tl.float64,
    WEIGHT_DECAY: tl.constexpr,
    MOMENTUM: tl.constexpr,
    DAMPENING: tl.constexpr,
    NESTEROV: tl.constexpr,
    MAXIMIZE: tl.constexpr,
    IS_FIRST_STEP: tl.constexpr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_FOUND_INF: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One-tensor step; ``MASKED`` selects the tail kernel for odd sizes."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if HAS_FOUND_INF:
        skip = (tl.load(found_inf_ptr) == 1) & (offsets >= 0)

    # Group every read before the first write: a store followed by a load makes
    # ``TritonXPUUnrollControl`` abort with a dominance error even though the
    # buffers are disjoint (see the homogeneous kernel).
    if MASKED:
        mask = offsets < n_elements
        param = tl.load(param_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        mbuf = tl.load(mbuf_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    else:
        param = tl.load(param_ptr + offsets).to(tl.float32)
        grad = tl.load(grad_ptr + offsets).to(tl.float32)
        mbuf = tl.load(mbuf_ptr + offsets).to(tl.float32)

    if HAS_GRAD_SCALE:
        grad_orig = grad
        grad = grad / tl.load(grad_scale_ptr).to(tl.float32)
        grad_scaled = grad
    else:
        grad_scaled = grad

    if MAXIMIZE:
        grad = -grad
    if WEIGHT_DECAY > 0:
        grad = grad + WEIGHT_DECAY * param

    if IS_FIRST_STEP:
        mbuf_new = grad
    else:
        mbuf_new = MOMENTUM * mbuf + (1.0 - DAMPENING) * grad

    if NESTEROV:
        update = grad + MOMENTUM * mbuf_new
    else:
        update = mbuf_new

    if LR_IS_TENSOR:
        lr = tl.load(lr_ptr).to(tl.float32)
    else:
        lr = lr_scalar.to(tl.float32)
    param_new = param - lr * update

    if HAS_GRAD_SCALE:
        if HAS_FOUND_INF:
            grad_out = tl.where(skip, grad_orig, grad_scaled).to(DT)
        else:
            grad_out = grad_scaled.to(DT)
    if HAS_FOUND_INF:
        mbuf_out = tl.where(skip, mbuf, mbuf_new).to(DT)
        param_out = tl.where(skip, param, param_new).to(DT)
    else:
        mbuf_out = mbuf_new.to(DT)
        param_out = param_new.to(DT)
    if MASKED:
        if HAS_GRAD_SCALE:
            tl.store(grad_ptr + offsets, grad_out, mask=mask)
        tl.store(mbuf_ptr + offsets, mbuf_out, mask=mask)
        tl.store(param_ptr + offsets, param_out, mask=mask)
    else:
        if HAS_GRAD_SCALE:
            tl.store(grad_ptr + offsets, grad_out)
        tl.store(mbuf_ptr + offsets, mbuf_out)
        tl.store(param_ptr + offsets, param_out)


def _fast_plan(params, grads, mbufs, *, momentum, lr, grad_scale, found_inf):
    """Metadata-only eligibility gate; ``None`` means "use the generic op".

    Nothing invalid is raised here: a list this gate refuses (mixed dtype or
    device, shape mismatch, non-contiguous, unsupported dtype) is handed to the
    generic implementation, which owns all validation and error messages.
    """
    n = len(params)
    if n == 0:
        return None
    if len(grads) != n or len(mbufs) != n:
        return None
    # Momentum is always active for the fused optimizer cases; the no-momentum
    # form is rare and left to the generic implementation.
    if momentum == 0:
        return None

    first = params[0]
    dtype = first.dtype
    device = first.device
    if dtype not in _FAST_DTYPES:
        return None

    if isinstance(lr, torch.Tensor):
        if lr.numel() != 1 or lr.device != device:
            return None
        lr_base = lr.reshape(())
        lr_scalar = 0.0
        lr_is_tensor = True
    else:
        if not isinstance(lr, (int, float)) or isinstance(lr, bool):
            return None
        lr_base = None
        lr_scalar = float(lr)
        lr_is_tensor = False

    for aux in (grad_scale, found_inf):
        if aux is not None:
            if not isinstance(aux, torch.Tensor):
                return None
            if aux.numel() != 1 or aux.device != device:
                return None

    numel = first.numel()
    uniform = n <= MAX_DIRECT
    for i in range(n):
        param = params[i]
        grad = grads[i]
        mbuf = mbufs[i]
        if (
            param.dtype != dtype
            or param.device != device
            or not param.is_contiguous()
            or param.numel() == 0
        ):
            return None
        if grad.shape != param.shape or mbuf.shape != param.shape:
            return None
        for other in (grad, mbuf):
            if (
                other.dtype != dtype
                or other.device != device
                or not other.is_contiguous()
            ):
                return None
        if uniform and param.numel() != numel:
            uniform = False

    block, num_warps = _pick_block(numel)
    if uniform and numel % block != 0:
        uniform = False

    return {
        "dtype": dtype,
        "device": device,
        "n": n,
        "uniform": uniform,
        "numel": numel,
        "block": block,
        "num_warps": num_warps,
        "lr_base": lr_base,
        "lr_scalar": lr_scalar,
        "lr_is_tensor": lr_is_tensor,
        "grad_scale": grad_scale,
        "found_inf": found_inf,
    }


def _launch(
    params,
    grads,
    mbufs,
    plan,
    *,
    weight_decay,
    momentum,
    dampening,
    nesterov,
    maximize,
    is_first_step,
):
    device = plan["device"]
    dtype = plan["dtype"]
    dt = tl_dtype(dtype)
    lr_arg = plan["lr_base"] if plan["lr_is_tensor"] else params[0]
    gs_arg = plan["grad_scale"] if plan["grad_scale"] is not None else params[0]
    fi_arg = plan["found_inf"] if plan["found_inf"] is not None else params[0]
    has_grad_scale = plan["grad_scale"] is not None
    has_found_inf = plan["found_inf"] is not None

    with torch_device_fn.device(device):
        if plan["uniform"]:
            n = plan["n"]
            block = plan["block"]
            p_ptrs = [t.data_ptr() for t in params]
            g_ptrs = [t.data_ptr() for t in grads]
            m_ptrs = [t.data_ptr() for t in mbufs]
            # Pad the unused pointer slots with the first tensor so one kernel
            # binary serves every list length up to MAX_DIRECT.
            p_ptrs += [p_ptrs[0]] * (MAX_DIRECT - n)
            g_ptrs += [g_ptrs[0]] * (MAX_DIRECT - n)
            m_ptrs += [m_ptrs[0]] * (MAX_DIRECT - n)
            _fused_sgd_kernel[(n, plan["numel"] // block)](
                *p_ptrs,
                *g_ptrs,
                *m_ptrs,
                gs_arg,
                fi_arg,
                lr_arg,
                n,
                dt,
                plan["lr_is_tensor"],
                plan["lr_scalar"],
                weight_decay,
                momentum,
                dampening,
                nesterov,
                maximize,
                is_first_step,
                has_grad_scale,
                has_found_inf,
                block,
                num_warps=plan["num_warps"],
                **_LAUNCH_OPTS,
            )
            return

        for i in range(plan["n"]):
            n_elements = params[i].numel()
            block, num_warps = _pick_block(n_elements)
            masked = n_elements % block != 0
            grid = ((n_elements + block - 1) // block,)
            _fused_sgd_tensor_kernel[grid](
                params[i],
                grads[i],
                mbufs[i],
                gs_arg,
                fi_arg,
                lr_arg,
                n_elements,
                dt,
                plan["lr_is_tensor"],
                plan["lr_scalar"],
                weight_decay,
                momentum,
                dampening,
                nesterov,
                maximize,
                is_first_step,
                has_grad_scale,
                has_found_inf,
                masked,
                block,
                num_warps=num_warps,
                **_LAUNCH_OPTS,
            )


def _fused_sgd_(
    self,
    grads,
    momentum_buffer_list,
    *,
    weight_decay: float = 0.0,
    momentum: float = 0.0,
    lr: float = 0.0,
    dampening: float = 0.0,
    nesterov: bool = False,
    maximize: bool = False,
    is_first_step: bool = False,
    grad_scale=None,
    found_inf=None,
):
    logger.debug("GEMS_KUNLUNXIN _FUSED_SGD_")
    plan = _fast_plan(
        self,
        grads,
        momentum_buffer_list,
        momentum=momentum,
        lr=lr,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )
    if plan is None:
        return _generic_fused_sgd_(
            self,
            grads,
            momentum_buffer_list,
            weight_decay=weight_decay,
            momentum=momentum,
            lr=lr,
            dampening=dampening,
            nesterov=nesterov,
            maximize=maximize,
            is_first_step=is_first_step,
            grad_scale=grad_scale,
            found_inf=found_inf,
        )
    _launch(
        self,
        grads,
        momentum_buffer_list,
        plan,
        weight_decay=weight_decay,
        momentum=momentum,
        dampening=dampening,
        nesterov=nesterov,
        maximize=maximize,
        is_first_step=is_first_step,
    )


def _fused_sgd__tensor_lr(
    self,
    grads,
    momentum_buffer_list,
    *,
    weight_decay: float = 0.0,
    momentum: float = 0.0,
    lr=None,
    dampening: float = 0.0,
    nesterov: bool = False,
    maximize: bool = False,
    is_first_step: bool = False,
    grad_scale=None,
    found_inf=None,
):
    logger.debug("GEMS_KUNLUNXIN _FUSED_SGD__TENSOR_LR")
    plan = _fast_plan(
        self,
        grads,
        momentum_buffer_list,
        momentum=momentum,
        lr=lr,
        grad_scale=grad_scale,
        found_inf=found_inf,
    )
    if plan is None:
        return _generic_tensor_lr(
            self,
            grads,
            momentum_buffer_list,
            weight_decay=weight_decay,
            momentum=momentum,
            lr=lr,
            dampening=dampening,
            nesterov=nesterov,
            maximize=maximize,
            is_first_step=is_first_step,
            grad_scale=grad_scale,
            found_inf=found_inf,
        )
    _launch(
        self,
        grads,
        momentum_buffer_list,
        plan,
        weight_decay=weight_decay,
        momentum=momentum,
        dampening=dampening,
        nesterov=nesterov,
        maximize=maximize,
        is_first_step=is_first_step,
    )


__all__ = ["_fused_sgd_", "_fused_sgd__tensor_lr"]
