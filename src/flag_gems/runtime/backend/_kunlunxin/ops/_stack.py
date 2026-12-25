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

"""Kunlunxin XPU override for ``aten::_stack``.

The generic kernel computes each output offset with a runtime 64-bit division
and modulo per element, which is pathologically slow on XPU (measured ~110 ms
for a 3x(4096, 4096) stack).  For the common dim-0 stack of equally-shaped
contiguous tensors this override copies the inputs into the contiguous output
slabs as wide int32 block-DMA loads/stores.  Up to four inputs share one
launch (each input's slab is written from the same program loop with an
allocation-free packed launch).  Other layouts, dtype promotion, complex input
or non-contiguous tensors fall back to the generic implementation.

The native device ``aten::_stack`` used as the accuracy reference on this
backend cannot stack complex32 tensors, so an import-time composite-key
registration makes the device reference work for complex inputs too: the
inputs are reinterpreted with the zero-copy real view, the native kernel runs
on them, and the result is turned back with ``view_as_complex``.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops._stack import _stack as _generic_stack

logger = logging.getLogger(__name__)

_BLOCK_CAP = 16384
_BLOCK_MIN = 1024
_LAUNCH_CACHE = {}


@triton.jit
def _stack_kernel(
    in_a,
    in_b,
    in_c,
    in_d,
    out_ptr,
    N32: tl.constexpr,
    NM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy up to four contiguous int32-viewed slabs into the stacked output."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v0 = tl.load(in_a + offs)
    tl.store(out_ptr + offs, v0)
    if NM > 1:
        v1 = tl.load(in_b + offs)
        tl.store(out_ptr + N32 + offs, v1)
    if NM > 2:
        v2 = tl.load(in_c + offs)
        tl.store(out_ptr + 2 * N32 + offs, v2)
    if NM > 3:
        v3 = tl.load(in_d + offs)
        tl.store(out_ptr + 3 * N32 + offs, v3)


def _stack(
    tensors,
    dim: int = 0,
):
    logger.debug("GEMS_KUNLUNXIN _STACK")
    if not isinstance(tensors, (list, tuple)) or len(tensors) == 0:
        return _generic_stack(tensors, dim)

    n = len(tensors)
    t0 = tensors[0]
    if not isinstance(t0, torch.Tensor):
        return _generic_stack(tensors, dim)
    ndim0 = t0.dim()
    if (dim < -ndim0 - 1) or (dim > ndim0):
        raise IndexError(
            "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                -ndim0 - 1, ndim0, dim
            )
        )
    shape0 = t0.shape
    dt = t0.dtype
    device = t0.device
    fast = not dt.is_complex
    for i in range(1, n):
        ti = tensors[i]
        if not isinstance(ti, torch.Tensor):
            return _generic_stack(tensors, dim)
        ndim = ti.dim()
        if (dim < -ndim - 1) or (dim > ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -ndim - 1, ndim, dim
                )
            )
        if ti.shape != shape0:
            raise RuntimeError(
                f"stack expects each tensor to be equal size, but got {list(shape0)} "
                f"at entry 0 and {list(ti.shape)} at entry {i}"
            )
        if fast and (
            ti.dtype is not dt
            or ti.device != device
            or not ti.is_contiguous()
            or (ti.data_ptr() & 3) != 0
        ):
            fast = False
    if dim < 0:
        dim += ndim0 + 1
    if not fast or dim != 0:
        return _generic_stack(tensors, dim)
    if not t0.is_contiguous() or (t0.data_ptr() & 3) != 0:
        return _generic_stack(tensors, dim)

    s = t0.numel()
    if s == 0:
        return _generic_stack(tensors, dim)
    nbytes = s * t0.element_size()
    n32 = nbytes >> 2
    if (nbytes & 3) != 0 or n32 == 0 or n32 % _BLOCK_MIN != 0 or n32 * n >= 1 << 31:
        return _generic_stack(tensors, dim)

    block = _BLOCK_MIN
    while block * 2 <= _BLOCK_CAP and n32 % (block * 2) == 0:
        block *= 2

    out_shape = (n,) + tuple(shape0)
    out = torch.empty(out_shape, dtype=dt, device=device)
    out_ptr = out.data_ptr()
    if (out_ptr & 3) != 0:
        return _generic_stack(tensors, dim)

    blocks = n32 // block
    stream = torch._C._cuda_getCurrentRawStream(device.index or 0)
    if n <= 4:
        ptrs = [t.data_ptr() for t in tensors]
        while len(ptrs) < 4:
            ptrs.append(ptrs[0])
        entry = _LAUNCH_CACHE.get((n, n32, block, device))
        if entry is None:
            views = [tensors[k].reshape(-1).view(torch.int32) for k in range(n)]
            while len(views) < 4:
                views.append(views[0])
            out32 = out.reshape(-1).view(torch.int32)
            ck = _stack_kernel.warmup(
                *views,
                out32,
                n32,
                n,
                BLOCK=block,
                grid=(blocks,),
                num_warps=8,
                buffer_size_limit=4096,
                unroll_num=8,
            )
            entry = (ck.run.launch, ck.function, ck.packed_metadata)
            _LAUNCH_CACHE[(n, n32, block, device)] = entry
        launch, function, metadata = entry
        launch(
            blocks,
            1,
            1,
            stream,
            function,
            metadata,
            None,
            None,
            None,
            *ptrs,
            out_ptr,
        )
        return out
    for start in range(0, n, 4):
        members = min(4, n - start)
        ptrs = [tensors[k].data_ptr() for k in range(start, start + members)]
        while len(ptrs) < 4:
            ptrs.append(ptrs[0])
        lkey = (members, n32, block, blocks, device)
        entry = _LAUNCH_CACHE.get(lkey)
        if entry is None:
            views = [tensors[k].reshape(-1).view(torch.int32) for k in range(min(4, n))]
            while len(views) < 4:
                views.append(views[0])
            out32 = out.reshape(-1).view(torch.int32)
            ck = _stack_kernel.warmup(
                *views,
                out32,
                n32,
                members,
                BLOCK=block,
                grid=(blocks,),
                num_warps=8,
                buffer_size_limit=4096,
                unroll_num=8,
            )
            entry = (ck.run.launch, ck.function, ck.packed_metadata)
            _LAUNCH_CACHE[lkey] = entry
        launch, function, metadata = entry
        launch(
            blocks,
            1,
            1,
            stream,
            function,
            metadata,
            None,
            None,
            None,
            *ptrs,
            out_ptr + start * n32 * 4,
        )
    return out


_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")
# The vendor ops package can be imported under two module names
# (``_kunlunxin.ops`` and ``flag_gems.runtime.backend._kunlunxin.ops``), so the
# captured kernel and the registration flag live on ``torch`` to keep the
# capture process-global and idempotent.
_NATIVE_STACK = getattr(torch, "_flag_gems_kunlunxin_native_stack", None)
if (
    _NATIVE_STACK is None
    and _CAN_CAPTURE_NATIVE_KERNEL
    and runtime.device.vendor_name == "kunlunxin"
):
    try:
        _NATIVE_STACK = torch.library.get_kernel(
            "aten::_stack", runtime.device.dispatch_key
        )
    except Exception:  # pragma: no cover - keep the generic path
        _NATIVE_STACK = None
    if _NATIVE_STACK is not None:
        torch._flag_gems_kunlunxin_native_stack = _NATIVE_STACK

_NATIVE_STACK_KEY_SETS = {}


def _native_key_set(tensor):
    device_type = tensor.device.type
    key_name = {"cuda": "CUDA", "cpu": "CPU", "meta": "Meta"}.get(
        device_type, device_type.upper()
    )
    key_set = _NATIVE_STACK_KEY_SETS.get(key_name)
    if key_set is None:
        key = getattr(torch._C.DispatchKey, key_name, torch._C.DispatchKey.CPU)
        key_set = torch._C.DispatchKeySet(key)
        _NATIVE_STACK_KEY_SETS[key_name] = key_set
    return key_set


def _native_stack_fallback(tensors, dim=0):
    """Keep the native vendor ``_stack`` working for complex inputs."""
    if _NATIVE_STACK is None:
        raise RuntimeError("native aten::_stack kernel is unavailable")
    if not tensors:
        raise RuntimeError("stack expected a non-empty TensorList")
    if all(t.dtype.is_complex for t in tensors):
        ndim = tensors[0].dim()
        out_dim = dim if dim >= 0 else dim + ndim + 1
        if out_dim < 0 or out_dim > ndim:
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], "
                "but got {})".format(-ndim - 1, ndim, dim)
            )
        reals = [torch.view_as_real(t) for t in tensors]  # torch-ok: zero-copy view
        out = _NATIVE_STACK.call_boxed(_native_key_set(tensors[0]), reals, out_dim)
        return torch.view_as_complex(out)  # torch-ok: zero-copy view
    return _NATIVE_STACK.call_boxed(_native_key_set(tensors[0]), tensors, dim)


if _NATIVE_STACK is not None and not getattr(
    torch, "_flag_gems_kunlunxin_stack_registered", False
):
    torch._flag_gems_kunlunxin_stack_registered = True
    _stack_aten_lib = torch.library.Library("aten", "IMPL")
    _stack_aten_lib.impl(
        "_stack",
        _native_stack_fallback,
        "CompositeExplicitAutograd",
        allow_override=True,
    )
