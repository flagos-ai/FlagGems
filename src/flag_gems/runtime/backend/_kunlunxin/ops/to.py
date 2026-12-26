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
from typing import Optional

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.to import (
    _allocate_preserve_format as _generic_allocate_preserve_format,
)
from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Capture the ORIGINAL native CPU `copy_` kernel while FlagGems overrides are
# not yet registered (module import happens before any use_gems()/enable()).
# Complex tensors (and CPU -> XPU transfers of complex data) are not supported
# by the triton kernels in this file; the vendor runtime performs such copies
# in its native copy backend. The captured CPU-slot kernel executes the real
# data movement independently of the FlagGems overrides registered on the CUDA
# dispatch key (dispatch is driven by the destination device, so plain calls
# would recurse into the registered to_copy/copy_ overrides).
try:
    _XPU_NATIVE_CPU_COPY = torch.library.get_kernel("aten::copy_", "CPU")
    _CPU_KS = torch._C.DispatchKeySet(torch._C.DispatchKey.CPU)
except Exception:  # pragma: no cover - defensive fallback
    _XPU_NATIVE_CPU_COPY = None
    _CPU_KS = None


@pointwise_dynamic(
    is_tensor=[
        True,
    ],
    promotion_methods=[(0, "DEFAULT")],
)
@triton.jit
def _to_copy_func(x):
    return x


@triton.jit
def _to_copy_contiguous_kernel(inp, out, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    values = tl.load(inp + offsets, mask=mask)
    tl.store(out + offsets, values.to(out.dtype.element_ty), mask=mask)


# Async/autogrid contiguous copy: this routes float->non-bf16-float casts
# through the tuned pointwise_dynamic codegen with hardware DMA-queue streaming
# (kunlunAutoGrid) and async load/store overlap (isCloseMemoryAsync=False),
# which is the op-layer equivalent of the vendor cast kernel's TriplePtr
# triple-buffered gm_load_async/gm_store_async pipeline. Measured on P800 (dev4)
# this matches native aten device time (.to(f64) 16.7M: 0.53 -> 0.95 speedup;
# 4.2M f16->f64: 0.55 -> 0.95) versus the plain single-buffer launch above.
_async_copy_config = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseMemoryAsync=False,
    kunlunAutoGrid=True,
)


@pointwise_dynamic(
    is_tensor=[
        True,
    ],
    promotion_methods=[(0, "DEFAULT")],
    config=_async_copy_config,
)
@triton.jit
def _to_copy_func_async(x):
    return x


@triton.jit
def _to_copy_to_complex_kernel(inp, out, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    values = tl.load(inp + offsets, mask=mask)
    real_offsets = offsets * 2
    tl.store(out + real_offsets, values.to(out.dtype.element_ty), mask=mask)
    tl.store(out + real_offsets + 1, 0.0, mask=mask)


@triton.jit
def _to_copy_contiguous_to_bf16_kernel(inp, out, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    values = tl.load(inp + offsets, mask=mask).to(tl.float32)
    fp32_bits = values.to(tl.uint32, bitcast=True)
    rounding_bias = 0x7FFF + ((fp32_bits >> 16) & 1)
    bf16_bits = ((fp32_bits + rounding_bias) >> 16).to(tl.uint16)
    out_bits = out.to(tl.pointer_type(tl.uint16))
    tl.store(out_bits + offsets, bf16_bits, mask=mask)


@triton.jit
def _to_copy_from_bf16_contiguous_kernel(
    inp, out, n_elements, BLOCK_SIZE: tl.constexpr
):
    # `inp` is a uint16 view of a bfloat16 tensor. Rebuilding the f32 value from
    # the raw bits (shift + bitcast) rather than `values.to(tl.float32)` keeps the
    # generated LLVM IR as `fptosi float`; the natural bf16->int widening is folded
    # by InstCombine into `fptosi bfloat`, which the XPU LLVM shipped with flagtree
    # 0.7.0 (used by CI) cannot select -- it aborts with "Cannot select: fp_to_sint
    # ... bf16" (Fatal Python error: Aborted). The shift/bitcast form is portable.
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    bits = tl.load(inp + offsets, mask=mask).to(tl.uint32)
    values = (bits << 16).to(tl.float32, bitcast=True)
    tl.store(out + offsets, values.to(out.dtype.element_ty), mask=mask)


def _to_copy_contiguous(inp, out, target_dtype):
    n_elements = inp.numel()
    if n_elements == 0:
        return out
    # float -> non-bf16 float contiguous casts (which dominate the
    # float_power / up-convert chains) go through the tuned pointwise_dynamic
    # autogrid + async-DMA path (_to_copy_func_async): it streams via hardware
    # DMA queues with load/store overlap, the op-layer equivalent of the vendor
    # cast kernel's triple-buffered gm_load_async pipeline, and matches native
    # aten device time (~0.95 vs the plain launch's ~0.53 at 16.7M). The bf16
    # SOURCE case is excluded (its async load miscompiles / produces WRONG values
    # on large shapes) and instead takes the big-tile plain kernel below, which
    # is verified correct. int sources and ->bf16 targets keep the safe 256
    # baseline (their vectorized vsitofp / ->bf16 paths abort at large tiles).
    #
    # SMALL shapes (<= 65536) are routed to the plain big-tile kernel below
    # instead: pointwise_dynamic's host-side prep (dynamic shape/grid analysis)
    # costs ~66us/call, which dwarfs the ~5us of device work on a tiny copy and
    # stalls the whole float_power chain (3 casts * ~66us). A direct triton
    # launch has only ~10-15us host overhead. The async DMA overlap only pays off
    # once the device work is large enough to hide behind (>=1M elements).
    if (
        n_elements > 65536
        and inp.is_floating_point()
        and inp.dtype != torch.bfloat16
        and target_dtype.is_floating_point
        and target_dtype != torch.bfloat16
    ):
        return _to_copy_func_async(inp, out0=out)

    if (
        inp.is_floating_point()
        and target_dtype.is_floating_point
        and target_dtype != torch.bfloat16
    ):
        # bf16 source -> non-bf16 float: big power-of-two tile, capped so small
        # tensors keep a single right-sized tile (verified correct at 16384).
        # Inline bit-length instead of triton.next_power_of_2 (identical result:
        # smallest pow2 >= n) -- the triton helper costs ~2.8us/call of pure
        # Python, which on a tiny host-bound cast chain is pure latency tax.
        # Small contiguous casts keep a 256-element minimum tile: a masked
        # over-sized tile is safe and avoids the slow small-tile case.
        block_size = 1 << (n_elements - 1).bit_length() if n_elements > 1 else 1
        if block_size < 256:
            block_size = 256
        if block_size > 16384:
            block_size = 16384
    else:
        # A 256-element tile serializes large contiguous copies into tens of
        # thousands of tiny masked launches, but is the only safe size for the
        # int->float / ->bf16 casts that miscompile at large tiles.
        block_size = 256
    if inp.dtype == torch.bfloat16 and not target_dtype.is_floating_point:
        # bf16 -> integer: route through the bit-rebuilt kernel so the int cast
        # is `fptosi float` instead of the unselectable `fptosi bfloat`. See
        # _to_copy_from_bf16_contiguous_kernel.
        src = inp.view(torch.uint16)
        kernel = _to_copy_from_bf16_contiguous_kernel
    elif target_dtype == torch.bfloat16:
        src = inp
        kernel = _to_copy_contiguous_to_bf16_kernel
    else:
        src = inp
        kernel = _to_copy_contiguous_kernel
    grid = ((n_elements + block_size - 1) // block_size,)
    # The torch_device_fn.device() context manager costs ~4us/call of pure
    # Python even when it is a no-op (device already current). On the common
    # cast path the input is already on the current device, so guard the ctx
    # with a cheap current_device() check (~0.4us) and launch directly when it
    # would be a no-op; only pay the ctx when the device genuinely differs.
    if inp.device.index == torch_device_fn.current_device():
        kernel[grid](src, out, n_elements, block_size)
    else:
        with torch_device_fn.device(inp.device):
            kernel[grid](src, out, n_elements, block_size)
    return out


def _to_copy_to_complex(inp, out):
    n_elements = inp.numel()
    if n_elements == 0:
        return out
    block_size = 256
    with torch_device_fn.device(inp.device):
        _to_copy_to_complex_kernel[(triton.cdiv(n_elements, block_size),)](
            inp, torch.view_as_real(out), n_elements, block_size
        )
    return out


close_interleave_config = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseInterleave=True,
)


@pointwise_dynamic(
    is_tensor=[
        True,
    ],
    promotion_methods=[(0, "DEFAULT")],
    config=close_interleave_config,
)
@triton.jit
def _to_copy_func_close_interleave(x):
    return x


def _resolve_dtype(x: torch.Tensor, dtype: Optional[torch.dtype]) -> torch.dtype:
    if dtype is None:
        return x.dtype
    if isinstance(dtype, torch.dtype):
        return dtype
    raise TypeError(f"Unsupported dtype argument type: {type(dtype)!r}")


def _resolve_device(x: torch.Tensor, device: Optional[torch.device]) -> torch.device:
    if device is None:
        return x.device
    return torch.device(device)


def _normalize_memory_format(
    memory_format: Optional[torch.memory_format],
) -> torch.memory_format:
    if memory_format is None:
        return torch.preserve_format
    return memory_format


def _allocate_preserve_format(x: torch.Tensor, empty_kwargs: dict) -> torch.Tensor:
    shape = tuple(x.size())
    strides = x.stride()
    if (
        len(shape) == 2
        and shape[0] > 1
        and shape[1] > 1
        and strides[0] > 0
        and strides[1] > strides[0] * (shape[0] - 1)
        and (strides[0] != 1 or strides[1] != shape[0])
    ):
        return torch.empty_strided(shape, (1, shape[0]), **empty_kwargs)
    return _generic_allocate_preserve_format(x, empty_kwargs)


# func: _to_copy(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None,
#   bool? pin_memory=None, bool non_blocking=False, MemoryFormat? memory_format=None) -> Tensor
def to_copy(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
):
    logger.debug("GEMS_KUNLUNXIN TO_COPY")
    if x.dtype == torch.bfloat16:
        to_dtype_fn = _to_copy_func_close_interleave
    else:
        to_dtype_fn = _to_copy_func

    # The specialized kernel supports dense strided tensors only.
    if (layout is not None and layout != torch.strided) or x.layout != torch.strided:
        raise NotImplementedError(
            "FlagGems to_copy currently supports strided tensors only."
        )
    if pin_memory is not None:
        raise NotImplementedError(
            "FlagGems to_copy does not yet support pin_memory=True."
        )

    # Lean fast-track for the overwhelmingly common cast case (contiguous,
    # same-device, real dtypes, no explicit memory_format). Cast chains such as
    # float_power's fp64 round-trip dispatch _to_copy 3-4 times per call and the
    # whole chain is host-bound by the per-call Python wrapper (~15-20us each on
    # top of the ~15us triton launch floor). This branch skips the generic
    # dtype/device/memory-format resolution, the duplicate bf16 probe and the
    # _allocate_preserve_format aten query (is_non_overlapping_and_dense), going
    # straight to a contiguous torch.empty + the tuned _to_copy_contiguous launch.
    # Semantics are identical: contiguous x with preserve_format yields a
    # contiguous output, which is exactly torch.empty(size). bf16 source keeps the
    # stock path (its close-interleave handling is dtype-sensitive).
    if (
        dtype is not None
        and device is None
        and layout is None
        and memory_format is None
        and x.layout == torch.strided
        and not x.is_quantized
        and not x.dtype.is_complex
        and not dtype.is_complex
        and x.dtype != torch.bfloat16
        and x.is_contiguous()
    ):
        out = torch.empty(x.size(), dtype=dtype, device=x.device)
        return _to_copy_contiguous(x, out, dtype)

    if x.is_quantized:
        raise NotImplementedError(
            "Quantized tensors are not supported in FlagGems to_copy yet."
        )

    target_dtype = _resolve_dtype(x, dtype)
    target_device = _resolve_device(x, device)
    target_memory_format = _normalize_memory_format(memory_format)
    if x.dtype == torch.bfloat16:
        to_dtype_fn = _to_copy_func_close_interleave
    else:
        to_dtype_fn = _to_copy_func

    if x.dtype.is_complex:
        # Complex tensors: the triton kernels in this file do not support
        # complex element types, so the native copy backend of the vendor
        # runtime is used (captured at import time, before FlagGems registers
        # its overrides on the CUDA dispatch key). This covers complexes
        # CPU -> XPU host transfers and complex<->complex conversions alike.
        if _XPU_NATIVE_CPU_COPY is None:
            raise NotImplementedError(
                "FlagGems to_copy does not support complex source tensors on Kunlunxin."
            )
        out = torch.empty_like(x, dtype=target_dtype, device=target_device)
        _XPU_NATIVE_CPU_COPY.call_boxed(_CPU_KS, out, x.contiguous(), False)
        # The native copy drops the lazy conjugate tag on complex tensors;
        # re-apply it via aten::conj (a pure metadata op, not overridden
        # anywhere in FlagGems) so a later resolve_conj materializes the
        # conjugated values as expected.
        if x.is_conj() and not out.is_conj():
            out = out.conj()
        return out

    if target_device != x.device or (
        x.device.type == "cpu" and target_device.type == "cpu"
    ):
        # Cross-device transfers (D2H / H2D) and CPU<->CPU conversions are
        # executed as real data movement by the native copy backend of the
        # vendor runtime, captured at import time before the FlagGems
        # overrides were registered (the same mechanism as the complex-tensor
        # host-transfer path above). No ATen/native redispatch is used, so the
        # result never routes through CPU compute fallbacks.
        if _XPU_NATIVE_CPU_COPY is None or _CPU_KS is None:
            raise NotImplementedError(
                "FlagGems to_copy does not support cross-device copies on Kunlunxin."
            )
        empty_kwargs = {"dtype": target_dtype, "device": target_device}
        if target_memory_format is torch.preserve_format:
            out = _allocate_preserve_format(x, empty_kwargs)
        else:
            out = torch.empty_like(
                x, memory_format=target_memory_format, **empty_kwargs
            )
        _XPU_NATIVE_CPU_COPY.call_boxed(_CPU_KS, out, x.contiguous(), False)
        return out

    empty_kwargs = {"dtype": target_dtype, "device": target_device}

    if target_memory_format is torch.preserve_format:
        out = _allocate_preserve_format(x, empty_kwargs)
    else:
        out = torch.empty_like(x, memory_format=target_memory_format, **empty_kwargs)

    if target_dtype.is_complex:
        if not x.is_contiguous() or not out.is_contiguous():
            raise NotImplementedError(
                "FlagGems to_copy only supports contiguous real-to-complex copies on Kunlunxin."
            )
        return _to_copy_to_complex(x, out)

    if x.is_contiguous() and out.is_contiguous():
        return _to_copy_contiguous(x, out, target_dtype)

    return to_dtype_fn(x, out0=out)
