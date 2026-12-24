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
from _kunlunxin.utils.codegen_config_utils import (
    CodeGenConfig,
    get_heuristics_for_num_warps,
)

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.libentry import LibEntry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# addcmul backward is pure elementwise work (two multiplies per element) and is
# entirely bandwidth bound. The generic pointwise_dynamic fallback emits a
# 256-element tile with no unrolling, so use the same tuned configuration as the
# forward addcmul kernel (see addcmul.py): 512-element 1D tiles, unroll 16 and
# vectorization left open.
config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    unroll_num=16,
    kunlunAutoGrid=True,
)


@pointwise_dynamic(
    is_tensor=[True, True, True, False],
    promotion_methods=[
        (0, 1, 2, "DEFAULT"),
        (0, 1, 2, "DEFAULT"),
    ],
    num_outputs=2,
    config=config_,
)
@triton.jit
def addcmul_backward_kernel(grad_output, tensor1, tensor2, value):
    # Keep the scaled operands in fp32: rounding them back to the input dtype
    # would truncate integer tensor2 * fractional value and reintroduce an
    # intermediate low-precision step before multiplying by grad_output.
    scaled_tensor2 = tensor2.to(tl.float32) * value
    scaled_tensor1 = tensor1.to(tl.float32) * value
    grad_tensor1 = grad_output * scaled_tensor2
    grad_tensor2 = grad_output * scaled_tensor1
    return grad_tensor1, grad_tensor2


# ---------------------------------------------------------------------------
# Fast launch path.
#
# The generated pointwise wrapper rebuilds StridedBuffer objects, re-runs the
# geometry heuristics and re-keys the LibEntry cache on every call. On XPU that
# host work costs ~40-55 us, which dominates the launch-bound small shapes: the
# kernel itself is only a few microseconds there. After the first launch we keep
# the compiled kernel and launch it directly (~10 us). The general wrapper is
# still used for every shape/layout it is needed for (broadcast, non-contiguous,
# mixed dtype, empty inputs, unusual alignment).
#
# The constants below mirror the generated rank-1 wrapper: dense operands make
# the tile geometry depend only on numel, and the kernel argument list is fully
# determined by that geometry.
_FAST_PLANS = {}
_FAST_SIGNATURE = (
    "in0_ptr",
    "in1_ptr",
    "in2_ptr",
    "val0",
    "out0_ptr",
    "out1_ptr",
    "in0_stride0",
    "in1_stride0",
    "in2_stride0",
    "out0_stride0",
    "out1_stride0",
    "s0",
    "num_tasks",
    "tiles_per_cta",
    "tile_size",
    "one_tile_per_cta",
    "in0_broadcast",
    "in1_broadcast",
    "in2_broadcast",
)
_FAST_DISABLED = False


def _fast_geometry(numel):
    """Tile geometry used by the generated rank-1 dense wrapper."""
    if numel <= 2048 * 64:
        num_ctas = 1
        num_tiles = 1
    else:
        num_ctas = 12
        num_tiles = 12
    tile_size = triton.next_power_of_2(triton.cdiv(numel, num_tiles))
    if tile_size == 32768:  # XPU legacy bad tile
        tile_size = 16384
        num_tiles = triton.cdiv(numel, tile_size)
        num_ctas = num_tiles
    tiles_per_cta = triton.cdiv(num_tiles, num_ctas)
    one_tile_per_cta = tiles_per_cta == 1
    num_warps = get_heuristics_for_num_warps(tile_size)
    return num_ctas, tiles_per_cta, tile_size, one_tile_per_cta, num_warps


def _fast_libentry():
    """Return the generated rank-1 LibEntry, or None if the layout changed."""
    global _FAST_DISABLED
    if _FAST_DISABLED:
        return None
    overload = addcmul_backward_kernel.instantiate(1)
    for value in overload.__globals__.values():
        if isinstance(value, LibEntry):
            names = tuple(p.name for p in value.jit_function.params)
            if names == _FAST_SIGNATURE:
                return value
            break
    _FAST_DISABLED = True
    return None


def _cached_launch(grad_output, tensor1, tensor2, value, grad_tensor1, grad_tensor2):
    """Launch the compiled fused kernel with a single positional argument list."""
    numel = grad_output.numel()
    device_index = grad_output.device.index
    if device_index is not None and device_index != torch_device_fn.current_device():
        return False
    # val0 is compiled with the scalar's type, so an int value and a float
    # value need separate plans. Keep the value itself for int/bool so
    # specialized integer constants cannot be reused.
    scalar_key = (
        type(value),
        value if isinstance(value, (bool, int)) else None,
    )
    key = (
        numel,
        grad_output.dtype,
        device_index,
        scalar_key,
        (
            grad_output.data_ptr() % 16,
            tensor1.data_ptr() % 16,
            tensor2.data_ptr() % 16,
            grad_tensor1.data_ptr() % 16,
            grad_tensor2.data_ptr() % 16,
        ),
    )
    plan = _FAST_PLANS.get(key)
    if plan is None:
        try:
            libentry = _fast_libentry()
            if libentry is None:
                return False
            num_ctas, tiles_per_cta, tile_size, one_tile_per_cta, num_warps = (
                _fast_geometry(numel)
            )
            args = (
                grad_output,
                tensor1,
                tensor2,
                value,
                grad_tensor1,
                grad_tensor2,
                1,
                1,
                1,
                1,
                1,
                numel,
                numel,
                tiles_per_cta,
                tile_size,
                one_tile_per_cta,
                False,
                False,
                False,
            )
            # LibEntry.run(..., warmup=False) already launched the kernel on
            # this cache miss, so return after caching the plan instead of
            # invoking the runner a second time.
            kernel, _ = libentry.run(
                *args,
                grid=(num_ctas, 1, 1),
                warmup=False,
                num_warps=num_warps,
                buffer_size_limit=4096,
                isCloseVectorization=False,
                unroll_num=16,
            )
            plan = (kernel[(num_ctas, 1, 1)], args[6:])
            _FAST_PLANS[key] = plan
            return True
        except Exception:
            # Fall back to the generated wrapper if the Triton/LibEntry launch
            # internals change; the wrapper is the reference path.
            global _FAST_DISABLED
            _FAST_DISABLED = True
            return False
    runner, tail = plan
    runner(
        grad_output,
        tensor1,
        tensor2,
        value,
        grad_tensor1,
        grad_tensor2,
        *tail,
    )
    return True


def addcmul_backward(grad_output, tensor1, tensor2, value=1.0):
    """Return all three addcmul gradients from one fused Triton launch.

    ``grad_self`` is exactly ``grad_output`` (as in ATen's formula), so it is
    returned as-is instead of being copied by the kernel; only the two scaled
    gradients are materialized by the single fused launch.
    """
    logger.debug("GEMS_KUNLUNXIN ADDCMUL_BACKWARD")
    grad_tensor1 = torch.empty_like(grad_output)
    grad_tensor2 = torch.empty_like(grad_output)
    numel = grad_output.numel()
    if (
        numel > 0
        and grad_output.shape == tensor1.shape == tensor2.shape
        and grad_output.dtype == tensor1.dtype == tensor2.dtype
        and grad_output.is_contiguous()
        and tensor1.is_contiguous()
        and tensor2.is_contiguous()
        and _cached_launch(
            grad_output,
            tensor1,
            tensor2,
            value,
            grad_tensor1,
            grad_tensor2,
        )
    ):
        return grad_output, grad_tensor1, grad_tensor2
    addcmul_backward_kernel(
        grad_output,
        tensor1,
        tensor2,
        value,
        out0=grad_tensor1,
        out1=grad_tensor2,
    )
    return grad_output, grad_tensor1, grad_tensor2
