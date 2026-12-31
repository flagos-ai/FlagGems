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

import ctypes
import logging
import os
import threading
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.ops.embedding_bag import (
    _HAS_OVERFLOW_OPTION,
    _embedding_bag_forward_kernel,
    _embedding_bag_impl,
    _raise_validation_error,
    _validation_block,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_forward_kernel = libentry(cache_binding=True)(
    _embedding_bag_forward_kernel.jit_function
)

# The forward-only entry launches the shared kernel with fixed constexpr
# options. Rebuilding the LibEntry specialization key for the 39-argument
# kernel costs ~0.1 ms of host time per call on the PPU host CPU, which is
# larger than the kernel itself for the benchmark shapes. Keep the compiled
# runner for each specialization (pointer alignment, dtype, constexpr values
# and grid) and call it directly once Triton has built it.
_FORWARD_CONSTEXPR_TAIL = tuple(
    (p.name, p.default) for p in _embedding_bag_forward_kernel.jit_function.params[24:]
)
_fast_launches = {}


def _forward_only_fast(
    weight,
    indices,
    offsets,
    mode,
    per_sample_weights,
    include_last_offset,
    padding_idx,
):
    """Host fast path for the tiled ``_embedding_bag_forward_only`` launch.

    Performs the same validation as ``_embedding_bag_impl`` and returns
    ``None`` when the call does not take the regular tiled specialization so
    the shared implementation handles it.
    """
    if weight.ndim != 2 or indices.ndim != 1 or offsets.ndim != 1:
        raise RuntimeError("weight must be 2D and indices and offsets must be 1D")
    if weight.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError(
            "weight must have float16, bfloat16, float32 or float64 dtype"
        )
    if indices.dtype not in (torch.int32, torch.int64) or offsets.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise RuntimeError("indices and offsets must have int32 or int64 dtype")
    if indices.device != weight.device or offsets.device != weight.device:
        raise RuntimeError("weight, indices and offsets must be on the same device")
    if mode not in (0, 1, 2):
        raise RuntimeError("mode must be 0 (sum), 1 (mean), or 2 (max)")
    if per_sample_weights is not None:
        if mode != 0:
            raise RuntimeError("per_sample_weights is only supported for mode='sum'")
        if (
            per_sample_weights.ndim != 1
            or per_sample_weights.numel() != indices.numel()
        ):
            raise RuntimeError(
                "per_sample_weights must be 1D with the same size as indices"
            )
        if (
            per_sample_weights.device != weight.device
            or per_sample_weights.dtype != weight.dtype
        ):
            raise RuntimeError(
                "per_sample_weights must have the same device and dtype as weight"
            )
    n, o = indices.numel(), offsets.numel()
    v, d = weight.shape
    if padding_idx != -1:
        if padding_idx < -v or padding_idx >= v:
            raise RuntimeError("padding_idx must be within the number of embeddings")
        if padding_idx < 0:
            padding_idx += v
    if include_last_offset and o == 0:
        raise RuntimeError("include_last_offset requires at least one offset")
    bags = o - int(include_last_offset)
    if bags == 0 and n != 0:
        raise RuntimeError("nonempty indices require at least one bag")
    if o == 0 or bags <= 0 or not (0 < d <= 1024 and 0 < v < 2**31):
        return None
    if bags > 1024 or n != bags * (n // bags):
        return None
    average = n // bags
    if average <= 0 or average > 64 or average != triton.next_power_of_2(average):
        return None
    stride_w0, stride_w1 = weight.stride(0), weight.stride(1)
    stride_i, stride_o = indices.stride(0), offsets.stride(0)
    stride_p = per_sample_weights.stride(0) if per_sample_weights is not None else 0
    if (v - 1) * stride_w0 + (d - 1) * stride_w1 >= 2**31:
        return None
    if n * stride_i >= 2**31 or o * stride_o >= 2**31:
        return None
    if per_sample_weights is not None and n * stride_p >= 2**31:
        return None
    if 0 < bags < 64 and d <= 64 and average <= 8:
        block_l = average
        block_d = max(4, triton.next_power_of_2(d) // 4)
        num_warps = 2
    else:
        block_l = min(32, average)
        block_d = min(512 if average <= 8 else 128, triton.next_power_of_2(d))
        num_warps = 4
    index_block = average
    dim_tiles = (d + block_d - 1) // block_d
    grid = (min(max(bags * dim_tiles, 1), 65535),)
    search_steps = bags.bit_length() if bags > 1 else 0
    has_per_sample = per_sample_weights is not None
    psw_align = per_sample_weights.data_ptr() % 16 == 0 if has_per_sample else True
    index_dtype = (
        torch.int64 if torch.int64 in (indices.dtype, offsets.dtype) else torch.int32
    )
    out = torch.empty((bags, d), device=weight.device, dtype=weight.dtype)
    offset2bag = torch.empty((n,), device=weight.device, dtype=index_dtype)
    bag_size = torch.empty((o,), device=weight.device, dtype=index_dtype)
    max_indices = torch.empty(
        (bags, d) if mode == 2 else (0,), device=weight.device, dtype=index_dtype
    )
    key = (
        weight.dtype,
        weight.data_ptr() % 16 == 0,
        indices.dtype,
        indices.data_ptr() % 16 == 0,
        offsets.dtype,
        offsets.data_ptr() % 16 == 0,
        has_per_sample,
        psw_align,
        out.data_ptr() % 16 == 0,
        offset2bag.data_ptr() % 16 == 0,
        bag_size.data_ptr() % 16 == 0,
        max_indices.data_ptr() % 16 == 0,
        n,
        o,
        bags,
        d,
        v,
        stride_w0,
        stride_w1,
        stride_i,
        stride_o,
        stride_p,
        padding_idx,
        mode,
        block_l,
        block_d,
        index_block,
        num_warps,
        search_steps,
        grid,
    )
    pid = os.getpid()
    plan = _fast_launches.get(key)
    with torch_device_fn.device(weight.device):
        if plan is not None and plan[0] == pid:
            runner, suffix = plan[1], plan[2]
        else:
            kwargs = {
                "ascend_abi": False,
                "bag_size_b": False,
                "search_steps": search_steps,
                "index_block": index_block,
                "async_assert": True,
                "serial_max": False,
                "key_max": mode == 2,
                "reciprocal_mean": mode == 1,
                "tiled": True,
                "regular_tile": True,
                "debug": True,
                "num_warps": num_warps,
            }
            if _HAS_OVERFLOW_OPTION:
                kwargs["sanitize_overflow"] = False
            result = _forward_kernel[grid](
                weight,
                indices,
                offsets,
                per_sample_weights,
                out,
                offset2bag,
                bag_size,
                max_indices,
                None,
                n,
                o,
                bags,
                d,
                v,
                stride_w0,
                stride_w1,
                stride_i,
                stride_o,
                stride_p,
                padding_idx,
                mode,
                has_per_sample,
                block_l,
                block_d,
                **kwargs,
            )
            kernel = result[0] if isinstance(result, tuple) else result
            suffix = tuple(
                kwargs.get(name, default) for name, default in _FORWARD_CONSTEXPR_TAIL
            )
            runner = kernel[(grid[0], 1, 1)]
            _fast_launches[key] = (pid, runner, suffix)
            return out, offset2bag, bag_size, max_indices
        runner(
            weight,
            indices,
            offsets,
            per_sample_weights,
            out,
            offset2bag,
            bag_size,
            max_indices,
            None,
            n,
            o,
            bags,
            d,
            v,
            stride_w0,
            stride_w1,
            stride_i,
            stride_o,
            stride_p,
            padding_idx,
            mode,
            has_per_sample,
            block_l,
            block_d,
            *suffix,
        )
    return out, offset2bag, bag_size, max_indices


@libentry(cache_binding=True)
@triton.jit
def _validate_input_blocks(
    indices,
    offsets,
    flags,
    n: tl.constexpr,
    o: tl.constexpr,
    v: tl.constexpr,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    last: tl.constexpr,
    block_size: tl.constexpr,
):
    block = tl.program_id(0)
    code = _validation_block(
        indices, offsets, block, n, o, v, stride_i, stride_o, last, block_size
    )
    # The completion event orders host reads. Valid blocks generate no
    # device-to-host writes, and each failing block owns a separate byte.
    if code != 0:
        tl.store(flags + block, code)


_validation_cache = threading.local()


class _InputValidation:
    """Check the input values on the calling stream and preserve recoverable errors."""

    slot = None

    def start(self, indices, offsets, rows, include_last):
        if torch_device_fn.is_current_stream_capturing():
            raise RuntimeError(
                "embedding_bag: host validation does not support graph capture"
            )
        n, o = indices.numel(), offsets.numel()
        size = min(256, triton.next_power_of_2(max(n, o)))
        blocks = triton.cdiv(max(n, o), size)
        slots = getattr(_validation_cache, "slots", None)
        if slots is None:
            slots = _validation_cache.slots = {}
        key = indices.device, blocks
        slot = slots.pop(key, None)
        if slot is None:
            flags = torch.zeros(
                blocks, device="cpu", dtype=torch.uint8, pin_memory=True
            )
            words = (ctypes.c_uint8 * blocks).from_address(flags.data_ptr())
            slot = flags, words, bytes(blocks), torch_device_fn.Event()
        flags, _, _, event = slot
        try:
            _validate_input_blocks[(blocks,)](
                indices,
                offsets,
                flags,
                n,
                o,
                rows,
                indices.stride(0),
                offsets.stride(0),
                include_last,
                size,
                num_warps=1 if size <= 128 else 4,
            )
            event.record()
        except BaseException:
            torch_device_fn.current_stream(indices.device).synchronize()
            raise
        self.slot = slot
        self.key = key
        self.slots = slots

    def finish(self):
        if self.slot is None:
            return
        _, words, zeros, event = self.slot
        try:
            for _ in range(8192):
                if event.query():
                    break
            else:
                event.synchronize()
        except BaseException:
            event.synchronize()
            raise
        if bytes(words) == zeros:
            # Valid blocks never write the mailbox. Reuse zeroed storage only
            # after the event has completed; the next call rechecks all inputs.
            self.slots[self.key] = self.slot
            return
        code = 0
        for word in words:
            code |= word
        _raise_validation_error(code)


def _embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_THEAD _EMBEDDING_BAG")
    validation = _InputValidation()
    try:
        result = _embedding_bag_impl(
            weight,
            indices,
            offsets,
            scale_grad_by_freq,
            mode,
            sparse,
            per_sample_weights,
            include_last_offset,
            padding_idx,
            _kernel=_forward_kernel,
            _tiled=True,
            _validate_tiled=validation.start,
            _launch_kwargs={"regular_tile": True, "reciprocal_mean": mode == 1},
        )
    finally:
        validation.finish()
    return result


def embedding_bag_forward_only(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_THEAD EMBEDDING_BAG_FORWARD_ONLY")
    fast = _forward_only_fast(
        weight,
        indices,
        offsets,
        mode,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )
    if fast is not None:
        return fast
    bags = offsets.numel() - int(include_last_offset)
    dim = weight.shape[1] if weight.ndim == 2 else 0
    average = indices.numel() // max(bags, 1)
    tile_config = None
    if 0 < bags < 64 and 0 < dim <= 64 and 0 < average <= 8:
        # More feature tiles keep the small bag grids from underfilling the PPU.
        tile_config = (average, max(4, triton.next_power_of_2(dim) // 4), 2)
    # CUDA ATen on PPU reports invalid device data through stream assertions.
    # Keep the checks in the reduction launch and let valid calls return
    # without waiting for a host-visible error flag.
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        forward_only=True,
        _kernel=_forward_kernel,
        _tiled=True,
        _tile_config=tile_config,
        _async_assert=True,
        _launch_kwargs={"regular_tile": True, "reciprocal_mean": mode == 1},
    )


def _embedding_bag_forward_only(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    warnings.warn(
        "_embedding_bag_forward_only is deprecated "
        "and will be removed in a future release; "
        "use embedding_bag_forward_only instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return embedding_bag_forward_only(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )
