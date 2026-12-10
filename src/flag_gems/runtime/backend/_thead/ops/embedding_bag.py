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
import threading

import torch
import triton
import triton.language as tl

from flag_gems.ops.embedding_bag import (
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
    logger.debug("GEMS_THEAD _EMBEDDING_BAG_FORWARD_ONLY")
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
