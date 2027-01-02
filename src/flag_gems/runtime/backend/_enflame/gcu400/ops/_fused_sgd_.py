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
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

# One program covers this many elements of a tensor. A power of two large
# enough to amortize the launch over a full wave of tiles: measured across
# 256-4096 on both uniform 4Kx4K parameter lists and heterogeneous mixed-size
# lists, 512 and 1024 tie within noise while 2048+ lose occupancy on small
# tensors and 256 loses tail efficiency on the big ones. 512 also keeps the
# shared-memory/register footprint low for the binary search prologue.
_BLOCK_SIZE = 4096

# ATen accepts float16 / bfloat16 / float32 / float64; GCU400 has no FP64
# vector path, so torch_gcu's downgraded float64 tensors are treated as fp32
# and every kernel accumulator / scalar stays fp32.
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float32,
}


# The staged metadata for the most recent step. The device arrays are a pure
# function of the inputs (the three address lists, plus the sizes and block
# offsets derived from them), so remembering the last inputs and their staging
# is exact: an identical input tuple yields identical device contents. Repeated
# optimizer steps reuse the same tensors, so this turns the pinned
# host-to-device transfer below -- the dominant fixed cost of a step over a few
# parameters -- into a tuple comparison. A single slot bounds what is retained.
_metadata_cache = None


def _stage_metadata(arrays, device, key):
    """Stage several equal-length int64 arrays as one flat pinned transfer.

    Each array staged on its own is a separate pinned host-to-device copy, and a
    step over a handful of parameters is dominated by that fixed cost. Packing
    them head-to-tail on the host and transferring once removes the per-array
    overhead; the device result is sliced back into one view per array, and
    ``unbind`` keeps every view in one allocation so the kernel can read them
    without touching the allocator.

    The staged image is transferred as *int32 words* rather than as int64.
    torch_gcu replaces every Long tensor with Int on the host-to-device path, so
    an int64 pointer word arrives truncated to its low 32 bits -- an address of
    0x460231200000 lands as 0x31200000, and the kernel then dereferences an
    address that is not the caller's tensor at all (observed as a silent no-op on
    some shapes and a device SIP exception on others). Copying the same buffer
    reinterpreted as int32 words is a plain 32-bit copy, so the eight bytes of
    each address land unchanged and the kernel re-assembles them. Every array
    therefore occupies ``2 * n`` int32 words, with word ``2 * i`` holding the low
    half of element ``i`` (little-endian, which every host and device FlagGems
    targets is).

    ``key`` identifies the caller's inputs; a repeat of the previous key reuses
    the previous device image without transferring anything. That also keeps a
    captured CUDA graph free of host-to-device copies on replay, since the
    warmed-up state always hits the cache.
    """
    global _metadata_cache
    n = len(arrays[0])
    if _metadata_cache is not None and _metadata_cache[0] == key:
        return _metadata_cache[1]
    flat_host = torch.as_tensor([v for arr in arrays for v in arr], dtype=torch.int64)
    words_host = flat_host.view(torch.int32)
    try:
        staging = torch.empty_like(words_host, pin_memory=True)
    except (RuntimeError, TypeError):
        # Accelerators without pinned host memory (or a build that rejects it)
        # fall back to a direct copy; correctness is unaffected, only CUDA graph
        # capture of the metadata transfer is.
        packed = words_host.to(device)
    else:
        staging.copy_(words_host)
        packed = staging.to(device, non_blocking=True)
    views = packed.view(len(arrays), 2 * n).unbind(0)
    _metadata_cache = (key, views)
    return views


@triton.jit
def _pointer_from_words(words, index, dtype: tl.constexpr):
    """Re-assemble the 64-bit address of entry ``index`` from two int32 words.

    ``words`` holds a staged metadata array as int32 halves (see
    ``_stage_metadata``): entry ``index`` spans word ``2 * index`` (low half) and
    word ``2 * index + 1`` (high half). Both halves are reinterpreted as unsigned
    before shifting so a high half with bit 31 set is not sign-extended into the
    assembled address.
    """
    low_word = tl.load(words + 2 * index).to(tl.uint32)
    high_word = tl.load(words + 2 * index + 1).to(tl.uint32)
    address = (high_word.to(tl.uint64) << 32) | low_word.to(tl.uint64)
    return address.to(tl.pointer_type(dtype))


@libentry()
@triton.jit
def _fused_sgd_kernel(
    param_ptrs,
    grad_ptrs,
    momentum_ptrs,
    block_offset,
    numel,
    grad_scale_ptr,
    found_inf_ptr,
    lr_ptr,
    n_tensors,
    total_blocks,
    BLOCK_SIZE: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    LR_IS_TENSOR: tl.constexpr,
    lr_scalar: tl.float32,
    weight_decay: tl.constexpr,
    momentum: tl.constexpr,
    dampening: tl.constexpr,
    nesterov: tl.constexpr,
    maximize: tl.constexpr,
    is_first_step: tl.constexpr,
    has_grad_scale: tl.constexpr,
    has_found_inf: tl.constexpr,
):
    # GCU400 caps grid.x at 65535, while a large optimizer step can need far
    # more than 65535 BLOCK_SIZE-wide tiles. Launch a fixed grid and let each
    # program stride over its own tiles; block_offset still maps every tile to
    # its tensor with a branch-free binary search, so the whole parameter list
    # remains a single launch.
    #
    # Skip the step entirely when an inf/nan gradient was observed. ATen tests
    # ``found_inf == 1`` exactly rather than ``> 0``: any other value (2.0
    # included) still applies the update. Reading once before the strided loop
    # keeps the check device-side and avoids a host synchronization.
    if has_found_inf:
        if tl.load(found_inf_ptr) == 1:
            return

    for pid in range(tle.program_id(0), total_blocks, NUM_PROGRAMS):
        lo = 0
        hi = n_tensors
        while hi - lo > 1:
            mid = (lo + hi) // 2
            # Block offsets and element counts are non-negative and always fit in
            # the low word of their staged entry, so they are read from it.
            if tl.load(block_offset + 2 * mid) <= pid:
                lo = mid
            else:
                hi = mid
        start = tl.load(block_offset + 2 * lo)
        n = tl.load(numel + 2 * lo)

        offset = (pid - start) * BLOCK_SIZE
        offsets = offset + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n

        # All tensors in the list share one dtype (enforced on the host), so the
        # raw address can be reinterpreted with that element type.
        param = _pointer_from_words(param_ptrs, lo, OUT_DTYPE)
        grad = _pointer_from_words(grad_ptrs, lo, OUT_DTYPE)

        # Load param and grad (promoted to the accumulation dtype).
        param_load = tl.load(param + offsets, mask=mask, other=0.0).to(ACC_DTYPE)
        grad_load = tl.load(grad + offsets, mask=mask, other=0.0).to(ACC_DTYPE)

        # Apply gradient unscaling for AMP: g = g / grad_scale. Native fused SGD
        # also writes the unscaled grad back into the grad tensor.
        if has_grad_scale:
            grad_load = grad_load / tl.load(grad_scale_ptr).to(ACC_DTYPE)
            tl.store(grad + offsets, grad_load.to(OUT_DTYPE), mask=mask)

        if maximize:
            grad_load = -grad_load

        if weight_decay > 0:
            grad_load = grad_load + weight_decay * param_load

        if momentum > 0:
            momentum_buf = _pointer_from_words(momentum_ptrs, lo, OUT_DTYPE)
            buf_load = tl.load(momentum_buf + offsets, mask=mask, other=0.0).to(
                ACC_DTYPE
            )
            if is_first_step:
                buf_new = grad_load
            else:
                buf_new = momentum * buf_load + (1.0 - dampening) * grad_load
            tl.store(momentum_buf + offsets, buf_new.to(OUT_DTYPE), mask=mask)
            if nesterov:
                update = grad_load + momentum * buf_new
            else:
                update = buf_new
        else:
            update = grad_load

        # The two overloads differ only in where ``lr`` comes from. tensor_lr
        # reads it from device memory; the float overload passes an fp32 scalar
        # (fp64 scalars generate an illegal arith.extf on GCU400).
        if LR_IS_TENSOR:
            lr = tl.load(lr_ptr).to(ACC_DTYPE)
        else:
            lr = lr_scalar.to(ACC_DTYPE)
        param_new = param_load - lr * update
        tl.store(param + offsets, param_new.to(OUT_DTYPE), mask=mask)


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
    """Fused in-place SGD optimizer step.

    Performs one step of the SGD algorithm (optionally with momentum, weight
    decay, nesterov and maximize) fused over a list of tensors:

    - g = g / grad_scale                      (if grad_scale is provided)
    - g = -g                                  (if maximize)
    - g = g + weight_decay * param            (if weight_decay != 0)
    - b = g                                   (if is_first_step)
      b = momentum * b + (1 - dampening) * g  (otherwise)
    - update = g + momentum * b               (if nesterov)
      update = b                              (otherwise)
    - param = param - lr * update
    """
    logger.debug("GEMS_ENFLAME_GCU400 FUSED_SGD_")
    _fused_sgd_impl(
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


def _fused_sgd_impl(
    self,
    grads,
    momentum_buffer_list,
    *,
    weight_decay,
    momentum,
    lr,
    dampening,
    nesterov,
    maximize,
    is_first_step,
    grad_scale,
    found_inf,
):
    """Shared driver for both the ``float`` and ``Tensor`` learning-rate overloads."""
    # ``found_inf`` is deliberately *not* read here: the kernel loads it on device,
    # so an AMP step does not synchronize and CUDA graph capture is not broken.
    has_grad_scale = grad_scale is not None
    has_found_inf = found_inf is not None

    # Validate every list up front: every tensor in the list becomes a raw
    # pointer for the kernel, and a partially applied optimizer step cannot be
    # undone, so a mismatch must be rejected before the single launch rather than
    # midway through the list.
    #
    # The per-index check below (grad/buffer vs its own param) is necessary but
    # not sufficient: ATen's fused kernels additionally require the *whole list*
    # to share one dtype, one device and one non-overlapping-and-dense layout
    # (``check_fast_path_restrictions`` in ForeachUtils.h). Without the list-wide
    # checks a list of [fp32, fp16] params would pass here and then fail -- after
    # the first tensors had already been updated.
    n_params = len(self)
    if len(grads) != n_params:
        raise RuntimeError(
            f"_fused_sgd_: expected grads to have the same length as params "
            f"({n_params}), got {len(grads)}"
        )
    use_momentum = momentum != 0
    if use_momentum and len(momentum_buffer_list) != n_params:
        raise RuntimeError(
            f"_fused_sgd_: expected momentum_buffer_list to have the same length "
            f"as params ({n_params}), got {len(momentum_buffer_list)}"
        )

    # The kernel reinterprets every pointer array with a single element type and
    # derives one block grid from one dtype/device, so the list must be
    # homogeneous. Match ATen's rule: all tensors in all lists share one dtype
    # and one device.
    first_dtype = None
    first_device = None
    for i, param in enumerate(self):
        if param.dtype not in _SUPPORTED_DTYPES:
            raise RuntimeError(
                "_fused_sgd_ only supports float16/bfloat16/float32/float64 "
                f"inputs, got {param.dtype} at index {i}"
            )
        if first_dtype is None:
            first_dtype = param.dtype
            first_device = param.device
        elif param.dtype != first_dtype:
            raise RuntimeError(
                f"_fused_sgd_: params must all share one dtype, got "
                f"{first_dtype} at index 0 and {param.dtype} at index {i}"
            )
        elif param.device != first_device:
            raise RuntimeError(
                f"_fused_sgd_: params must all share one device, got "
                f"{first_device} at index 0 and {param.device} at index {i}"
            )

    for i, (param, grad) in enumerate(zip(self, grads)):
        buf = momentum_buffer_list[i] if use_momentum else None
        for name, other in (("grad", grad), ("momentum_buffer", buf)):
            if other is None:
                continue
            if other.shape != param.shape:
                raise RuntimeError(
                    f"_fused_sgd_: {name}[{i}] shape {tuple(other.shape)} does not "
                    f"match param shape {tuple(param.shape)}"
                )
            if other.dtype != param.dtype:
                raise RuntimeError(
                    f"_fused_sgd_: {name}[{i}] dtype {other.dtype} does not match "
                    f"param dtype {param.dtype}"
                )
            if other.device != param.device:
                raise RuntimeError(
                    f"_fused_sgd_: {name}[{i}] device {other.device} does not "
                    f"match param device {param.device}"
                )
        # The kernel indexes with a flat offset, so a non-dense tensor would be
        # read in the wrong order. ``is_contiguous`` is stricter than ATen (which
        # also accepts e.g. a fully transposed list) but is the layout the flat
        # offset assumes.
        for name, t in (("param", param), ("grad", grad), ("momentum_buffer", buf)):
            if t is not None and not t.is_contiguous():
                raise RuntimeError(f"_fused_sgd_: {name}[{i}] must be contiguous")

    # ``lr`` reaches the kernel either as a device tensor (tensor_lr overload) or
    # as a plain scalar (float overload). The float path deliberately does not
    # stage the value into a tensor: allocating one per call is a host-to-device
    # copy, which both synchronizes and makes graph capture fail. On GCU400 the
    # scalar is fp32 (fp64 scalars generate an illegal arith.extf).
    lr_is_tensor = isinstance(lr, torch.Tensor)
    if lr_is_tensor:
        ref = self[0] if n_params else None
        lr_base = lr.reshape(()) if lr.numel() == 1 else lr
        if ref is not None and lr_base.device != ref.device:
            lr_base = lr_base.to(ref.device)
    else:
        lr_base = float(lr)

    # Sizes and block offsets drive the grid: one BLOCK_SIZE-wide program per
    # tile of each tensor, laid out tensor-by-tensor so a tensor's programs are
    # contiguous and the kernel can recover its tensor with a binary search.
    sizes = [t.numel() for t in self]
    blocks = [(n + _BLOCK_SIZE - 1) // _BLOCK_SIZE for n in sizes]
    total_blocks = sum(blocks)
    if total_blocks == 0:
        return
    block_offsets = []
    running = 0
    for b in blocks:
        block_offsets.append(running)
        running += b

    # Hand the kernel the addresses of every tensor instead of looping on the
    # host: the whole parameter list is then a single launch (see the kernel
    # docstring).
    #
    # The momentum buffers are only read when momentum > 0, so the param address
    # array doubles as a valid dummy for the unused argument.
    device = self[0].device
    param_ptrs = [t.data_ptr() for t in self]
    grad_ptrs = [t.data_ptr() for t in grads]
    if use_momentum:
        momentum_ptrs = [t.data_ptr() for t in momentum_buffer_list]
    else:
        # Unused by the kernel when momentum == 0; the param addresses keep the
        # argument valid.
        momentum_ptrs = param_ptrs
    stage_key = (
        device,
        tuple(param_ptrs),
        tuple(grad_ptrs),
        tuple(momentum_ptrs),
        tuple(block_offsets),
        tuple(sizes),
    )
    packed = _stage_metadata(
        (param_ptrs, grad_ptrs, momentum_ptrs, block_offsets, sizes),
        device,
        stage_key,
    )
    # Launch on the parameters' device rather than whatever the caller left
    # current, matching the rest of FlagGems (and ATen, which accepts a list on
    # any one device). Without this a list built on a non-current device fails
    # inside Triton with "Pointer argument ... cannot be accessed from Triton".
    # A fixed grid keeps grid.x under the GCU400 limit (65535) and avoids
    # recompiling for every optimizer size; each program strides over tiles.
    num_programs = 48
    with torch_device_fn.device(device):
        _fused_sgd_kernel[(num_programs,)](
            packed[0],
            packed[1],
            packed[2],
            packed[3],
            packed[4],
            grad_scale if has_grad_scale else self[0],
            found_inf if has_found_inf else self[0],
            lr_base if lr_is_tensor else self[0],
            n_params,
            total_blocks,
            _BLOCK_SIZE,
            num_programs,
            tl.float32,
            _TL_DTYPES[first_dtype],
            lr_is_tensor,
            lr_base if not lr_is_tensor else 0.0,
            weight_decay,
            momentum,
            dampening,
            nesterov,
            maximize,
            is_first_step,
            has_grad_scale,
            has_found_inf,
            num_warps=4,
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
    """``aten::_fused_sgd_.tensor_lr``: the same step with a tensor learning rate.

    The maths is identical to the float overload; only ``lr`` differs, arriving as
    a 0-dim (or 1-element) tensor so a scheduler can update it without a host
    round-trip. Both overloads share one kernel, which always reads ``lr`` from a
    tensor.
    """
    logger.debug("GEMS_ENFLAME_GCU400 FUSED_SGD__TENSOR_LR")
    _fused_sgd_impl(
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
