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

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.complex_views import real_view
from flag_gems.utils.shape_utils import volume

device_ = device
logger = logging.getLogger(__name__)

_BLOCK_SIZE = 1024


def _zeros_grid(n_elements):
    """Launch grid for the flat zeroing kernel, capped at the program budget.

    The number of blocks follows ``numel`` linearly, so on backends that limit
    a single grid dimension the launch can be rejected for large tensors
    (Hygon fails once gridX reaches 2**24, see Issue #8848). Cap the grid at
    the vendor program budget ``pointwise_dynamic`` already honours;
    ``zeros_kernel`` zeroes the remaining blocks with a grid-stride loop.
    """
    n_blocks = triton.cdiv(n_elements, _BLOCK_SIZE)
    max_programs = get_codegen_config().max_grid_size[0]
    return (min(n_blocks, max_programs),)


@triton.jit
def zeros_kernel(
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    num_programs = ext.num_programs(axis=0)
    # Grid-stride loop over the blocks that were cut off by the capped grid.
    # Cast before dividing so tensors with more than INT32_MAX elements stay
    # addressable.
    n_blocks = tl.cdiv(tl.cast(n_elements, tl.int64), BLOCK_SIZE)
    for block_id in range(pid, n_blocks, num_programs):
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        tl.store(output_ptr + offsets, 0.0, mask=mask)


def zeros(size, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS ZEROS")
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.device(device_.name)

    out = torch.empty(size, device=device, dtype=dtype)
    N = volume(size)
    target, count = (real_view(out), 2 * N) if dtype.is_complex else (out, N)
    with torch_device_fn.device(device):
        zeros_kernel[_zeros_grid(count)](target, count, BLOCK_SIZE=_BLOCK_SIZE)
    return out


class ZeroFunction(torch.autograd.Function):
    """Autograd bridge for ``zero_``.

    ``_FULL_CONFIG`` registers this module's ``zero_`` at *both* the device key
    and the backend-specific Autograd key (``AutogradCUDA`` on NVIDIA; the same
    wiring ``gt_``/``ge_`` use).  The Autograd registration is what lets the
    Triton ``zero_backward`` kernel run: without it ATen's ``ZeroBackward0``
    owns the differentiable path and our backward is never reached.

    Two invariants follow from that wiring and are why ``zero_`` and not this
    Function does the guard and the version bump:

    * With a kernel registered at the Autograd key, ``ADInplaceOrView`` never
      runs (the Autograd key wins and does not fall back through it), so the
      "leaf Variable ... in an in-place operation" check has to happen before
      anything is written.  Doing it first also leaves the tensor's data
      untouched on rejection, which is what native does.
    * The version counter therefore advances exactly once, from ``mark_dirty``
      in the differentiable path and from the explicit ``increment_version``
      in the plain path.  Relying on ``ADInplaceOrView`` to bump it *in
      addition* to ``mark_dirty`` -- the previous wiring -- produced a delta of
      2 where native advances by 1.
    """

    @staticmethod
    def forward(ctx, self):
        # ``mark_dirty`` records the in-place write on the autograd node so the
        # double-backward / saved-tensor checks stay correct, and it advances
        # the version counter for this path.
        ctx.mark_dirty(self)
        # Toggling grad off keeps the launch itself from being recorded again;
        # the Triton kernel allocates nothing and does not recurse into zero_.
        with torch.no_grad():
            _zero_impl(self)
        return self

    @staticmethod
    def backward(ctx, grad_output):
        from flag_gems.ops.zero_backward import zero_backward

        return zero_backward(grad_output)


def _zero_impl(x: torch.Tensor) -> torch.Tensor:
    if not x.is_contiguous():
        # fill imports sum, which imports zero_; defer this dependency until
        # package initialization has finished.
        # `zeros_kernel` walks flat offsets 0..numel-1 from the view's data
        # pointer and ignores strides, so a non-contiguous view would be zeroed
        # outside its own memory and partly left untouched. Fall back to the
        # scalar fill, which writes through the tensor's strides (the same path
        # ATen's `zero_` uses) and needs no temporary buffer. See Issue #7115.
        # The generic `fill_scalar_` is called directly rather than through
        # `x.fill_(0)`: some vendor overrides of `fill_` still store flat
        # offsets and would reintroduce the same defect on a strided view.
        # The *private* ``_fill_scalar_`` is used rather than the public
        # ``fill_scalar_``: the public wrapper advances the version counter,
        # and this helper must stay a raw write so the single bump happens at
        # the one place the operator is entered (``ZeroFunction``'s
        # ``mark_dirty`` or ``zero_``'s ``increment_version``), matching
        # native's +1.
        #
        # Imported here rather than at module scope to keep
        # `zeros -> fill -> sum -> zeros` from closing at import time:
        # `fill` pulls in `sum` for its backward, and `sum.sum_out` calls
        # `zero_`.  At module scope this makes `import flag_gems` fail.
        from flag_gems.ops.fill import _fill_scalar_

        if x.dtype.is_complex:
            # The fill kernel has no complex dtype. Each real part is a strided
            # view of the same storage and writes where the complex element lies.
            for part in (x.real, x.imag):
                _fill_scalar_(part, 0)
        else:
            _fill_scalar_(x, 0)
        return x
    N = x.numel()
    if N == 0:
        return x
    target, count = (real_view(x), 2 * N) if x.dtype.is_complex else (x, N)
    with torch_device_fn.device(x.device):
        zeros_kernel[_zeros_grid(count)](target, count, BLOCK_SIZE=_BLOCK_SIZE)
    return x


def zero_(x: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS ZERO_")
    # Launch-planning tests call this with a metadata-only stand-in exposing
    # only dtype/device/numel/is_contiguous, so probe for ``requires_grad``
    # instead of assuming a real Tensor. A stand-in is never differentiable.
    if torch.is_grad_enabled() and getattr(x, "requires_grad", False):
        # Reject the calls native rejects *before* the kernel writes, so a
        # rejected call leaves the data bit-identical.  This Function is
        # registered at the Autograd key, so ADInplaceOrView does not run and
        # would not have raised for us (see ``ZeroFunction``).
        if x.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an "
                "in-place operation."
            )
        if x._base is not None and x._base.is_leaf:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used "
                "in an in-place operation."
            )
        return ZeroFunction.apply(x)
    # No autograd node is built on this path, so the write has to bump the
    # version counter itself.  The device-key registration means
    # ADInplaceOrView does not do it for us either, and bumping here is what
    # keeps the delta at native's +1 instead of the +2 that ``mark_dirty`` plus
    # an ``ADInplaceOrView`` bump produced.  Same probe as above: a
    # metadata-only stand-in has no version counter.
    _zero_impl(x)
    if isinstance(x, torch.Tensor):
        torch.autograd.graph.increment_version(x)
    return x


zero_.attaches_autograd = True
