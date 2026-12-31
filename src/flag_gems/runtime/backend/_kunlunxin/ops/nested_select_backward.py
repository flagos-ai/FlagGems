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

"""Kunlunxin override of ``_nested_select_backward``.

Differences from the generic implementation:

* The component offsets are read *on device* inside the kernel instead of
  being synced to the host with ``.item()`` before launch, so the operator
  does not round-trip to the host per call.
* The output is zero-initialised and the kernel scatters only the selected
  component, using a single range predicate on the linear element offset.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _nested_select_backward_kernel(
    grad_ptr,
    out_ptr,
    offsets_ptr,
    index,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)

    # Component boundaries, read on device: no host synchronization.
    start = tl.load(offsets_ptr + index).to(tl.int64)
    end = tl.load(offsets_ptr + index + 1).to(tl.int64)

    span = (end - start) * n_cols
    mask = offs < span

    val = tl.load(grad_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + start * n_cols + offs, val, mask=mask)


def nested_select_backward(grad, self, dim, index):
    """Backward for ``torch.nested.nested_tensor.select(dim, index)``.

    Scatters ``grad`` (the gradient of the selected component) into the
    ``index``-th component of a zero buffer with the same nested structure
    as ``self``. Only the batch dimension (``dim == 0``) is reachable from
    PyTorch autograd.
    """
    logger.debug("GEMS_KUNLUNXIN NESTED_SELECT_BACKWARD")
    if not self.is_nested:
        raise ValueError(
            "_nested_select_backward expects `self` to be a nested tensor."
        )

    ndim = self.dim()
    if dim < 0:
        dim += ndim
    if dim != 0:
        raise NotImplementedError(
            f"_nested_select_backward only supports dim == 0, got dim == {dim}."
        )

    buffer = self.values().contiguous()
    offsets = self.offsets().contiguous()
    num_components = offsets.numel() - 1
    if index < 0:
        index += num_components

    grad = grad.contiguous()
    n_cols = buffer.shape[-1] if buffer.dim() > 1 else 1

    out = torch.zeros(buffer.shape, dtype=grad.dtype, device=grad.device)
    total_grad = grad.numel()
    if total_grad > 0:
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(total_grad, BLOCK_SIZE),)
        _nested_select_backward_kernel[grid](
            grad,
            out,
            offsets,
            index,
            n_cols,
            BLOCK_SIZE=BLOCK_SIZE,
        )

    from flag_gems.ops import _nested_view_from_jagged

    return _nested_view_from_jagged(out, offsets, out, ragged_idx=1)


def _nested_select_backward(grad, self, dim, index):
    warnings.warn(
        "_nested_select_backward is deprecated and will be removed in a future release; "
        "use nested_select_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return nested_select_backward(grad, self, dim, index)
