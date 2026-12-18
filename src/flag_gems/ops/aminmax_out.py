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

import flag_gems

logger = logging.getLogger(__name__)


def _reject_bad_dim(inp, dim):
    """Match ATen: a dim outside ``[-rank, rank)`` is an error.

    ``dim=None`` reduces the whole tensor, including a scalar. A real dim on a
    scalar, or any axis past the rank, is rejected here so the kernel is not
    the first place the failure shows up.
    """
    if dim is None:
        return
    dims = [dim] if isinstance(dim, int) else list(dim)
    rank = inp.ndim
    if rank == 0 or any(axis < -rank or axis >= rank for axis in dims):
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )


def _output_shape(inp, dim, keepdim):
    """Result shape of ``aminmax`` for ``dim`` / ``keepdim``.

    ``aten::aminmax.out`` hands us tensors already in this shape. The shared
    kernel, when reducing along ``dim`` with ``keepdim=False``, writes the
    unsqueezed layout and squeezes afterwards, so the wrapper views the
    caller's storage back to that layout.
    """
    # ``dim=None`` reduces the whole tensor to a scalar. ATen ignores
    # ``keepdim`` on that path; only a real ``dim`` keeps singleton axes.
    if dim is None:
        return ()
    dims = [dim] if isinstance(dim, int) else list(dim)
    rank = inp.ndim
    reduced = {d % rank for d in dims}
    shape = [1 if i in reduced else size for i, size in enumerate(inp.shape)]
    if keepdim:
        return tuple(shape)
    return tuple(size for i, size in enumerate(shape) if i not in reduced)


def _keepdim_view(tensor, dim, rank):
    """View a squeezed result as the keepdim layout the kernel writes."""
    dims = [dim] if isinstance(dim, int) else list(dim)
    shape = list(tensor.shape)
    for axis in sorted({d % rank for d in dims}):
        shape.insert(axis, 1)
    return tensor.view(shape)


def aminmax_out(self, dim=None, keepdim=False, *, min, max):
    """``aten::aminmax.out(self, *, dim, keepdim, min, max)``.

    Thin wrapper around ``aminmax``. The functional entry allocates both
    results; this one writes them into the supplied tensors. ``min`` and
    ``max`` are the schema names, so the dispatcher can pass them by keyword.
    """
    logger.debug("GEMS AMINMAX_OUT")
    _reject_bad_dim(self, dim)
    if min.dtype != self.dtype or max.dtype != self.dtype:
        raise RuntimeError(
            f"aminmax.out: expected dtype {self.dtype}, got min {min.dtype}, max {max.dtype}"
        )
    if min.device != self.device or max.device != self.device:
        raise RuntimeError("aminmax.out: expected all tensors on the same device")

    expected = _output_shape(self, dim, keepdim)
    if tuple(min.shape) != expected:
        min.resize_(expected)
    if tuple(max.shape) != expected:
        max.resize_(expected)

    if dim is not None and not keepdim:
        stored_min = _keepdim_view(min, dim, self.ndim)
        stored_max = _keepdim_view(max, dim, self.ndim)
    else:
        stored_min, stored_max = min, max
    flag_gems.aminmax(self, dim=dim, keepdim=keepdim, out=(stored_min, stored_max))
    return min, max
