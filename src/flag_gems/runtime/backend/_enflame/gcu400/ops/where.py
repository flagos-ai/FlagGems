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

from ..utils.pointwise_dynamic import CodeGenConfig, pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(1, 2, "NO_OPMATH")],
    config=CodeGenConfig(8192, (48, 1, 1), 4, True, prefer_1d_tile=True),
)
@triton.jit
def where_inner(condition, self, other):
    return tl.where(condition, self, other)


def where_self_out(condition, self, other, out=None):
    logger.debug("GEMS_ENFLAME_GCU400 WHERE_SELF_OUT")
    result_type = torch.result_type(self, other)
    if out is not None:
        assert (
            out.dtype == result_type
        ), f"Expected out type to be {result_type}, but got {out.dtype}."

    c, a, b = list(
        map(
            lambda x: x if isinstance(x, torch.Tensor) else torch.tensor(x),
            (condition, self, other),
        )
    )

    if a.dtype != result_type:
        a = a.to(result_type)
    if b.dtype != result_type:
        b = b.to(result_type)

    devices = map(lambda x: x.device, (c, a, b))
    devices = list(filter(lambda k: k.type != "cpu", devices))

    assert len(devices), "CPU only. There seems a mistake to dispatch to here."

    device = devices[0]
    if c.device != device and c.ndim == 0:
        c = c.to(device)
    if a.device != device and a.ndim == 0:
        a = a.to(device)
    if b.device != device and b.ndim == 0:
        b = b.to(device)

    assert (
        len(set(devices)) == 1
    ), f"Expected all tensors to be on the same device, but found at least two devices, {devices}"
    assert (
        c.dtype == torch.bool
    ), f"where expected condition to be a boolean tensor, but got a tensor with dtype {condition.dtype}"

    if out is None:
        out_shape = torch.broadcast_shapes(c.shape, a.shape, b.shape)
        out = torch.empty(out_shape, dtype=result_type, device=device)

    # Workaround for a triton_gcu / GCU400 LLVM backend bug:
    # for single-element pointwise kernels, the compiler emits
    # `extract_vector_elt (v16i32 = bitcast v512i1)` for the boundary-check
    # mask, which the backend cannot select ("LLVM ERROR: Cannot select").
    # The triton kernel is therefore skipped for the single-element case.
    #
    # The fallback must stay entirely on device: reading the three scalars back
    # with `.item()` issues a device sync, which is illegal while a CUDA graph
    # is being captured (`GCU error: (topsStreamSynchronize(stream)) = this
    # operation is disallowed while the stream is in capture mode`).  A
    # `copy_` + in-place `masked_scatter_` selects exactly the same value with
    # no host readback: start from ``other`` and overwrite it with ``self``
    # wherever the condition is true.
    if out.numel() == 1:
        shape = out.shape
        out.copy_(b.reshape(shape))
        out.masked_scatter_(c.reshape(shape), a.reshape(shape))
        return out

    ndim = max(c.ndim, a.ndim, b.ndim)
    where_inner.instantiate(ndim)
    where_inner(c, a, b, out0=out)
    return out


def where_self(condition, self, other):
    logger.debug("GEMS_ENFLAME_GCU400 WHERE_SELF")
    return where_self_out(condition, self, other)


def where_scalar_self(condition, self, other):
    logger.debug("GEMS_ENFLAME_GCU400 WHERE_SCALAR_SELF")
    return where_self_out(condition, self, other)


def where_scalar_other(condition, self, other):
    logger.debug("GEMS_ENFLAME_GCU400 WHERE_SCALAR_OTHER")
    return where_self_out(condition, self, other)
