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
"""Kunlunxin sparse_coo_tensor.

Complex dense indices are routed through their real view: this device cannot
convert complex index tensors to int64, while native COO construction discards
the imaginary part and keeps the real part.
"""

import importlib
import logging

import torch

from flag_gems.ops.sparse_coo_tensor import sparse_coo_tensor as _sparse_coo_tensor

logger = logging.getLogger(__name__)
_generic_module = importlib.import_module("flag_gems.ops.sparse_coo_tensor")


def sparse_coo_tensor(
    indices,
    values,
    size=None,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    is_coalesced=None,
):
    logger.debug("GEMS_KUNLUNXIN SPARSE_COO_TENSOR")
    if (
        dtype is None
        and layout is None
        and device is None
        and is_coalesced is None
        and (pin_memory is None or pin_memory is False)
        and isinstance(indices, torch.Tensor)
        and isinstance(values, torch.Tensor)
        and indices.dtype == torch.int64
        and indices.layout == torch.strided
        and values.layout == torch.strided
        and indices.device.type != "cpu"
        and indices.device == values.device
    ):
        # No conversion is needed for these tensors: mirror the generic
        # validation, then assemble the container from the same tensors.
        if indices.ndim != 2:
            raise RuntimeError("indices must be sparse_dim x nnz")
        nnz = values.shape[0] if values.ndim else 1
        if indices.shape[1] != nnz:
            raise RuntimeError("indices and values must have the same nnz")
        if size is not None:
            for extent in size:
                if extent < 0:
                    raise RuntimeError(
                        f"sparse COO size contains a negative dimension: {extent}"
                    )
            return torch.sparse_coo_tensor(indices, values, size)
        if pin_memory is None:
            size = _generic_module._infer_size(indices, values)
            return torch.sparse_coo_tensor(indices, values, size)
    if (
        isinstance(indices, torch.Tensor)
        and indices.dtype.is_complex
        and indices.layout == torch.strided
    ):
        indices = indices.real
    return _sparse_coo_tensor(
        indices,
        values,
        size,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        is_coalesced=is_coalesced,
    )
