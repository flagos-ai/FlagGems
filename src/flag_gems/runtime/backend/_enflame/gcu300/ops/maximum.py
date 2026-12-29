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

from flag_gems.runtime import device

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
device = device.name


def _is_float64_scalar(*args):
    return any(
        isinstance(a, torch.Tensor) and a.dtype == torch.float64 and a.ndim == 0
        for a in args
    )


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def maximum_kernel(X, Y):
    if X.dtype == tl.bfloat16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)

    return tl.maximum(X, Y)


def _check_backend(tensor):
    if tensor.device.type != device:
        raise RuntimeError(
            f"maximum(): expected a tensor on the {device} backend, but got "
            f"{tensor.device}"
        )


def _is_cpu_0d_tensor(tensor):
    return tensor.dim() == 0 and tensor.device.type == "cpu"


def _maximum_with_cpu_scalar(scalar, tensor):
    # ATen treats a 0-dim CPU tensor as a wrapped scalar: the result keeps the
    # device tensor's dtype. Move the scalar to the device at the promoted
    # dtype so the tensor/tensor kernel produces that same result dtype.
    _check_backend(tensor)
    result_dtype = torch.result_type(scalar, tensor)
    scalar = scalar.to(device=tensor.device, dtype=result_dtype)
    if tensor.dtype != result_dtype:
        tensor = tensor.to(result_dtype)
    return maximum_kernel(tensor, scalar)


def maximum(X, Y):
    logger.debug("GEMS_ENFLAME_GCU300 MAXIMUM")
    if _is_float64_scalar(X, Y):
        dev = X.device
        return torch.maximum(X.cpu(), Y.cpu()).to(dev)
    if X.device == Y.device:
        _check_backend(X)
        return maximum_kernel(X, Y)
    if _is_cpu_0d_tensor(X):
        return _maximum_with_cpu_scalar(X, Y)
    if _is_cpu_0d_tensor(Y):
        return _maximum_with_cpu_scalar(Y, X)
    raise RuntimeError(
        "Expected all tensors to be on the same device, but found at least "
        f"two devices, {X.device} and {Y.device}!"
    )
