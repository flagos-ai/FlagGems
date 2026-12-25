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

import importlib.util
from importlib import metadata

import torch

from . import consts


def _is_npu_device(device):
    return device is not None and torch.device(device).type == "npu"


def randn(*size, dtype=None, device=None, requires_grad=False, **kwargs):
    """torch.randn wrapper with a CPU fallback for complex tensors on NPU.

    aclnnInplaceNormal does not support complex dtypes on Ascend NPU, so
    complex random tensors are generated on CPU and moved to the target device.
    """
    if dtype is not None and dtype.is_complex and _is_npu_device(device):
        out = torch.randn(*size, dtype=dtype, device="cpu", **kwargs).to(device)
        if requires_grad:
            out.requires_grad_(True)
        return out
    return torch.randn(
        *size,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
        **kwargs,
    )


def randn_like(input, **kwargs):
    """torch.randn_like wrapper with a CPU fallback for complex tensors on NPU."""
    dtype = kwargs.get("dtype") or input.dtype
    if dtype.is_complex and input.device.type == "npu":
        requires_grad = kwargs.pop("requires_grad", False)
        out = torch.randn_like(input.cpu(), **kwargs).to(input.device)
        if requires_grad:
            out.requires_grad_(True)
        return out
    return torch.randn_like(input, **kwargs)


def SkipVersion(module_name, pattern):
    if importlib.util.find_spec(module_name) is None:
        return True

    op = pattern[0]
    assert op in ("=", "<", ">"), f"Invalid comparison operator: {op}"
    try:
        M, N = pattern[1:].split(".")
        M, N = int(M), int(N)
    except Exception:
        raise ValueError("Cannot parse version number from pattern.")

    try:
        version = metadata.version(module_name)
        major, minor = map(int, version.split(".")[:2])
    except Exception:
        raise ImportError(f"Cannot determine version of module: {module_name}")

    if op == "=":
        return major == M and minor == N

    if op == "<":
        return (major, minor) < (M, N)

    return (major, minor) > (M, N)


def generate_tensor_input(shape, dtype, device):
    if dtype in consts.FLOAT_DTYPES:
        return torch.randn(shape, dtype=dtype, device=device)

    if dtype in consts.INT_DTYPES:
        return torch.randint(
            torch.iinfo(dtype).min,
            torch.iinfo(dtype).max,
            shape,
            dtype=dtype,
            device="cpu",
        ).to(device)

    if dtype in consts.BOOL_DTYPES:
        return torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(device)

    if dtype in consts.COMPLEX_DTYPES:
        return randn(shape, dtype=dtype, device=device)


def binary_input_fn(shape, dtype, device):
    inp1 = generate_tensor_input(shape, dtype, device)
    inp2 = generate_tensor_input(shape, dtype, device)
    yield inp1, inp2


def unary_input_fn(shape, dtype, device):
    yield generate_tensor_input(shape, dtype, device),
