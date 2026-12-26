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

"""Tensor metadata, dtype rules and Triton copies for reductions."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _copy_value(value):
    return value


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _fill_value(inp, value):
    return tl.full(inp.shape, value, inp.dtype)


def fill_scalar_(inp, value):
    if inp.numel():
        _fill_value(inp, value, out0=inp)
    return inp


def copy_to(out, inp):
    if out.shape != inp.shape:
        raise RuntimeError("copy source and destination must have the same shape")
    if out.numel():
        if (
            out.device.type == "gcu"
            and out.ndim > 0
            and out.shape[-1] > 1
            and out.stride(-1) != 1
        ):
            from flag_gems.runtime import device

            # The GCU400 copy provider already guards this strided-store
            # lowering and uses its native copy contract. Keep GCU300 on
            # the existing Triton path: its native int64 copy is unsupported.
            if device.support_int64:
                from flag_gems import copy_ as device_copy_

                return device_copy_(out, inp)
        if (
            inp.device.type == "npu"
            and inp.dtype == out.dtype == torch.float64
            and not inp.is_neg()
            and not out.is_neg()
        ):
            # BiSheng cannot broadcast an f64 lane in a strided copy.
            # Equal-width integer views preserve the payload in both directions.
            _copy_value(inp.view(torch.int64), out0=out.view(torch.int64))
            return out
        if (
            inp.device.type == "npu"
            and inp.element_size() < 4
            and not inp.is_contiguous()
        ):
            # The Ascend copy kernel gathers narrow strided inputs before
            # casting. A pointwise read can pick up adjacent elements.
            from flag_gems import copy_ as device_copy_

            return device_copy_(out, inp)
        if out.dtype == torch.bool and inp.dtype != torch.bool:
            # A float store to bool can truncate fractional values. Use the
            # same nonzero test as copy_ before converting to bool storage.
            from flag_gems.ops.copy import copy_

            return copy_(out, inp)
        _copy_value(inp, out0=out)
    return out


def contiguous_cast(inp, dtype=None):
    dtype = inp.dtype if dtype is None else dtype
    if inp.is_contiguous() and inp.dtype == dtype:
        return inp
    result = torch.empty(inp.shape, dtype=dtype, device=inp.device)
    return copy_to(result, inp)


def prepare_out(out, shape, dtype, device):
    if out.dtype != dtype:
        raise RuntimeError(f"expected out dtype {dtype}, got {out.dtype}")
    if out.device != device:
        raise RuntimeError("input and out must be on the same device")
    if tuple(out.shape) != tuple(shape):
        out.resize_(shape)
    # Empty outputs have no elements that can overlap, irrespective of stride.
    if out.numel() > 1 and any(
        size > 1 and stride == 0 for size, stride in zip(out.shape, out.stride())
    ):
        raise RuntimeError("out has overlapping elements")
    return out


def accumulation_dtype(dtype):
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def reduction_dtype(inp, dtype=None):
    if dtype is None:
        dtype = inp.dtype
        if not (dtype.is_floating_point or dtype.is_complex):
            dtype = torch.int64
    if dtype.is_complex or inp.is_complex():
        raise NotImplementedError("complex reductions require a complex kernel")
    return dtype


def normalize_dims(inp, dim):
    if dim is None or dim == [] or dim == ():
        return list(range(inp.ndim))
    dims = [dim] if isinstance(dim, int) else list(dim)
    rank = max(inp.ndim, 1)
    result = []
    for d in dims:
        if d < -rank or d >= rank:
            raise IndexError(f"Dimension out of range for rank {inp.ndim}: {d}")
        d %= rank
        if d in result:
            raise RuntimeError(f"dim {d} appears multiple times")
        result.append(d)
    return result if inp.ndim else []


def compress_dims(inp, dims):
    order = [d for d in range(inp.ndim) if d not in dims] + list(dims)
    return contiguous_cast(inp.permute(order))
