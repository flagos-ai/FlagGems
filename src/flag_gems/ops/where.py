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
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

_FAST_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_FAST_INT_DTYPES = (torch.int32, torch.int64)
_FAST_DTYPES = (*_FAST_FLOAT_DTYPES, *_FAST_INT_DTYPES)


# Lightweight 1D contiguous `where` kernels (`tensor-scalar`, `tensor-0d_ptr`, `tensor-tensor`)
# that bypass `@pointwise_dynamic` N-D stride analysis, `broadcast_shapes` overhead, and
# host-to-device scalar tensor materialization (`torch.tensor(scalar).to(device)`).
@triton.jit(do_not_specialize=["n_elements", "scalar_val"])
def _where_tensor_scalar_kernel(
    cond_ptr,
    x_ptr,
    scalar_val,
    out_ptr,
    n_elements,
    SCALAR_IS_SELF: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Flat 1D contiguous `where` selecting between tensor `x_ptr` and Python scalar `scalar_val`."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    zero_val = tl.zeros([], dtype=x_ptr.dtype.element_ty)
    cond = tl.load(cond_ptr + offs, mask=mask, other=False)
    x = tl.load(x_ptr + offs, mask=mask, other=zero_val)
    s = tl.full([BLOCK_SIZE], scalar_val, dtype=x.dtype)
    out = tl.where(cond, s, x) if SCALAR_IS_SELF else tl.where(cond, x, s)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _where_tensor_scalar_ptr_kernel(
    cond_ptr,
    x_ptr,
    scalar_ptr,
    out_ptr,
    n_elements,
    SCALAR_IS_SELF: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Flat 1D contiguous `where` selecting between tensor `x_ptr` and a 1-element device tensor."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    zero_val = tl.zeros([], dtype=x_ptr.dtype.element_ty)
    cond = tl.load(cond_ptr + offs, mask=mask, other=False)
    x = tl.load(x_ptr + offs, mask=mask, other=zero_val)
    s = tl.load(scalar_ptr).to(x.dtype)
    out = tl.where(cond, s, x) if SCALAR_IS_SELF else tl.where(cond, x, s)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _where_tensor_tensor_kernel(
    cond_ptr,
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Flat 1D contiguous `where` selecting elementwise between two same-shape tensors."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    zero_val = tl.zeros([], dtype=x_ptr.dtype.element_ty)
    cond = tl.load(cond_ptr + offs, mask=mask, other=False)
    x = tl.load(x_ptr + offs, mask=mask, other=zero_val)
    y = tl.load(y_ptr + offs, mask=mask, other=zero_val)
    tl.store(out_ptr + offs, tl.where(cond, x, y), mask=mask)


def _prepare_contiguous_out(ref_tensor: torch.Tensor, out: torch.Tensor | None):
    """Allocate an output buffer matching `ref_tensor`, or validate `out` is contiguous and matching."""
    if out is None:
        return torch.empty_like(ref_tensor)
    if (
        out.is_contiguous()
        and out.shape == ref_tensor.shape
        and out.dtype == ref_tensor.dtype
    ):
        return out
    return None


def _coerce_py_scalar(scalar, dtype: torch.dtype):
    """Coerce a Python `int`/`float` scalar to `dtype`, rejecting `bool` to preserve PyTorch promotion."""
    if isinstance(scalar, bool):
        return None
    if dtype in _FAST_FLOAT_DTYPES and isinstance(scalar, (int, float)):
        return float(scalar)
    if dtype in _FAST_INT_DTYPES and isinstance(scalar, int):
        return int(scalar)
    return None


@pointwise_dynamic(
    is_tensor=[True, True, True],
    promotion_methods=[(1, 2, "NO_OPMATH")],
)
@triton.jit
def where_inner(condition, self, other):
    return tl.where(condition, self, other)


def where_self_out(condition, self, other, out=None):
    """Select elements from `self` or `other` based on `condition`, with 1D contiguous fast paths."""
    logger.debug("GEMS WHERE_SELF_OUT")
    # Fast path for contiguous boolean `condition` (`< 2^31` elements): dispatches directly
    # to flat 1D kernels when operands are contiguous same-shape tensors, Python scalars,
    # or 1-element device tensors (common in logits masking and sampler penalty updates).
    if (
        isinstance(condition, torch.Tensor)
        and condition.is_cuda
        and condition.dtype == torch.bool
        and condition.is_contiguous()
    ):
        n_elements = condition.numel()
        if 0 < n_elements < (1 << 31):
            block_size = 1024
            grid = (triton.cdiv(n_elements, block_size),)
            cond_dev, cond_shape = condition.device, condition.shape

            if (
                isinstance(self, torch.Tensor)
                and not isinstance(other, torch.Tensor)
                and self.shape == cond_shape
                and self.is_contiguous()
                and self.device == cond_dev
                and (s_val := _coerce_py_scalar(other, self.dtype)) is not None
                and (out_buf := _prepare_contiguous_out(self, out)) is not None
            ):
                with torch_device_fn.device(cond_dev):
                    _where_tensor_scalar_kernel[grid](
                        condition,
                        self,
                        s_val,
                        out_buf,
                        n_elements,
                        SCALAR_IS_SELF=False,
                        BLOCK_SIZE=block_size,
                        num_warps=4,
                    )
                return out_buf

            if (
                not isinstance(self, torch.Tensor)
                and isinstance(other, torch.Tensor)
                and other.shape == cond_shape
                and other.is_contiguous()
                and other.device == cond_dev
                and (s_val := _coerce_py_scalar(self, other.dtype)) is not None
                and (out_buf := _prepare_contiguous_out(other, out)) is not None
            ):
                with torch_device_fn.device(cond_dev):
                    _where_tensor_scalar_kernel[grid](
                        condition,
                        other,
                        s_val,
                        out_buf,
                        n_elements,
                        SCALAR_IS_SELF=True,
                        BLOCK_SIZE=block_size,
                        num_warps=4,
                    )
                return out_buf

            if (
                isinstance(self, torch.Tensor)
                and isinstance(other, torch.Tensor)
                and self.device == cond_dev
                and other.device == cond_dev
                and self.dtype in _FAST_DTYPES
                and other.dtype in _FAST_DTYPES
            ):
                if (
                    self.shape == cond_shape
                    and other.shape == cond_shape
                    and self.dtype == other.dtype
                    and self.is_contiguous()
                    and other.is_contiguous()
                    and (out_buf := _prepare_contiguous_out(self, out)) is not None
                ):
                    with torch_device_fn.device(cond_dev):
                        _where_tensor_tensor_kernel[grid](
                            condition,
                            self,
                            other,
                            out_buf,
                            n_elements,
                            BLOCK_SIZE=block_size,
                            num_warps=4,
                        )
                    return out_buf

                res_dt = torch.result_type(self, other)
                if (
                    self.shape == cond_shape
                    and other.numel() == 1
                    and self.is_contiguous()
                    and res_dt == self.dtype
                    and (out_buf := _prepare_contiguous_out(self, out)) is not None
                ):
                    with torch_device_fn.device(cond_dev):
                        _where_tensor_scalar_ptr_kernel[grid](
                            condition,
                            self,
                            other,
                            out_buf,
                            n_elements,
                            SCALAR_IS_SELF=False,
                            BLOCK_SIZE=block_size,
                            num_warps=4,
                        )
                    return out_buf

                if (
                    self.numel() == 1
                    and other.shape == cond_shape
                    and other.is_contiguous()
                    and res_dt == other.dtype
                    and (out_buf := _prepare_contiguous_out(other, out)) is not None
                ):
                    with torch_device_fn.device(cond_dev):
                        _where_tensor_scalar_ptr_kernel[grid](
                            condition,
                            other,
                            self,
                            out_buf,
                            n_elements,
                            SCALAR_IS_SELF=True,
                            BLOCK_SIZE=block_size,
                            num_warps=4,
                        )
                    return out_buf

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

    ndim = max(c.ndim, a.ndim, b.ndim)
    where_inner.instantiate(ndim)
    where_inner(c, a, b, out0=out)
    return out


def where_self(condition, self, other):
    logger.debug("GEMS WHERE_SELF")
    return where_self_out(condition, self, other)


def where_scalar_self(condition, self, other):
    logger.debug("GEMS WHERE_SCALAR_SELF")
    return where_self_out(condition, self, other)


def where_scalar_other(condition, self, other):
    logger.debug("GEMS WHERE_SCALAR_OTHER")
    return where_self_out(condition, self, other)
