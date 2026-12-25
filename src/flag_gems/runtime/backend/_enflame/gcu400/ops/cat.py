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
from typing import List, Tuple, Union

import torch
import triton
import triton.language as tl

from flag_gems.utils.memory_overlap import assert_no_overlap

logger = logging.getLogger(__name__)


def _is_float8_e8m0fnu(dtype: torch.dtype) -> bool:
    return str(dtype) == "torch.float8_e8m0fnu"


def _should_use_uint8_view_path(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
) -> bool:
    if len(A) == 0:
        return False
    first_dtype = A[0].dtype
    if not _is_float8_e8m0fnu(first_dtype):
        return False
    if A[0].element_size() != 1:
        return False
    for tensor in A[1:]:
        if tensor.dtype != first_dtype or tensor.element_size() != 1:
            return False
    return True


def _cat_build_working_list_uint8_view(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
    dim: int,
):
    original_dtype = A[0].dtype
    A_u8 = [tensor.view(torch.uint8) for tensor in A]
    mode, payload = _cat_build_working_list(A_u8, dim)
    return mode, payload, original_dtype


@triton.jit
def cat_copy_func_kernel_4(
    out_ptr,
    in_ptr_a,
    in_ptr_b,
    in_ptr_c,
    in_ptr_d,
    dim_size_in_a,
    dim_size_in_b,
    dim_size_in_c,
    dim_size_in_d,
    dim_size_out,
    dim_prod_post,
    dim_offset_a: tl.int64,
    dim_offset_b: tl.int64,
    dim_offset_c: tl.int64,
    dim_offset_d: tl.int64,
    total_elements_a,
    total_elements_b,
    total_elements_c,
    total_elements_d,
    BLOCK_X: tl.constexpr,
):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    if pid_y == 0:
        in_ptr = in_ptr_a
        dim_size_in = dim_size_in_a
        dim_offset = tl.cast(dim_offset_a, tl.int64)
        total_elements = total_elements_a
    elif pid_y == 1:
        in_ptr = in_ptr_b
        dim_size_in = dim_size_in_b
        dim_offset = tl.cast(dim_offset_b, tl.int64)
        total_elements = total_elements_b
    elif pid_y == 2:
        in_ptr = in_ptr_c
        dim_size_in = dim_size_in_c
        dim_offset = tl.cast(dim_offset_c, tl.int64)
        total_elements = total_elements_c
    else:
        in_ptr = in_ptr_d
        dim_size_in = dim_size_in_d
        dim_offset = tl.cast(dim_offset_d, tl.int64)
        total_elements = total_elements_d

    block_start = pid_x * BLOCK_X
    offsets = tl.arange(0, BLOCK_X)
    mask = block_start + offsets < total_elements

    idx = block_start + offsets

    pre_idx = idx // (dim_size_in * dim_prod_post)
    dim_idx = (idx // dim_prod_post) % dim_size_in
    post_idx = idx % dim_prod_post

    out_idx = (
        pre_idx.to(tl.int64) * dim_size_out * dim_prod_post
        + (dim_idx + dim_offset) * dim_prod_post
        + post_idx
    )

    data = tl.load(in_ptr + idx, mask=mask)
    tl.store(out_ptr + out_idx, data, mask=mask)


def _cat_run_kernel(
    A: List[torch.Tensor],
    dim: int,
    out_shape: List[int],
    out: torch.Tensor,
):
    dim_offset = 0
    i = 0
    while i < len(A):
        tensors_in_batch = A[i : i + 4]
        num_tensors_in_batch = len(tensors_in_batch)

        args = []
        total_elements_list = []
        current_dim_offset = dim_offset

        for j in range(4):
            if j < num_tensors_in_batch:
                tensor = tensors_in_batch[j].contiguous()
                shape = tensor.shape
                total_elements = tensor.numel()
                dim_size_in = shape[dim]

                args.extend([tensor, dim_size_in, current_dim_offset, total_elements])
                total_elements_list.append(total_elements)
                current_dim_offset += dim_size_in
            else:
                args.extend([tensors_in_batch[0], 0, 0, 0])
                total_elements_list.append(0)

        dim_size_out = out_shape[dim]
        dim_prod_post = 1
        for d in range(dim + 1, A[0].ndim):
            dim_prod_post *= A[0].shape[d]

        grid_y = num_tensors_in_batch
        max_elements_in_batch = max(total_elements_list) if total_elements_list else 0
        BLOCK = 2048
        if max_elements_in_batch // BLOCK > 65535:
            BLOCK = 32768
        grid = (triton.cdiv(max_elements_in_batch, BLOCK), grid_y)

        (
            tensor_a,
            dim_size_in_a,
            dim_offset_a,
            total_elements_a,
            tensor_b,
            dim_size_in_b,
            dim_offset_b,
            total_elements_b,
            tensor_c,
            dim_size_in_c,
            dim_offset_c,
            total_elements_c,
            tensor_d,
            dim_size_in_d,
            dim_offset_d,
            total_elements_d,
        ) = args

        cat_copy_func_kernel_4[grid](
            out,
            tensor_a,
            tensor_b,
            tensor_c,
            tensor_d,
            dim_size_in_a,
            dim_size_in_b,
            dim_size_in_c,
            dim_size_in_d,
            dim_size_out,
            dim_prod_post,
            dim_offset_a,
            dim_offset_b,
            dim_offset_c,
            dim_offset_d,
            total_elements_a,
            total_elements_b,
            total_elements_c,
            total_elements_d,
            BLOCK_X=BLOCK,
        )

        dim_offset = current_dim_offset
        i += num_tensors_in_batch


def _cat_build_working_list(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int
):
    """Returns (mode, payload) where mode is 'single'|'empty'|'multi'."""
    if len(A) == 0:
        raise RuntimeError("torch.cat(): expected a non-empty list of Tensors")
    if len(A) == 1:
        return "single", A[0]

    device = A[0].device
    dtype = A[0].dtype
    A = list(A)
    for i in range(len(A) - 1, -1, -1):
        if A[i].shape == torch.Size([0]):
            A.pop(i)
    if len(A) == 0:
        return "empty", torch.tensor([], device=device, dtype=dtype)
    if len(A) == 1:
        return "single", A[0]

    assert dim >= -A[0].ndim and dim < A[0].ndim, f"Invalid dim: {dim}"
    dim %= A[0].ndim

    inp_shapes = [list(_.shape) for _ in A]
    inp0_shape = inp_shapes[0]
    for s in inp_shapes[1:]:
        if len(s) != len(inp0_shape):
            raise RuntimeError(
                f"Tensors must have same number of dimensions: got {len(inp0_shape)} and {len(s)}"
            )
    for tensor_idx, inp_shape in enumerate(inp_shapes):
        for idx, (common_length, length) in enumerate(zip(inp0_shape, inp_shape)):
            if idx != dim and length != common_length:
                raise RuntimeError(
                    f"Sizes of tensors must match except in dimension {dim}. "
                    f"Expected size {common_length} but got size {length} for tensor number "
                    f"{tensor_idx} in the list"
                )

    dtypes = [t.dtype for t in A]
    dtype = dtypes[0]
    for dt in dtypes[1:]:
        dtype = torch.promote_types(dtype, dt)
    A = [t.to(dtype) if t.dtype != dtype else t for t in A]

    shapes = [t.shape for t in A]
    cat_dim_sizes = [s[dim] for s in shapes]
    out_shape = list(shapes[0])
    out_shape[dim] = sum(cat_dim_sizes)
    return "multi", (A, dim, out_shape, dtype, A[0].device)


def cat_out(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]],
    dim: int = 0,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 CAT_OUT")
    A = list(A)
    from flag_gems.ops.cat import _needs_graph_op

    if _needs_graph_op(A, out):
        return torch.ops.flag_gems._cat_out_graph_v1.default(A, dim, out)
    if not out.is_contiguous() or any(
        t.ndim == 0
        or t.numel() == 0
        or not t.is_contiguous()
        or t.numel() > 2**31 - 1
        or t.device != out.device
        or t.dtype != out.dtype
        or t.dtype != A[0].dtype
        for t in A
    ):
        from flag_gems.ops.cat import cat_out as common_cat_out

        return common_cat_out(A, dim, out=out)

    # Vendor kernels must observe the same write contract as the shared path.
    output_numel = sum(t.numel() for t in A)
    for tensor in A:
        assert_no_overlap(out, tensor)
        if output_numel != out.numel():
            assert_no_overlap(out, tensor, destination_numel=output_numel)
    from .cat__opt import try_fast_cat_out as _try_fast_cat_out

    if _try_fast_cat_out(A, dim, out):
        return out
    if _should_use_uint8_view_path(A):
        mode, payload, original_dtype = _cat_build_working_list_uint8_view(A, dim)
        if mode == "single":
            t = payload.view(original_dtype)
            out.resize_(t.shape)
            if out.dtype != t.dtype:
                out.copy_(t.to(out.dtype))
            else:
                out.copy_(t)
            return out
        if mode == "empty":
            t = payload.view(original_dtype)
            out.resize_(t.shape)
            out.copy_(t)
            return out

        A_u8, dim, out_shape, _, _ = payload
        if out.dtype != original_dtype:
            raise RuntimeError(
                f"cat.out: expected out dtype {original_dtype}, got {out.dtype}"
            )
        if list(out.shape) != out_shape:
            out.resize_(out_shape)
        out_u8 = out.view(torch.uint8)
        _cat_run_kernel(A_u8, dim, out_shape, out_u8)
        return out

    mode, payload = _cat_build_working_list(A, dim)
    if mode == "single":
        t = payload
        out.resize_(t.shape)
        if out.dtype != t.dtype:
            out.copy_(t.to(out.dtype))
        else:
            out.copy_(t)
        return out
    if mode == "empty":
        t = payload
        out.resize_(t.shape)
        out.copy_(t)
        return out

    A, dim, out_shape, dtype, device = payload
    if out.dtype != dtype:
        raise RuntimeError(f"cat.out: expected out dtype {dtype}, got {out.dtype}")
    if list(out.shape) != out_shape:
        out.resize_(out_shape)
    _cat_run_kernel(A, dim, out_shape, out)
    return out


def _cat_forward(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0
) -> torch.Tensor:
    if any(
        t.ndim == 0
        or t.numel() == 0
        or not t.is_contiguous()
        or t.numel() > 2**31 - 1
        or t.dtype != A[0].dtype
        for t in A
    ):
        from flag_gems.ops.cat import cat as common_cat

        return common_cat(A, dim)
    logger.debug("GEMS_ENFLAME_GCU400 CAT")
    A = list(A)
    from .cat__opt import try_fast_cat as _try_fast_cat

    _fast = _try_fast_cat(A, dim)
    if _fast is not None:
        return _fast
    if _should_use_uint8_view_path(A):
        mode, payload, original_dtype = _cat_build_working_list_uint8_view(A, dim)
        if mode == "single":
            t = payload.view(original_dtype)
            out = torch.empty(t.shape, dtype=original_dtype, device=t.device)
            _cat_run_kernel(
                [payload],
                dim % payload.ndim,
                list(payload.shape),
                out.view(torch.uint8),
            )
            return out
        if mode == "empty":
            return payload.view(original_dtype)

        A_u8, dim, out_shape, _, device = payload
        out_u8 = torch.empty(out_shape, dtype=torch.uint8, device=device)
        _cat_run_kernel(A_u8, dim, out_shape, out_u8)
        return out_u8.view(original_dtype)

    mode, payload = _cat_build_working_list(A, dim)
    if mode == "single":
        # A single-tensor cat must return a fresh tensor, never alias the input.
        out = torch.empty(payload.shape, dtype=payload.dtype, device=payload.device)
        _cat_run_kernel([payload], dim % payload.ndim, list(payload.shape), out)
        return out
    if mode == "empty":
        return payload

    A, dim, out_shape, dtype, device = payload
    out = torch.empty(out_shape, dtype=dtype, device=device)
    _cat_run_kernel(A, dim, out_shape, out)
    return out


class CatFunction(torch.autograd.Function):
    """Autograd wrapper mirroring the common cat implementation.

    The forward reuses the enflame Triton kernels via ``_cat_forward``; the
    backward returns narrow views of the incoming gradient so higher-order
    gradients and storage aliasing hold (matching ``torch.cat``).
    """

    @staticmethod
    def forward(ctx, dim, *tensors):
        output = _cat_forward(tensors, dim)
        ctx.dim = dim % output.ndim
        ctx.shapes = [x.shape for x in tensors]
        ctx.dtypes = [x.dtype for x in tensors]
        ctx.two_split = None
        if (
            len(tensors) == 2
            and tensors[0].dtype == tensors[1].dtype == output.dtype
            and (tensors[0].ndim == tensors[1].ndim)
            and (tensors[0].shape[ctx.dim] > 0)
            and (tensors[1].shape[ctx.dim] > 0)
        ):
            ctx.two_split = (
                ctx.dim,
                tensors[0].shape[ctx.dim],
                tensors[1].shape[ctx.dim],
            )
            ctx.two_dtype = output.dtype
        return output

    @staticmethod
    def backward(ctx, grad):
        if ctx.two_split is not None and grad.dtype == ctx.two_dtype:
            dim, size0, size1 = ctx.two_split
            needs = ctx.needs_input_grad
            return (
                None,
                grad.narrow(dim, 0, size0) if needs[1] else None,
                grad.narrow(dim, size0, size1) if needs[2] else None,
            )
        return CatFunction._backward_once(ctx, grad)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def _backward_once(ctx, grad):
        outputs = []
        start = 0
        for shape, dtype, needed in zip(
            ctx.shapes, ctx.dtypes, ctx.needs_input_grad[1:]
        ):
            if len(shape) == 1 and shape[0] == 0:
                result = (
                    torch.empty(shape, dtype=dtype, device=grad.device)
                    if needed
                    else None
                )
            else:
                size = shape[ctx.dim]
                result = grad.narrow(ctx.dim, start, size) if needed else None
                start += size
                if result is not None and result.dtype != dtype:
                    from flag_gems.ops.cat import copy_tensor

                    result = copy_tensor(result, dtype)
            outputs.append(result)
        return (None, *outputs)


def cat(
    A: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 CAT")
    tensors = tuple(A)
    from flag_gems.ops.cat import _cat_graph, _needs_graph_op

    if _needs_graph_op(tensors):
        return _cat_graph(list(tensors), dim)
    if torch.is_grad_enabled() and any(x.requires_grad for x in tensors):
        return CatFunction.apply(dim, *tensors)
    return _cat_forward(tensors, dim)
