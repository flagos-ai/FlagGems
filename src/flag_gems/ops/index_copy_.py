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

import importlib
import logging
import os
from typing import Any, Callable, Dict, List, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_fill import index_fill
from flag_gems.ops.index_select import index_select
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer

logger = logging.getLogger(__name__)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")

    code.newline()
    code.newline()

    return code


def generate_index_copy_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # Decorators
    code.writeline("@libentry()")
    code.writeline("@triton.jit")

    # Signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        if rank > 0:
            code.writeline("index,")
            code.writeline("last_writer,")
            code.writeline("src,")
            code.writeline("out,")
            code.writeline("N,")

            code.writeline("inp_numel: tl.constexpr,")
            code.writeline("inp_stride_dim: tl.constexpr,")
            code.writeline("inp_shape_dim: tl.constexpr,")
            code.writeline("src_shape_dim: tl.constexpr,")
            code.writeline("delta: tl.constexpr,")

            stride_args = ", ".join(
                f"src_stride_{i}: tl.constexpr" for i in range(rank)
            )
            code.writeline(f"{stride_args}, # stride for src")

            shape_args = ", ".join(f"src_shape_{i}: tl.constexpr" for i in range(rank))
            code.writeline(f"{shape_args}, # shape for src")

            code.writeline("BLOCK_SIZE: tl.constexpr,")

        code.writeline("):")

        # Kernel
        with code.indent():
            code.writeline("pid = tl.program_id(axis=0)")
            code.writeline("offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)")
            code.writeline("mask = offsets < N")

            for i in range(rank - 1, -1, -1):
                code.writeline(f"src_offset{i} = offsets % src_shape_{i}")
                code.writeline(f"offsets = offsets // src_shape_{i}")
            code.newline()
            comp = [f"src_offset{i} * src_stride_{i}" for i in range(rank)]
            code.writeline(f"src_offset = {' + '.join(comp)}")

            code.writeline("pre_cal = inp_stride_dim * src_shape_dim")

            # index copy
            code.writeline("pre_idx = (src_offset // pre_cal).to(tl.int64)")
            code.writeline(
                "dim_idx = (src_offset % pre_cal // inp_stride_dim).to(tl.int64)"
            )
            code.writeline(
                "src_dim_idx = tl.load(index + dim_idx, mask=mask, other=0).to(tl.int64)"
            )
            code.writeline(
                "valid_index = (src_dim_idx >= 0) & (src_dim_idx < inp_shape_dim)"
            )
            code.writeline(
                "tl.device_assert((~mask) | valid_index, "
                '"index value out of bounds: 0 <= index < self.size(dim)")'
            )

            # CPU ATen applies the copies in order, so with a repeated index the
            # LAST source position wins. A parallel kernel cannot order programs,
            # so the wrapper precomputes a per-index-position "is the last writer"
            # mask on the host (a scatter over positions) and the kernel only
            # loads it — one extra byte per index entry, no in-kernel scan, and
            # the semantics are identical on every backend (the in-kernel
            # vectorized scan misbehaved on Ascend CANN for bf16 inputs).
            code.writeline(
                "is_last_pos = tl.load(last_writer + dim_idx, mask=mask, other=0) > 0"
            )

            code.writeline(
                "input_idx = (src_offset + "
                "(delta * pre_idx + src_dim_idx - dim_idx) * inp_stride_dim"
                ").to(tl.int64)"
            )

            code.writeline("input_mask = (input_idx >= 0) & (input_idx < inp_numel)")
            code.writeline("store_mask = mask & valid_index & input_mask & is_last_pos")
            code.writeline("src_val = tl.load(src + src_offset, mask=mask, other=0)")
            code.writeline("tl.store(out + input_idx, src_val, mask=store_mask)")

        code.newline()
        code.newline()
        return code


def parameter_for_wrapper() -> str:
    # out, index, src, dim, inp_stride_dim, src_shape_dim, delta, N, inp.numel()
    parameters: List[str] = []
    parameters.append("out")
    parameters.append("index")
    parameters.append("last_writer")
    parameters.append("src")
    parameters.append("dim")
    parameters.append("inp_stride_dim")
    parameters.append("inp_shape_dim")
    parameters.append("src_shape_dim")
    parameters.append("delta")
    parameters.append("N")
    parameters.append("inp_numel")

    return ", ".join(parameters)


def generate_destination_passing_wrapper(
    rank: int,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    parameters: str = parameter_for_wrapper()
    wrapper_signature: str = f"def {wrapper_name}({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        code.writeline("src_strides = list(src.stride())")
        code.writeline("src_shapes = list(src.shape)")

        # Kernel launch
        code.writeline("if N <= 4096:")
        code.writeline("    BLOCK_SIZE = 64")
        code.writeline("elif N <= 65536:")
        code.writeline("    BLOCK_SIZE = 128")
        code.writeline("elif N <= 524288:")
        code.writeline("    BLOCK_SIZE = 256")
        code.writeline("else:")
        code.writeline("    BLOCK_SIZE = 512")
        code.writeline("grid = (triton.cdiv(N, BLOCK_SIZE),)")
        kernel_launch: str = f"{kernel_name}[grid]("
        code.writeline(kernel_launch)
        with code.indent():
            code.writeline(
                "index, last_writer, src, out, N, inp_numel, inp_stride_dim, inp_shape_dim, src_shape_dim, delta, "
            )
            if rank > 0:
                s = ", ".join(f"src_strides[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                s = ", ".join(f"src_shapes[{i}]" for i in range(rank))
                code.writeline(f"{s},")
            code.writeline("BLOCK_SIZE=BLOCK_SIZE")
        code.writeline(")")
        code.writeline("return out")

    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # inputs: [out, index, last_writer, src, dim, inp_stride_dim, inp_shape_dim, src_shape_dim, delta, N, inp.numel()]
    shape = inputs[3].shape
    rank = len(shape)

    code = generate_imports(code)
    code = generate_index_copy_kernel(rank, kernel_name, code)
    code = generate_destination_passing_wrapper(rank, wrapper_name, kernel_name, code)
    return code


class IndexCopyFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Dict[int, Callable[..., Any]] = {}

    def __call__(self, *args, **kwargs):
        key = self.arg_key(*args)
        if key in self.overloads:
            return self.overloads[key](*args, **kwargs)

        code = IndentedBuffer()
        code = generate_code(
            args,
            "_index_copy_wrapper",
            "_index_copy_jit_function",
            code,
        )

        file_name = f"index_copy_rank_{key}_pid_{self.pid}.py"

        try:
            with open(code_cache_dir() / file_name, "wt", encoding="utf-8") as f:
                f.write(code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}_pid_{self.pid}",
                f.name,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_index_copy_wrapper")
            self.overloads[key] = overload
        except Exception as e:
            raise RuntimeError(
                f"Failed to generate or load index_copy kernel: {e}"
            ) from e

        return overload(*args, **kwargs)

    def arg_key(self, *args) -> int:
        # Cache per rank: shape and stride are passed to Triton as
        # tl.constexpr, so Triton specializes the kernel on its own.
        src = args[3]
        return src.ndim


_index_copy_func = IndexCopyFunction()


_FALLBACK_KEYSET = torch._C.DispatchKeySet(
    torch._C.DispatchKey.CompositeExplicitAutograd
)


@libentry()
@triton.jit
def _index_copy_clone_kernel(
    inp,
    out,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    value = tl.load(inp + offsets, mask=mask)
    tl.store(out + offsets, value, mask=mask)


def _clone_without_copy_dispatch(inp):
    # Lightweight Triton copy to avoid dispatch interference with FlagGems' copy_ override.
    if not inp.is_contiguous():
        return torch.ops.aten.clone.default.redispatch(_FALLBACK_KEYSET, inp)

    out = torch.empty_like(inp)
    n_elements = inp.numel()
    if n_elements == 0:
        return out

    block_size = 256
    grid = (triton.cdiv(n_elements, block_size),)
    _index_copy_clone_kernel[grid](
        inp,
        out,
        n_elements,
        BLOCK_SIZE=block_size,
    )
    return out


def _last_writer_mask(index):
    """Per-index-position mask: 1 if this position is the LAST occurrence of
    its index value (CPU ATen's last-writer semantics for duplicates).

    scatter_reduce with amax is deterministic under duplicate indices (a
    plain scatter_ is not): the table holds each value's largest position,
    and a position is the last writer exactly when it equals that entry.
    """
    n = index.numel()
    idx64 = index.to(torch.int64)
    positions = torch.arange(n, device=index.device, dtype=torch.int64)
    table = torch.full(
        (int(index.max().item()) + 1,), -1, dtype=torch.int64, device=index.device
    )
    table.scatter_reduce_(0, idx64, positions, reduce="amax")
    return (positions == table[idx64]).to(torch.uint8)


def _index_copy_forward(inp, dim, index, src):
    assert -inp.ndim <= dim < inp.ndim, "Invalid dim"
    dim %= inp.ndim
    assert index.numel() == src.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert (
        inp.ndim == src.ndim
    ), "Self and source should have the same number of dimensions"
    assert all(
        (inp.size(i) == src.size(i)) or i == dim for i in range(0, inp.ndim)
    ), "src.size(d) == self.size(d) for all dimensions d != dim"

    inp_stride_dim = inp.stride(dim)
    src_shape_dim = src.size(dim)
    inp_shape_dim = inp.size(dim)
    delta = inp.size(dim) - src_shape_dim
    N = src.numel()

    with torch_device_fn.device(inp.device):
        out = _clone_without_copy_dispatch(inp)
        if N > 0:
            last_writer = _last_writer_mask(index)
            _index_copy_func(
                out,
                index,
                last_writer,
                src,
                dim,
                inp_stride_dim,
                inp_shape_dim,
                src_shape_dim,
                delta,
                N,
                inp.numel(),
            )
    return out


def index_copy_backward(grad_output, dim, index):
    """Backward of ``index_copy``.

    The copied rows are removed from the ``inp`` gradient, and the ``src``
    gradient gathers the output gradient at ``index``.
    """
    logger.debug("GEMS INDEX_COPY_BACKWARD")
    grad_input = index_fill(grad_output, dim, index, 0)
    grad_src = index_select(grad_output, dim, index)
    return grad_input, grad_src


class IndexCopyOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, index, src, forward_impl):
        ctx.dim = dim
        ctx.save_for_backward(index)
        return forward_impl(inp, dim, index, src)

    @staticmethod
    def backward(ctx, grad_output):
        (index,) = ctx.saved_tensors
        grad_input, grad_src = index_copy_backward(grad_output, ctx.dim, index)
        return grad_input, None, None, grad_src, None


def index_copy(inp, dim, index, src):
    logger.debug("GEMS INDEX_COPY")
    return IndexCopyOpFunction.apply(inp, dim, index, src, _index_copy_forward)


def index_copy_(inp, dim, index, src):
    logger.debug("GEMS INDEX_COPY_")
    assert -inp.ndim <= dim < inp.ndim, "Invalid dim"
    dim %= inp.ndim
    assert index.numel() == src.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert (
        inp.ndim == src.ndim
    ), "Self and source should have the same number of dimensions"
    assert all(
        (inp.size(i) == src.size(i)) or i == dim for i in range(0, inp.ndim)
    ), "src.size(d) == self.size(d) for all dimensions d != dim"

    inp_stride_dim = inp.stride(dim)
    src_shape_dim = src.size(dim)
    inp_shape_dim = inp.size(dim)
    delta = inp.size(dim) - src_shape_dim
    N = src.numel()

    if N > 0:
        with torch_device_fn.device(inp.device):
            _index_copy_func(
                inp,
                index,
                _last_writer_mask(index),
                src,
                dim,
                inp_stride_dim,
                inp_shape_dim,
                src_shape_dim,
                delta,
                N,
                inp.numel(),
            )
    return inp
