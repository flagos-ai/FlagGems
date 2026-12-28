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
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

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
    dim: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # Decorators
    code.writeline("@libentry()")
    non_specialize = ["N", "inp_shape_dim"] + [f"src_shape_{i}" for i in range(rank)]
    code.writeline(f"@triton.jit(do_not_specialize={non_specialize})")

    # Signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        if rank > 0:
            code.writeline("index,")
            code.writeline("src,")
            code.writeline("out,")
            code.writeline("N,")
            code.writeline("index_stride,")
            code.writeline("inp_shape_dim,")

            src_stride_args = ", ".join(f"src_stride_{i}" for i in range(rank))
            code.writeline(f"{src_stride_args},  # stride for src")

            out_stride_args = ", ".join(f"out_stride_{i}" for i in range(rank))
            code.writeline(f"{out_stride_args},  # stride for out")

            shape_args = ", ".join(f"src_shape_{i}" for i in range(rank))
            code.writeline(f"{shape_args},  # shape for src")

            code.writeline("BLOCK_SIZE: tl.constexpr,")

        code.writeline("):")

        # Kernel
        with code.indent():
            code.writeline("pid = tl.program_id(axis=0).to(tl.int64)")
            code.writeline(
                "offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)"
            )
            code.writeline("mask = offsets < N")
            code.writeline("rem = offsets")

            for i in range(rank - 1, -1, -1):
                code.writeline(f"coord_{i} = rem % src_shape_{i}")
                code.writeline(f"rem = rem // src_shape_{i}")
            code.newline()

            src_comp = [f"coord_{i} * src_stride_{i}" for i in range(rank)]
            code.writeline(f"src_offset = {' + '.join(src_comp)}")

            code.writeline(f"dim_idx = coord_{dim}")
            code.writeline(
                "src_dim_idx = tl.load("
                "index + dim_idx * index_stride, mask=mask, other=0"
                ").to(tl.int64)"
            )
            code.writeline(
                "valid_index = (src_dim_idx >= 0) & (src_dim_idx < inp_shape_dim)"
            )
            code.writeline(
                "tl.device_assert((~mask) | valid_index, "
                '"index value out of bounds: 0 <= index < self.size(dim)")'
            )

            out_comp = [
                (
                    f"src_dim_idx * out_stride_{i}"
                    if i == dim
                    else f"coord_{i} * out_stride_{i}"
                )
                for i in range(rank)
            ]
            code.writeline(f"out_offset = {' + '.join(out_comp)}")

            code.writeline("store_mask = mask & valid_index")
            code.writeline("src_val = tl.load(src + src_offset, mask=mask, other=0)")
            code.writeline("tl.store(out + out_offset, src_val, mask=store_mask)")

        code.newline()
        code.newline()
        return code


def parameter_for_wrapper() -> str:
    parameters: List[str] = [
        "out",
        "index",
        "src",
        "dim",
        "inp_shape_dim",
        "N",
    ]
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
        code.writeline("out_strides = list(out.stride())")
        code.writeline("src_shapes = list(src.shape)")
        code.writeline("index_stride = index.stride(0) if index.ndim > 0 else 0")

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
            code.writeline("index, src, out, N, index_stride, inp_shape_dim,")
            if rank > 0:
                s = ", ".join(f"src_strides[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                s = ", ".join(f"out_strides[{i}]" for i in range(rank))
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
    # inputs: [out, index, src, dim, inp_shape_dim, N]
    rank = inputs[2].ndim
    dim = inputs[3]

    code = generate_imports(code)
    code = generate_index_copy_kernel(rank, dim, kernel_name, code)
    code = generate_destination_passing_wrapper(rank, wrapper_name, kernel_name, code)
    return code


class IndexCopyFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Dict[Tuple[int, int], Callable[..., Any]] = {}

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

        file_name = f"index_copy_rank_{key[0]}_dim_{key[1]}.py"
        file_path = code_cache_dir() / file_name

        try:
            write_atomic(file_path, code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key[0]}_dim_{key[1]}_pid_{self.pid}",
                file_path,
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

    def arg_key(self, *args) -> Tuple[int, int]:
        src = args[2]
        dim = args[3]
        return (src.ndim, dim)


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

    inp_shape_dim = inp.size(dim)
    N = src.numel()

    with torch_device_fn.device(inp.device):
        out = _clone_without_copy_dispatch(inp)
        if N > 0:
            _index_copy_func(
                out,
                index,
                src,
                dim,
                inp_shape_dim,
                N,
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

    inp_shape_dim = inp.size(dim)
    N = src.numel()

    if N > 0:
        with torch_device_fn.device(inp.device):
            _index_copy_func(
                inp,
                index,
                src,
                dim,
                inp_shape_dim,
                N,
            )
    return inp
