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
from typing import Any, Callable, List, Mapping, Tuple

import torch

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer

logger = logging.getLogger(__name__)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry, libtuner")
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")
    code.writeline("from flag_gems import runtime")
    code.writeline("from flag_gems.runtime import torch_device_fn")

    code.newline()
    code.newline()

    return code


def generate_nonzero_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # the decorators
    code.writeline("@libentry()")
    code.writeline(
        "@triton.heuristics(runtime.get_heuristic_config('elementwise_generic'))"
    )
    code.writeline("@triton.jit")

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        if rank > 0:
            code.writeline("inp,")
            code.writeline("prefix_sum,")
            code.writeline("out,")
            code.writeline("n_elements: tl.constexpr,")
            code.writeline("count,")

            shape_args = ", ".join(f"dim{i}_size" for i in range(rank))
            code.writeline(f"{shape_args}, # shape for src")

            code.writeline("BLOCK_SIZE: tl.constexpr,")

        code.writeline("):")

        # Kernel Code
        with code.indent():
            code.writeline("pid = ext.program_id(0)")
            code.writeline("offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)")
            code.writeline("mask = offset < n_elements")
            code.newline()

            code.writeline("inp_vals = tl.load(inp + offset, mask=mask)")
            code.writeline("out_offset = tl.load(prefix_sum + offset, mask=mask) - 1")
            code.writeline("nonzero_mask = mask & (inp_vals != 0)")
            code.writeline("idx_flat = offset")
            code.newline()

            for i in range(rank - 1, -1, -1):
                code.writeline(f"remainder = idx_flat % dim{i}_size")
                code.writeline(f"idx_flat //= dim{i}_size")
                code.writeline(
                    f"tl.store(out + out_offset + ext.column_offset(count, {i}), remainder, mask=nonzero_mask)"
                )
                code.newline()

        code.newline()
        code.newline()
        return code


def parameter_for_wrapper() -> str:
    # inp_bool, prefix_sum, out, n_elements, inp_ndim, shape
    parameters: List[str] = []
    parameters.append("inp_bool")
    parameters.append("prefix_sum")
    parameters.append("out")
    parameters.append("n_elements")
    parameters.append("inp_ndim")
    parameters.append("shape")
    parameters.append("count")

    return ", ".join(parameters)


def generate_destination_passing_wrapper(
    rank: int,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    parameters: str = parameter_for_wrapper()
    wrapper_signature: str = f"def {wrapper_name} ({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        code.writeline(
            'grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)'
        )
        kernel_launch: str = f"{kernel_name}[grid]("
        code.writeline(kernel_launch)
        with code.indent():
            code.writeline("inp_bool, prefix_sum, out, n_elements, count, ")
            if rank > 0:
                s = ", ".join(f"shape[{i}]" for i in range(rank))
                code.writeline(f"{s}")

        code.writeline(")")
        code.writeline("return out")

    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # inputs: [inp_bool, prefix_sum, out, n_elements, inp_ndim, shape, count]
    shape = inputs[-2]
    rank = len(shape)
    code = generate_imports(code)
    code = generate_nonzero_kernel(rank, kernel_name, code)
    code = generate_destination_passing_wrapper(rank, wrapper_name, kernel_name, code)
    return code


class NonzeroFunction:
    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, *args, **kwargs):
        key = f"{self.arg_key(*args)}"
        if key in self.overloads:
            overload = self.overloads[key]
        else:
            code = IndentedBuffer()
            code = generate_code(
                args,
                "_nonzero_wrapper",
                "_nonzero_jit_function",
                code,
            )

            file_name = f"nonzero_rank_{key}_pid_{self.pid}.py"

            with open(code_cache_dir() / file_name, "wt", encoding="utf-8") as f:
                f.write(code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}_pid_{self.pid}",
                f.name,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_nonzero_wrapper")
            self.overloads[key] = overload

        return overload(*args, **kwargs)

    def arg_key(self, *args):
        # args: [inp_bool, prefix_sum, out, n_elements, inp_ndim, shape, count]
        return args[-3]


_nonzero_func = NonzeroFunction()


# DispatchKeySet to redispatch to the native ATen implementation,
# bypassing our registered dispatch override (avoids recursion).
_FALLBACK_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS_METAX NONZERO")
    if as_tuple:
        # The tuple contract (exact-storage test) requires the generic
        # unbind semantics; the metax triton path provides them directly.
        return _metax_nonzero_impl(inp, as_tuple=True)
    out = torch.ops.aten.nonzero.default.redispatch(  # allow-torch-compute
        _FALLBACK_KEYSET, inp
    )
    if out.shape[0] == 0 and out.stride() != (1, out.shape[0]):
        # The MACA kernel gives empty selections stride (1, 1); the generic
        # and CUDA ATen contracts use a zero-sized second axis so that the
        # column-major layout stays intact (see the exact-storage test).
        return torch.empty_strided(
            out.shape, (1, out.shape[0]), dtype=out.dtype, device=out.device
        )
    # The MACA nonzero pipeline (masked select + scatter) is faster than the
    # cumsum + scatter Triton path on C550 across the benchmark shapes.
    return out


def _metax_nonzero_impl(inp, *, as_tuple=False):
    logger.debug("GEMS_METAX NONZERO_IMPL")

    # The tuple form treats a scalar as a one-element vector.
    if as_tuple and inp.ndim == 0:
        inp = inp.reshape(1)
    rank, n = inp.ndim, inp.numel()
    if n == 0:
        out = torch.empty_strided(
            (0, rank), (1, 0), dtype=torch.int64, device=inp.device
        )
    else:
        flat = inp.contiguous().view(n)
        selected = flat if flat.dtype == torch.bool else flat != 0
        prefix_sum = selected.cumsum(dim=0, dtype=torch.int64)
        count = int(prefix_sum[-1].item())
        out = torch.empty_strided(
            (count, rank), (1, count), dtype=torch.int64, device=inp.device
        )
        if count and rank:
            _nonzero_func(selected, prefix_sum, out, n, rank, inp.shape, count)
    return out.unbind(1) if as_tuple else out
