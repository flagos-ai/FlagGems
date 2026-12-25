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

from flag_gems.utils.code_cache import cache_dir
from flag_gems.utils.code_utils import IndentedBuffer

logger = logging.getLogger(__name__)

_EXACT_CONSTANT_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


# --------------------------- padding wrapper genration -----------------------------------
def parameter_for_wrapper() -> str:
    """Generate parameter declaration with type annotation for wrapper function.
    Example: in0: torch.Tensor, val0: float, out0: torch.Tensor
    """
    parameters: List[str] = []

    parameters.append("in0")
    parameters.append("pad")
    parameters.append("mode")
    parameters.append("value=0")
    return ", ".join(parameters)


def parameter_for_wrapper_out() -> str:
    """Generate parameter declaration with type annotation for wrapper function.
    Example: in0: torch.Tensor, val0: float, out0: torch.Tensor
    """
    parameters: List[str] = []

    parameters.append("in0")
    parameters.append("out0")
    parameters.append("dst_shape")
    parameters.append("pad_before")
    parameters.append("pad_after")
    parameters.append("mode")
    parameters.append("value=0")

    return ", ".join(parameters)


def parameter_ref_for_wrapper() -> str:
    """Generate parameter reference for wrapper function.
    Example: in0, val0, out0, out0_offset
    """
    parameters: List[str] = []

    parameters.append("in0")
    parameters.append("out0")
    parameters.append("dst_shape")
    parameters.append("pad_before")
    parameters.append("pad_after")
    parameters.append("mode")
    parameters.append("value")

    return ", ".join(parameters)


def output_ref_for_wrapper() -> str:
    return "out0"


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import math")
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("from triton import language as tl")
    code.newline()
    code.writeline("from flag_gems.utils.libentry import libentry")
    code.writeline("from flag_gems.runtime import torch_device_fn")
    code.writeline("from flag_gems.utils import triton_lang_extension as ext")
    code.writeline("from flag_gems.utils.type_utils import type_promotion")
    code.newline()
    code.newline()
    return code


def generate_functional_padding_wrapper(
    wrapper_name: str,
    destination_passing_func_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # wrapper signature
    parameters: str = parameter_for_wrapper()
    wrapper_signature: str = f"def {wrapper_name}({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        code.writeline("ndim = in0.ndim")
        code.writeline("pad_size = len(pad)")
        code.writeline("assert pad_size % 2 == 0")
        code.newline()
        code.writeline("pad_before = [0 for _ in range(ndim)]")
        code.writeline("pad_after = [0 for _ in range(ndim)]")
        code.newline()
        code.writeline("pad_pair = pad_size // 2 ")
        code.writeline("for i in range(pad_pair): ")
        with code.indent():
            code.writeline("pad_before[ndim - i - 1] = pad[2 * i]")
            code.writeline("pad_after[ndim - i - 1] = pad[2 * i + 1]")
        code.writeline("dst_shape = list(in0.shape)")
        code.writeline("for i in range(ndim): ")
        with code.indent():
            code.writeline("dst_shape[i] += pad_before[i] + pad_after[i]")

        code.writeline(
            ("out0 = torch.empty(dst_shape, device=in0.device, dtype=in0.dtype)")
        )

        # call destination_passing_func
        output_names: str = output_ref_for_wrapper()
        call_str = (
            f"{output_names} = {destination_passing_func_name}"
            f"({parameter_ref_for_wrapper()})"
        )
        code.writeline(call_str)

        return_str = "return out0"
        code.writeline(return_str)
        code.newline()
        code.newline()

    return code


def generate_destination_passing_padding_wrapper(
    rank: int,
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # wrapper signature
    parameters: str = parameter_for_wrapper_out()

    wrapper_signature: str = f"def {wrapper_name}({parameters}):"
    code.writeline(wrapper_signature)

    with code.indent():
        # Zero-sized output: a negative pad may crop some dimension down to 0
        # (e.g. pad=(-5, 0) on a size-5 dim).  `next_power_of_2(0)` is 0, so the
        # grid computation below would divide by a zero tile size.  There is
        # nothing to launch for an empty output -> return it as-is.
        code.writeline("if out0.numel() == 0: ")
        with code.indent():
            code.writeline("return out0")
        code.newline()
        # docstring
        code.writeline("num_ctas = 12")
        code.writeline(
            "BLOCK_SIZE = triton.next_power_of_2(triton.cdiv(out0.numel(), num_ctas))"
        )
        # NOTE (kunlunxin/XPU): cap BLOCK_SIZE so it never becomes a giant
        # constexpr tile. The original `next_power_of_2(cdiv(numel, 12))` produced
        # e.g. `tensor<67108864>` (67M-element) tiles for the 655M/1G benchmark
        # outputs, exploding the IR to ~1.1GB. The kernel already covers the whole
        # output via `grid = cdiv(numel, BLOCK_SIZE)` + `mask=offset<out_elem_cnt`,
        # so bounding the tile just uses more (smaller) programs with identical
        # semantics for every mode.
        code.writeline("BLOCK_SIZE = min(BLOCK_SIZE, 8192)")
        code.writeline("grid = (triton.cdiv(out0.numel(), BLOCK_SIZE), 1, 1)")
        code.newline()

        code.writeline("x_shape = in0.shape")
        code.writeline("in_strides0 = in0.stride()")
        code.writeline("out_strides = out0.stride()")

        # input strides for each input tensor w.r.t. the task index space
        if rank > 0:
            code.writeline("# strides of each tensor argument w.r.t the task space")
            for i in range(rank):
                code.writeline(f"valid_dim{i}_start = pad_before[{i}]")

                code.writeline(f"valid_dim{i}_end = dst_shape[{i}] - pad_after[{i}]")

        code.newline()

        code.writeline("IS_CONSTANT = mode == 'constant'")
        code.writeline("IS_REFLECT = mode == 'reflect'")
        code.writeline("IS_REPLICATE = mode == 'replicate'")
        code.writeline("IS_CIRCULAR = mode == 'circular'")

        code.newline()

        # grid
        code.writeline("# kernel launch")
        code.writeline("import os")
        code.writeline('os.environ["TRITONXPU_OTHER_SIM"] = "1"')
        code.writeline('os.environ["TRITONXPU_STORE_MASK_SIM"] = "1"')
        # launch kernel
        code.writeline("with torch_device_fn.device(in0.device):")
        with code.indent():
            kernel_launch: str = f"{kernel_name}[grid]("
            code.writeline(kernel_launch)

            with code.indent():
                code.writeline("in0, out0, ")

                if rank > 0:
                    s = ", ".join(f"x_shape[{j}]" for j in range(rank))
                    code.writeline(f"{s}, # shape for x")

                    s = ", ".join(f"in_strides0[{j}]" for j in range(rank))
                    code.writeline(f"{s}, # stride for x")

                    s = ", ".join(f"out_strides[{j}]" for j in range(rank))
                    code.writeline(f"{s}, # stride for out")

                    s = ", ".join(f"valid_dim{j}_start" for j in range(rank))
                    code.writeline(f"{s}, # valid dim start")

                    s = ", ".join(f"valid_dim{j}_end" for j in range(rank))
                    code.writeline(f"{s}, # valid dim end")

                    code.writeline("in0.numel(), ")
                    code.writeline("out0.numel(), ")
                    code.writeline("value, ")
                    code.writeline("IS_CONSTANT, ")
                    code.writeline("IS_REFLECT, ")
                    code.writeline("IS_REPLICATE, ")
                    code.writeline("IS_CIRCULAR, ")
                    code.writeline("BLOCK_SIZE, ")
                    code.writeline("buffer_size_limit=512, ")
            code.writeline(")")

        code.writeline('if "TRITONXPU_OTHER_SIM" in os.environ: ')
        with code.indent():
            code.writeline('del os.environ["TRITONXPU_OTHER_SIM"]')

        code.writeline('if "TRITONXPU_STORE_MASK_SIM" in os.environ: ')
        with code.indent():
            code.writeline('del os.environ["TRITONXPU_STORE_MASK_SIM"]')

        code.writeline("return out0")
        code.newline()
        code.newline()
    return code


def generate_pad_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # make the inlined function visible in the context
    code.newline()

    # the decorators
    code.writeline("@libentry()")
    non_specialize_arg_names = ["value"]
    code.writeline(f"@triton.jit(do_not_specialize={non_specialize_arg_names})")

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        code.writeline("in0_ptr: tl.tensor, # of tl.pointer_type")

        code.writeline("out0_ptr: tl.tensor, # of tl.pointer_type")

        if rank > 0:
            # shape for inputs
            shape_args = ", ".join(f"x_shape{j}: tl.constexpr" for j in range(rank))
            code.writeline(f"{shape_args}, # shape for x")

            # shape for inputs
            stride_args = ", ".join(f"in_strides{j}: tl.constexpr" for j in range(rank))
            code.writeline(f"{stride_args}, # stride for x")

            # shape for inputs
            stride_args = ", ".join(
                f"out_strides{j}: tl.constexpr" for j in range(rank)
            )
            code.writeline(f"{stride_args}, # stride for out")

            # shape for inputs
            stride_args = ", ".join(
                f"valid_dim{j}_start: tl.constexpr" for j in range(rank)
            )
            code.writeline(f"{stride_args}, # valid dim start")

            # shape for inputs
            stride_args = ", ".join(
                f"valid_dim{j}_end: tl.constexpr" for j in range(rank)
            )
            code.writeline(f"{stride_args}, # valid dim end")

            code.writeline("in_elem_cnt: tl.constexpr, ")
            code.writeline("out_elem_cnt: tl.constexpr, ")
            code.writeline("value, # padding value")
            code.writeline("IS_CONSTANT: tl.constexpr, ")
            code.writeline("IS_REFLECT: tl.constexpr, ")
            code.writeline("IS_REPLICATE: tl.constexpr, ")
            code.writeline("IS_CIRCULAR: tl.constexpr, ")
            code.writeline("BLOCK_SIZE: tl.constexpr, ")

    code.writeline("):")

    with code.indent():
        code.writeline("pid = ext.program_id(0)")
        code.writeline("block_offset = pid * BLOCK_SIZE")
        code.writeline("offset = block_offset + tl.arange(0, BLOCK_SIZE)")
        code.newline()

        code.writeline("remaining = offset ")
        for i in range(rank):
            code.writeline(f"idx = remaining // out_strides{i}")
            code.writeline(f"dst_index_{i} = idx")
            code.writeline(f"remaining = remaining - idx * out_strides{i}")
            code.newline()

        code.writeline("if_pad_false_mask = tl.zeros((BLOCK_SIZE, ), dtype=tl.int32)")
        code.writeline("if_pad_true_mask = tl.full((BLOCK_SIZE, ), 1, dtype=tl.int32)")

        code.writeline(
            "cond = ((dst_index_0 >= valid_dim0_start) & (dst_index_0 < valid_dim0_end))"
        )

        for i in range(1, rank):
            code.writeline(
                f"cond &= ((dst_index_{i} >= valid_dim{i}_start) & (dst_index_{i} < valid_dim{i}_end))"
            )

        code.writeline(
            "if_pad = tl.where(cond, if_pad_false_mask, if_pad_true_mask).to(tl.int1)"
        )

        for i in range(rank):
            code.writeline(f"src_index_{i} = dst_index_{i} - valid_dim{i}_start ")

        for i in range(rank):
            code.writeline(
                f"src_index_{i} = tl.where(src_index_{i} < 0, 0, src_index_{i})"
            )

        code.newline()
        code.writeline("if IS_REFLECT: ")
        with code.indent():
            for i in range(rank):
                code.writeline(
                    f"""src_index_{i} = tl.where(dst_index_{i} < valid_dim{i}_start,
                        valid_dim{i}_start - dst_index_{i}, src_index_{i})"""
                )
            for i in range(rank):
                code.writeline(
                    f"""src_index_{i} = tl.where(dst_index_{i} >= valid_dim{i}_end,
                    (x_shape{i} + valid_dim{i}_start - 1) * 2 - dst_index_{i} - valid_dim{i}_start, src_index_{i})"""
                )

        code.newline()
        code.writeline("if IS_REPLICATE: ")
        with code.indent():
            for i in range(rank):
                code.writeline(
                    f"src_index_{i} = tl.where(dst_index_{i} < valid_dim{i}_start, 0, src_index_{i})"
                )
            for i in range(rank):
                code.writeline(
                    f"src_index_{i} = tl.where(dst_index_{i} >= valid_dim{i}_end, x_shape{i} - 1, src_index_{i})"
                )

        code.newline()
        code.writeline("if IS_CIRCULAR: ")
        with code.indent():
            for i in range(rank):
                code.writeline(
                    f"""src_index_{i} = tl.where(dst_index_{i} < valid_dim{i}_start,
                        dst_index_{i} + x_shape{i} - valid_dim{i}_start, src_index_{i})"""
                )
            for i in range(rank):
                code.writeline(
                    f"""src_index_{i} = tl.where(dst_index_{i} >= valid_dim{i}_end,
                        dst_index_{i} - valid_dim{i}_end, src_index_{i})"""
                )

        code.newline()

        code.writeline("src_offset = src_index_0 * in_strides0")
        for i in range(1, rank):
            code.writeline(f"src_offset += src_index_{i} * in_strides{i}")

        code.writeline(f"load_cond = src_index_{i} < x_shape{i}")
        for i in range(1, rank):
            code.writeline(f"load_cond &= src_index_{i} < x_shape{i}")

        code.writeline("if IS_CONSTANT: ")
        with code.indent():
            code.writeline(
                "x_val = tl.load(in0_ptr + src_offset, mask=((if_pad == 0) & load_cond), other=value)"
            )
        code.writeline("else: ")
        with code.indent():
            code.writeline(
                "x_val = tl.load(in0_ptr + src_offset, mask=load_cond, other=0)"
            )
        code.writeline("tl.store(out0_ptr + offset, x_val, mask=offset < out_elem_cnt)")

    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    destination_passing_func_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    shape = inputs[0].shape
    rank = len(shape)

    # the only runtime determined factor is the rank of the task space
    code = generate_imports(code)
    code = generate_functional_padding_wrapper(
        wrapper_name, destination_passing_func_name, code
    )
    code = generate_destination_passing_padding_wrapper(
        rank, destination_passing_func_name, kernel_name, code
    )
    code = generate_pad_kernel(rank, kernel_name, code)
    return code


class PadFunction:
    """Utility to generate function for general pointwise operation. It generate wrapper & JITFunction
    which are specialized according to the rank of the task space(the broadcasted shape of all input tensors).
    The generated code are written out to the cache directory (defaults to ~/.flaggems).
    """

    def __init__(self):
        self.pid = os.getpid()
        self.overloads: Mapping[str, Callable] = {}

    def __call__(self, *args, **kwargs):
        # note: kwargs should not be used in JITFunction directly
        key = f"{self.arg_key(*args)}"
        if key in self.overloads:
            overload = self.overloads[key]
        else:
            # generate file & import it
            code = IndentedBuffer()
            code = generate_code(
                args,
                "_wrapper",
                "_wrapper_out",
                "_jit_function",
                code,
            )

            file_name = f"constant_pad_rank_{key}_pid_{self.pid}.py"

            with open(cache_dir() / file_name, "wt", encoding="utf-8") as f:
                f.write(code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}_pid_{self.pid}",
                f.name,
            )

            m = importlib.util.module_from_spec(spec)
            # do not expose it to sys.modules
            # sys.modules["_add_module"] = m
            spec.loader.exec_module(m)
            overload = getattr(m, "_wrapper")
            self.overloads[key] = overload
        return overload(*args, **kwargs)

    def arg_key(self, *args):
        tensors = [item for item in args if torch.is_tensor(item)]
        max_rank = max(item.ndim for item in tensors)
        return max_rank


_pad_func = PadFunction()


def _constant_pad_fast(self, pad, value):
    """Fast path for `mode == "constant"` with non-negative pads.

    The generated `_pad_func` kernel walks every output element and recovers its
    multi-dim index with per-element `//` / `%` (divmod) against the output
    strides, which is both compute-heavy and (with the unbounded tile) IR-heavy.
    For constant padding the result is simply: an output prefilled with `value`,
    with the input block copied into the interior. That is two pure-bandwidth
    passes (fill + interior copy) and no index arithmetic, matching how torch
    itself implements constant pad.

    The interior is a *strided* narrow view of the output. Writing into it with
    the gems `copy_` (`interior.copy_(self)`) is catastrophic on kunlunxin: the
    gems triton `_copy_kernel` degrades to fully discrete access for a strided
    fp16/bf16 destination (~83x slower than native, e.g. 21.6ms vs 0.26ms for a
    [64,512,512] pad), and its CompositeExplicitAutograd fallback is just as slow.
    We instead invoke the ATen `_copy_from` primitive directly: gems overrides
    only `copy_`/`copy`, never `_copy_from`, so this reaches the vendor's native
    strided-copy engine (fast for every dtype) even while `use_gems` is active.
    """
    ndim = self.ndim
    pad_pairs = len(pad) // 2

    pad_before = [0 for _ in range(ndim)]
    pad_after = [0 for _ in range(ndim)]
    for i in range(pad_pairs):
        pad_before[ndim - 1 - i] = pad[2 * i]
        pad_after[ndim - 1 - i] = pad[2 * i + 1]

    dst_shape = [self.shape[i] + pad_before[i] + pad_after[i] for i in range(ndim)]

    out = torch.empty(dst_shape, device=self.device, dtype=self.dtype)
    out.fill_(value)
    if self.numel() == 0:
        return out

    # narrow the output down to the interior region that receives the input
    interior = out
    for d in range(ndim):
        interior = interior.narrow(d, pad_before[d], self.shape[d])
    # Native strided copy (bypasses the slow gems strided copy_). `_copy_from`
    # copies `self` into `interior` and handles non-contiguous src correctly.
    torch.ops.aten._copy_from(self, interior, False)
    return out


def _constant_pad_integer(self, pad, value):
    if len(pad) % 2 or len(pad) > 2 * self.ndim:
        raise RuntimeError("padding length must be even and at most twice input rank")

    crop_specs = []
    positive_pads = []
    for pair in range(len(pad) // 2):
        axis = self.ndim - pair - 1
        left, right = pad[2 * pair : 2 * pair + 2]
        start = max(-left, 0)
        length = self.size(axis) - start - max(-right, 0)
        if length < 0:
            raise RuntimeError("negative padding exceeds the input dimension")
        crop_specs.append((axis, start, length))
        positive_pads.extend((max(left, 0), max(right, 0)))

    for axis, start, length in crop_specs:
        if length != self.size(axis):
            self = self.narrow(axis, start, length)
    if not any(positive_pads):
        from flag_gems import clone

        return clone(self, memory_format=torch.contiguous_format)

    # The shared masked-load kernel does not preserve integral fills on XPU.
    # Keep the Scalar intact across fill_ and copy the cropped interior.
    return _constant_pad_fast(self, positive_pads, 0 if value is None else value)


def pad(self, pad, mode="constant", value=None):
    logger.debug("GEMS_KUNLUNXIN PAD")
    if mode == "constant" and self.dtype in _EXACT_CONSTANT_DTYPES and self.ndim > 0:
        return _constant_pad_integer(self, pad, value)
    if mode == "constant" and (
        self.ndim == 0
        or not self.dtype.is_floating_point
        or self.dtype == torch.float64
    ):
        from flag_gems.ops.pad import pad as common_pad

        return common_pad(self, pad, mode, value)
    if mode == "circular" and any(amount < 0 for amount in pad):
        from flag_gems.ops.pad import pad as common_pad

        return common_pad(self, pad, mode, value)

    ndim = self.ndim

    if value is None:
        value = 0.0

    pad_pairs = len(pad) // 2

    if mode == "reflect":
        for i in range(pad_pairs):
            pad_l, pad_r = pad[2 * i], pad[2 * i + 1]
            input_size = self.shape[ndim - 1 - i]
            assert (
                pad_l < input_size and pad_r < input_size
            ), f"padding size should be less than the corresponding input dimension, \
                 but got padding size: {pad_l}, {pad_r}, input size: {self.shape}"

    if mode == "circular":
        for i in range(pad_pairs):
            pad_l, pad_r = pad[2 * i], pad[2 * i + 1]
            input_size = self.shape[ndim - 1 - i]
            assert (
                pad_l <= input_size and pad_r <= input_size
            ), "Padding value causes wrapping around more than once."

    # Fast constant path: only for non-negative pads (negative pads crop, which
    # the narrow/copy shortcut cannot express -> fall back to the general kernel).
    #
    # This path fills the output then writes the input into a strided interior
    # view via the ATen `_copy_from` primitive (native strided copy). Because it
    # no longer relies on the gems `copy_` (whose triton kernel is both slow and,
    # for a last-dim-only narrow on ndim >= 5 fp16/bf16, buggy), there is no rank
    # restriction: `_copy_from` is correct and fast for every rank and dtype.
    if mode == "constant" and all(p >= 0 for p in pad):
        return _constant_pad_fast(self, pad, float(value))

    out = _pad_func(self, pad, mode, float(value))
    return out


def constant_pad_nd(self, pad_list, value=0):
    if self.dtype in _EXACT_CONSTANT_DTYPES and self.ndim > 0:
        return _constant_pad_integer(self, pad_list, value)
    if (
        self.ndim == 0
        or not self.dtype.is_floating_point
        or self.dtype == torch.float64
    ):
        from flag_gems.ops.pad import constant_pad_nd as common_pad

        return common_pad(self, pad_list, value)
    return pad(self, pad_list, mode="constant", value=value)
