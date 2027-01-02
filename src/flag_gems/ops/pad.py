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
import math
import os
from typing import Any, Callable, List, Mapping, Tuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

logger = logging.getLogger(__name__)

_PAD_MAX_GRID_X = 65535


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
    code.writeline("import struct")
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("from triton import language as tl")
    code.newline()
    code.writeline("from flag_gems import runtime")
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
        # docstring
        code.writeline('pad_configs = runtime.get_tuned_config("pad")')
        code.writeline(
            'BLOCK_SIZE = pad_configs[0].kwargs.get("BLOCK_SIZE", 256) '
            "if pad_configs else 256"
        )
        code.writeline("if 0 < out0.numel() < BLOCK_SIZE:")
        with code.indent():
            code.writeline("BLOCK_SIZE = triton.next_power_of_2(out0.numel())")
        code.newline()

        code.writeline("if out0.numel() == 0:")
        with code.indent():
            code.writeline("return out0")
        # On Ascend an empty source need not enter the reader even when
        # every load is masked. A positive output consists only of fills.
        code.writeline(
            "if mode == 'constant' and in0.device.type == 'npu' "
            "and in0.numel() == 0:"
        )
        with code.indent():
            code.writeline("from flag_gems import fill_scalar_")
            code.writeline("return fill_scalar_(out0, value)")
        code.writeline("tiles = triton.cdiv(out0.numel(), BLOCK_SIZE)")
        code.writeline("launch_tiles = tiles")
        code.writeline("if in0.device.type in ('npu', 'gcu'):")
        with code.indent():
            code.writeline(f"launch_tiles = min(tiles, {_PAD_MAX_GRID_X})")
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

        code.writeline("# Check which dimensions have padding")
        for i in range(rank):
            code.writeline(
                f"dim{i}_has_pad = pad_before[{i}] > 0 or pad_after[{i}] > 0"
            )
        code.writeline("if in0.dtype == torch.float64:")
        with code.indent():
            code.writeline(
                'value = struct.unpack("q", struct.pack("d", float(value)))[0]'
            )
        code.writeline("IS_CONSTANT = mode == 'constant'")
        code.writeline("IS_REFLECT = mode == 'reflect'")
        code.writeline("IS_REPLICATE = mode == 'replicate'")
        code.writeline("IS_CIRCULAR = mode == 'circular'")

        code.newline()

        # grid
        code.writeline("# kernel launch")

        # launch kernel
        code.writeline("with torch_device_fn.device(in0.device):")
        with code.indent():
            # Ascend and GCU have a bounded grid.x. Keep the tuned tile
            # shape and launch disjoint ranges for larger outputs.
            code.writeline("for tile_start in range(0, tiles, launch_tiles):")
            with code.indent():
                code.writeline("grid = (min(launch_tiles, tiles - tile_start), 1, 1)")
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

                        s = ", ".join(f"bool(dim{i}_has_pad)" for i in range(rank))
                        code.writeline(f"{s}, # dim has padding flags")

                        code.writeline("in0.numel(), ")
                        code.writeline("out0.numel(), ")
                        code.writeline("value, ")
                        code.writeline("IS_CONSTANT, ")
                        code.writeline("IS_REFLECT, ")
                        code.writeline("IS_REPLICATE, ")
                        code.writeline("IS_CIRCULAR, ")
                        code.writeline("BLOCK_SIZE, ")
                        code.writeline("tile_start, ")
                code.writeline(")")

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
    non_specialize_arg_names = ["value", "tile_start"]
    code.writeline(f"@triton.jit(do_not_specialize={non_specialize_arg_names})")

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        code.writeline("in0_ptr: tl.tensor, # of tl.pointer_type")

        code.writeline("out0_ptr: tl.tensor, # of tl.pointer_type")

        if rank > 0:
            # shape for inputs
            shape_args = ", ".join(f"x_shape{j}: int" for j in range(rank))
            code.writeline(f"{shape_args}, # shape for x")

            # shape for inputs
            stride_args = ", ".join(f"in_strides{j}: int" for j in range(rank))
            code.writeline(f"{stride_args}, # stride for x")

            # shape for inputs
            stride_args = ", ".join(f"out_strides{j}: int" for j in range(rank))
            code.writeline(f"{stride_args}, # stride for out")

            # shape for inputs
            stride_args = ", ".join(f"valid_dim{j}_start: int" for j in range(rank))
            code.writeline(f"{stride_args}, # valid dim start")

            # shape for inputs
            stride_args = ", ".join(f"valid_dim{j}_end: int" for j in range(rank))
            code.writeline(f"{stride_args}, # valid dim end")

            for i in range(rank):
                code.writeline(f"dim{i}_has_pad: tl.constexpr, ")

            code.writeline("in_elem_cnt: tl.constexpr, ")
            code.writeline("out_elem_cnt: tl.constexpr, ")
            code.writeline("value, # padding value")
            code.writeline("IS_CONSTANT: tl.constexpr, ")
            code.writeline("IS_REFLECT: tl.constexpr, ")
            code.writeline("IS_REPLICATE: tl.constexpr, ")
            code.writeline("IS_CIRCULAR: tl.constexpr, ")
            code.writeline("BLOCK_SIZE: tl.constexpr, ")
            code.writeline("tile_start: int, ")

    code.writeline("):")

    with code.indent():
        code.writeline("if IS_CONSTANT and out0_ptr.dtype.element_ty == tl.float64:")
        with code.indent():
            code.writeline(
                "value = tl.cast(value, tl.int64).to(tl.float64, bitcast=True)"
            )
        code.writeline("pid = ext.program_id(0)")
        code.writeline("if out_elem_cnt > 2147483647:")
        with code.indent():
            code.writeline("pid = pid.to(tl.int64)")
        code.writeline("block_offset = (pid + tile_start) * BLOCK_SIZE")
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
                    f"""src_index_{i} = tl.where(dim{i}_has_pad & (dst_index_{i} < valid_dim{i}_start),
                        valid_dim{i}_start - dst_index_{i}, src_index_{i})"""
                )
            for i in range(rank):
                code.writeline(
                    f"""src_index_{i} = tl.where(dim{i}_has_pad & (dst_index_{i} >= valid_dim{i}_end),
                    (x_shape{i} + valid_dim{i}_start - 1) * 2 - dst_index_{i} - valid_dim{i}_start, src_index_{i})"""
                )

        code.newline()
        code.writeline("if IS_REPLICATE: ")
        with code.indent():
            for i in range(rank):
                code.writeline(
                    f"src_index_{i} = tl.where(dim{i}_has_pad & (dst_index_{i} < valid_dim{i}_start), 0, src_index_{i})"
                )
            for i in range(rank):
                end_cond = f"dst_index_{i} >= valid_dim{i}_end"
                code.writeline(
                    f"src_index_{i} = tl.where(dim{i}_has_pad & ({end_cond}), "
                    f"x_shape{i} - 1, src_index_{i})"
                )

        code.newline()
        code.writeline("if IS_CIRCULAR: ")
        with code.indent():
            for i in range(rank):
                code.writeline(
                    f"""src_index_{i} = tl.where(dim{i}_has_pad & (dst_index_{i} < valid_dim{i}_start),
                        dst_index_{i} + x_shape{i} - valid_dim{i}_start, src_index_{i})"""
                )
            for i in range(rank):
                code.writeline(
                    f"""src_index_{i} = tl.where(dim{i}_has_pad & (dst_index_{i} >= valid_dim{i}_end),
                        dst_index_{i} - valid_dim{i}_end, src_index_{i})"""
                )

        code.newline()

        code.writeline("src_offset = src_index_0 * in_strides0")
        for i in range(1, rank):
            code.writeline(f"src_offset += src_index_{i} * in_strides{i}")

        code.writeline("load_cond = src_index_0 < x_shape0")
        for i in range(1, rank):
            code.writeline(f"load_cond &= src_index_{i} < x_shape{i}")

        code.writeline("if IS_CONSTANT: ")
        with code.indent():
            # use explicit comparison and bitwise-and for non-scalar masks
            code.writeline(
                "x_val = tl.load(in0_ptr + src_offset, "
                "mask=((if_pad == 0) & load_cond & (offset < out_elem_cnt)), other=value)"
            )
        code.writeline("else: ")
        with code.indent():
            code.writeline(
                "x_val = tl.load(in0_ptr + src_offset, mask=(load_cond & (offset < out_elem_cnt)), other=0)"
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
                "_pad_wrapper",
                "_pad_wrapper_out",
                "_pad_jit_function",
                code,
            )

            file_name = f"constant_pad_rank_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}",
                file_path,
            )

            m = importlib.util.module_from_spec(spec)
            # do not expose it to sys.modules
            # sys.modules["_add_module"] = m
            spec.loader.exec_module(m)
            overload = getattr(m, "_pad_wrapper")
            self.overloads[key] = overload
        return overload(*args, **kwargs)

    def arg_key(self, *args):
        tensors = [item for item in args if torch.is_tensor(item)]
        max_rank = max(item.ndim for item in tensors)
        return max_rank


_pad_func = PadFunction()


@triton.jit
def _dense_constant_pad(
    src,
    dst,
    n,
    fill,
    SHAPE: tl.constexpr,
    OUT: tl.constexpr,
    LEFT: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    linear = i
    offset = tl.zeros((BLOCK,), tl.int32)
    valid = i < n
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = linear % OUT[d] - LEFT[d]
        valid = valid & (coordinate >= 0) & (coordinate < SHAPE[d])
        offset += coordinate * STRIDES[d]
        linear = linear // OUT[d]
    x = tl.load(src + tl.where(valid, offset, 0), valid, other=fill)
    tl.store(dst + i, x, i < n)


def pad(self, pad, mode="constant", value=None):
    logger.debug("GEMS PAD")

    ndim = self.ndim
    if len(pad) % 2 or len(pad) > 2 * ndim:
        raise RuntimeError("padding length must be even and at most twice input rank")
    for i in range(len(pad) // 2):
        size = self.shape[ndim - 1 - i]
        if size + min(pad[2 * i], 0) + min(pad[2 * i + 1], 0) < 0:
            raise RuntimeError("negative padding exceeds the input dimension")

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

    if mode not in ("constant", "reflect", "replicate", "circular"):
        raise NotImplementedError(f"unsupported padding mode: {mode}")
    if ndim == 0:
        from flag_gems.ops.clone import clone

        return clone(self)
    if mode == "circular" and any(amount < 0 for amount in pad):
        pad = list(pad)
        for i in range(len(pad) // 2):
            axis = ndim - 1 - i
            left, right = pad[2 * i : 2 * i + 2]
            start = max(-left, 0)
            size = self.shape[axis] - start - max(-right, 0)
            if size < 0:
                raise RuntimeError("negative padding exceeds the input dimension")
            if max(left, right) > size:
                raise RuntimeError(
                    "circular padding exceeds the cropped input dimension"
                )
            self = self.narrow(axis, start, size)
            pad[2 * i : 2 * i + 2] = [max(left, 0), max(right, 0)]
    if (
        runtime.device.vendor_name == "iluvatar"
        and mode == "constant"
        and ndim <= 4
        and self.is_contiguous()
        and not self.is_neg()
        and self.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and 0 < self.numel() < 2**31
        and all(p >= 0 for p in pad)
        and isinstance(value, (int, float))
    ):
        left = [0] * ndim
        shape = list(self.shape)
        for i in range(pad_pairs):
            left[-1 - i] = pad[2 * i]
            shape[-1 - i] += pad[2 * i] + pad[2 * i + 1]
        if math.prod(shape) < 2**31:
            out = torch.empty(shape, device=self.device, dtype=self.dtype)
            with runtime.torch_device_fn.device(self.device):
                _dense_constant_pad[(triton.cdiv(out.numel(), 1024),)](
                    self,
                    out,
                    out.numel(),
                    float(value),
                    tuple(self.shape),
                    tuple(shape),
                    tuple(left),
                    tuple(self.stride()),
                    1024,
                )
            return out
    out = _pad_func(self, pad, mode, value)
    return out


class _ConstantPadNdFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, self, pad_list, value):
        ctx.pad_list = list(pad_list)
        ctx.save_for_backward(self)
        return pad(self, pad_list, mode="constant", value=value)

    @staticmethod
    def backward(ctx, grad_output):
        # ``aten::constant_pad_nd`` has no standalone backward operator, so the
        # gradient runs a Triton kernel from
        # ``flag_gems.ops.constant_pad_nd_backward``.
        (self,) = ctx.saved_tensors
        from flag_gems.ops.constant_pad_nd_backward import constant_pad_nd_backward

        return constant_pad_nd_backward(grad_output, self, ctx.pad_list), None, None


def constant_pad_nd(self, pad_list, value=0):
    if torch.is_grad_enabled() and self.requires_grad:
        return _ConstantPadNdFunction.apply(self, pad_list, value)
    return pad(self, pad_list, mode="constant", value=value)
