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
import triton
import triton.language as tl
from packaging import version

from flag_gems.ops.prod import reduce_mul
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.memory_overlap import assert_no_overlap
from flag_gems.utils.reduction_helpers import contiguous_cast, copy_to
from flag_gems.utils.shape_utils import (
    MemOverlap,
    has_internal_overlapping,
    restride_dim,
)

logger = logging.getLogger(__name__)

# ATen added nonempty int32 indices in 2.8. Earlier versions only accept int64.
_SCATTER_INDEX_DTYPES = (
    (torch.int32, torch.int64)
    if version.parse(torch.__version__.split("+", 1)[0]).release[:2] >= (2, 8)
    else (torch.int64,)
)
_SCATTER_INDEX_MESSAGE = "/".join(
    str(dt).split(".")[-1] for dt in _SCATTER_INDEX_DTYPES
)

LEGACY_REDUCTIONS = {"add": "sum", "multiply": "prod"}


@triton.jit(debug=False)
def _scatter_bounds_kernel(
    index,
    status,
    n,
    size,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK).to(tl.int64)
    valid = tl.full((BLOCK,), 1, tl.int32)
    for start in range(pid * BLOCK, n, tl.num_programs(0) * BLOCK):
        linear = start + lane
        live = linear < n
        rem = tl.where(live, linear, 0)
        addr = tl.full((BLOCK,), 0, tl.int64)
        for d in tl.static_range(len(SHAPE) - 1, -1, -1):
            addr += (rem % SHAPE[d]) * STRIDES[d]
            rem = rem // SHAPE[d]
        value = tl.load(index + addr, live, other=0).to(tl.int64)
        valid = valid & ((~live) | ((value >= 0) & (value < size))).to(tl.int32)
    tl.store(status + pid, tl.min(valid, axis=0))


@triton.jit(do_not_specialize=["start"])
def _kunlun_set_block(
    src,
    index,
    out,
    start,
    SHAPE: tl.constexpr,
    SS: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    DIM: tl.constexpr,
    SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = start + tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    src_offset = tl.full((BLOCK,), 0, tl.int64)
    idx_offset = tl.full((BLOCK,), 0, tl.int64)
    dst_offset = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        loc = i % SHAPE[axis]
        i = i // SHAPE[axis]
        src_offset += loc * SS[axis]
        idx_offset += loc * IS[axis]
        if axis != DIM:
            dst_offset += loc * OS[axis]
    col = tl.load(index + idx_offset).to(tl.int64)
    # Keep even a rejected index within the physical allocation while
    # the preceding device-side bounds check propagates its error.
    col = tl.maximum(0, tl.minimum(col, SIZE - 1))
    value = tl.load(src + src_offset)
    tl.store(out + dst_offset + col * OS[DIM], value)


def _kunlun_set(src, index, out, dim):
    # A partial indirect store on XPU can also write the last value into
    # the first row. Use the bounds-check tile size for full blocks and
    # split just the remainder into exact powers of two. No masked stores.
    if not out.size(dim):
        raise RuntimeError("scatter index out of bounds")
    left = index.numel()
    start = 0
    while left:
        block = min(256, 1 << (left.bit_length() - 1))
        grid = left // block
        _kunlun_set_block[(grid,)](
            src,
            index,
            out,
            start,
            tuple(index.shape),
            src.stride(),
            index.stride(),
            out.stride(),
            dim,
            out.size(dim),
            block,
        )
        start += grid * block
        left -= grid * block


@triton.jit(do_not_specialize=["start", "first", "span"])
def _kunlun_reduce_line(
    src,
    index,
    out,
    start,
    first,
    span,
    SHAPE: tl.constexpr,
    SS: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    DIM: tl.constexpr,
    SIZE: tl.constexpr,
    ADD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One destination per program. Neither duplicate keys nor padding can
    # race a store. The next chunk of a long line runs on the same stream.
    i = start + tl.program_id(0).to(tl.int64)
    target = i % SIZE
    i = i // SIZE
    col = first + tl.arange(0, BLOCK).to(tl.int64)
    valid = col < span
    col = tl.minimum(col, span - 1)
    src_offset = col * SS[DIM]
    idx_offset = col * IS[DIM]
    dst_offset = target * OS[DIM]
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        if axis != DIM:
            loc = i % SHAPE[axis]
            i = i // SHAPE[axis]
            src_offset += loc * SS[axis]
            idx_offset += loc * IS[axis]
            dst_offset += loc * OS[axis]
    idx = tl.load(index + idx_offset).to(tl.int64)
    take = valid & (idx == target)
    value = tl.load(src + src_offset)
    base = tl.load(out + dst_offset)
    if ADD:
        acc = base + tl.sum(tl.where(take, value, 0), 0)
    else:
        acc = base * tl.reduce(tl.where(take, value, 1), 0, reduce_mul)
    tl.store(out + dst_offset, acc)


def _kunlun_add_rows(src, index, out, dim):
    # Reuse the vendor's on-chip accumulator for supported row widths.
    # Only pack the active region. Preserve untouched columns and holes.
    from flag_gems.runtime.backend._kunlunxin.ops.scatter_add_ import (
        _try_scatter_add_2d_tle,
    )

    shape = list(index.shape)
    shape[dim] = out.size(dim)
    dst = out.as_strided(shape, out.stride()).movedim(dim, -1)
    packed = contiguous_cast(dst)
    width = out.size(dim)
    span = index.size(dim)
    idx = contiguous_cast(index.movedim(dim, -1)).view(-1, span)
    values = contiguous_cast(src.movedim(dim, -1)).view(-1, span)
    if _try_scatter_add_2d_tle(packed.view(-1, width), 1, idx, values) is None:
        return False
    if packed is not dst:
        copy_to(dst, packed)
    return True


def _kunlun_reduce(src, index, out, dim, reduce):
    width = out.size(dim)
    span = index.size(dim)
    n = index.numel() // span * width
    if (
        reduce == "add"
        and out.dtype == torch.float32
        and 0 < width <= 65536
        and max(n, index.numel()) < 2**31
        and _kunlun_add_rows(src, index, out, dim)
    ):
        return
    # Exact integer and unsupported-layout path. No global XPU atomics.
    block = min(1024, triton.next_power_of_2(span))
    for start in range(0, n, 2**30):
        grid = min(n - start, 2**30)
        for first in range(0, span, block):
            _kunlun_reduce_line[(grid,)](
                src,
                index,
                out,
                start,
                first,
                span,
                tuple(index.shape),
                src.stride(),
                index.stride(),
                out.stride(),
                dim,
                width,
                reduce == "add",
                block,
            )


@triton.jit
def _kunlun_all_tiles(status, result, count, BLOCK: tl.constexpr):
    # The generic XPU all may report false for a completely valid partial
    # tile. Repeat the last flag for padding, preserving the integer min.
    i = tl.arange(0, BLOCK)
    value = tl.load(status + tl.minimum(i, count - 1))
    tl.store(result, tl.min(value, axis=0))


def _check_kunlun_scatter_bounds(index, size):
    # XPU cannot rely on device assertions. Compare indices as integers
    # (the vendor scalar comparisons round to fp32) before any scatter writes.
    import flag_gems

    n = index.numel()
    grid = min(triton.cdiv(n, 256), 4096)
    status = torch.empty((grid,), dtype=torch.int32, device=index.device)
    _scatter_bounds_kernel[(grid,)](
        index, status, n, size, tuple(index.shape), index.stride(), 256
    )
    result = status
    if grid > 1:
        result = torch.empty((), dtype=torch.int32, device=index.device)
        _kunlun_all_tiles[(1,)](status, result, grid, triton.next_power_of_2(grid))
    flag_gems._assert_async(result, "scatter index out of bounds")


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("from flag_gems import runtime")
    code.writeline("import flag_gems")
    # code.writeline("from flag_gems.utils import triton_lang_extension as ext")
    code.newline()
    code.newline()
    return code


def generate_scatter_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # make the inlined function visible in the context
    code.newline()

    # the autotune function

    code.writeline("def heur_block(args):")
    with code.indent():
        code.writeline("if(flag_gems.vendor_name in ['metax', 'iluvatar']):")
        with code.indent():
            code.writeline("return 256")
        code.writeline("return 128")
    code.newline()
    code.newline()

    code.writeline("def loop_count(args):")
    with code.indent():
        code.writeline("return 4")
    code.newline()
    code.newline()

    # the decorators
    code.writeline("@libentry()")
    code.writeline("@triton.heuristics(")
    with code.indent():
        code.writeline("{")
        with code.indent():
            code.writeline('"BLOCK": heur_block,')
            code.writeline('"LOOP": loop_count,')
        code.writeline("}")
    code.writeline(")")
    inp_stride_vars = ",".join(f"'inp_stride_{i}'" for i in range(rank))
    index_stride_vars = ",".join(f"'index_stride_{i}'" for i in range(rank))
    src_stride_vars = ",".join(f"'src_stride_{i}'" for i in range(rank))
    shape_vars = ",".join(f"'shape_{i}'" for i in range(rank))
    kunlun = device.vendor_name == "kunlunxin"
    code.writeline(
        f"@triton.jit(debug={not kunlun}, do_not_specialize=['N','stride_dim','inp_size_dim',"
        f"{inp_stride_vars},{index_stride_vars},{src_stride_vars},{shape_vars}])"
    )

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        if rank > 0:
            code.writeline("src_strided,")
            code.writeline("index,")
            code.writeline("inp,")
            code.writeline("out,")

            stride_args = ", ".join(f"inp_stride_{i}: int" for i in range(rank))
            code.writeline(f"{stride_args}, # stride for inp")

            stride_args = ", ".join(f"index_stride_{i}: int" for i in range(rank))
            code.writeline(f"{stride_args}, # stride for index")

            stride_args = ", ".join(f"src_stride_{i}: int" for i in range(rank))
            code.writeline(f"{stride_args}, # stride for src")

            shape_args = ", ".join(f"shape_{i}: int" for i in range(rank))
            code.writeline(f"{shape_args}, # shape")
            code.writeline("inp_size_dim,")
            code.writeline("stride_dim,")
            code.writeline("N,")
            # reduce options
            code.writeline("IS_ADD: tl.constexpr,")
            code.writeline("IS_MUL: tl.constexpr,")
            code.writeline("BLOCK: tl.constexpr,")
            code.writeline("LOOP: tl.constexpr,")
            code.writeline("INT32_OFFSET: tl.constexpr")

    code.writeline("):")

    # Kernel Code
    with code.indent():
        code.writeline("pid = tl.program_id(0)")
        code.writeline("if not INT32_OFFSET:")
        with code.indent():
            code.writeline("pid = pid.to(tl.int64)")
        code.writeline("offsets = pid * LOOP * BLOCK + tl.arange(0, BLOCK)")

        #   1. Calculate inp_offsets and idx_offsets
        code.writeline("for loop_iter in tl.static_range(LOOP):")
        with code.indent():
            code.writeline("mask = offsets < N")
            code.writeline("cur_idx = offsets")
            code.writeline("if INT32_OFFSET:")
            with code.indent():
                code.writeline("inp_offsets = tl.zeros((BLOCK, ), dtype=tl.int32)")
                code.writeline("idx_offsets = tl.zeros((BLOCK, ), dtype=tl.int32)")
                code.writeline("src_offsets = tl.zeros((BLOCK, ), dtype=tl.int32)")
            code.writeline("else:")
            with code.indent():
                code.writeline("inp_offsets = tl.zeros((BLOCK, ), dtype=tl.int64)")
                code.writeline("idx_offsets = tl.zeros((BLOCK, ), dtype=tl.int64)")
                code.writeline("src_offsets = tl.zeros((BLOCK, ), dtype=tl.int64)")
            for i in range(rank)[::-1]:
                code.writeline("if INT32_OFFSET:")
                with code.indent():
                    code.writeline(f"shape_{i} = shape_{i}.to(tl.int32)")
                    code.writeline(f"inp_stride_{i} = inp_stride_{i}.to(tl.int32)")
                    code.writeline(f"index_stride_{i} = index_stride_{i}.to(tl.int32)")
                    code.writeline(f"src_stride_{i} = src_stride_{i}.to(tl.int32)")
                code.writeline(f"mod = cur_idx % shape_{i}")
                code.writeline(f"inp_offsets += mod * inp_stride_{i}")
                code.writeline(f"idx_offsets += mod * index_stride_{i}")
                code.writeline(f"src_offsets += mod * src_stride_{i}")
                if i != 0:
                    code.writeline(f"cur_idx = cur_idx // shape_{i}")

            #   2. Use offsets to scatter
            code.writeline(
                "cur_src = tl.load(src_strided + src_offsets, mask=mask, other=0)"
            )
            code.writeline(
                "cur_index = tl.load(index + idx_offsets, mask=mask, other=0)"
            )
            code.writeline("if INT32_OFFSET:")
            with code.indent():
                code.writeline("cur_index = cur_index.to(tl.int32)")
                code.writeline("stride_dim = stride_dim.to(tl.int32)")

            code.writeline("cur_index = cur_index.to(tl.int64)")
            code.writeline("stride_dim = stride_dim.to(tl.int64)")
            if not kunlun:
                code.writeline(
                    "tl.device_assert((~mask) | ((cur_index >= 0) & (cur_index < inp_size_dim)), "
                    "'scatter index out of bounds')"
                )
            code.writeline(
                "mask = mask & (cur_index >= 0) & (cur_index < inp_size_dim)"
            )
            code.writeline("dim_offsets = cur_index * stride_dim")
            code.writeline("inp_offsets += dim_offsets")
            code.newline()
            code.writeline("if IS_ADD: ")
            with code.indent():
                if device.vendor_name == "nvidia":
                    code.writeline("cur_src = cur_src.to(out.dtype.element_ty)")
                code.writeline(
                    "tl.atomic_add(out + inp_offsets, cur_src, mask=mask, sem='relaxed')"
                )
            code.writeline("elif IS_MUL: ")
            with code.indent():
                code.writeline("inp_offsets = tl.where(mask, inp_offsets, 0)")
                code.writeline("stop = ~mask")
                code.writeline("block_stop = False")
                code.writeline("while not block_stop:")
                with code.indent():
                    code.writeline
                    code.writeline("cur_inp = tl.load(out + inp_offsets)")
                    code.writeline("res = tl.where(stop, cur_inp, cur_inp * cur_src)")
                    code.writeline(
                        "cas_res = tl.atomic_cas(out + inp_offsets, cur_inp, res, sem='relaxed')"
                    )
                    code.writeline(
                        "stop |= (cur_inp == cas_res) | ((cur_inp != cur_inp) & (cas_res != cas_res))"
                    )
                    code.writeline("block_stop = tl.sum(stop.to(tl.int32)) == BLOCK")

            code.writeline("else: ")
            with code.indent():
                code.writeline("tl.store(out + inp_offsets, cur_src, mask=mask)")

            code.writeline("offsets += BLOCK")

    code.newline()
    code.newline()
    return code


def parameter_for_wrapper() -> str:
    # src_strided, index, inp, out, dim, M, N, reduce
    parameters: List[str] = []

    parameters.append("src_strided")
    parameters.append("index")
    parameters.append("inp")
    parameters.append("out")
    parameters.append("dim_size")
    parameters.append("dim_stride")
    parameters.append("N")
    parameters.append("reduce: tl.constexpr=None")
    parameters.append("int32_offset: tl.constexpr=None")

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
        code.writeline("inp_strides = list(inp.stride())")
        code.writeline("index_strides = index.stride()")
        code.writeline("src_strides = src_strided.stride()")
        code.writeline("index_shapes = list(index.shape)")
        code.writeline("inp_size_dim = dim_size")
        code.writeline("stride_dim = dim_stride")

        code.writeline('IS_ADD = reduce == "add"')
        code.writeline('IS_MUL = reduce == "multiply"')
        code.writeline("int32_offset = False")

        # kernel launch
        code.writeline("grid = lambda meta: (")
        with code.indent():
            code.writeline('triton.cdiv(N, meta["BLOCK"] * meta["LOOP"]), ')
        code.writeline(")")

        kernel_launch: str = f"{kernel_name}[grid]("
        code.writeline(kernel_launch)

        with code.indent():
            code.writeline("src_strided, index, inp, out, ")
            if rank > 0:
                s = ", ".join(f"inp_strides[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                s = ", ".join(f"index_strides[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                s = ", ".join(f"src_strides[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                s = ", ".join(f"index_shapes[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                code.writeline("inp_size_dim,")
                code.writeline("stride_dim,")
                code.writeline("N,")
                # reduce options
                code.writeline("IS_ADD,")
                code.writeline("IS_MUL,")
                code.writeline("INT32_OFFSET=int32_offset,")
        code.writeline(")")
        code.writeline("return out")

    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # inputs: [src_strided, index, inp, out, dim, M, N, reduce]
    shape = inputs[1].shape
    rank = len(shape)

    code = generate_imports(code)
    code = generate_scatter_kernel(rank, kernel_name, code)
    code = generate_destination_passing_wrapper(rank, wrapper_name, kernel_name, code)
    return code


class ScatterFunction:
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
                "_scatter_wrapper",
                "_scatter_jit_function",
                code,
            )

            file_name = f"scatter_rank_{key}.py"
            if device.vendor_name == "kunlunxin":
                file_name = f"scatter_checked_kunlun_rank_{key}.py"
            file_path = code_cache_dir() / file_name
            write_atomic(file_path, code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}",
                file_path,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_scatter_wrapper")
            self.overloads[key] = overload

        return overload(*args, **kwargs)

    def arg_key(self, *args):
        tensors = [item for item in args if torch.is_tensor(item)]
        max_rank = max(item.ndim for item in tensors)
        return max_rank


_scatter_func = ScatterFunction()


def _can_use_dense_scatter(inp, index, src):
    # The vendor fast paths address dense storage directly. Contiguity alone
    # does not imply that a storage read has the tensor's logical sign.
    return index.numel() > 0 and all(
        t.ndim > 0 and t.numel() < 2**31 and t.is_contiguous() and not t.is_neg()
        for t in (inp, index, src)
    )


def _scatter_value(tensor):
    # Triton reads the physical storage even when a lazy negative view is dense.
    if tensor.is_neg():
        from flag_gems.ops.resolve_neg import resolve_neg

        return resolve_neg(tensor)
    return tensor


def _validate_scatter(inp, dim, index, src, reduce):
    ndim = max(inp.ndim, 1)
    if not -ndim <= dim < ndim:
        raise IndexError("scatter dimension out of range")
    dim %= ndim
    if index.numel() and index.dtype not in _SCATTER_INDEX_DTYPES:
        raise RuntimeError(
            "scatter index must have " + _SCATTER_INDEX_MESSAGE + " dtype"
        )
    if index.device != inp.device or src.device != inp.device:
        raise RuntimeError("scatter operands must be on the same device")
    if inp.dtype != src.dtype:
        raise RuntimeError("scatter source and destination dtypes must match")
    if inp.dtype == torch.bool and (inp.is_neg() or src.is_neg()):
        raise NotImplementedError("scatter does not support negated bool tensors")
    if reduce not in (None, "add", "multiply"):
        raise RuntimeError("scatter reduce must be add or multiply")
    # ATen bypasses index dtype and shape checks for an empty index, but still
    # checks the source dtype, dimension and reduction kind.
    if index.numel() == 0:
        return dim
    if src.ndim and dim >= src.ndim:
        raise IndexError("scatter dimension out of range for src")
    if inp.ndim != index.ndim or inp.ndim != src.ndim:
        # ATen treats a scalar as a length-one vector on the scatter axis.
        if ndim != 1 or index.ndim > 1 or src.ndim > 1 or inp.numel() == 0:
            raise RuntimeError("scatter operands must have the same rank")
        if index.numel() > src.numel():
            raise RuntimeError("scatter index must not be larger than source")
        return dim
    for axis in range(inp.ndim):
        if index.shape[axis] > src.shape[axis]:
            raise RuntimeError("scatter index must not be larger than source")
        if axis != dim and index.shape[axis] > inp.shape[axis]:
            raise RuntimeError("scatter index exceeds destination shape")
    return dim


def _scatter_launch(inp, dim, index, src, reduce, out):
    if index.numel() == 0:
        return out
    index = _scatter_value(index)
    result = out
    if inp.ndim == 0 or index.ndim == 0 or src.ndim == 0:
        inp, out, index, src = (
            t.unsqueeze(0) if t.ndim == 0 else t for t in (inp, out, index, src)
        )
    src_strided = src.as_strided(index.shape, src.stride())
    # The cloned destination can have different strides from the original view.
    out_restrided = restride_dim(out, dim, index.shape)
    with torch_device_fn.device(out.device):
        if device.vendor_name == "kunlunxin":
            _check_kunlun_scatter_bounds(index, out.size(dim))
            if reduce is None:
                _kunlun_set(src_strided, index, out, dim)
            else:
                _kunlun_reduce(src_strided, index, out, dim, reduce)
            return result
        _scatter_func(
            src_strided,
            index,
            out_restrided,
            out,
            out.size(dim),
            out.stride(dim),
            index.numel(),
            reduce,
            int32_offset=False,
        )
    return result


def _scatter_clone(inp, dtype=None):
    # Preserve the strides of non-overlapping dense inputs. A slice with
    # holes may be compacted, so all write offsets use the new strides.
    out = torch.empty_like(
        inp, dtype=dtype or inp.dtype, memory_format=torch.preserve_format
    )
    return copy_to(out, inp)


def _scatter_reduce_workspace(inp, dim, index, src, reduce, inplace):
    dtype = torch.float32 if inp.dtype.is_floating_point else torch.int32
    work = _scatter_clone(inp, dtype=dtype)
    # Convert each active source value as it enters the FP32 atomic add.
    # Keep the wide accumulator and round just once on the final copy.
    if device.vendor_name == "nvidia" and reduce == "add" and dtype == torch.float32:
        values = src
    else:
        values = _scatter_clone(src, dtype=dtype)
    _scatter_launch(work, dim, index, values, reduce, work)
    if inplace:
        copy_to(inp, work)
        return inp
    return _scatter_clone(work, dtype=inp.dtype)


def scatter(inp, dim, index, src, reduce=None):
    logger.debug("GEMS SCATTER")
    dim = _validate_scatter(inp, dim, index, src, reduce)
    inp, src = _scatter_value(inp), _scatter_value(src)
    if reduce is not None and inp.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
    ):
        return _scatter_reduce_workspace(inp, dim, index, src, reduce, False)
    out = _scatter_clone(inp)
    return _scatter_launch(inp, dim, index, src, reduce, out)


def scatter_(inp, dim, index, src, reduce=None):
    logger.debug("GEMS SCATTER_")
    dim = _validate_scatter(inp, dim, index, src, reduce)
    if has_internal_overlapping(inp) == MemOverlap.Yes:
        raise RuntimeError("scatter destination has internal overlap")
    assert_no_overlap(inp, index)
    assert_no_overlap(inp, src)
    if inp.is_neg():
        # Write through the original storage. Addition and replacement invert
        # the source sign, while multiplication keeps the same multiplier.
        values = src if reduce == "multiply" else src._neg_view()
        scatter_(inp._neg_view(), dim, index, values, reduce)
        return inp
    src = _scatter_value(src)
    if reduce is not None and inp.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
    ):
        return _scatter_reduce_workspace(inp, dim, index, src, reduce, True)
    return _scatter_launch(inp, dim, index, src, reduce, inp)
