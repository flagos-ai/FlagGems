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

from flag_gems.ops.scatter import (
    _scatter_value,
    clear,
    gather,
    scalar_scatter_layout,
    scalar_to_vector,
    vector_to_scalar,
)
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.index_autograd import index_autograd
from flag_gems.utils.shape_utils import (
    MemOverlap,
    has_internal_overlapping,
    restride_dim,
)

from ..utils.config_utils import MAX_GRID_DIM

logger = logging.getLogger(__name__)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import torch")
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.newline()
    code.writeline("from flag_gems.utils import libentry")
    code.writeline("from flag_gems import runtime")
    code.writeline("import flag_gems")
    # code.writeline("from flag_gems.utils import triton_lang_extension as tle")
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
        code.writeline("return 32")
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
    code.writeline(
        f"@triton.jit(do_not_specialize=['N','stride_dim','inp_size_dim',"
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
        code.writeline("num_ctas = tl.num_programs(0)")
        code.writeline("num_jobs = tl.cdiv(N, BLOCK * LOOP)")
        code.writeline("for job_id in range(pid, num_jobs, num_ctas):")
        with code.indent():
            code.writeline("if not INT32_OFFSET:")
            with code.indent():
                code.writeline("job_id = job_id.to(tl.int64)")
            code.writeline("offsets = job_id * LOOP * BLOCK + tl.arange(0, BLOCK)")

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
                        code.writeline(
                            f"index_stride_{i} = index_stride_{i}.to(tl.int32)"
                        )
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

                code.writeline("dim_offsets = cur_index * stride_dim")
                code.writeline("inp_offsets += dim_offsets")
                code.newline()
                code.writeline("if IS_ADD: ")
                with code.indent():
                    code.writeline(
                        "tl.atomic_add(out + inp_offsets, cur_src, mask=mask, sem='relaxed')"
                    )
                code.writeline("elif IS_MUL: ")
                with code.indent():
                    code.writeline("stop = tl.where(mask, 0, 1).to(tl.int1)")
                    code.writeline("block_stop = False")
                    code.writeline("while not block_stop:")
                    with code.indent():
                        code.writeline
                        code.writeline(
                            "cur_inp = tl.load(out + inp_offsets, mask=mask, other=0)"
                        )
                        code.writeline(
                            "res = tl.where(stop, cur_inp, cur_inp * cur_src)"
                        )
                        code.writeline(
                            "cas_res = tl.atomic_cas(out + inp_offsets, cur_inp, res, sem='relaxed')"
                        )
                        code.writeline("stop |= cur_inp == cas_res")
                        code.writeline(
                            "block_stop = tl.sum(stop.to(tl.int32)) == BLOCK"
                        )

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
        code.writeline("int32_offset = int32_offset or True")

        # kernel launch
        code.writeline("grid = lambda meta: (")
        with code.indent():
            code.writeline(
                f'min(triton.cdiv(N, meta["BLOCK"] * meta["LOOP"]), {MAX_GRID_DIM}), '
            )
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


def _write_back(dst, src):
    from .copy import _copy_kernel

    _copy_kernel(src, out0=dst)
    return dst


def _reduce_needs_fp32_upcast(dtype, reduce):
    """Whether a reduce scatter must accumulate in fp32.

    The reduce kernels rely on 32-bit atomics, which have no bfloat16 form, so
    every bf16 reduce is staged through fp32 and rounded back afterwards. fp16
    add/multiply needs the extra mantissa as well to stay inside the aten
    tolerance and to round once after repeated contributions.
    """
    if reduce is None:
        return False
    if dtype == torch.bfloat16:
        return True
    return reduce in ("add", "multiply") and dtype == torch.float16


def _scatter_forward_impl(inp, dim, index, src, reduce=None):
    if not -inp.ndim <= dim < inp.ndim:
        raise IndexError("scatter dimension out of range")
    dim %= inp.ndim
    if index.numel():
        if dim >= max(1, src.ndim):
            raise IndexError("scatter dimension out of range for src")
        if index.ndim != inp.ndim or index.ndim != src.ndim:
            raise RuntimeError(
                "scatter expects self, index and src to have the same rank"
            )
        for axis, size in enumerate(index.shape):
            if size > src.size(axis) or (axis != dim and size > inp.size(axis)):
                raise RuntimeError(
                    "scatter index exceeds src or non-scatter input dimensions"
                )
    return _enflame_scatter_forward(inp, dim, index, src, reduce)


def _enflame_scatter_forward(inp, dim, index, src, reduce=None):
    inp, src, index = (
        _scatter_value(inp),
        _scatter_value(src),
        _scatter_value(index),
    )
    if index.numel() == 0:
        return inp.clone()
    orig_dtype = inp.dtype
    needs_upcast = _reduce_needs_fp32_upcast(orig_dtype, reduce)
    if needs_upcast:
        inp = inp.to(torch.float32)
        src = src.to(torch.float32)

    out = inp.clone()

    if has_internal_overlapping(out) == MemOverlap.Yes:
        out = out.contiguous()

    src_strided = src.as_strided(index.shape, src.stride())
    # src must be checked using the view after as_strided: the leading dimensions of the original src may be larger
    if reduce in (None, "add") and is_last_dim_flat(out, dim, index, src_strided):
        if reduce is None and enough_rows_for_row_flat(index):
            scatter_row_flat(out, dim, index, src_strided)
        else:
            scatter_last_dim(out, dim, index, src_strided, reduce == "add")
        if needs_upcast:
            out = out.to(orig_dtype)
        return out
    if reduce == "multiply" and is_last_dim_flat(out, dim, index, src_strided):
        scatter_last_dim_multiply(out, dim, index, src_strided)
        if needs_upcast:
            out = out.to(orig_dtype)
        return out
    out_restrided = restride_dim(out, dim, index.shape)
    dim_size = out.size(dim)
    dim_stride = out.stride(dim)
    N = index.numel()

    int32_size_dim = lambda x: x.stride(dim) * x.size(dim) < 2**32
    use_int32_offset = all(map(int32_size_dim, (out, index, src)))
    _scatter_func(
        src_strided,
        index,
        out_restrided,
        out,
        dim_size,
        dim_stride,
        N,
        reduce,
        int32_offset=use_int32_offset,
    )

    if needs_upcast:
        out = out.to(orig_dtype)
    return out


def _enflame_scatter_invoke(inputs, p):
    inp, src = inputs
    return _scatter_forward_impl(inp, p["dim"], p["index"], src)


def _enflame_scatter_vjp(grad, inputs, p):
    dim, index = p["dim"], p["index"]
    grad = _scatter_value(grad)
    index = _scatter_value(index)
    dx = clear(grad, dim, index)
    if not p["need_src"]:
        return dx, None
    if not p["matching_shape"]:
        raise RuntimeError("scatter backward requires src.shape == index.shape")
    return dx, gather(grad, dim, index)


def _no_prepare(inputs, p, slots):
    return None


def _scatter_autograd(inputs, p):
    x, src = inputs
    index = p["index"]
    scalar = scalar_scatter_layout(x, src, index)
    if scalar:
        if p["dim"] not in (-1, 0):
            raise IndexError("dimension out of range for scalar scatter")
        p["index"] = scalar_to_vector(index)
        inputs = tuple(scalar_to_vector(t) for t in inputs)
    p["need_src"] = src.requires_grad
    p["matching_shape"] = src.shape == index.shape or (scalar and src.ndim == 0)
    result = index_autograd(
        inputs,
        p,
        _enflame_scatter_invoke,
        _no_prepare,
        _enflame_scatter_vjp,
        save_inputs=False,
    )
    return vector_to_scalar(result) if scalar and x.ndim == 0 else result


def scatter(inp, dim, index, src, reduce=None):
    logger.debug("GEMS_ENFLAME_GCU400 SCATTER")
    if reduce is not None or not isinstance(src, torch.Tensor):
        return _scatter_forward_impl(inp, dim, index, src, reduce)
    return _scatter_autograd([inp, src], {"dim": dim, "index": index})


def scatter_(inp, dim, index, src, reduce=None):
    logger.debug("GEMS_ENFLAME_GCU400 SCATTER_")
    if index.numel() == 0:
        return inp
    if inp.is_neg():
        values = src if reduce == "multiply" else src._neg_view()
        scatter_(inp._neg_view(), dim, index, values, reduce)
        return inp
    src = _scatter_value(src)
    index = _scatter_value(index)

    orig_dtype = inp.dtype
    needs_upcast = _reduce_needs_fp32_upcast(orig_dtype, reduce)
    if needs_upcast:
        out = inp.to(torch.float32)
        src = src.to(torch.float32)
    else:
        out = inp

    assert (
        has_internal_overlapping(out) != MemOverlap.Yes
    ), "Unsupported operation: trying to inplace write to an internally overlapping tensor."

    src_restrided = src.as_strided(index.shape, src.stride())
    if reduce in (None, "add") and is_last_dim_flat(out, dim, index, src_restrided):
        if reduce is None and enough_rows_for_row_flat(index):
            scatter_row_flat(out, dim, index, src_restrided)
        else:
            scatter_last_dim(out, dim, index, src_restrided, reduce == "add")
        if needs_upcast:
            _write_back(inp, out.to(orig_dtype))
        return inp
    if reduce == "multiply" and is_last_dim_flat(out, dim, index, src_restrided):
        scatter_last_dim_multiply(out, dim, index, src_restrided)
        if needs_upcast:
            _write_back(inp, out.to(orig_dtype))
        return inp
    out_restrided = restride_dim(out, dim, index.shape)
    dim_size = out.size(dim)
    dim_stride = out.stride(dim)
    N = index.numel()

    int32_size_dim = lambda x: x.stride(dim) * x.size(dim) < 2**32
    use_int32_offset = all(map(int32_size_dim, (out, index, src)))
    _scatter_func(
        src_restrided,
        index,
        out_restrided,
        out,
        dim_size,
        dim_stride,
        N,
        reduce,
        int32_offset=use_int32_offset,
    )

    if needs_upcast:
        _write_back(inp, out.to(orig_dtype))
    return inp


def _install_scatter_autograd_shim():
    get_kernel = getattr(torch.library, "get_kernel", None)
    if get_kernel is None or not hasattr(torch.ops.aten, "scatter"):
        return None
    lib = torch.library.Library("aten", "IMPL")

    def materialize(grad):
        if grad.is_neg() and not grad.is_complex():
            from flag_gems.ops.resolve_neg import resolve_neg

            return resolve_neg(grad)
        return grad

    entries = (
        ("scatter.src", torch.ops.aten.scatter.src),
        ("scatter_add", torch.ops.aten.scatter_add.default),
    )
    # The same gcu400/ops/scatter.py can be loaded twice under different
    # module names (_enflame.gcu400.ops.scatter and gcu400.ops.scatter), so
    # this module-level shim runs more than once in one process.  Skip a
    # (op, dispatch key) pair that Python has already registered: re-registering
    # raises RuntimeError on torch builds whose Library.impl does not default to
    # allow_override=True.  The existing registration already carries the same
    # wrapper, so skipping loses nothing.
    registered = getattr(torch.library, "_impls", ())
    for key, op in entries:
        if f"aten/{key}/AutogradPrivateUse1" in registered:
            continue
        native = get_kernel(op, "AutogradPrivateUse1")
        if native is None:
            continue

        def with_grad(keys, inp, dim, index, src, native=native):
            out = native.call_boxed(keys, inp, dim, index, src)
            if out.requires_grad and not out.is_complex():
                out.register_hook(materialize)
            return out

        try:
            lib.impl(
                key,
                with_grad,
                "AutogradPrivateUse1",
                with_keyset=True,
                allow_override=True,
            )
        except TypeError:
            lib.impl(key, with_grad, "AutogradPrivateUse1", with_keyset=True)
    return lib


_SCATTER_AUTOGRAD_LIB = _install_scatter_autograd_shim()


# ---------------------------------------------------------------------------
# Last-dimension scatter fast path
#
# Benchmarks and most real calls scatter along the last dimension: index/src positions outside the scatter
# dimension map to the output, so the write address = row base + index value. No per-element
# rank-times `/` `%` coordinate decomposition is needed - compress leading dims into "rows" and treat the last as
# "columns",
# covering with a BLOCK_M x BLOCK_N 2D tile, with only one multiply-add inside the tile.
# ---------------------------------------------------------------------------

LAST_DIM_TILE_BYTES = 4 * 1024
LAST_DIM_MAX_BLOCK_N = 2048
LAST_DIM_ATOMIC_BLOCK_N = 4096
LAST_DIM_ROWOWN_MAX_WIDTH = 16384


@triton.jit(
    do_not_specialize=[
        "rows",
        "width",
        "idx_row_stride",
        "src_row_stride",
        "out_row_stride",
        "num_col_tile",
    ]
)
def scatter_row_flat_kernel(
    src_ptr,
    index_ptr,
    out_ptr,
    rows,
    width,
    idx_row_stride,
    src_row_stride,
    out_row_stride,
    num_col_tile,
    INT32: tl.constexpr,
    EVEN_COLS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row-locked trailing-dim scatter: each CTA claims whole rows in turn and scans column tiles.

    The write address is row base + index value; all scattered writes to the same row are done by
    the same CTA over adjacent iterations. The row axis needs no mask (the range loop is
    naturally bounded); only the column mask is used when the trailing width does not divide BLOCK_N.
    """
    pid = tl.program_id(0)
    num_cta = tl.num_programs(0)
    for row in range(pid, rows, num_cta):
        if INT32:
            idx_row = row.to(tl.int32) * idx_row_stride.to(tl.int32)
            src_row = row.to(tl.int32) * src_row_stride.to(tl.int32)
            out_row = row.to(tl.int32) * out_row_stride.to(tl.int32)
        else:
            idx_row = row.to(tl.int64) * idx_row_stride
            src_row = row.to(tl.int64) * src_row_stride
            out_row = row.to(tl.int64) * out_row_stride
        for col_tile in range(0, num_col_tile):
            col_idx = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
            if EVEN_COLS:
                index_val = tl.load(index_ptr + idx_row + col_idx)
                src_val = tl.load(src_ptr + src_row + col_idx)
            else:
                cmask = col_idx < width
                index_val = tl.load(index_ptr + idx_row + col_idx, mask=cmask, other=0)
                src_val = tl.load(src_ptr + src_row + col_idx, mask=cmask, other=0)
            if INT32:
                out_off = out_row + index_val.to(tl.int32)
            else:
                out_off = out_row + index_val
            if EVEN_COLS:
                tl.store(out_ptr + out_off, src_val)
            else:
                tl.store(out_ptr + out_off, src_val, mask=cmask)


# Temporary override for tuning (remove after the sweep)
_TUNE_BLOCK_M = int(os.environ.get("FG_SC_BM", "0"))
_TUNE_BLOCK_N = int(os.environ.get("FG_SC_BN", "0"))
_TUNE_WARPS = int(os.environ.get("FG_SC_NW", "0"))


@triton.jit(
    do_not_specialize=[
        "rows",
        "width",
        "idx_row_stride",
        "src_row_stride",
        "out_row_stride",
        "num_col_tile",
    ]
)
def scatter_last_dim_kernel(
    src_ptr,
    index_ptr,
    out_ptr,
    rows,
    width,
    idx_row_stride,
    src_row_stride,
    out_row_stride,
    num_col_tile,
    IS_ADD: tl.constexpr,
    INT32: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Scatter along the last dim: tile = BLOCK_M rows x BLOCK_N columns.

    rows/width are the flattened index's row count and row width; the three row_strides are
    index/src/out's flattened row strides (leading dims must be chain-homogeneous, see is_last_dim_flat).
    """
    pid = tl.program_id(0)
    num_cta = tl.num_programs(0)
    num_tile = tl.cdiv(rows, BLOCK_M) * num_col_tile
    for tile in range(pid, num_tile, num_cta):
        # Each tile does one division here, amortized over BLOCK_M*BLOCK_N elements
        row_tile = tile // num_col_tile
        col_tile = tile - row_tile * num_col_tile
        row_idx = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        col_idx = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        idx_off = row_idx[:, None] * idx_row_stride + col_idx[None, :]
        src_off = row_idx[:, None] * src_row_stride + col_idx[None, :]
        if EVEN:
            # Whole tile inside the compute domain: drop per-element predicates, especially worthwhile for the atomic
            # path
            index_val = tl.load(index_ptr + idx_off)
            src_val = tl.load(src_ptr + src_off)
        else:
            mask = (row_idx[:, None] < rows) & (col_idx[None, :] < width)
            index_val = tl.load(index_ptr + idx_off, mask=mask, other=0)
            src_val = tl.load(src_ptr + src_off, mask=mask, other=0)
        if INT32:
            out_off = row_idx[:, None].to(tl.int32) * out_row_stride
            out_off += index_val.to(tl.int32)
        else:
            out_off = row_idx[:, None].to(tl.int64) * out_row_stride
            out_off += index_val
        if IS_ADD:
            if EVEN:
                tl.atomic_add(out_ptr + out_off, src_val, sem="relaxed")
            else:
                tl.atomic_add(out_ptr + out_off, src_val, mask=mask, sem="relaxed")
        else:
            if EVEN:
                tl.store(out_ptr + out_off, src_val)
            else:
                tl.store(out_ptr + out_off, src_val, mask=mask)


@triton.jit(
    do_not_specialize=[
        "rows",
        "width",
        "idx_row_stride",
        "src_row_stride",
        "out_row_stride",
        "num_col_tile",
    ]
)
def scatter_last_dim_mul_kernel(
    src_ptr,
    index_ptr,
    out_ptr,
    rows,
    width,
    idx_row_stride,
    src_row_stride,
    out_row_stride,
    num_col_tile,
    INT32: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Last-dim scatter multiplication: out[.., index] *= src, CAS loop keeps commutativity semantics.

    Unlike scatter_last_dim_kernel this multiplies; with no native atomic_mul it can only use
    atomic_cas for read-multiply-write retry. One multiply-add inside the tile locates addresses (saving the generic
    kernel's
    rank-times / %), i32 offsets, unfinished lanes spin by "writing back the old value".
    """
    pid = tl.program_id(0)
    num_cta = tl.num_programs(0)
    num_tile = tl.cdiv(rows, BLOCK_M) * num_col_tile
    for tile in range(pid, num_tile, num_cta):
        row_tile = tile // num_col_tile
        col_tile = tile - row_tile * num_col_tile
        row_idx = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        col_idx = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        idx_off = row_idx[:, None] * idx_row_stride + col_idx[None, :]
        src_off = row_idx[:, None] * src_row_stride + col_idx[None, :]
        if EVEN:
            index_val = tl.load(index_ptr + idx_off)
            src_val = tl.load(src_ptr + src_off)
        else:
            mask = (row_idx[:, None] < rows) & (col_idx[None, :] < width)
            index_val = tl.load(index_ptr + idx_off, mask=mask, other=0)
            src_val = tl.load(src_ptr + src_off, mask=mask, other=0)
        if INT32:
            out_off = row_idx[:, None].to(tl.int32) * out_row_stride
            out_off += index_val.to(tl.int32)
        else:
            out_off = row_idx[:, None].to(tl.int64) * out_row_stride
            out_off += index_val
        running = tl.load(out_ptr + out_off)
        pending = tl.full((BLOCK_M, BLOCK_N), 1, dtype=tl.int1)
        if not EVEN:
            pending = pending & mask
        block_stop = tl.sum(pending.to(tl.int32)) == 0
        while not block_stop:
            updated = tl.where(pending, running * src_val, running)
            observed = tl.atomic_cas(out_ptr + out_off, running, updated)
            done = (observed == running) & pending
            running = tl.where(done, updated, observed)
            pending = pending & (~done)
            block_stop = tl.sum(pending.to(tl.int32)) == 0


# Measured grid enlargement gives no gain on the multiply CAS path (atomic throughput is the cap), so use a sufficient
# constant cap
SCATTER_MUL_MAX_GRID = 4096


def scatter_last_dim_multiply(out, dim, index, src):
    """Host-side dispatch for trailing-dim scatter (multiply), writing into out and returning it."""
    rank = index.dim()
    width = index.shape[-1]
    rows = index.numel() // width
    element_size = max(out.element_size(), index.element_size())  # noqa: F841
    block_m = 1
    block_n = min(triton.next_power_of_2(width), LAST_DIM_MAX_BLOCK_N)
    num_col_tile = triton.cdiv(width, block_n)
    # When parallelism is insufficient, narrow the column block so more CTAs participate in the same row
    while triton.cdiv(rows, block_m) * num_col_tile < MAX_GRID_DIM and block_n > 64:
        block_n //= 2
        num_col_tile = triton.cdiv(width, block_n)
    grid = min(triton.cdiv(rows, block_m) * num_col_tile, SCATTER_MUL_MAX_GRID)
    even = rows % block_m == 0 and width % block_n == 0
    int32 = all(_max_offset(t) < 2**31 for t in (out, index, src))
    scatter_last_dim_mul_kernel[(grid,)](
        src,
        index,
        out,
        rows,
        width,
        index.stride(rank - 2),
        src.stride(rank - 2),
        out.stride(rank - 2),
        num_col_tile,
        INT32=int32,
        EVEN=even,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out


def _max_offset(tensor):
    """Maximum linear offset a tensor may access, used to decide whether addresses fit int32."""
    return sum(
        (size - 1) * stride
        for size, stride in zip(tensor.shape, tensor.stride())
        if size > 1
    )


def _flat_leading(tensor, rank):
    """Whether leading dims are chain-homogeneous: rank-1 leading dims can be flattened into one "row" dim."""
    if tensor.stride(rank - 1) != 1:
        return False
    for i in range(rank - 2):
        if tensor.stride(i) != tensor.shape[i + 1] * tensor.stride(i + 1):
            return False
    return True


def is_last_dim_flat(out, dim, index, src):
    """Decide whether the last-dim 2D tile fast path applies.

    Row flattening is based on index's leading dims, so all three tensors' leading shapes must match
    index exactly (larger dims cannot map row numbers with a single stride).
    """
    rank = index.dim()
    if rank < 2:
        return False
    # dim may be negative (-1 is most common); normalize before checking for the last dim
    if dim % rank != rank - 1:
        return False
    if out.dim() != rank or src.dim() != rank:
        return False
    if index.shape[-1] == 0 or index.numel() == 0:
        return False
    leading = tuple(index.shape[:-1])
    for tensor in (out, index, src):
        if tuple(tensor.shape[:-1]) != leading:
            return False
        if not _flat_leading(tensor, rank):
            return False
    return True


def _last_dim_tile(rows, width, element_size, add):
    """Choose (BLOCK_M, BLOCK_N).

    Transactional writes (plain scatter) lay tiles by a 16 KiB byte budget; atomic writes (scatter_add)
    cost is entirely determined by atomic count, and one row covering 4096 columns measured faster than 2048, so
    use one row + a large column block. When parallelism is low, narrow columns first, then rows.
    """
    budget = max(1, LAST_DIM_TILE_BYTES // element_size)

    def _rows_per_tile(col_block):
        """Non-atomic path lays rows by byte budget; with enough rows a single-row tile is faster."""
        if rows >= 8 * MAX_GRID_DIM:
            return 1
        return max(1, min(triton.next_power_of_2(rows), budget // col_block))

    if add:
        block_n = min(triton.next_power_of_2(width), LAST_DIM_ATOMIC_BLOCK_N)
        block_m = 1
        if _TUNE_BLOCK_M:
            block_m = _TUNE_BLOCK_M
        if _TUNE_BLOCK_N:
            block_n = min(triton.next_power_of_2(width), _TUNE_BLOCK_N)
    else:
        block_n = min(triton.next_power_of_2(width), LAST_DIM_MAX_BLOCK_N)
        block_m = _rows_per_tile(block_n)
    num_col_tile = triton.cdiv(width, block_n)
    # With low parallelism narrow only the column block: splitting rows on small cases makes the tile loop overhead
    # dominant
    while triton.cdiv(rows, block_m) * num_col_tile < MAX_GRID_DIM and block_n > 64:
        block_n //= 2
        num_col_tile = triton.cdiv(width, block_n)
        if not add:
            block_m = _rows_per_tile(block_n)
    return block_m, block_n, num_col_tile


def scatter_last_dim(out, dim, index, src, add):
    """Host dispatch for last-dim scatter, writes out in place and returns it."""
    rank = index.dim()
    width = index.shape[-1]
    rows = index.numel() // width
    element_size = max(out.element_size(), index.element_size())
    block_m, block_n, num_col_tile = _last_dim_tile(rows, width, element_size, add)
    grid = min(MAX_GRID_DIM, triton.cdiv(rows, block_m) * num_col_tile)
    even = rows % block_m == 0 and width % block_n == 0
    int32 = all(_max_offset(t) < 2**31 for t in (out, index, src))
    scatter_last_dim_kernel[(grid,)](
        src,
        index,
        out,
        rows,
        width,
        index.stride(rank - 2),
        src.stride(rank - 2),
        out.stride(rank - 2),
        num_col_tile,
        IS_ADD=add,
        INT32=int32,
        EVEN=even,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        # For non-atomic writes, nw4 is measured better than nw2 (2026-11-16 sweep: (4096,4096) oop -4%,
        # (1024,65536) in-place -0.3%); atomic-write throughput grows linearly with warp count and saturates at 4
        num_warps=4,
    )
    return out


def enough_rows_for_row_flat(index):
    """Dispatch threshold for the row-locked path.

    With fewer rows than MAX_GRID_DIM the row locking lacks parallelism; when the index trailing
    width exceeds the threshold the row-locked form loses slightly (~0.9%: very wide rows
    serialize column tiles along the CTA critical path), so both fall back to the tiled form.
    """
    if index.dim() < 2 or index.shape[-1] == 0:
        return False
    if index.shape[-1] > LAST_DIM_ROWOWN_MAX_WIDTH:
        return False
    return index.numel() // index.shape[-1] >= MAX_GRID_DIM


def scatter_row_flat(out, dim, index, src):
    """Host-side dispatch for the row-locked trailing-dim scatter, writing into out."""
    rank = index.dim()
    width = index.shape[-1]
    rows = index.numel() // width
    block_n = min(triton.next_power_of_2(width), LAST_DIM_MAX_BLOCK_N)
    if block_n > 512:
        # Column-block width bands from measurements (2026-11-16 GCU400 sweep): when 512 < width <= 2048,
        # BN=512; when width > 2048, BN=2048 is best; splitting wide rows into multiple tiles lets the next tile's
        # load overlap with the previous tile's scatter write. At 512 and below, the whole row is one block.
        block_n = 512 if width <= 2048 else 2048
    num_col_tile = triton.cdiv(width, block_n)
    even_cols = width % block_n == 0
    int32 = all(_max_offset(t) < 2**31 for t in (out, index, src))
    scatter_row_flat_kernel[(MAX_GRID_DIM,)](
        src,
        index,
        out,
        rows,
        width,
        index.stride(rank - 2),
        src.stride(rank - 2),
        out.stride(rank - 2),
        num_col_tile,
        INT32=int32,
        EVEN_COLS=even_cols,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out
