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
import operator
import os
from numbers import Number, Real
from typing import Any, Callable, List, Mapping, Tuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.index_select import index_select
from flag_gems.ops.neg import neg
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)
_SCALAR_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeExplicitAutograd)


def generate_imports(code: IndentedBuffer) -> IndentedBuffer:
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")

    code.newline()
    code.newline()

    return code


def generate_index_add_kernel(
    rank: int,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # the decorators
    code.writeline("@libentry()")
    code.writeline("@triton.jit")

    # signature
    code.writeline(f"def {kernel_name}(")
    with code.indent():
        if rank > 0:
            code.writeline("index,")
            code.writeline("src,")
            code.writeline("out,")
            code.writeline("N,")
            code.writeline("inp_numel,")
            code.writeline("inp_stride_dim,")
            code.writeline("inp_shape_dim,")
            code.writeline("src_shape_dim,")
            code.writeline("delta,")
            code.writeline("alpha,")

            stride_args = ", ".join(f"src_stride_{i}: int" for i in range(rank))
            code.writeline(f"{stride_args}, # stride for src")

            shape_args = ", ".join(f"src_shape_{i}: int" for i in range(rank))
            code.writeline(f"{shape_args}, # shape for src")

            code.writeline("BLOCK_SIZE: tl.constexpr,")
            code.writeline("USE_INT64_SOURCE: tl.constexpr,")

        code.writeline("):")

        # Kernel Code
        with code.indent():
            code.writeline("pid = tl.program_id(axis=0)")
            code.writeline("if USE_INT64_SOURCE:")
            with code.indent():
                code.writeline("pid = pid.to(tl.int64)")
            code.writeline("offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)")
            code.writeline("mask = offsets < N")

            for i in range(rank - 1, -1, -1):
                code.writeline(f"src_offset{i} = offsets % src_shape_{i}")
                code.writeline(f"offsets = offsets // src_shape_{i}")
            code.newline()
            comp = [f"src_offset{i} * src_stride_{i}" for i in range(rank)]
            code.writeline(f"src_offset = {' + '.join(comp)}")

            code.writeline("if USE_INT64_SOURCE:")
            with code.indent():
                code.writeline(
                    "pre_cal = tl.cast(inp_stride_dim, tl.int64) * src_shape_dim"
                )
            code.writeline("else:")
            with code.indent():
                code.writeline("pre_cal = inp_stride_dim * src_shape_dim")

            # index add
            code.writeline("pre_idx = (src_offset // pre_cal).to(tl.int64)")
            code.writeline(
                "dim_idx = (src_offset % pre_cal // inp_stride_dim).to(tl.int64)"
            )
            code.writeline(
                "src_dim_idx = (tl.load(index + dim_idx, mask=mask, other=0)).to(tl.int64)"
            )
            code.writeline(
                "tl.device_assert((~mask) | ((src_dim_idx >= 0) & "
                '(src_dim_idx < inp_shape_dim)), "0 <= index < self.size(dim)")'
            )
            code.writeline(
                "input_idx = (src_offset + (delta * pre_idx + src_dim_idx - dim_idx) * inp_stride_dim).to(tl.int64)"
            )

            code.writeline(
                "input_mask = mask & (input_idx >= 0) & (input_idx < inp_numel)"
            )
            code.writeline(
                "add_on = tl.load(src + src_offset, mask=mask, other=0) * alpha"
            )
            code.writeline(
                "tl.atomic_add(out + input_idx, add_on, mask=input_mask, sem='relaxed')"
            )
            # TODO: tl.atomic_add doesn't support bfloat16! The following method may be unsafe.
            # code.writeline("cur_out = tl.load(out + input_idx, mask=input_mask)")
            # code.writeline("tl.store(out + input_idx, cur_out + add_on, mask=input_mask)")

        code.newline()
        code.newline()
        return code


def parameter_for_wrapper() -> str:
    # out, index, src, dim, inp_stride_dim, src_shape_dim, delta, N, inp.numel(), alpha
    parameters: List[str] = []
    parameters.append("out")
    parameters.append("index")
    parameters.append("src")
    parameters.append("dim")
    parameters.append("inp_stride_dim")
    parameters.append("inp_shape_dim")
    parameters.append("src_shape_dim")
    parameters.append("delta")
    parameters.append("N")
    parameters.append("inp_numel")
    parameters.append("alpha")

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
        code.writeline("src_strides = list(src.stride())")
        code.writeline("src_shapes = list(src.shape)")

        # kernel launch
        code.writeline("BLOCK_SIZE = 128")  # BLOCK_SIZE setting
        code.writeline("grid = (triton.cdiv(N, BLOCK_SIZE),)")
        kernel_launch: str = f"{kernel_name}[grid]("
        code.writeline(kernel_launch)
        with code.indent():
            code.writeline(
                "index, src, out, N, inp_numel, inp_stride_dim, inp_shape_dim, src_shape_dim, delta, alpha, "
            )
            if rank > 0:
                s = ", ".join(f"src_strides[{i}]" for i in range(rank))
                code.writeline(f"{s},")

                s = ", ".join(f"src_shapes[{i}]" for i in range(rank))
                code.writeline(f"{s},")
            code.writeline("BLOCK_SIZE=BLOCK_SIZE,")
            # Pointer lowering on some backends scales byte offsets in the
            # source index type. Preserve cheap int32 division where it fits.
            code.writeline(
                "USE_INT64_SOURCE=src.numel() * src.element_size() > 2147483647"
            )
        code.writeline(")")
        code.writeline("return out")

    return code


def generate_code(
    inputs: Tuple[Any],
    wrapper_name: str,
    kernel_name: str,
    code: IndentedBuffer,
) -> IndentedBuffer:
    # inputs: [out, index, src, dim, inp_stride_dim, inp_shape_dim, src_shape_dim, delta, N, inp.numel(), alpha]
    shape = inputs[2].shape
    rank = len(shape)

    code = generate_imports(code)
    code = generate_index_add_kernel(rank, kernel_name, code)
    code = generate_destination_passing_wrapper(rank, wrapper_name, kernel_name, code)
    return code


class IndexAddFunction:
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
                "_index_add_wrapper",
                "_index_add_jit_function",
                code,
            )

            file_name = f"index_add_rank_{key}_pid_{self.pid}.py"

            with open(code_cache_dir() / file_name, "wt", encoding="utf-8") as f:
                f.write(code.getvalue())

            # load
            spec = importlib.util.spec_from_file_location(
                f"_gen_module_rank_{key}_pid_{self.pid}",
                f.name,
            )

            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            overload = getattr(m, "_index_add_wrapper")
            self.overloads[key] = overload

        return overload(*args, **kwargs)

    def arg_key(self, *args):
        tensors = [item for item in args if torch.is_tensor(item)]
        max_rank = max(item.ndim for item in tensors)
        return max_rank


_index_add_func = IndexAddFunction()


def _normalize_dim(inp, dim):
    dim = operator.index(dim)
    rank = max(inp.ndim, 1)
    if not -rank <= dim < rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    return dim % rank


def _validate_index_add_args(inp, dim, index, src):
    dim = _normalize_dim(inp, dim)
    if index.ndim > 1:
        raise IndexError("Index is supposed to be a vector")
    if index.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("Expected dtype int32/int64 for index")
    if inp.dtype != src.dtype:
        raise RuntimeError("Self and source must have the same scalar type")
    if inp.device != src.device or index.device != inp.device:
        raise RuntimeError("Expected all tensors to be on the same device")
    if inp.ndim != src.ndim or any(
        inp.size(i) != src.size(i) for i in range(inp.ndim) if i != dim
    ):
        raise RuntimeError(
            "source tensor shape must match self tensor shape, "
            "excluding the specified dimension"
        )
    src_size = src.size(dim) if src.ndim else 1
    if index.numel() != src_size:
        raise RuntimeError("Number of indices should be equal to source.size(dim)")
    return dim


def _resolve_kernel_tensor(tensor):
    # Pointer kernels access physical storage, not the lazy-negative value.
    if tensor.is_neg():
        # Apply the sign once without re-entering the registered resolve_neg.
        # Integer payloads take the arithmetic path: the neg kernel's
        # sign-bit flip is float-only, and Triton type-checks the dormant
        # bitcast branches even when their guard is false.
        if not tensor.is_floating_point():
            tensor = -torch._neg_view(tensor)
        else:
            tensor = neg(torch._neg_view(tensor))
    return tensor.contiguous()


def _normalize_index_add_alpha(inp, alpha):
    # The usual identity scale needs no allocation. Other scales must pass
    # ATen's scalar conversion even when there is no source work to launch.
    if type(alpha) in (int, float) and alpha in (-1, 0, 1):
        return alpha
    if isinstance(alpha, torch.Tensor):
        if alpha.ndim:
            raise TypeError("alpha must be a number or a scalar tensor")
        alpha = alpha.item()
    if not isinstance(alpha, Number):
        raise TypeError("alpha must be a number")
    # BF16 already accumulates in FP32. Do not round its multiplier to BF16
    # before the existing FP32 multiply (e.g. -256 + 2560 * 0.1 == 0).
    conversion_dtype = torch.float32 if inp.dtype == torch.bfloat16 else inp.dtype
    converted = torch.ops.aten.scalar_tensor.default.redispatch(  # allow-torch-compute (CPU scalar conversion)
        _SCALAR_KEYSET, alpha, dtype=conversion_dtype, device=torch.device("cpu")
    ).item()
    # Tensor construction can silently round a finite Half overflow to its
    # largest value or infinity; Native index_add uses checked conversion.
    # Explicit infinity/NaN remain legal floating scales.
    real_alpha = alpha.real
    if (
        inp.is_floating_point()
        and isinstance(real_alpha, Real)
        and math.isfinite(real_alpha)
        and abs(real_alpha) > torch.finfo(inp.dtype).max
    ):
        raise RuntimeError(f"value cannot be converted to {inp.dtype} without overflow")
    return converted


def _assert_index_in_bounds(index, upper_bound):
    if not index.numel():
        return
    valid = index >= 0
    # Above the largest int32 value, all nonnegative int32 indices fit.
    # Comparing against that Python integer would narrow it to int32.
    if index.dtype != torch.int32 or upper_bound <= torch.iinfo(torch.int32).max:
        valid = valid & (index < upper_bound)
    if not bool(valid.all().item()):
        raise AssertionError("0 <= index < self.size(dim)")


def _assert_no_overlap(inp, other):
    # ATen rejects identical views, including an identical empty tensor.
    if inp is other:
        raise RuntimeError("input overlaps with source or index; clone it first")
    if not inp.numel() or not other.numel() or not torch._C._is_alias_of(inp, other):
        return
    # Dense views occupy a single byte interval. Sharing storage alone is not
    # overlap: disjoint slices are legal. For non-dense views ATen likewise
    # permits indeterminate overlap; materialization below prevents read races.
    if not torch.ops.aten.is_non_overlapping_and_dense(  # allow-torch-compute (layout query)
        inp
    ):
        return
    if not torch.ops.aten.is_non_overlapping_and_dense(  # allow-torch-compute (layout query)
        other
    ):
        return
    start = inp.data_ptr()
    other_start = other.data_ptr()
    if (
        start < other_start + other.numel() * other.element_size()
        and other_start < start + inp.numel() * inp.element_size()
    ):
        raise RuntimeError("input overlaps with source or index; clone it first")


def _launch_index_add(out, dim, index, src, alpha):
    # The existing address decomposition assumes contiguous source/output.
    # Scalars use the same rank-one kernel without changing the public shape.
    work_out = out.reshape(1) if out.ndim == 0 else out
    src = src.reshape(1) if src.ndim == 0 else src
    with torch_device_fn.device(out.device):
        _index_add_func(
            work_out,
            index,
            src,
            dim,
            # Singleton dimensions can retain arbitrary strides even after
            # contiguous(); addressing needs the logical trailing width.
            math.prod(work_out.shape[dim + 1 :]),
            work_out.size(dim),
            src.size(dim),
            work_out.size(dim) - src.size(dim),
            src.numel(),
            work_out.numel(),
            alpha,
        )
    return out


@libentry(cache_binding=True)
@triton.jit
def _index_add_inverse_init(Inverse, Status, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    dst = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Inverse + dst, -1, dst < D)
    if pid == 0:
        tl.store(Status, 0)


@libentry(cache_binding=True)
@triton.jit
def _index_add_inverse(Index, Inverse, Status, S, D, BLOCK: tl.constexpr):
    src = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dst = tl.load(Index + src, src < S, 0)
    valid = (dst >= 0) & (dst < D)
    previous = tl.atomic_xchg(
        Inverse + dst.to(tl.int32), src, (src < S) & valid, sem="relaxed"
    )
    invalid = tl.max(((src < S) & ~valid).to(tl.int32), 0)
    repeated = tl.max(
        tl.where((src < S) & valid, previous != -1, False).to(tl.int32), 0
    )
    status = invalid | (repeated << 1)
    if status != 0:
        tl.atomic_or(Status, status, sem="relaxed")


@libentry(cache_binding=True)
@triton.jit
def _index_add_gather(
    X,
    Src,
    Out,
    Inverse,
    N,
    ALPHA,
    INNER: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    Status=None,
):
    if Status is not None:
        if tl.load(Status) != 0:
            return
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    row = pos // INNER
    src_index = tl.load(Inverse + row % D, pos < N, -1)
    selected = src_index >= 0
    active = pos < N
    src_pos = (row // D * S + src_index) * INNER + pos % INNER
    update = tl.load(Src + src_pos, active & selected, 0).to(tl.float32) * ALPHA
    if X.dtype.element_ty == tl.float16:
        update = update.to(tl.float16).to(tl.float32)
    original = tl.load(X + pos, active, 0)
    value = (original.to(tl.float32) + update).to(original.dtype)
    value = tl.where(selected, value, original)
    tl.store(Out + pos, value, active)


def _try_index_add_gather(inp, dim, index, src, alpha):
    # The inverse table takes two launches. Keep the existing scatter for
    # small tensors where preparing the table costs more than the update.
    if (
        runtime.device.vendor_name not in ("nvidia", "iluvatar")
        or (runtime.device.vendor_name == "iluvatar" and alpha != 1)
        or not inp.is_cuda
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inp.ndim == 0
        or (runtime.device.vendor_name == "nvidia" and inp.numel() < 128 * 1024)
        or not (inp.is_contiguous() and src.is_contiguous() and index.is_contiguous())
        or (inp.is_neg() or src.is_neg() or index.is_neg())
    ):
        return None, False

    source_size = index.numel()
    dest_size = inp.size(dim)
    if source_size > dest_size or dest_size > 65536 or source_size * 8 < dest_size:
        return None, False

    inner = math.prod(inp.shape[dim + 1 :])
    inv = torch.empty(dest_size, dtype=torch.int32, device=inp.device)
    status = torch.empty((), dtype=torch.int32, device=inp.device)
    count = inp.numel()
    with torch_device_fn.device(inp.device):
        _index_add_inverse_init[(triton.cdiv(dest_size, 256),)](
            inv, status, dest_size, 256, num_warps=4
        )
        _index_add_inverse[(triton.cdiv(source_size, 256),)](
            index, inv, status, source_size, dest_size, 256, num_warps=4
        )
        # Copy the status before enqueueing the guarded update. Synchronizing
        # just this event lets the GPU start the gather while the host checks
        # for repeated or out-of-bounds indices.
        overlap = runtime.device.vendor_name == "iluvatar"
        if overlap:
            checked = torch.empty((), dtype=status.dtype, device="cpu", pin_memory=True)
            checked.copy_(status, non_blocking=True)
            ready = torch_device_fn.Event()
            ready.record()
        else:
            flags = status.item()
            if flags & 1:
                raise AssertionError("0 <= index < self.size(dim)")
            if flags:
                # Bounds were checked even when duplicate indices need scatter.
                return None, True
        out = torch.empty_like(inp)
        block = 1024
        warps = 4
        if runtime.device.vendor_name == "iluvatar":
            block = 4096 if dest_size <= 8192 else 1024
            warps = 8
        _index_add_gather[(triton.cdiv(count, block),)](
            inp,
            src,
            out,
            inv,
            count,
            alpha,
            inner,
            source_size,
            dest_size,
            count >= 2**31,
            block,
            Status=status if overlap else None,
            num_warps=warps,
            enable_fp_fusion=False,
        )
        if overlap:
            ready.synchronize()
            flags = checked.item()
            if flags & 1:
                raise AssertionError("0 <= index < self.size(dim)")
            if flags:
                # Bounds were checked even when duplicate indices need scatter.
                return None, True
    return out, True


def _index_add_impl(inp, dim, index, src, alpha=1):
    logger.debug("GEMS INDEX_ADD")
    dim = _validate_index_add_args(inp, dim, index, src)
    alpha = _normalize_index_add_alpha(inp, alpha)
    if src.numel() == 0:
        return inp.clone(memory_format=torch.contiguous_format)

    out, checked = _try_index_add_gather(inp, dim, index, src, alpha)
    if out is not None:
        return out
    index = _resolve_kernel_tensor(index).reshape(-1)
    if not checked:
        _assert_index_in_bounds(index, inp.size(dim) if inp.ndim else 1)
    work_inp = _resolve_kernel_tensor(inp)
    work_src = _resolve_kernel_tensor(src)
    needs_cast = inp.dtype == torch.bfloat16
    out = work_inp.float() if needs_cast else work_inp.clone()
    if needs_cast:
        work_src = work_src.float()
    _launch_index_add(out, dim, index, work_src, alpha)
    return out.to(inp.dtype) if needs_cast else out


def index_add_backward(grad_output, dim, index, alpha=1):
    """Backward of ``index_add`` with respect to ``src``.

    ``grad_input`` is ``grad_output`` unchanged; the source gradient gathers the
    output gradient at the scattered indices and scales it by ``alpha``.
    """
    logger.debug("GEMS INDEX_ADD_BACKWARD")
    grad_src = index_select(grad_output, dim, index)
    if alpha == 1:
        return grad_src
    return grad_src * alpha


class IndexAddOpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, index, src, alpha):
        ctx.dim = dim
        ctx.index = index
        ctx.alpha = alpha
        return _index_add_impl(inp, dim, index, src, alpha)

    @staticmethod
    def backward(ctx, grad_output):
        grad_src = index_add_backward(grad_output, ctx.dim, ctx.index, ctx.alpha)
        return grad_output, None, None, grad_src, None


def index_add(inp, dim, index, src, alpha=1):
    logger.debug("GEMS INDEX_ADD")
    return IndexAddOpFunction.apply(inp, dim, index, src, alpha)


@triton.jit
def _index_add_dense(
    Index,
    Src,
    Out,
    Valid,
    N,
    INNER: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    ALPHA,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    CHECK_BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    okay = True
    if CHECK_BLOCK:
        i = tl.arange(0, CHECK_BLOCK)
        checked = tl.load(Index + i, i < S, 0).to(tl.int64)
        okay = (
            tl.min(((i >= S) | ((checked >= 0) & (checked < D))).to(tl.int32), 0) != 0
        )
        if pid == 0:
            tl.store(Valid, okay)
    if okay:
        pos = pid * BLOCK + tl.arange(0, BLOCK)
        mask = pos < N
        row = pos // INNER
        index = tl.load(Index + row % S, mask, 0)
        if not WIDE:
            index = index.to(tl.int32)
        dst = (row // S * D + index) * INNER + pos % INNER
        value = tl.load(Src + pos, mask, 0)
        if value.dtype == tl.bfloat16:
            value = value.to(tl.float32)
        tl.atomic_add(Out + dst, value * ALPHA, mask, sem="relaxed")


def _can_check_in_scatter(out, index, src):
    return (
        runtime.device.vendor_name == "nvidia"
        and out.is_cuda
        and out.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (out.dtype != torch.float16 or out.data_ptr() % 4 == 0)
        and index.numel() <= 1024
        and src.numel() <= 32768
    )


def _launch_inplace_index_add(out, dim, index, src, alpha, check=False):
    # The existing address decomposition assumes contiguous source/output.
    # Scalars use the same rank-one kernel without changing the public shape.
    work_out = out.reshape(1) if out.ndim == 0 else out
    src = src.reshape(1) if src.ndim == 0 else src
    with torch_device_fn.device(out.device):
        if (
            runtime.device.vendor_name == "nvidia"
            and work_out.is_cuda
            and work_out.dtype in (torch.float16, torch.float32)
            and (work_out.dtype != torch.float16 or work_out.data_ptr() % 4 == 0)
        ):
            inner = math.prod(work_out.shape[dim + 1 :])
            count = src.numel()
            block = 256 if count < 65536 else 512
            valid = (
                torch.empty((), dtype=torch.bool, device=out.device) if check else None
            )
            check_block = triton.next_power_of_2(index.numel()) if check else 0
            _index_add_dense[(triton.cdiv(count, block),)](
                index,
                src,
                work_out,
                valid,
                count,
                inner,
                src.size(dim),
                work_out.size(dim),
                alpha,
                max(count, work_out.numel()) >= 2**31,
                block,
                check_block,
                num_warps=4,
            )
            if check and not valid.item():
                raise AssertionError("0 <= index < self.size(dim)")
            return out
    return _launch_index_add(out, dim, index, src, alpha)


@triton.jit
def _index_add_cast_kernel(Src, Out, N, WIDE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Src + pos, pos < N, 0)
    tl.store(Out + pos, value, pos < N)


def _index_add_cast(src, dst):
    count = src.numel()
    if count:
        block = 1024
        with torch_device_fn.device(src.device):
            _index_add_cast_kernel[(triton.cdiv(count, block),)](
                src, dst, count, count >= 2**31, block, num_warps=4
            )
    return dst


@triton.jit
def _index_add_inplace_unique_indices(Index, Seen, Status, N, D, BLOCK: tl.constexpr):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = tl.load(Index + pos, pos < N, 0)
    valid = (index >= 0) & (index < D)
    old = tl.atomic_xchg(Seen + index, pos + 1, (pos < N) & valid, sem="relaxed")
    invalid = tl.max(((pos < N) & ~valid).to(tl.int32), 0)
    repeated = tl.max(((pos < N) & valid & (old != 0)).to(tl.int32), 0)
    status = invalid | (repeated << 1)
    if status != 0:
        tl.atomic_or(Status, status, sem="relaxed")


@triton.jit
def _index_add_inplace_unique_update(
    Inp,
    Src,
    Seen,
    N,
    Alpha,
    INNER: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    row = pos // INNER
    mapped = tl.load(Seen + row % D, pos < N, 0)
    active = (pos < N) & (mapped > 0)
    src_pos = (row // D * S + mapped - 1) * INNER + pos % INNER
    update = tl.load(Src + src_pos, active, 0).to(tl.float32) * Alpha
    if Inp.dtype.element_ty == tl.float16:
        update = update.to(tl.float16).to(tl.float32)
    original = tl.load(Inp + pos, active, 0)
    tl.store(Inp + pos, original.to(tl.float32) + update, active)


def _try_index_add_inplace_unique(inp, dim, index, src, alpha):
    if (
        runtime.device.vendor_name != "nvidia"
        or not inp.is_cuda
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inp.ndim == 0
        or src.numel() < 65536
        or not (inp.is_contiguous() and src.is_contiguous() and index.is_contiguous())
        or (inp.is_neg() or src.is_neg() or index.is_neg())
    ):
        return False, False

    source_size = index.numel()
    dest_size = inp.size(dim)
    if source_size > dest_size or dest_size > 65536:
        return False, False

    # One flag per destination plus a status word detects concurrent duplicates.
    with torch_device_fn.device(inp.device):
        flags = torch.zeros(dest_size + 1, dtype=torch.int32, device=inp.device)
        status = flags[-1]
        _index_add_inplace_unique_indices[(triton.cdiv(source_size, 256),)](
            index, flags, status, source_size, dest_size, 256, num_warps=4
        )
        result = status.item()
        if result & 1:
            raise AssertionError("0 <= index < self.size(dim)")
        if result:
            return False, True

        # A destination-ordered update coalesces stores even for shuffled indices.
        count = inp.numel()
        block = 1024
        _index_add_inplace_unique_update[(triton.cdiv(count, block),)](
            inp,
            src,
            flags,
            count,
            alpha,
            math.prod(src.shape[dim + 1 :]),
            source_size,
            dest_size,
            count >= 2**31,
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )
    if inp.dtype == torch.bfloat16:
        torch.autograd.graph.increment_version(inp)
    return True, True


def index_add_(inp, dim, index, src, alpha=1):
    logger.debug("GEMS INDEX_ADD_")
    dim = _validate_index_add_args(inp, dim, index, src)
    alpha = _normalize_index_add_alpha(inp, alpha)
    if has_internal_overlapping(inp) == MemOverlap.Yes:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )
    _assert_no_overlap(inp, src)
    _assert_no_overlap(inp, index)
    if src.numel() == 0:
        return inp

    updated, checked = _try_index_add_inplace_unique(inp, dim, index, src, alpha)
    if updated:
        return inp
    index = _resolve_kernel_tensor(index).reshape(-1)
    work_inp = _resolve_kernel_tensor(inp)
    work_src = _resolve_kernel_tensor(src)
    needs_cast = inp.dtype == torch.bfloat16
    use_cast_kernel = needs_cast and runtime.device.vendor_name == "nvidia"
    if use_cast_kernel:
        out = _index_add_cast(work_inp, torch.empty_like(work_inp, dtype=torch.float32))
    else:
        out = work_inp.float() if needs_cast else work_inp
    if needs_cast and runtime.device.vendor_name != "nvidia":
        work_src = work_src.float()
    check = not checked and _can_check_in_scatter(out, index, work_src)
    if not checked and not check:
        _assert_index_in_bounds(index, inp.size(dim) if inp.ndim else 1)
    _launch_inplace_index_add(out, dim, index, work_src, alpha, check=check)
    if use_cast_kernel and inp.is_contiguous() and not inp.is_neg():
        _index_add_cast(out, inp)
        torch.autograd.graph.increment_version(inp)
    elif out is not inp:
        inp.copy_(out.to(inp.dtype) if needs_cast else out)
    return inp
