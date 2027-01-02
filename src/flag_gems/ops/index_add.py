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
import threading
from numbers import Number, Real
from typing import Any, Callable, List, Mapping, Tuple

import torch
import triton
import triton.language as tl
from torch import Tensor as _IA_TENSOR

from flag_gems import runtime
from flag_gems.ops.index_select import index_select
from flag_gems.ops.neg import neg
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)
_SCALAR_KEYSET = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeExplicitAutograd)


# ---------------------------------------------------------------------------
# Host-side fast kernel launch for Iluvatar.
#
# ``kernel[grid](*args, num_warps=w)`` goes through ``JITFunction.run`` which
# rebuilds the argument binder, specialization list, cache key and launch
# metadata on every call (~13 us on the host).  The CPU time is not hidden by
# device work here, so it shows up directly in end-to-end latency.  Once a
# (kernel, specialization) pair has been compiled we remember the raw compiled
# kernel and issue the launch directly (~3 us).
#
# The specialization key mirrors Triton's own rules (verified against
# ``native_specialize_impl``): integer ``1`` is baked in as a constant,
# multiples of 16 carry the divisibility attribute, other integers only
# distinguish int32 vs int64, and tensors only distinguish dtype and pointer
# alignment.
# ---------------------------------------------------------------------------
try:  # pragma: no cover
    _get_raw_device = torch._C._cuda_getDevice
except Exception:
    _get_raw_device = None

try:  # pragma: no cover - guarded for non-Triton runtimes
    from triton import knobs as _knobs
    from triton.compiler.compiler import CompiledKernel as _CompiledKernel
    from triton.runtime import driver as _triton_driver
    from triton.runtime.jit import JITFunction as _JITFunction

    _HAS_FAST_LAUNCH = True
except Exception:  # pragma: no cover
    _HAS_FAST_LAUNCH = False

_INDEX_ADD_LAUNCH_CACHE = {}
_INDEX_ADD_LAUNCH_MAX = 512
_INDEX_ADD_PARAM_CACHE = {}
_IA_I32_MIN = -(2**31)
_IA_I32_MAX = 2**31 - 1
_IA_MISSING = object()


def _ia_param_kinds(entry):
    info = _INDEX_ADD_PARAM_CACHE.get(id(entry))
    if info is None:
        info = tuple(
            (0 if p.is_constexpr else (2 if p.do_not_specialize else 1))
            for p in entry.params
        )
        _INDEX_ADD_PARAM_CACHE[id(entry)] = info
    return info


def _ia_arg_key(arg, kind):
    """Cheap specialization key matching Triton's binder for one argument.

    ``kind`` is 0 for constexpr, 1 for specialized runtime arguments and 2 for
    ``do_not_specialize`` arguments.  Mirrors what
    ``triton.runtime.jit.native_specialize_impl`` returns on this backend:
    integer ``1`` becomes a compile-time constant, multiples of 16 get the
    divisibility attribute, other integers only distinguish i32 vs i64, and
    tensors distinguish dtype and pointer alignment.
    """
    t = type(arg)
    if t is _IA_TENSOR:
        if kind == 0:
            return ("c", id(arg))
        return (arg.dtype, arg.data_ptr() & 15 == 0, arg.device.index)
    if t is int:
        if kind == 0:
            return ("c", arg)
        if kind == 2:
            return "i32" if _IA_I32_MIN <= arg <= _IA_I32_MAX else "i64"
        if arg == 1:
            return 1
        if _IA_I32_MIN <= arg <= _IA_I32_MAX:
            return ("D",) if (arg & 15) == 0 else 0
        return ("i64D",) if (arg & 15) == 0 else "i64"
    if kind == 0:
        return ("c", arg)
    if t is bool:
        return "b"
    if t is float:
        return "f"
    if arg is None:
        return "none"
    if t is str:
        return ("s", arg)
    if hasattr(arg, "dtype") and hasattr(arg, "data_ptr"):
        return (arg.dtype, arg.data_ptr() & 15 == 0, arg.device.index)
    return _IA_MISSING


def _ia_fast_launch(entry, grid, args, launch_kwargs):
    """Launch ``entry[grid](*args, **launch_kwargs)`` via a cached runner.

    Returns the ``CompiledKernel`` on a fresh compile, else ``None``.  Falls
    back to the regular JIT path whenever anything looks unusual.
    """
    if (
        not _HAS_FAST_LAUNCH
        or type(entry) is not _JITFunction
        or len(grid) != 1
        or type(grid[0]) is not int
        or _triton_driver.active.__class__.__name__ != "CorexDriver"
        or _knobs.runtime.launch_enter_hook.calls
        or _knobs.runtime.launch_exit_hook.calls
    ):
        return entry[grid](*args, **launch_kwargs)
    kinds = _ia_param_kinds(entry)
    n = len(args)
    if len(kinds) != n:
        return entry[grid](*args, **launch_kwargs)
    key_parts = tuple(map(_ia_arg_key, args, kinds))
    if _IA_MISSING in key_parts:
        return entry[grid](*args, **launch_kwargs)
    cache_key = (
        id(entry),
        grid[0],
        launch_kwargs.get("num_warps"),
        launch_kwargs.get("enable_fp_fusion"),
    )
    table = _INDEX_ADD_LAUNCH_CACHE.get(cache_key)
    if table is not None:
        for saved_key, runner in table:
            if saved_key == key_parts:
                runner(*args)
                return None
    kernel = entry[grid](*args, **launch_kwargs)
    if (
        isinstance(kernel, _CompiledKernel)
        and kernel.metadata is not None
        and kernel.metadata.num_ctas == 1
        and kernel.metadata.global_scratch_size == 0
        and kernel.metadata.profile_scratch_size == 0
        and not kernel.metadata.launch_cooperative_grid
        and not kernel.metadata.launch_pdl
    ):
        try:
            kernel._init_handles()
            run = kernel.run
            function = kernel.function
            metadata = kernel.packed_metadata
            drv = _triton_driver.active
            g0 = grid[0]
            get_stream = drv.get_current_stream
            get_device = drv.get_current_device

            if _get_raw_device is not None and drv.__class__.__name__ == "CorexDriver":

                def runner(*a):
                    stream = get_stream(_get_raw_device())
                    run(g0, 1, 1, stream, function, metadata, None, None, None, *a)

            else:

                def runner(*a):
                    stream = get_stream(get_device())
                    run(g0, 1, 1, stream, function, metadata, None, None, None, *a)

            if table is None:
                if len(_INDEX_ADD_LAUNCH_CACHE) >= _INDEX_ADD_LAUNCH_MAX:
                    _INDEX_ADD_LAUNCH_CACHE.clear()
                table = []
                _INDEX_ADD_LAUNCH_CACHE[cache_key] = table
            if len(table) >= 32:
                table.pop(0)
            table.append((key_parts, runner))
        except Exception:
            pass
    return kernel


_DEVCTX = torch_device_fn.device


def _device_ctx(device):
    """Enter ``torch_device_fn.device`` only when it would change devices.

    On single-GPU hosts (the common case) the tensor already lives on the
    current device, so the context manager is a no-op that still costs ~2.6us
    of Python per launch.  ``torch.cuda.current_device`` also runs its lazy
    init checks on every call, so use the raw binding when available.
    """
    idx = device.index
    if idx is None:
        return _NULL_CTX
    cur = (
        _get_raw_device()
        if _get_raw_device is not None
        else torch.cuda.current_device()
    )
    if idx == cur:
        return _NULL_CTX
    return _DEVCTX(device)


class _NullCtx:
    __slots__ = ()

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_NULL_CTX = _NullCtx()


def _next_pow2(n):
    """Return the smallest power of two >= n (n >= 1)."""
    return 1 << (n - 1).bit_length()


_VALID_FLAG_CACHE = {}


def _valid_flag(device):
    flag = _VALID_FLAG_CACHE.get(device)
    if flag is None:
        flag = torch.empty((), dtype=torch.bool, device=device)
        _VALID_FLAG_CACHE[device] = flag
    return flag


_IA_KW4 = {"num_warps": 4}
_IA_KW8 = {"num_warps": 8}
_IA_KW4_NOFUSE = {"num_warps": 4, "enable_fp_fusion": False}
_IA_KW8_NOFUSE = {"num_warps": 8, "enable_fp_fusion": False}


@triton.jit
def _index_add_bounds_kernel(Index, Flag, Val, N, D, BLOCK: tl.constexpr):
    # Each block checks its chunk of the index vector and atomically records
    # ``Val`` (or ``Val + 1`` on an invalid index) into ``Flag``. ``Val`` is
    # strictly larger than every value written by earlier calls, so the shared
    # scalar can be reused without re-initialization and the caller only needs
    # one scalar read (``flag < Val`` means valid).
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pos < N
    idx = tl.load(Index + pos, mask, 0).to(tl.int64)
    bad = tl.max((mask & ((idx < 0) | (idx >= D))).to(tl.int32), 0)
    tl.atomic_max(Flag, Val + bad)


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


_INDEX_DTYPES = (torch.int32, torch.int64)


def _validate_index_add_args(inp, dim, index, src):
    dim = operator.index(dim)
    rank = inp.ndim if inp.ndim else 1
    if not -rank <= dim < rank:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-rank}, {rank - 1}], but got {dim})"
        )
    dim %= rank
    if index.ndim > 1:
        raise IndexError("Index is supposed to be a vector")
    if index.dtype not in _INDEX_DTYPES:
        raise RuntimeError("Expected dtype int32/int64 for index")
    if inp.dtype is not src.dtype:
        raise RuntimeError("Self and source must have the same scalar type")
    if inp.device != src.device or index.device != inp.device:
        raise RuntimeError("Expected all tensors to be on the same device")
    in_shape = inp.shape
    src_shape = src.shape
    if len(in_shape) != len(src_shape):
        raise RuntimeError(
            "source tensor shape must match self tensor shape, "
            "excluding the specified dimension"
        )
    for i, a in enumerate(in_shape):
        if i != dim and a != src_shape[i]:
            raise RuntimeError(
                "source tensor shape must match self tensor shape, "
                "excluding the specified dimension"
            )
    if index.numel() != (src_shape[dim] if src_shape else 1):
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


_index_add_bounds_state = {}
_index_add_bounds_lock = threading.Lock()


def _next_bounds_val(device):
    # Monotonic even counter shared across calls so the flag tensor never
    # needs zeroing on the hot path. Wraps around only after ~1e9 calls.
    state = _index_add_bounds_state.get(device)
    if state is None:
        # flag tensor initialized once (not on the hot path).
        flag = torch.zeros((), dtype=torch.int32, device=device)
        state = [flag, 0]
        _index_add_bounds_state[device] = state
    state[1] = (state[1] + 1) & 0x3FFFFFFF
    if state[1] == 0:
        state[0].zero_()
        state[1] = 1
    return state[0], state[1] * 2


def _assert_index_in_bounds(index, upper_bound):
    if not index.numel():
        return
    if runtime.device.vendor_name == "iluvatar" and index.is_cuda:
        work = index.reshape(-1)
        if not work.is_contiguous():
            work = work.contiguous()
        count = work.numel()
        block = 1024 if count <= 16384 else 4096
        with _index_add_bounds_lock:
            flag, val = _next_bounds_val(work.device)
            with torch_device_fn.device(work.device):
                _index_add_bounds_kernel[(triton.cdiv(count, block),)](
                    work, flag, val, count, upper_bound, block, num_warps=4
                )
            bad = flag.item() >= val + 1
        if bad:
            raise AssertionError("0 <= index < self.size(dim)")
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


@triton.jit
def _index_add_inverse_init(Inverse, Status, D, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    dst = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(Inverse + dst, -1, dst < D)
    if pid == 0:
        tl.store(Status, 0)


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
):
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


@triton.jit
def _index_add_gather_rows(
    X,
    Src,
    Out,
    Inverse,
    N_ROWS,
    ALPHA,
    S: tl.constexpr,
    D: tl.constexpr,
    INNER: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Row-tiled variant of ``_index_add_gather`` (contiguous rows of INNER)."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if WIDE:
        pid_r = pid_r.to(tl.int64)
    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    src_index = tl.load(Inverse + rows % D, rows < N_ROWS, -1)
    selected = src_index >= 0
    active_r = rows < N_ROWS
    src_rows = rows // D * S + src_index
    cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = cols < INNER
    out_off = rows[:, None] * INNER + cols[None, :]
    src_off = src_rows[:, None] * INNER + cols[None, :]
    amask = active_r[:, None] & c_mask[None, :]
    smask = (selected & active_r)[:, None] & c_mask[None, :]
    update = tl.load(Src + src_off, smask, 0).to(tl.float32) * ALPHA
    if X.dtype.element_ty == tl.float16:
        update = update.to(tl.float16).to(tl.float32)
    original = tl.load(X + out_off, amask, 0)
    value = (original.to(tl.float32) + update).to(original.dtype)
    value = tl.where(selected[:, None], value, original)
    tl.store(Out + out_off, value, amask)


def _try_index_add_gather(inp, dim, index, src, alpha):
    # The inverse table takes two launches. Keep the existing scatter for
    # small tensors where preparing the table costs more than the update.
    if (
        runtime.device.vendor_name not in ("nvidia", "iluvatar")
        or not inp.is_cuda
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inp.ndim == 0
        or inp.numel() < 128 * 1024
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
        flags = status.item()
        if flags & 1:
            raise AssertionError("0 <= index < self.size(dim)")
        if flags:
            # Bounds were checked even when duplicate indices need scatter.
            return None, True
        out = torch.empty_like(inp)
        if runtime.device.vendor_name == "iluvatar" and inner >= 256:
            n_rows = inp.numel() // inner
            block_c = min(
                inner, 2048 if inner >= 2048 else triton.next_power_of_2(inner)
            )
            block_r = max(1, 2048 // block_c)
            grid = (
                triton.cdiv(n_rows, block_r),
                triton.cdiv(inner, block_c),
            )
            _index_add_gather_rows[grid](
                inp,
                src,
                out,
                inv,
                n_rows,
                alpha,
                source_size,
                dest_size,
                inner,
                count >= 2**31,
                block_r,
                block_c,
                num_warps=8,
                enable_fp_fusion=False,
            )
            return out, True
        if runtime.device.vendor_name == "iluvatar":
            # Larger blocks amortize the per-index inverse lookup; 512/8 is
            # the faster point for many-element tensors on this backend.
            if count >= 4 * 1024 * 1024:
                block = 512
                num_warps = 8
            else:
                block = 1024
                num_warps = 4 if count >= 128 * 1024 else 8
        else:
            block = 1024
            num_warps = 4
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
            num_warps=num_warps,
            enable_fp_fusion=False,
        )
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
    work_inp = _resolve_kernel_tensor(inp)
    work_src = _resolve_kernel_tensor(src)
    needs_cast = inp.dtype == torch.bfloat16
    is_iluvatar = runtime.device.vendor_name == "iluvatar"
    if is_iluvatar:
        # Under FlagGems dispatch, torch clone()/to() on CUDA hit the generic
        # Python-level pointwise kernels; a dedicated copy kernel avoids that
        # per-call host overhead.
        if needs_cast:
            out = _index_add_cast(
                work_inp, torch.empty_like(work_inp, dtype=torch.float32)
            )
            work_src = _index_add_cast(
                work_src, torch.empty_like(work_src, dtype=torch.float32)
            )
        else:
            out = torch.empty(work_inp.shape, dtype=work_inp.dtype, device=inp.device)
            _index_add_cast(work_inp, out)
    else:
        out = work_inp.float() if needs_cast else work_inp.clone()
        if needs_cast:
            work_src = work_src.float()
    check = not checked and _can_check_in_scatter(out, index, work_src)
    if not checked and not check:
        _assert_index_in_bounds(index, inp.size(dim) if inp.ndim else 1)
    _launch_inplace_index_add(out, dim, index, work_src, alpha, check=check)
    if needs_cast:
        if is_iluvatar:
            result = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
            _index_add_cast(out, result)
            return result
        return out.to(inp.dtype)
    return out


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
    if not (
        torch.is_grad_enabled()
        and (inp.requires_grad or src.requires_grad or index.requires_grad)
    ):
        return _index_add_impl(inp, dim, index, src, alpha)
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
    if runtime.device.vendor_name == "iluvatar":
        # Every block re-validates the index vector when CHECK_BLOCK is set,
        # so keep the total redundant work bounded and the index small enough
        # to fit a single vector load.
        n_index = index.numel()
        if not (
            out.is_cuda
            and out.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and (out.dtype != torch.float16 or out.data_ptr() % 4 == 0)
            and n_index <= 4096
        ):
            return False
        count = src.numel()
        block = 256 if count < 65536 else 512
        grid = (count + block - 1) // block
        check_block = _next_pow2(max(n_index, 1))
        return grid * check_block <= 4 * 1024 * 1024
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
    with _device_ctx(out.device):
        if (
            runtime.device.vendor_name in ("nvidia", "iluvatar")
            and work_out.is_cuda
            and work_out.is_contiguous()
            and src.is_contiguous()
            and index.is_contiguous()
            and work_out.dtype in (torch.float16, torch.float32)
            and (work_out.dtype != torch.float16 or work_out.data_ptr() % 4 == 0)
        ):
            inner = math.prod(work_out.shape[dim + 1 :])
            count = src.numel()
            block = 256 if count < 65536 else 512
            valid = _valid_flag(out.device) if check else None
            check_block = _next_pow2(index.numel()) if check else 0
            _ia_fast_launch(
                _index_add_dense,
                ((count + block - 1) // block,),
                (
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
                ),
                _IA_KW4,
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
        with _device_ctx(src.device):
            _ia_fast_launch(
                _index_add_cast_kernel,
                ((count + block - 1) // block,),
                (src, dst, count, count >= 2**31, block),
                _IA_KW4,
            )
    return dst


# Generational unique-index bookkeeping.
#
# ``Seen[d]`` stores ``(GEN << 17) | (source_pos + 1)`` for the index that
# maps to destination ``d`` in the current call.  ``GEN`` is a per-call
# generation counter that is bumped on the host; stale entries from previous
# calls are ignored by comparing the generation tag, so the table never needs
# to be re-initialized between calls.  ``Status`` records ``(GEN << 2) | bits``
# where bit 0 flags an out-of-range index and bit 1 a duplicate.  The update
# kernel checks Status once per block and skips the work for the whole grid
# when the generation is flagged, which lets the caller defer the scalar read
# to after both kernels are queued (a single host sync instead of two).
_UNIQUE_MAX_DEST = 1 << 16
_UNIQUE_MAX_SOURCE = 1 << 17
_UNIQUE_GEN_LIMIT = 1 << 14


@triton.jit
def _index_add_inplace_unique_indices(
    Index, Seen, Status, N, D, GEN, BLOCK: tl.constexpr
):
    pos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inb = pos < N
    index = tl.load(Index + pos, inb, 0).to(tl.int64)
    valid = (index >= 0) & (index < D)
    tag = (GEN << 17) | (pos + 1)
    old = tl.atomic_xchg(Seen + index.to(tl.int32), tag, inb & valid, sem="relaxed")
    invalid = tl.max((inb & ~valid).to(tl.int32), 0)
    repeated = tl.max((inb & valid & ((old >> 17) == GEN)).to(tl.int32), 0)
    status = invalid | (repeated << 1)
    if status != 0:
        tl.atomic_max(Status, (GEN << 2) | status, sem="relaxed")


@triton.jit
def _index_add_inplace_unique_update(
    Inp,
    Src,
    Seen,
    Status,
    N,
    Alpha,
    INNER: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    GEN,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    if (tl.load(Status) >> 2) != GEN:
        pos = pid * BLOCK + tl.arange(0, BLOCK)
        row = pos // INNER
        mapped = tl.load(Seen + row % D, pos < N, 0)
        active = (pos < N) & ((mapped >> 17) == GEN)
        src_row = (mapped & 0x1FFFF) - 1
        src_pos = (row // D * S + src_row) * INNER + pos % INNER
        update = tl.load(Src + src_pos, active, 0).to(tl.float32)
        if Inp.dtype.element_ty == tl.bfloat16:
            # Round the scaled update to fp32 before the accumulation so the
            # backend cannot contract the multiply into the add; the fp32
            # scratch path this replaces rounds the product first.
            update = tl.fma(update, Alpha, 0.0)
        else:
            update = update * Alpha
        if Inp.dtype.element_ty == tl.float16:
            update = update.to(tl.float16).to(tl.float32)
        original = tl.load(Inp + pos, active, 0)
        tl.store(Inp + pos, original.to(tl.float32) + update, active)


@triton.jit
def _index_add_inplace_unique_update_rows(
    Inp,
    Src,
    Seen,
    Status,
    N_ROWS,
    Alpha,
    S: tl.constexpr,
    D: tl.constexpr,
    INNER: tl.constexpr,
    GEN,
    WIDE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Row-tiled variant of ``_index_add_inplace_unique_update``."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    if WIDE:
        pid_r = pid_r.to(tl.int64)
    if (tl.load(Status) >> 2) != GEN:
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mapped = tl.load(Seen + rows % D, rows < N_ROWS, 0)
        active_r = (rows < N_ROWS) & ((mapped >> 17) == GEN)
        src_rows = rows // D * S + (mapped & 0x1FFFF) - 1
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = cols < INNER
        out_off = rows[:, None] * INNER + cols[None, :]
        src_off = src_rows[:, None] * INNER + cols[None, :]
        mask = active_r[:, None] & c_mask[None, :]
        update = tl.load(Src + src_off, mask, 0).to(tl.float32)
        if Inp.dtype.element_ty == tl.bfloat16:
            update = tl.fma(update, Alpha, 0.0)
        else:
            update = update * Alpha
        if Inp.dtype.element_ty == tl.float16:
            update = update.to(tl.float16).to(tl.float32)
        original = tl.load(Inp + out_off, mask, 0)
        tl.store(Inp + out_off, original.to(tl.float32) + update, mask)


_UNIQUE_STATE = {}
_UNIQUE_LOCK = threading.Lock()


def _unique_state(device):
    """Per-device ``(seen, status, gen)`` with generation-tagged reuse."""
    state = _UNIQUE_STATE.get(device)
    if state is None:
        seen = torch.zeros(_UNIQUE_MAX_DEST, dtype=torch.int32, device=device)
        status = torch.zeros((), dtype=torch.int32, device=device)
        state = [seen, status, 0, None]
        _UNIQUE_STATE[device] = state
    gen = state[2] + 1
    if gen >= _UNIQUE_GEN_LIMIT:
        # Generation tag field is 17 bits wide in Seen and 29 bits in Status;
        # the source-position field is 17 bits, so keep the generation below
        # 2**14 and reset the tables when the counter wraps.
        state[0].zero_()
        state[1].zero_()
        gen = 1
    state[2] = gen
    return state[0], state[1], gen


def _index_add_inplace_unique_iluvatar(inp, dim, index, src, alpha):
    """Fast unique-index in-place path for Iluvatar (single host sync)."""
    is_bf16 = inp.dtype is torch.bfloat16
    min_source = 2 if is_bf16 else 65536
    if (
        not inp.is_cuda
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inp.ndim == 0
        or src.numel() < min_source
        or not (inp.is_contiguous() and src.is_contiguous() and index.is_contiguous())
        or (inp.is_neg() or src.is_neg() or index.is_neg())
    ):
        return False, False
    if not is_bf16 and inp.numel() < 4 * 1024 * 1024:
        # The single-launch dense scatter is cheaper for small fp16/fp32
        # tensors; the two-kernel unique path starts paying off on large
        # tensors.  bf16 runs natively in the unique kernels and avoids the
        # fp32 cast round-trip, so it is faster at every size.
        return False, False
    source_size = index.numel()
    dest_size = inp.size(dim)
    if (
        source_size > dest_size
        or dest_size > _UNIQUE_MAX_DEST
        or source_size >= _UNIQUE_MAX_SOURCE
    ):
        return False, False

    with _UNIQUE_LOCK:
        seen, status, gen = _unique_state(inp.device)
    count = inp.numel()
    inner = math.prod(src.shape[dim + 1 :])
    wide = count >= 2**31
    with _device_ctx(inp.device):
        _ia_fast_launch(
            _index_add_inplace_unique_indices,
            ((source_size + 255) >> 8,),
            (index, seen, status, source_size, dest_size, gen, 256),
            _IA_KW4,
        )
        if inner >= 256:
            n_rows = count // inner
            block_c = min(inner, 1024)
            block_r = max(1, 1024 // block_c)
            _ia_fast_launch(
                _index_add_inplace_unique_update_rows,
                ((n_rows + block_r - 1) // block_r, (inner + block_c - 1) // block_c),
                (
                    inp,
                    src,
                    seen,
                    status,
                    n_rows,
                    alpha,
                    source_size,
                    dest_size,
                    inner,
                    gen,
                    wide,
                    block_r,
                    block_c,
                ),
                _IA_KW8_NOFUSE if block_c >= 1024 else _IA_KW4_NOFUSE,
            )
        else:
            if count >= 32 * 1024 * 1024:
                # Very large tensors: wider blocks amortize the inverse lookup
                # better on this backend.
                block = 512
            elif count >= 4 * 1024 * 1024:
                block = 4096
            else:
                block = 1024
            _ia_fast_launch(
                _index_add_inplace_unique_update,
                ((count + block - 1) // block,),
                (
                    inp,
                    src,
                    seen,
                    status,
                    count,
                    alpha,
                    inner,
                    source_size,
                    dest_size,
                    gen,
                    wide,
                    block,
                ),
                _IA_KW8_NOFUSE,
            )
        result = status.item()
    if (result >> 2) == gen:
        if result & 1:
            raise AssertionError("0 <= index < self.size(dim)")
        return False, True
    if inp.dtype == torch.bfloat16:
        torch.autograd.graph.increment_version(inp)
    return True, True


def _try_index_add_inplace_unique(inp, dim, index, src, alpha):
    if runtime.device.vendor_name == "iluvatar":
        return _index_add_inplace_unique_iluvatar(inp, dim, index, src, alpha)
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
        _ia_fast_launch(
            _index_add_inplace_unique_indices,
            ((source_size + 255) >> 8,),
            (index, flags, status, source_size, dest_size, 1, 256),
            _IA_KW4,
        )
        result = status.item()
        if result & 1:
            raise AssertionError("0 <= index < self.size(dim)")
        if result:
            return False, True
        # A destination-ordered update coalesces stores even for shuffled indices.
        count = inp.numel()
        inner = math.prod(src.shape[dim + 1 :])
        block = 1024
        _ia_fast_launch(
            _index_add_inplace_unique_update,
            (triton.cdiv(count, block),),
            (
                inp,
                src,
                flags,
                status,
                count,
                alpha,
                inner,
                source_size,
                dest_size,
                1,
                count >= 2**31,
                block,
            ),
            _IA_KW4_NOFUSE,
        )
    if inp.dtype == torch.bfloat16:
        torch.autograd.graph.increment_version(inp)
    return True, True


def index_add_(inp, dim, index, src, alpha=1):
    if logger.isEnabledFor(logging.DEBUG):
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
    # Fast path: contiguous, in-place, plain float dtype, no lazy negation.
    # Everything below is validated by the general path anyway, so this is just
    # an early shortcut that avoids three _resolve_kernel_tensor + reshape
    # calls and a duplicated set of checks inside _launch_inplace_index_add.
    if (
        inp.dtype is not torch.bfloat16
        and inp.numel() < 4 * 1024 * 1024
        and inp.is_cuda
        and inp.is_contiguous()
        and src.is_contiguous()
        and index.is_contiguous()
        and not inp.is_neg()
        and not src.is_neg()
        and not index.is_neg()
        and index.ndim == 1
    ):
        count = src.numel()
        block = 256 if count < 65536 else 512
        inner = math.prod(inp.shape[dim + 1 :]) if inp.ndim > dim + 1 else 1
        dest = inp.size(dim) if inp.ndim else 1
        src_dim = src.size(dim) if src.ndim else 1
        n_index = index.numel()
        # The in-kernel bounds check needs the index to fit a vector load and
        # the redundant work to stay small; otherwise fall back to the
        # dedicated bounds kernel.
        use_inline_check = (
            n_index <= 4096
            and (inp.dtype in (torch.float16, torch.float32))
            and (inp.dtype != torch.float16 or inp.data_ptr() % 4 == 0)
        )
        check_block = _next_pow2(n_index) if n_index else 0
        if (
            use_inline_check
            and ((count + block - 1) // block) * (check_block or 1) <= 4 * 1024 * 1024
        ):
            valid = _valid_flag(inp.device)
            with _device_ctx(inp.device):
                _ia_fast_launch(
                    _index_add_dense,
                    ((count + block - 1) // block,),
                    (
                        index,
                        src,
                        inp,
                        valid,
                        count,
                        inner,
                        src_dim,
                        dest,
                        alpha,
                        max(count, inp.numel()) >= 2**31,
                        block,
                        check_block,
                    ),
                    _IA_KW4,
                )
                if not valid.item():
                    raise AssertionError("0 <= index < self.size(dim)")
            return inp

    index = _resolve_kernel_tensor(index).reshape(-1)
    work_inp = _resolve_kernel_tensor(inp)
    work_src = _resolve_kernel_tensor(src)
    needs_cast = inp.dtype == torch.bfloat16
    vendor = runtime.device.vendor_name
    use_cast_kernel = needs_cast and vendor in ("nvidia", "iluvatar")
    if use_cast_kernel:
        out = _index_add_cast(work_inp, torch.empty_like(work_inp, dtype=torch.float32))
        if vendor == "iluvatar":
            work_src = _index_add_cast(
                work_src, torch.empty_like(work_src, dtype=torch.float32)
            )
    else:
        out = work_inp.float() if needs_cast else work_inp
        if needs_cast:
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
