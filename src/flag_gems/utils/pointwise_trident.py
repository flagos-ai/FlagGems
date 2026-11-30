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

"""Trident runtime backend for PointwiseDynamicFunction.

Zero Python-side L1/L2 dispatch caches: all dtype/shape/stride specialization
and caching are delegated directly to ``@trident.jit``.

Two components:
1. Direct contiguous 1D ``@trident.jit`` entrypoints (``_alloc_1d``, ``_out_1d``,
   ``_inplace_1d``) for the common same-shape contiguous tensor path.
2. ``TridentFallbackExecutor`` for ``instantiate(ndim)`` and all general ND,
   non-contiguous, broadcasting, dtype-promoting, scalar-arg, multi-output,
   0D, empty, and aliased calls.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.shape_utils import (
    MemOverlap,
    broadcast_shapes,
    broadcasted_stride,
    has_internal_overlapping,
)

if TYPE_CHECKING:
    from flag_gems.utils.pointwise_dynamic import PointwiseDynamicFunction

logger = logging.getLogger(__name__)

_INT32_MAX = (1 << 31) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def comma_sep(items: Iterable[str]) -> str:
    return ", ".join(items)


def tuple_content(items: List[str]) -> str:
    return f"{items[0]}," if len(items) == 1 else ", ".join(items)


def is_storage_aliased(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when ``a`` and ``b`` share underlying storage memory."""
    return (
        a.data_ptr() == b.data_ptr()
        or a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


def canonicalize_pointwise_layout(
    broadcast_shape: Tuple[int, ...],
    aligned_strides: Tuple[Tuple[int, ...], ...],
    ref_index: int = -1,
    allow_sort: bool = True,
) -> Tuple[Tuple[int, ...], Tuple[Tuple[int, ...], ...]]:
    """Collapse arbitrary ND broadcast/strided tensors to minimal irreducible rank."""
    dims = [i for i, s in enumerate(broadcast_shape) if s != 1]
    if not dims:
        return (1,), tuple((0,) for _ in aligned_strides)

    if allow_sort and len(dims) > 1:
        ref = aligned_strides[ref_index]
        dims.sort(key=lambda i: ref[i], reverse=True)

    c_shape: List[int] = [broadcast_shape[dims[0]]]
    c_strides: List[List[int]] = [[st[dims[0]]] for st in aligned_strides]

    for i in dims[1:]:
        si = broadcast_shape[i]
        if all(cs[-1] == si * st[i] for cs, st in zip(c_strides, aligned_strides)):
            c_shape[-1] *= si
            for cs, st in zip(c_strides, aligned_strides):
                cs[-1] = st[i]
        else:
            c_shape.append(si)
            for cs, st in zip(c_strides, aligned_strides):
                cs.append(st[i])

    return tuple(c_shape), tuple(tuple(cs) for cs in c_strides)


def emit_trident_imports(code: IndentedBuffer, *, need_tensor_helpers: bool = False) -> None:
    code.writemultiline(
        "import math\n"
        "import torch\n"
        "import triton\n"
        "import trident\n"
        "from triton import language as tl\n"
        "from flag_gems.utils.shape_utils import heuristics_for_num_warps\n"
    )
    if need_tensor_helpers:
        code.writemultiline(
            "from flag_gems.utils.shape_utils import (\n"
            "    heuristics_for_tile_size,\n"
            "    stride_order,\n"
            ")\n"
            "from flag_gems.utils.tensor_wrapper import StridedBuffer\n\n"
            "def _fast_stride_order(strides):\n"
            "    n = len(strides)\n"
            "    if n == 1: return (0,)\n"
            "    if n == 2: return (1, 0) if strides[0] >= strides[1] else (0, 1)\n"
            "    return tuple(stride_order(strides))\n"
        )


def emit_grid_partition(
    code: IndentedBuffer,
    *,
    mode: str,
    max_grid0: int,
    fill_scalar_fixed: bool = False,
) -> None:
    if fill_scalar_fixed:
        code.writemultiline(
            "tiles_per_cta = 1\n"
            f"grid_x = min(num_tiles, {max_grid0})\n"
            "one_tile_per_cta = True\n"
            "grid = (grid_x, 1, 1)"
        )
        return
    if mode == "one_tile":
        code.writemultiline("tiles_per_cta = 1\none_tile_per_cta = True\ngrid = (num_tiles, 1, 1)")
    elif mode == "balanced":
        code.writemultiline(
            "cta_x = 128\n"
            "tiles_per_cta = triton.cdiv(num_tiles, cta_x)\n"
            "grid_x = triton.cdiv(num_tiles, tiles_per_cta)\n"
            "one_tile_per_cta = tiles_per_cta == 1\n"
            "grid = (grid_x, 1, 1)"
        )
    else:
        code.writemultiline(
            f"tiles_per_cta = triton.cdiv(num_tiles, {max_grid0})\n"
            "one_tile_per_cta = tiles_per_cta == 1\n"
            f"grid_x = num_tiles if one_tile_per_cta else min(num_tiles, {max_grid0})\n"
            "grid = (grid_x, 1, 1)"
        )


def emit_kernel_launch(
    code: IndentedBuffer,
    jit_fn_name: str,
    arg_lines: List[str],
    ret_expr: Optional[str],
) -> None:
    code.writeline(f"{jit_fn_name}[grid](")
    with code.indent():
        for line in arg_lines:
            code.writeline(line)
    code.writeline(")")
    if ret_expr is not None:
        code.writeline(f"return {ret_expr}")


def compile_and_bind(
    owner: PointwiseDynamicFunction,
    *,
    code_str: str,
    entry_name: str,
    jit_fn_name: str,
    jit_fn: Any,
    cache_tag: str,
) -> Callable:
    """Write generated Trident wrapper to code_cache_dir, import, and bind Triton JIT."""
    h = hashlib.sha1(code_str.encode()).hexdigest()[:12]
    mod_name = f"_trident_pw_{owner._scalar_fn_cache_key}_{cache_tag}_{h}"
    file_path = str(code_cache_dir() / f"{mod_name}.py")
    write_atomic(file_path, code_str)
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.__dict__[jit_fn_name] = jit_fn
    return getattr(mod, entry_name)


def build_contiguous_1d_wrapper(
    owner: PointwiseDynamicFunction,
    *,
    out_mode: str,
    alias_index: Optional[int] = None,
    always_bool: bool = False,
) -> Callable:
    """Compile a single cacheless ``@trident.jit`` 1D contiguous wrapper.

    Handles all contiguous shapes and dtypes via Trident's native dispatcher.
    ``out_mode`` is one of ``"alloc_like"``, ``"external_out"``, ``"inplace_alias"``.
    """
    from flag_gems.utils.pointwise_dynamic import KernelABI

    schema, config = owner.fx, owner.config
    num_inputs = schema.num_inputs()
    in_names = [f"in{i}" for i in range(num_inputs)]
    t_indices = [i for i in range(num_inputs) if schema.is_tensor(i)]
    t_names = [f"in{i}" for i in t_indices]
    out_names = ["out0"]
    tile_size = config.max_tile_size
    max_grid0 = config.max_grid_size[0]
    mode = "balanced" if config.balance_grid else "dynamic"

    abi = KernelABI(
        emit_libentry=False,
        runtime_strides=False,
        explicit_offsets=False,
        prefer_block_pointer=False,
    )
    mat = owner.materialize_kernel(1, abi)
    jit_fn_name = mat.kernel_info.kernel_name
    entry_name = f"_trident_c1d_{out_mode}" + (f"_{alias_index}" if alias_index is not None else "")

    code = IndentedBuffer()
    emit_trident_imports(code)
    code.writeline("@trident.jit" if config.trident_dynamic else "@trident.jit(dynamic=False)")
    params = list(in_names) + (list(out_names) if out_mode == "external_out" else [])
    code.writeline(f"def {entry_name}({comma_sep(params)}):")
    with code.indent():
        if out_mode == "alloc_like":
            if always_bool:
                code.writeline(f"out0 = torch.empty_like({t_names[0]}, dtype=torch.bool)")
            else:
                code.writeline(f"out0 = torch.empty_like({t_names[0]})")
        elif out_mode == "inplace_alias":
            assert alias_index is not None
            code.writeline(f"out0 = {t_names[alias_index]}")

        code.writemultiline(
            f"num_tasks = {t_names[0]}.numel()\n"
            f"tile_size = {tile_size}\n"
            "num_tiles = triton.cdiv(num_tasks, tile_size)\n"
            "num_warps = heuristics_for_num_warps(tile_size)"
        )
        emit_grid_partition(code, mode=mode, max_grid0=max_grid0)

        launch_lines = [
            f"{comma_sep(in_names + out_names)},",
            f"{comma_sep('1' for _ in t_names)},",
            "1,",
            "num_tasks, num_tasks,",
            "tiles_per_cta=tiles_per_cta, tile_size0=tile_size, one_tile_per_cta=one_tile_per_cta,",
            "num_warps=num_warps,",
        ]
        emit_kernel_launch(code, jit_fn_name, launch_lines, "out0" if out_mode == "alloc_like" else None)

    return compile_and_bind(
        owner,
        code_str=code.getvalue(),
        entry_name=entry_name,
        jit_fn_name=jit_fn_name,
        jit_fn=mat.jit_function,
        cache_tag=entry_name,
    )


def fast_tile_2d(max_tile: int, m: int, n: int) -> Tuple[int, int]:
    """Fast equivalent of heuristics_for_tile_size(max_tile, m, n) without loop overhead."""
    bn = max_tile if n > (max_tile >> 1) else (1 if n <= 1 else (1 << (n - 1).bit_length()))
    rem = max_tile // bn
    bm = rem if m > (rem >> 1) else (1 if m <= 1 else (1 << (m - 1).bit_length()))
    return bm, bn


def build_canonical_jit(
    owner: PointwiseDynamicFunction,
    rank: int,
    *,
    like_idx: Optional[int] = None,
    always_bool: bool = False,
) -> Callable:
    """Compile a Tier-1 canonical Rank-1 or Rank-2 ``@trident.jit`` entrypoint directly.

    When ``like_idx is not None``, ``out0 = torch.empty_like(...)`` is sunk inside
    ``@trident.jit`` so allocation is traced/fused by Trident with zero Python dispatch.
    """
    from flag_gems.utils.pointwise_dynamic import KernelABI

    assert rank in (1, 2)
    schema, config = owner.fx, owner.config
    num_inputs = schema.num_inputs()
    in_names = [f"in{i}" for i in range(num_inputs)]
    t_indices = [i for i in range(num_inputs) if schema.is_tensor(i)]
    t_names = [f"in{i}" for i in t_indices]
    alloc_inside = like_idx is not None
    tensor_vars = t_names + ["out0"]
    max_grid0 = config.max_grid_size[0]
    mode = "balanced" if config.balance_grid else "dynamic"
    fill_fixed = "fill_scalar" in owner._scalar_fn.__name__

    abi = KernelABI(
        emit_libentry=False,
        runtime_strides=True,
        explicit_offsets=False,
        prefer_block_pointer=False,
    )
    mat = owner.materialize_kernel(rank, abi)
    jit_fn_name = mat.kernel_info.kernel_name
    tag = f"alloc{like_idx}{'_bool' if always_bool else ''}" if alloc_inside else "ext"
    entry_name = f"_trident_canon_{rank}d_{tag}"

    stride_params = [f"{v}_s{j}" for v in tensor_vars for j in range(rank)]
    shape_params = [f"shape{j}" for j in range(rank)]
    tile_params = [f"tile_size{j}" for j in range(rank)]
    params = (
        in_names
        + ([] if alloc_inside else ["out0"])
        + stride_params
        + shape_params
        + tile_params
    )

    code = IndentedBuffer()
    emit_trident_imports(code)
    code.writeline("@trident.jit" if config.trident_dynamic else "@trident.jit(dynamic=False)")
    code.writeline(f"def {entry_name}({comma_sep(params)}):")
    with code.indent():
        if alloc_inside:
            like_name = t_names[like_idx]
            if always_bool:
                code.writeline(f"out0 = torch.empty_like({like_name}, dtype=torch.bool)")
            else:
                code.writeline(f"out0 = torch.empty_like({like_name})")

        if rank == 1:
            code.writemultiline(
                "num_tasks = shape0\n"
                "tile_size = tile_size0\n"
                "num_tiles = triton.cdiv(shape0, tile_size0)\n"
                "num_warps = heuristics_for_num_warps(tile_size)"
            )
            t_kw = "tile_size0=tile_size0"
        else:
            code.writemultiline(
                "num_tasks = shape0 * shape1\n"
                "tile_size = tile_size0 * tile_size1\n"
                "num_tiles = triton.cdiv(shape0, tile_size0) * triton.cdiv(shape1, tile_size1)\n"
                "num_warps = heuristics_for_num_warps(tile_size)"
            )
            t_kw = "tile_size0=tile_size0, tile_size1=tile_size1"

        emit_grid_partition(code, mode=mode, max_grid0=max_grid0, fill_scalar_fixed=fill_fixed)
        launch_lines = [
            f"{comma_sep(in_names + ['out0'])},",
            f"{comma_sep(stride_params)},",
            f"{comma_sep(shape_params)}, num_tasks,",
            f"tiles_per_cta=tiles_per_cta, {t_kw}, one_tile_per_cta=one_tile_per_cta,",
            "num_warps=num_warps,",
        ]
        emit_kernel_launch(code, jit_fn_name, launch_lines, "out0" if alloc_inside else None)

    return compile_and_bind(
        owner,
        code_str=code.getvalue(),
        entry_name=entry_name,
        jit_fn_name=jit_fn_name,
        jit_fn=mat.jit_function,
        cache_tag=entry_name,
    )


class TridentFallbackExecutor:
    """Fallback Trident wrapper generator (``instantiate(ndim)`` & general path)."""

    def __init__(self, owner: PointwiseDynamicFunction):
        self.owner = owner
        self._overloads: Dict[Tuple[int, bool], Callable] = {}

    def instantiate(self, ndim: int, *, prefer_block_pointer: Optional[bool] = None) -> Callable:
        from flag_gems.utils.pointwise_dynamic import KernelABI

        owner, config = self.owner, self.owner.config
        use_bptr = (
            config.prefer_block_pointer
            if prefer_block_pointer is None
            else prefer_block_pointer
        )
        effective_bptr = use_bptr and ndim > 0 and not config.prefer_1d_tile
        key = (ndim, effective_bptr)
        cached = self._overloads.get(key)
        if cached is not None:
            return cached
        abi = KernelABI(
            emit_libentry=False,
            runtime_strides=ndim > 0,
            explicit_offsets=ndim > 0,
            prefer_block_pointer=effective_bptr,
        )
        mat = owner.materialize_kernel(ndim, abi)
        jit_fn_name = mat.kernel_info.kernel_name
        wrapper_name = f"_trident_fb_wrapper_{ndim}d"
        wrapper_code = self.emit_fallback_wrapper(
            wrapper_name, jit_fn_name, ndim, effective_bptr, explicit_offsets=ndim > 0
        )
        fn = compile_and_bind(
            owner,
            code_str=wrapper_code,
            entry_name=wrapper_name,
            jit_fn_name=jit_fn_name,
            jit_fn=mat.jit_function,
            cache_tag=f"fb_{ndim}d_bp{int(effective_bptr)}",
        )
        self._overloads[key] = fn
        return fn

    def emit_fallback_wrapper(
        self,
        wrapper_name: str,
        jit_fn_name: str,
        ndim: int,
        use_bptr: bool,
        *,
        explicit_offsets: bool,
    ) -> str:
        schema, config = self.owner.fx, self.owner.config
        num_inputs, num_outputs = schema.num_inputs(), schema.num_output_tensors()
        in_names = [f"in{i}" for i in range(num_inputs)]
        out_names = [f"out{i}" for i in range(num_outputs)]
        t_in_names = [f"in{i}" for i in range(num_inputs) if schema.is_tensor(i)]
        tensor_vars = t_in_names + out_names
        inner_name = f"{wrapper_name}_inner"
        fill_fixed = "fill_scalar" in self.owner._scalar_fn.__name__

        code = IndentedBuffer()
        emit_trident_imports(code, need_tensor_helpers=True)

        inner_params: List[str] = []
        call_args: List[str] = []
        for i in range(num_inputs):
            inner_params.append(f"in{i}")
            call_args.append(f"in{i}_base" if schema.is_tensor(i) else f"in{i}")
        for i in range(num_outputs):
            inner_params.append(f"out{i}")
            call_args.append(f"out{i}_base")
        if explicit_offsets:
            for v in tensor_vars:
                inner_params.append(f"{v}_offset")
                call_args.append(f"{v}_offset")
        if ndim > 0:
            for v in tensor_vars:
                for j in range(ndim):
                    inner_params.append(f"{v}_stride{j}")
                    call_args.append(f"{v}_strides[{j}]")
                if use_bptr:
                    for j in range(ndim):
                        inner_params.append(f"{v}_stride_order{j}")
                        call_args.append(f"{v}_stride_order[{j}]")
            for j in range(ndim):
                inner_params.append(f"shape{j}")
                call_args.append(f"shape[{j}]")
            if config.prefer_1d_tile:
                inner_params.append("tile_size")
                call_args.append("tile_size")
            else:
                for j in range(ndim):
                    inner_params.append(f"tile_size{j}")
                    call_args.append(f"tile_sizes[{j}]")

        ret_e = "out0" if num_outputs == 1 else f"({comma_sep(out_names)})"
        s_in_names = [f"in{i}" for i in range(num_inputs) if not schema.is_tensor(i)]
        bkey_parts = [f"{v}_base.dtype" for v in tensor_vars]
        bkey_parts += [f"{v}_base.ndim" for v in tensor_vars]
        bkey_parts += [f"type({s})" for s in s_in_names]
        if ndim > 0:
            bkey_parts.append("tile_size" if config.prefer_1d_tile else "tile_sizes")
            if use_bptr:
                bkey_parts += [f"{v}_stride_order" for v in tensor_vars]
        bkey_expr = f"({tuple_content(bkey_parts)})"
        jit_call = (
            f"trident.jit({inner_name})"
            if config.trident_dynamic
            else f"trident.jit(dynamic=False)({inner_name})"
        )

        code.writeline("_inner_buckets = {}")
        code.newline()
        code.writeline(f"def {wrapper_name}({comma_sep(in_names + out_names)}):")
        with code.indent():
            if ndim > 0:
                if config.prefer_1d_tile:
                    tile_expr = f"min(triton.next_power_of_2(out0.numel()), {config.max_tile_size})"
                    code.writemultiline(
                        f"shape = out0.shape\nif out0.numel() == 0:\n    return {ret_e}\ntile_size = {tile_expr}"
                    )
                else:
                    tile_expr = f"heuristics_for_tile_size({config.max_tile_size}, *shape)"
                    code.writemultiline(
                        f"shape = out0.shape\nif out0.numel() == 0:\n    return {ret_e}\ntile_sizes = {tile_expr}"
                    )
            for v in tensor_vars:
                if ndim > 0:
                    code.writemultiline(
                        f"if type({v}) is torch.Tensor: {v}_strides, {v}_offset, {v}_base = {v}.stride(), 0, {v}\n"
                        f"elif type({v}) is StridedBuffer: {v}_strides, {v}_offset, {v}_base = {v}._strides, {v}.offset, {v}._base\n"
                        f"else: {v}_strides, {v}_offset, {v}_base = {v}.stride(), "
                        f"({v}.offset if isinstance({v}, StridedBuffer) else 0), ({v}.unwrap() if isinstance({v}, StridedBuffer) else {v})"
                    )
                    if use_bptr:
                        code.writeline(f"{v}_stride_order = _fast_stride_order({v}_strides)")
                else:
                    code.writeline(
                        f"{v}_base = {v} if type({v}) is torch.Tensor else "
                        f"({v}._base if type({v}) is StridedBuffer else ({v}.unwrap() if isinstance({v}, StridedBuffer) else {v}))"
                    )
            code.writemultiline(
                f"_bkey = {bkey_expr}\n"
                "_fn = _inner_buckets.get(_bkey)\n"
                "if _fn is None:\n"
                f"    _fn = {jit_call}\n"
                "    _inner_buckets[_bkey] = _fn\n"
                f"_fn({comma_sep(call_args)})\n"
                f"return {ret_e}"
            )
        code.newline()

        code.writeline(f"def {inner_name}({comma_sep(inner_params)}):")
        with code.indent():
            if ndim == 0:
                code.writemultiline("num_warps = 1\ngrid = (1, 1, 1)")
            else:
                code.writemultiline(
                    f"shape = ({tuple_content([f'shape{j}' for j in range(ndim)])})\n"
                    f"num_tasks = math.prod(shape)\nif num_tasks == 0:\n    return {ret_e}"
                )
                if config.prefer_1d_tile:
                    code.writeline("num_tiles = triton.cdiv(num_tasks, tile_size)")
                else:
                    code.writemultiline(
                        f"tile_sizes = ({tuple_content([f'tile_size{j}' for j in range(ndim)])})\n"
                        "tile_size = math.prod(tile_sizes)\n"
                        "num_tiles = math.prod([triton.cdiv(s, ts) for s, ts in zip(shape, tile_sizes)])"
                    )
                emit_grid_partition(
                    code,
                    mode="balanced" if config.balance_grid else "dynamic",
                    max_grid0=config.max_grid_size[0],
                    fill_scalar_fixed=fill_fixed,
                )
                code.writeline("num_warps = heuristics_for_num_warps(tile_size)")

            launch_lines = [f"{comma_sep(in_names + out_names)},"]
            if explicit_offsets:
                launch_lines.append(f"{comma_sep(f'{v}_offset' for v in tensor_vars)},")
            if ndim > 0:
                for v in tensor_vars:
                    launch_lines.append(f"{', '.join(f'{v}_stride{j}' for j in range(ndim))},")
                    if use_bptr:
                        launch_lines.append(f"{', '.join(f'{v}_stride_order{j}' for j in range(ndim))},")
                t_kw = (
                    "tile_size=tile_size"
                    if config.prefer_1d_tile
                    else ", ".join(f"tile_size{j}=tile_size{j}" for j in range(ndim))
                )
                launch_lines += [
                    f"{', '.join(f'shape[{j}]' for j in range(ndim))}, num_tasks,",
                    f"tiles_per_cta=tiles_per_cta, {t_kw}, one_tile_per_cta=one_tile_per_cta,",
                ]
            launch_lines.append("num_warps=num_warps,")
            emit_kernel_launch(code, jit_fn_name, launch_lines, ret_e)
        return code.getvalue()

    def execute(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        clean_kwargs = {k: v for k, v in kwargs.items() if v is not None}
        return self.owner._call_real_impl(*args, **clean_kwargs)


class TridentPointwiseBackend:
    """Cacheless Trident backend plugged into PointwiseDynamicFunction.

    Delegates all dtype/shape/stride caching to ``@trident.jit`` itself.
    """

    def __init__(self, owner: PointwiseDynamicFunction):
        self.owner = owner
        schema, config = owner.fx, owner.config
        self._num_inputs = schema.num_inputs()
        self._num_outputs = schema.num_output_tensors()
        self._tensor_indices = tuple(i for i in range(self._num_inputs) if schema.is_tensor(i))
        self._scalar_indices = tuple(i for i in range(self._num_inputs) if not schema.is_tensor(i))
        self._expected_scalar_dtypes = tuple(
            (i, schema._dtypes[i])
            for i in self._scalar_indices
            if schema._dtypes is not None and schema._dtypes[i] is not None
        )
        self._enable_c1d = (
            self._num_outputs == 1
            and bool(self._tensor_indices)
            and not config.prefer_1d_tile
            and "fill_scalar" not in owner._scalar_fn.__name__
        )
        pm0 = schema._promotion_methods[0][-1] if self._num_outputs == 1 else None
        pm0_name = getattr(pm0, "name", None)
        self._is_default_promo = pm0_name == "DEFAULT"
        self._is_always_bool = pm0_name == "ALWAYS_BOOL"
        # Per-ndim contiguous @trident.jit entrypoints (aligning with overloads[ndim];
        # no dtype/shape/stride/tile L1/L2 cache).
        self._c1d: Dict[Tuple[str, Optional[int], int, Tuple[type, ...]], Callable] = {}
        self._canon: Dict[Tuple[Any, ...], Callable] = {}
        self._max_tile = config.max_tile_size
        self._half_tile = self._max_tile >> 1
        self._fallback = TridentFallbackExecutor(owner)
        self.dispatch: Callable = self.dispatch_call

    def validate_scalars(self, args: Tuple[Any, ...]) -> Optional[Tuple[type, ...]]:
        if not self._scalar_indices:
            return ()
        stypes = []
        for i in self._scalar_indices:
            v = args[i]
            tv = type(v)
            if tv is int:
                if not (_INT64_MIN <= v <= _INT64_MAX):
                    return None
            elif tv is not float and tv is not bool:
                return None
            stypes.append(tv)
        for i, expected_dt in self._expected_scalar_dtypes:
            if not isinstance(args[i], expected_dt):
                return None
        return tuple(stypes)

    def get_c1d(
        self,
        out_mode: str,
        ndim: int,
        stypes: Tuple[type, ...],
        alias_index: Optional[int] = None,
    ) -> Callable:
        key = (out_mode, alias_index, ndim, stypes)
        fn = self._c1d.get(key)
        if fn is None:
            fn = build_contiguous_1d_wrapper(
                self.owner,
                out_mode=out_mode,
                alias_index=alias_index,
                always_bool=self._is_always_bool if out_mode == "alloc_like" else False,
            )
            self._c1d[key] = fn
        return fn

    def can_use_c1d(self, args: Tuple[Any, ...]) -> Optional[torch.Tensor]:
        t0 = args[self._tensor_indices[0]]
        if (
            type(t0) is not torch.Tensor
            or not t0.is_contiguous()
            or t0.ndim == 0
            or t0.device.type in ("cpu", "meta")
            or t0.is_complex()
            or t0.is_neg()
            or t0.is_conj()
        ):
            return None
        numel = t0.numel()
        if numel == 0 or numel > _INT32_MAX:
            return None
        shape0, device0 = t0.shape, t0.device
        for idx in self._tensor_indices[1:]:
            ti = args[idx]
            if (
                type(ti) is not torch.Tensor
                or not ti.is_contiguous()
                or ti.shape != shape0
                or ti.device != device0
                or ti.is_complex()
                or ti.is_neg()
                or ti.is_conj()
            ):
                return None
        return t0

    def try_canonical(
        self, args: Tuple[Any, ...], out0: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        """Tier-1 canonical Rank-1/Rank-2 path for broadcast & non-contiguous tensors."""
        t_list = [args[i] for i in self._tensor_indices]
        t0 = t_list[0]
        dev0 = t0.device
        if dev0.type in ("cpu", "meta"):
            return None
        for ti in t_list:
            if (
                type(ti) is not torch.Tensor
                or ti.device != dev0
                or ti.ndim == 0
                or ti.numel() == 0
                or ti.is_complex()
                or ti.is_neg()
                or ti.is_conj()
            ):
                return None

        stypes = self.validate_scalars(args)
        if stypes is None:
            return None

        try:
            bcast_shape = broadcast_shapes([ti.shape for ti in t_list])
        except Exception:
            return None
        if not bcast_shape:
            return None
        bcast_numel = 1
        for s in bcast_shape:
            bcast_numel *= s
        if bcast_numel == 0 or bcast_numel > _INT32_MAX:
            return None

        alias_index: Optional[int] = None
        like_pos: Optional[int] = None
        if out0 is not None:
            if (
                type(out0) is not torch.Tensor
                or out0.device != dev0
                or out0.shape != bcast_shape
                or out0.is_complex()
                or out0.is_neg()
                or out0.is_conj()
                or has_internal_overlapping(out0) == MemOverlap.Yes
            ):
                return None
            ok, alias_index = self.resolve_alias(args, out0)
            if not ok:
                return None
            out_dtype = out0.dtype
            out_stride = out0.stride()
        else:
            out_dtype = self.owner.promote_dtypes(args)[0]
            for tp, ti in enumerate(t_list):
                if ti.shape == bcast_shape and has_internal_overlapping(ti) == MemOverlap.No:
                    like_pos = tp
                    out_stride = ti.stride()
                    break
            else:
                # C-contiguous stride for newly allocated bcast_shape
                acc = 1
                rev = []
                for s in reversed(bcast_shape):
                    rev.append(acc)
                    acc *= s
                out_stride = tuple(reversed(rev))

        aligned_strides = tuple(
            broadcasted_stride(ti.shape, ti.stride(), bcast_shape) for ti in t_list
        ) + (out_stride,)
        c_shape, c_strides = canonicalize_pointwise_layout(
            bcast_shape, aligned_strides, ref_index=-1, allow_sort=(alias_index is None)
        )
        rank = len(c_shape)
        if rank not in (1, 2):
            return None

        if (
            rank == 1
            and all(st[0] == 1 for st in c_strides)
            and all(ti.ndim == t0.ndim for ti in t_list)
        ):
            ndim = t0.ndim
            if out0 is None:
                if self._is_always_bool or (
                    self._is_default_promo
                    and not stypes
                    and all(ti.dtype == t0.dtype for ti in t_list[1:])
                ):
                    return self.get_c1d("alloc_like", ndim, stypes)(*args)
                if out_dtype == t0.dtype:
                    return self.get_c1d("alloc_like", ndim, stypes)(*args)
                out0 = torch.empty_like(t0, dtype=out_dtype)
                self.get_c1d("external_out", ndim, stypes)(*args, out0)
                return out0
            if alias_index is not None:
                self.get_c1d("inplace_alias", ndim, stypes, alias_index)(*args)
            else:
                self.get_c1d("external_out", ndim, stypes)(*args, out0)
            return out0

        for st in c_strides:
            max_off = 0
            for s, d in zip(c_shape, st):
                if d < 0 or max_off > _INT32_MAX:
                    return None
                max_off += (s - 1) * d
            if max_off > _INT32_MAX:
                return None

        if rank == 1:
            n0 = c_shape[0]
            t0_sz = self._max_tile if n0 > self._half_tile else (1 if n0 <= 1 else (1 << (n0 - 1).bit_length()))
            tile_sizes: Tuple[int, ...] = (t0_sz,)
        else:
            tile_sizes = fast_tile_2d(self._max_tile, c_shape[0], c_shape[1])

        in_dtypes = tuple(ti.dtype for ti in t_list)
        in_ndims = tuple(ti.ndim for ti in t_list)
        alloc_inside = (
            out0 is None
            and like_pos is not None
            and (out_dtype == t_list[like_pos].dtype or self._is_always_bool)
        )
        if out0 is None and not alloc_inside:
            out0 = (
                torch.empty_like(t_list[like_pos], dtype=out_dtype)
                if like_pos is not None
                else torch.empty(bcast_shape, dtype=out_dtype, device=dev0)
            )

        bkey = (
            rank,
            alloc_inside,
            like_pos if alloc_inside else None,
            self._is_always_bool if alloc_inside else False,
            in_dtypes,
            out_dtype,
            in_ndims,
            stypes,
            tile_sizes,
        )
        fn = self._canon.get(bkey)
        if fn is None:
            fn = build_canonical_jit(
                self.owner,
                rank,
                like_idx=like_pos if alloc_inside else None,
                always_bool=self._is_always_bool if alloc_inside else False,
            )
            self._canon[bkey] = fn

        flat_strides = [d for st in c_strides for d in st]
        if alloc_inside:
            return fn(*args, *flat_strides, *c_shape, *tile_sizes)
        fn(*args, out0, *flat_strides, *c_shape, *tile_sizes)
        return out0

    def resolve_alias(self, args: Tuple[Any, ...], out0: torch.Tensor) -> Tuple[bool, Optional[int]]:
        alias_index: Optional[int] = None
        for t_pos, arg_idx in enumerate(self._tensor_indices):
            ti = args[arg_idx]
            if out0 is ti:
                if alias_index is not None:
                    return False, None
                alias_index = t_pos
            elif is_storage_aliased(out0, ti):
                return False, None
        return True, alias_index

    def dispatch_call(self, *args: Any, **kwargs: Any) -> Any:
        if (
            self._enable_c1d
            and len(args) == self._num_inputs
            and not (self.owner._capture_output_pool and self.owner._is_capturing())
        ):
            if not kwargs:
                t0 = self.can_use_c1d(args)
                if t0 is not None:
                    stypes = self.validate_scalars(args)
                    if stypes is not None:
                        ndim = t0.ndim
                        if self._is_always_bool or (
                            self._is_default_promo
                            and not stypes
                            and all(args[i].dtype == t0.dtype for i in self._tensor_indices[1:])
                        ):
                            return self.get_c1d("alloc_like", ndim, stypes)(*args)
                        out_dtype = self.owner.promote_dtypes(args)[0]
                        if out_dtype == t0.dtype:
                            return self.get_c1d("alloc_like", ndim, stypes)(*args)
                        out0 = torch.empty_like(t0, dtype=out_dtype)
                        self.get_c1d("external_out", ndim, stypes)(*args, out0)
                        return out0
            elif len(kwargs) == 1:
                out0 = kwargs.get("out0")
                if type(out0) is torch.Tensor and out0.is_contiguous():
                    t0 = self.can_use_c1d(args)
                    if t0 is not None and out0.shape == t0.shape and out0.device == t0.device:
                        stypes = self.validate_scalars(args)
                        if stypes is not None:
                            ok, alias_index = self.resolve_alias(args, out0)
                            if ok:
                                ndim = t0.ndim
                                if alias_index is not None:
                                    self.get_c1d("inplace_alias", ndim, stypes, alias_index)(*args)
                                else:
                                    self.get_c1d("external_out", ndim, stypes)(*args, out0)
                                return out0
            if not kwargs or (len(kwargs) == 1 and kwargs.get("out0") is not None):
                res = self.try_canonical(args, kwargs.get("out0") if kwargs else None)
                if res is not None:
                    return res
        return self._fallback.execute(args, kwargs)

    def instantiate_fallback(
        self, ndim: int, *, prefer_block_pointer: Optional[bool] = None
    ) -> Callable:
        return self._fallback.instantiate(ndim, prefer_block_pointer=prefer_block_pointer)
