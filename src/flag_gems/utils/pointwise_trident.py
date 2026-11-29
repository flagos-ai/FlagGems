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

"""Standalone pluggable Trident backend for FlagGems ``pointwise_dynamic``.

Loaded lazily only when ``CodeGenConfig.enable_trident_jit`` is ``True``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, Literal, Optional, Sequence, Tuple

import torch

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.device_info import get_device_capability
from flag_gems.utils.pointwise_dynamic import (
    KernelABI,
    KernelInfo,
    PointwiseKernelMaterialization,
    _cs,
    _tensor_inputs_all_complex,
    _tuple_content,
    _type_name,
)
from flag_gems.utils.shape_utils import (
    MemOverlap,
    all_c_contiguous,
    broadcast_shapes,
    check_tensor_attributes,
    has_internal_overlapping,
    heuristics_for_num_warps,
)
from flag_gems.utils.tensor_wrapper import StridedBuffer

if TYPE_CHECKING:
    from flag_gems.utils.pointwise_dynamic import PointwiseDynamicFunction

_INT32_MAX: int = torch.iinfo(torch.int32).max
_INT64_MIN: int = -9223372036854775808
_INT64_MAX: int = 9223372036854775807


def _fast_tile_size(max_tile: int, shape: Sequence[int]) -> Tuple[int, ...]:
    """Pure-Python equivalent of heuristics_for_tile_size (avoids @triton.jit next_power_of_2)."""
    ndim = len(shape)
    if ndim == 1:
        s0 = shape[0]
        t0 = 1 if s0 <= 1 else (1 << (s0 - 1).bit_length())
        return (max_tile if t0 > max_tile else t0,)
    if ndim == 2:
        s1 = shape[1]
        t1 = min(max_tile, 1 if s1 <= 1 else (1 << (s1 - 1).bit_length()))
        rem = max_tile // t1
        if rem <= 1:
            return (1, t1)
        s0 = shape[0]
        return (min(rem, 1 if s0 <= 1 else (1 << (s0 - 1).bit_length())), t1)
    tile_sizes = [0] * ndim
    for i in range(ndim - 1, -1, -1):
        s = shape[i]
        t = min(max_tile, 1 if s <= 1 else (1 << (s - 1).bit_length()))
        tile_sizes[i] = t
        max_tile = max(1, max_tile // t)
    return tuple(tile_sizes)


def _fast_stride_order(strides: Sequence[int]) -> Tuple[int, ...]:
    """Pure-Python equivalent of stride_order specialized for rank 1/2/3."""
    n = len(strides)
    if n == 1:
        return (0,)
    if n == 2:
        a0, a1 = abs(strides[0]), abs(strides[1])
        return (0, 1) if a0 <= a1 else (1, 0)
    if n == 3:
        a0, a1, a2 = abs(strides[0]), abs(strides[1]), abs(strides[2])
        if a0 <= a1:
            return (0, 1, 2) if a1 <= a2 else ((0, 2, 1) if a0 <= a2 else (2, 0, 1))
        return (1, 0, 2) if a0 <= a2 else ((1, 2, 0) if a1 <= a2 else (2, 1, 0))
    return tuple(sorted(range(n), key=lambda i: abs(strides[i])))


class LRUDict(OrderedDict):
    """Lightweight bounded LRU cache avoiding full-clear thrashing."""

    def __init__(self, maxsize: int = 512):
        super().__init__()
        self._maxsize = maxsize

    def get_lru(self, key: Any) -> Any:
        val = self.get(key)
        if val is not None:
            self.move_to_end(key)
        return val

    def put_lru(self, key: Any, value: Any) -> None:
        self[key] = value
        self.move_to_end(key)
        if len(self) > self._maxsize:
            self.popitem(last=False)


@dataclass(frozen=True)
class OutputSpec:
    kind: Literal["alloc_like", "alloc_empty", "external_out", "inplace_alias"]
    ref_index: Optional[int] = None


@dataclass(frozen=True)
class LayoutSpec:
    kind: Literal["contiguous_1d", "dynamic_nd"]
    in_ndims: Tuple[int, ...] = ()
    in_dim_maps: Tuple[Tuple[int, ...], ...] = ()
    size_sources: Tuple[Tuple[int, int], ...] = ()
    in_stride_orders: Tuple[Tuple[int, ...], ...] = ()
    out_stride_order: Tuple[int, ...] = ()


@dataclass(frozen=True)
class TridentLaunchSpec:
    in_dtypes: Tuple[torch.dtype, ...]
    out_dtypes: Tuple[torch.dtype, ...]
    scalar_types: Tuple[type, ...]
    ndim: int
    tile_sizes: Tuple[int, ...]
    grid_mode: Literal["one_tile", "balanced", "multi_tile"]
    output: OutputSpec
    layout: LayoutSpec
    prefer_block_pointer: bool


def _is_dense_non_overlapping(
    shape: Tuple[int, ...], strides: Tuple[int, ...], numel: int
) -> bool:
    """Return True iff torch.empty_like(preserve_format) is guaranteed to preserve stride order."""
    if any(s <= 0 for s in strides) or any(sz <= 1 for sz in shape):
        return False
    if len(set(strides)) != len(shape):
        return False
    expected = 1
    for st, sz in sorted(zip(strides, shape), key=lambda p: p[0]):
        if st != expected:
            return False
        expected *= sz
    return expected == numel


def _is_storage_aliased(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if distinct tensors a and b may alias overlapping/shared storage."""
    if a is b:
        return False
    if a._base is not None or b._base is not None:
        return True
    try:
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    except RuntimeError:
        return True


def _load_generated_module(module_name: str, file_path: str, source: str):
    write_atomic(file_path, source)
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TridentWrapperGenerator:
    """Single source of truth for generating @trident.jit launch wrappers."""

    def __init__(self, owner: PointwiseDynamicFunction):
        self.owner = owner
        self._compiled: LRUDict = LRUDict(maxsize=256)

    def get_or_compile(self, spec: TridentLaunchSpec) -> Callable:
        cached = self._compiled.get_lru(spec)
        if cached is not None:
            return cached
        fn = self._compile(spec)
        self._compiled.put_lru(spec, fn)
        return fn

    def _compile(self, spec: TridentLaunchSpec) -> Callable:
        owner, schema, config = self.owner, self.owner.fx, self.owner.config
        is_1d = spec.layout.kind == "contiguous_1d"
        abi = (
            KernelABI(False, False, False, True, False)
            if is_1d
            else KernelABI(False, True, True, False, spec.prefer_block_pointer)
        )
        mat = owner.materialize_kernel(1 if is_1d else spec.ndim, abi)
        layout_tag = f"c1d_d{spec.ndim}" if is_1d else f"nd{spec.ndim}"
        jit_fn_name = mat.kernel_info.kernel_name
        sig_hash = hashlib.sha1(
            repr((spec, config.trident_dynamic, config.max_grid_size)).encode()
        ).hexdigest()[:16]
        scalar_name = owner._scalar_fn.__name__
        wrapper_name = f"{scalar_name}_trident_{layout_tag}_{sig_hash}"
        file_path = str(
            code_cache_dir()
            / f"pointwise_trident_{owner._scalar_fn_cache_key}_{scalar_name}_{layout_tag}_{sig_hash}.py"
        )

        code = IndentedBuffer()
        code.writemultiline("import torch\nimport triton\nimport trident")
        code.writeline("from flag_gems.runtime import torch_device_fn")
        if spec.grid_mode == "balanced":
            code.writeline(
                "from flag_gems.utils.pointwise_dynamic import _balanced_grid_partition"
            )
        code.newline()
        code.writeline(
            "@trident.jit" if config.trident_dynamic else "@trident.jit(dynamic=False)"
        )

        in_params = [
            f"{'in' if schema.is_tensor(i) else 'val'}{schema.input_index(i)}"
            for i in range(schema.num_inputs())
        ]
        # No "/" and no "*" so Trident's arity-specialized _fast_call is enabled.
        if spec.output.kind == "external_out":
            sig_params, out_names = in_params + ["out0"], ["out0"]
        elif spec.output.kind == "inplace_alias":
            sig_params, out_names = in_params, [f"in{spec.output.ref_index}"]
        else:
            sig_params = in_params
            out_names = [f"out{i}" for i in range(schema.num_output_tensors())]

        code.writeline(f"def {wrapper_name}({_cs(sig_params)}):")
        with code.indent():
            if is_1d:
                if spec.output.kind == "alloc_like":
                    for i, dt in enumerate(spec.out_dtypes):
                        code.writeline(
                            f"out{i} = torch.empty_like(in0, dtype=torch.{str(dt).removeprefix('torch.')})"
                        )
                code.writeline("num_tasks = in0.numel()")
                code.writeline(f"num_tiles = triton.cdiv(num_tasks, {spec.tile_sizes[0]})")
            else:
                ndim = spec.ndim
                for j, (st, sd) in enumerate(spec.layout.size_sources):
                    code.writeline(f"s{j} = in{st}.size({sd})")
                shape_expr = f"({_tuple_content([f's{j}' for j in range(ndim)])})"
                for i, dt in enumerate(spec.out_dtypes):
                    dt_e = f"torch.{str(dt).removeprefix('torch.')}"
                    if spec.output.kind == "alloc_like":
                        code.writeline(
                            f"out{i} = torch.empty_like(in{spec.output.ref_index}, dtype={dt_e})"
                        )
                    elif spec.output.kind == "alloc_empty":
                        code.writeline(
                            f"out{i} = torch.empty({shape_expr}, dtype={dt_e}, device=in0.device)"
                        )
                code.writeline(f"num_tasks = {' * '.join(f's{j}' for j in range(ndim))}")
                code.writeline(
                    f"num_tiles = {' * '.join(f'triton.cdiv(s{j}, {spec.tile_sizes[j]})' for j in range(ndim))}"
                )

            max_grid0 = config.max_grid_size[0]
            num_warps = heuristics_for_num_warps(math.prod(spec.tile_sizes))
            if spec.grid_mode == "one_tile":
                code.writeline("num_ctas = num_tiles")
                tpc_e, ot_e = "1", "True"
            elif spec.grid_mode == "balanced":
                code.writeline(
                    f"num_ctas, tiles_per_cta = _balanced_grid_partition(num_tiles, {max_grid0})"
                )
                code.writeline("one_tile_per_cta = tiles_per_cta == 1")
                tpc_e, ot_e = "tiles_per_cta", "one_tile_per_cta"
            else:
                code.writeline(f"num_ctas = {max_grid0}")
                code.writeline(f"tiles_per_cta = triton.cdiv(num_tiles, {max_grid0})")
                tpc_e, ot_e = "tiles_per_cta", "False"
            code.writeline("grid = (num_ctas, 1, 1)")

            total_tensors = schema.num_input_tensors() + schema.num_output_tensors()
            code.writeline("with torch_device_fn.device(in0.device.index):")
            with code.indent():
                code.writeline(f"{jit_fn_name}[grid](")
                with code.indent():
                    code.writeline(f"{_cs(in_params + out_names)},")
                    if is_1d:
                        code.writeline(f"{', '.join(['1'] * total_tensors)},")
                        code.writeline("num_tasks, num_tasks,")
                        code.writeline(
                            f"tiles_per_cta={tpc_e}, tile_size0={spec.tile_sizes[0]}, "
                            f"one_tile_per_cta={ot_e}, num_warps={num_warps},"
                        )
                    else:
                        ndim = spec.ndim
                        code.writeline(f"{', '.join(['0'] * total_tensors)},")
                        for tp in range(schema.num_input_tensors()):
                            dm = spec.layout.in_dim_maps[tp]
                            code.writeline(
                                f"{', '.join('0' if m < 0 else f'in{tp}.stride({m})' for m in dm)},"
                            )
                            if spec.prefer_block_pointer:
                                code.writeline(
                                    f"{', '.join(str(o) for o in spec.layout.in_stride_orders[tp])},"
                                )
                        for op in range(schema.num_output_tensors()):
                            code.writeline(
                                f"{', '.join(f'{out_names[op]}.stride({j})' for j in range(ndim))},"
                            )
                            if spec.prefer_block_pointer:
                                code.writeline(
                                    f"{', '.join(str(o) for o in spec.layout.out_stride_order)},"
                                )
                        code.writeline(f"{', '.join(f's{j}' for j in range(ndim))}, num_tasks,")
                        t_kw = ", ".join(
                            f"tile_size{j}={spec.tile_sizes[j]}" for j in range(ndim)
                        )
                        code.writeline(
                            f"tiles_per_cta={tpc_e}, {t_kw}, one_tile_per_cta={ot_e}, num_warps={num_warps},"
                        )
                code.writeline(")")
            code.writeline(f"return {_cs(out_names)}")

        mod = _load_generated_module(
            f"_gen_trident_{owner._scalar_fn_cache_key}_{layout_tag}_{sig_hash}",
            file_path,
            code.getvalue(),
        )
        mod.__dict__[jit_fn_name] = mat.entry
        return getattr(mod, wrapper_name)


class TridentFallbackExecutor:
    """Two-stage Trident fallback wrapper (outer StridedBuffer unwrap + inner @trident.jit)."""

    def __init__(self, owner: PointwiseDynamicFunction):
        self.owner = owner
        self._overloads: Dict[tuple, Callable] = {}

    def _fill_scalar_fixed_tiles(self) -> bool:
        import flag_gems

        major, _ = get_device_capability()
        return (
            self.owner._scalar_fn.__name__.find("fill_scalar") != -1
            and flag_gems.vendor_name == "nvidia"
            and major >= 9
        )

    def instantiate_fallback(
        self,
        ndim: int,
        *,
        prefer_block_pointer: Optional[bool] = None,
        specialize_contiguous: bool = False,
    ) -> Callable:
        owner, config = self.owner, self.owner.config
        effective_bptr = (
            False
            if (specialize_contiguous or config.prefer_1d_tile)
            else (
                config.prefer_block_pointer
                if prefer_block_pointer is None
                else prefer_block_pointer
            )
        )
        cache_key = (
            ndim,
            effective_bptr,
            specialize_contiguous,
            config.prefer_1d_tile,
            config.balance_grid,
        )
        if cache_key in self._overloads:
            return self._overloads[cache_key]

        explicit_layout = (
            not config.prefer_1d_tile and not specialize_contiguous and ndim > 0
        )
        abi = KernelABI(
            emit_libentry=False,
            runtime_strides=(not specialize_contiguous and not config.prefer_1d_tile),
            explicit_offsets=explicit_layout,
            specialize_contiguous=specialize_contiguous,
            prefer_block_pointer=effective_bptr,
        )
        mat = owner.materialize_kernel(ndim, abi)
        jit_fn_name = mat.kernel_info.kernel_name
        wrapper_name = f"{owner._scalar_fn.__name__}_trident_fallback_rank_{ndim}"
        inner_name = f"{wrapper_name}_launch"
        sig_hash = hashlib.sha1(
            repr((cache_key, config.trident_dynamic, config.max_tile_size)).encode()
        ).hexdigest()[:12]
        file_path = str(
            code_cache_dir()
            / f"pointwise_trident_fb_{owner._scalar_fn_cache_key}_r{ndim}_{sig_hash}.py"
        )

        source = self._emit_fallback_wrapper(
            wrapper_name, inner_name, jit_fn_name, ndim,
            effective_bptr, specialize_contiguous, explicit_layout,
        )
        mod = _load_generated_module(
            f"_gen_trident_fb_{owner._scalar_fn_cache_key}_r{ndim}_{sig_hash}",
            file_path,
            source,
        )
        mod.__dict__[jit_fn_name] = mat.entry
        overload = getattr(mod, wrapper_name)
        self._overloads[cache_key] = overload

        owner_key = f"{ndim}_{effective_bptr}_{config.balance_grid}"
        if not specialize_contiguous and owner_key not in owner._kernel_info_cache:
            kinfo = KernelInfo(file_path, jit_fn_name, wrapper_name, ndim)
            owner._kernel_info_cache[owner_key] = kinfo
            owner._materialization_cache[owner_key] = PointwiseKernelMaterialization(
                cache_key=owner_key, ndim=ndim, wrapper=overload, entry=mat.entry,
                jit_function=mat.jit_function, kernel_info=kinfo,
                runtime_chain=mat.runtime_chain, max_tile_size=mat.max_tile_size,
                max_grid_size=mat.max_grid_size,
                max_num_warps_per_cta=mat.max_num_warps_per_cta,
                prefer_block_pointer=effective_bptr, prefer_1d_tile=config.prefer_1d_tile,
            )
        return overload

    def _emit_fallback_wrapper(
        self, wrapper_name: str, inner_name: str, jit_fn_name: str,
        ndim: int, use_bptr: bool, specialize_contiguous: bool, explicit_layout: bool,
    ) -> str:
        schema, config = self.owner.fx, self.owner.config
        in_names = [
            f"{'in' if schema.is_tensor(i) else 'val'}{schema.input_index(i)}"
            for i in range(schema.num_inputs())
        ]
        out_names = [f"out{i}" for i in range(schema.num_output_tensors())]
        ret_e = _cs(out_names)
        decorator = "@trident.jit" if config.trident_dynamic else "@trident.jit(dynamic=False)"
        n_in_t, n_out_t = schema.num_input_tensors(), schema.num_output_tensors()
        tensor_groups = (("in", n_in_t), ("out", n_out_t))

        code = IndentedBuffer()
        code.writemultiline("import math\nfrom typing import Union\nimport torch\nimport triton\nimport trident")
        code.writeline("from flag_gems.runtime import torch_device_fn")
        code.writeline("from flag_gems.utils.shape_utils import heuristics_for_num_warps")
        code.writeline("from flag_gems.utils.tensor_wrapper import StridedBuffer")
        code.writeline("from flag_gems.utils.pointwise_trident import _fast_tile_size, _fast_stride_order")
        if config.balance_grid:
            code.writeline("from flag_gems.utils.pointwise_dynamic import _balanced_grid_partition")
        code.newline()

        def _fmt_input_param(i, tensor_ty):
            if schema.is_tensor(i):
                return f"{in_names[i]}: {tensor_ty}"
            at = schema.input_type(i)
            return f"{in_names[i]}: {_type_name(at)}" if at is not None else in_names[i]

        outer_params = (
            [_fmt_input_param(i, "Union[torch.Tensor, StridedBuffer]") for i in range(schema.num_inputs())]
            + ["*"]
            + [f"{o}: Union[torch.Tensor, StridedBuffer]" for o in out_names]
        )
        inner_params = (
            [_fmt_input_param(i, "torch.Tensor") for i in range(schema.num_inputs())]
            + [f"{o}: torch.Tensor" for o in out_names]
        )
        if explicit_layout:
            for k, c in tensor_groups:
                for i in range(c):
                    inner_params.append(f"{k}{i}_offset: int")
                    inner_params.extend(f"{k}{i}_stride{j}: int" for j in range(ndim))
            inner_params.extend(f"shape{j}: int" for j in range(ndim))
        if use_bptr and ndim > 0:
            for k, c in tensor_groups:
                for i in range(c):
                    inner_params.extend(f"{k}{i}_stride_order{j}: int" for j in range(ndim))
        if ndim > 0:
            inner_params.extend(
                ["tile_size: int"] if config.prefer_1d_tile else [f"tile_size{j}: int" for j in range(ndim)]
            )

        # Outer Python unwrap + metadata wrapper
        code.writeline(f"def {wrapper_name}({_cs(outer_params)}):")
        with code.indent():
            checks = [f"in{i}.shape" for i in range(n_in_t)] + [f"out{i}.shape" for i in range(n_out_t)]
            code.writeline(f"assert {' == '.join(checks)}, 'operand shapes mismatch'")
            if ndim > 0:
                code.writeline("shape = (out0.numel(),)" if specialize_contiguous else "shape = out0.shape")
                code.writemultiline(f"if out0.numel() == 0:\n    return {ret_e}")
                max_tile = config.max_tile_size // (2 if _tensor_inputs_all_complex(schema) else 1)
                if self._fill_scalar_fixed_tiles():
                    code.writeline("tile_sizes = (1024,)" if config.prefer_1d_tile else f"tile_sizes = tuple([1] * {ndim - 1} + [64])")
                elif config.prefer_1d_tile:
                    code.writeline(f"tile_sizes = _fast_tile_size({max_tile}, (out0.numel(),))")
                else:
                    code.writeline(f"tile_sizes = _fast_tile_size({max_tile}, shape)")

            for k, c in tensor_groups:
                for i in range(c):
                    v = f"{k}{i}"
                    if explicit_layout:
                        code.writemultiline(
                            f"if type({v}) is torch.Tensor:\n"
                            f"    {v}_strides, {v}_offset, {v}_base = {v}.stride(), 0, {v}\n"
                            f"elif type({v}) is StridedBuffer:\n"
                            f"    {v}_strides, {v}_offset, {v}_base = {v}._strides, {v}.offset, {v}._base\n"
                            f"else:\n"
                            f"    {v}_strides = {v}.stride()\n"
                            f"    {v}_offset = {v}.offset if isinstance({v}, StridedBuffer) else 0\n"
                            f"    {v}_base = {v}.unwrap() if isinstance({v}, StridedBuffer) else {v}"
                        )
                    else:
                        code.writeline(
                            f"{v}_base = {v} if type({v}) is torch.Tensor else "
                            f"({v}._base if type({v}) is StridedBuffer else "
                            f"({v}.unwrap() if isinstance({v}, StridedBuffer) else {v}))"
                        )
                    if use_bptr and ndim > 0:
                        st_src = f"{v}_strides" if explicit_layout else f"{v}.stride()"
                        code.writeline(f"{v}_stride_order = _fast_stride_order({st_src})")

            call_args = [f"{in_names[i]}_base" if schema.is_tensor(i) else in_names[i] for i in range(schema.num_inputs())]
            call_args.extend(f"{o}_base" for o in out_names)
            if explicit_layout:
                for k, c in tensor_groups:
                    for i in range(c):
                        call_args.append(f"{k}{i}_offset")
                        call_args.extend(f"{k}{i}_strides[{j}]" for j in range(ndim))
                call_args.extend(f"shape[{j}]" for j in range(ndim))
            if use_bptr and ndim > 0:
                for k, c in tensor_groups:
                    for i in range(c):
                        call_args.extend(f"{k}{i}_stride_order[{j}]" for j in range(ndim))
            if ndim > 0:
                call_args.extend(["tile_sizes[0]"] if config.prefer_1d_tile else [f"tile_sizes[{j}]" for j in range(ndim)])
            code.writeline(f"{inner_name}({_cs(call_args)})")
            code.writeline(f"return {ret_e}")
        code.newline()

        # Inner @trident.jit launch function (no "*", activates _fast_call)
        code.writeline(decorator)
        code.writeline(f"def {inner_name}({_cs(inner_params)}):")
        with code.indent():
            if ndim == 0:
                code.writemultiline("num_warps = 1\ngrid = (1, 1, 1)")
            else:
                if explicit_layout:
                    code.writeline(f"shape = ({_tuple_content([f'shape{j}' for j in range(ndim)])})")
                    code.writeline("num_tasks = math.prod(shape)")
                else:
                    code.writeline("shape = (out0.numel(),)" if specialize_contiguous else "shape = out0.shape")
                    code.writeline("num_tasks = out0.numel()")
                code.writemultiline(f"if num_tasks == 0:\n    return {ret_e}")
                if config.prefer_1d_tile:
                    code.writeline("num_tiles = triton.cdiv(num_tasks, tile_size)")
                else:
                    code.writeline(f"tile_sizes = ({_tuple_content([f'tile_size{j}' for j in range(ndim)])})")
                    code.writeline("tile_size = math.prod(tile_sizes)")
                    code.writeline("num_tiles = math.prod([triton.cdiv(s, ts) for s, ts in zip(shape, tile_sizes)])")
                max_grid0 = config.max_grid_size[0]
                if config.balance_grid:
                    code.writeline(f"num_ctas, tiles_per_cta = _balanced_grid_partition(num_tiles, {max_grid0})")
                elif self._fill_scalar_fixed_tiles():
                    code.writemultiline("num_ctas = num_tiles\ntiles_per_cta = triton.cdiv(num_tiles, num_ctas)")
                else:
                    code.writemultiline(f"num_ctas = min({max_grid0}, num_tiles)\ntiles_per_cta = triton.cdiv(num_tiles, num_ctas)")
                code.writeline("num_warps = heuristics_for_num_warps(tile_size)")
                code.writemultiline("one_tile_per_cta = tiles_per_cta == 1\ngrid = (num_ctas, 1, 1)")

            if not explicit_layout and ndim > 0 and not specialize_contiguous:
                for k, c in tensor_groups:
                    for i in range(c):
                        code.writeline(f"{k}{i}_strides = {k}{i}.stride()")

            code.writeline("with torch_device_fn.device(in0.device.index):")
            with code.indent():
                code.writeline(f"{jit_fn_name}[grid](")
                with code.indent():
                    code.writeline(f"{_cs(in_names + out_names)},")
                    if explicit_layout:
                        offs = [f"in{i}_offset" for i in range(n_in_t)] + [f"out{i}_offset" for i in range(n_out_t)]
                        code.writeline(f"{_cs(offs)},")
                    if ndim > 0:
                        for k, c in tensor_groups:
                            for i in range(c):
                                s_e = ", ".join(
                                    "1" if specialize_contiguous else (f"{k}{i}_stride{j}" if explicit_layout else f"{k}{i}_strides[{j}]")
                                    for j in range(ndim)
                                )
                                code.writeline(f"{s_e},")
                                if use_bptr:
                                    code.writeline(f"{', '.join(f'{k}{i}_stride_order{j}' for j in range(ndim))},")
                        code.writeline(f"{', '.join(f'shape[{j}]' for j in range(ndim))}, num_tasks,")
                        t_kw = "tile_size=tile_size" if config.prefer_1d_tile else ", ".join(f"tile_size{j}=tile_size{j}" for j in range(ndim))
                        code.writeline(f"tiles_per_cta=tiles_per_cta, {t_kw}, one_tile_per_cta=one_tile_per_cta,")
                    code.writeline("num_warps=num_warps,")
                code.writeline(")")
            code.writeline(f"return {ret_e}")
        return code.getvalue()

    def execute(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        owner, schema = self.owner, self.owner.fx
        outputs_need_alloc, out_tensors = [], []
        for i in range(schema.num_output_tensors()):
            k = f"out{i}"
            if k in kwargs and kwargs[k] is not None:
                out_tensors.append(kwargs[k])
            else:
                outputs_need_alloc.append(i)

        valid_out_keys = {f"out{i}" for i in range(schema.num_output_tensors())}
        clean_kwargs = {k: v for k, v in kwargs.items() if k in valid_out_keys}

        if schema._is_tensor is not None and not check_tensor_attributes(args, schema._is_tensor):
            raise ValueError(
                "Input arguments must be passed by position, and the corresponding dtype must be specified."
            )
        in_tensors = [item for i, item in enumerate(args) if schema.is_tensor(i)]
        out_dtypes = owner.promote_dtypes(args, outputs_need_alloc)

        tensors = out_tensors + in_tensors
        task_shape = broadcast_shapes([item.shape for item in in_tensors])
        ndim = len(task_shape)

        for idx, item in enumerate(out_tensors):
            if tuple(item.shape) != tuple(task_shape):
                raise RuntimeError(
                    f"out tensor at index {idx} shape is invalid, should be {task_shape} but is {item.shape}!"
                )
            if has_internal_overlapping(item) == MemOverlap.Yes:
                raise RuntimeError("Pointwise Input arguments should not have internal overlapping.")

        for item in tensors:
            if item.shape == task_shape:
                allocated_outputs = [
                    owner._alloc_output(item.shape, dt, item.device, like_tensor=item)
                    for dt in out_dtypes
                ]
                break
        else:
            allocated_outputs = [
                owner._alloc_output(task_shape, dt, tensors[0].device) for dt in out_dtypes
            ]

        for seq_id, output_id in enumerate(outputs_need_alloc):
            clean_kwargs[f"out{output_id}"] = allocated_outputs[seq_id]

        expanded_args = tuple(
            item.expand(task_shape)
            if (schema.is_tensor(i) and isinstance(item, torch.Tensor) and item.shape != task_shape)
            else item
            for i, item in enumerate(args)
        )

        # Compute per-call block-pointer flag without mutating owner.config.
        task_numel = math.prod(task_shape) if ndim > 0 else 1
        effective_bptr = False if task_numel > _INT32_MAX else owner.config.prefer_block_pointer
        specialize_contiguous = (
            not owner.config.prefer_1d_tile
            and ndim > 0
            and owner.use_fast_path(tensors)
            and all_c_contiguous(tensors)
        )
        overload = self.instantiate_fallback(
            1 if specialize_contiguous else ndim,
            prefer_block_pointer=effective_bptr,
            specialize_contiguous=specialize_contiguous,
        )
        out = overload(*expanded_args, **clean_kwargs)
        if schema.num_output_tensors() == 1:
            return out.unwrap() if isinstance(out, StridedBuffer) else out
        return tuple(o.unwrap() if isinstance(o, StridedBuffer) else o for o in out)


class LaunchSpecResolver:
    """Resolves slow-path calls into Contiguous1D / DynamicND TridentLaunchSpec or Fallback."""

    def __init__(
        self, owner: PointwiseDynamicFunction, generator: TridentWrapperGenerator,
        fallback: TridentFallbackExecutor, l1_alloc: dict, l1_out: dict, l1_nd: LRUDict,
    ):
        self.owner = owner
        self.generator = generator
        self.fallback = fallback
        self.l1_alloc_cache = l1_alloc
        self.l1_out_cache = l1_out
        self.l1_nd_cache = l1_nd

        schema = owner.fx
        self._num_inputs = schema.num_inputs()
        self._num_outputs = schema.num_output_tensors()
        self._tensor_indices = tuple(i for i in range(self._num_inputs) if schema.is_tensor(i))
        self._scalar_indices = tuple(i for i in range(self._num_inputs) if not schema.is_tensor(i))
        self._expected_scalar_dtypes = tuple(
            (i, schema._dtypes[i])
            for i in self._scalar_indices
            if schema._dtypes is not None and schema._dtypes[i] is not None
        )
        self._max_tile = owner.config.max_tile_size
        self._half_tile = self._max_tile >> 1
        self._max_grid0 = owner.config.max_grid_size[0]
        self._skip_fast = (
            not self._tensor_indices
            or owner.config.prefer_1d_tile
            or owner._scalar_fn.__name__.find("fill_scalar") != -1
        )

    def _validate_scalars(self, args: Tuple[Any, ...]) -> Optional[Tuple[type, ...]]:
        if not self._scalar_indices:
            return ()
        stypes = []
        for i in self._scalar_indices:
            v = args[i]
            tv = type(v)
            if isinstance(v, (torch.Tensor, complex)) or (
                tv is int and not (_INT64_MIN <= v <= _INT64_MAX)
            ):
                return None
            stypes.append(tv)
        for i, expected_dt in self._expected_scalar_dtypes:
            if not isinstance(args[i], expected_dt):
                return None
        return tuple(stypes)

    def _grid_mode(self, num_tiles: int) -> Literal["one_tile", "balanced", "multi_tile"]:
        if self.owner.config.balance_grid:
            return "balanced"
        return "one_tile" if num_tiles <= self._max_grid0 else "multi_tile"

    def _try_contiguous(self, args: Tuple[Any, ...], out0: Any) -> Optional[Any]:
        t_indices = self._tensor_indices
        t0 = args[t_indices[0]]
        if (
            type(t0) is not torch.Tensor or not t0.is_contiguous()
            or t0.ndim == 0 or t0.is_complex() or t0.device.type == "cpu"
        ):
            return None
        numel = t0.numel()
        if numel == 0 or numel > _INT32_MAX:
            return None
        shape0, device0 = t0.shape, t0.device
        in_dtypes = [t0.dtype]
        for idx in t_indices[1:]:
            ti = args[idx]
            if (
                type(ti) is not torch.Tensor or not ti.is_contiguous()
                or ti.shape != shape0 or ti.device != device0 or ti.is_complex()
            ):
                return None
            in_dtypes.append(ti.dtype)

        scalar_types = self._validate_scalars(args)
        if scalar_types is None:
            return None

        tile = (
            self._max_tile if numel > self._half_tile
            else (1 if numel <= 1 else (1 << (numel - 1).bit_length()))
        )
        grid_mode = self._grid_mode((numel + tile - 1) // tile)
        in_dtypes_t, ndim = tuple(in_dtypes), t0.ndim

        if out0 is None:
            out_dtypes = self.owner.promote_dtypes(args)
            if any(dt.is_complex for dt in out_dtypes):
                return None
            spec = TridentLaunchSpec(
                in_dtypes_t, out_dtypes, scalar_types, ndim, (tile,), grid_mode,
                OutputSpec("alloc_like", 0), LayoutSpec("contiguous_1d"), False,
            )
            fn = self.generator.get_or_compile(spec)
            if grid_mode == "one_tile":
                self.l1_alloc_cache[(*in_dtypes_t, *scalar_types, ndim, tile)] = fn
            return fn(*args)

        if (
            self._num_outputs != 1 or type(out0) is not torch.Tensor
            or not out0.is_contiguous() or out0.is_complex()
            or out0.shape != shape0 or out0.device != device0
        ):
            return None

        alias_index: Optional[int] = None
        for t_pos, arg_idx in enumerate(t_indices):
            ti = args[arg_idx]
            if out0 is ti:
                if alias_index is not None:
                    return None
                alias_index = t_pos
            elif _is_storage_aliased(out0, ti):
                return None

        out_spec = (
            OutputSpec("inplace_alias", alias_index)
            if alias_index is not None
            else OutputSpec("external_out")
        )
        spec = TridentLaunchSpec(
            in_dtypes_t, (out0.dtype,), scalar_types, ndim, (tile,), grid_mode,
            out_spec, LayoutSpec("contiguous_1d"), False,
        )
        fn = self.generator.get_or_compile(spec)
        if grid_mode == "one_tile":
            self.l1_out_cache[(*in_dtypes_t, out0.dtype, *scalar_types, alias_index, ndim, tile)] = fn
        if alias_index is not None:
            fn(*args)
        else:
            fn(*args, out0)
        return out0

    def _try_dynamic_nd(self, args: Tuple[Any, ...]) -> Optional[Any]:
        t_indices = self._tensor_indices
        t0 = args[t_indices[0]]
        if type(t0) is not torch.Tensor or t0.is_complex() or t0.device.type == "cpu":
            return None
        device0 = t0.device
        t_list, in_dtypes, in_ndims = [t0], [t0.dtype], [t0.ndim]
        for idx in t_indices[1:]:
            ti = args[idx]
            if type(ti) is not torch.Tensor or ti.device != device0 or ti.is_complex():
                return None
            t_list.append(ti)
            in_dtypes.append(ti.dtype)
            in_ndims.append(ti.ndim)

        ndim = max(in_ndims)
        if ndim == 0 or ndim > 4:
            return None
        scalar_types = self._validate_scalars(args)
        if scalar_types is None:
            return None

        prefer_bptr = self.owner.config.prefer_block_pointer
        nd_l1_key = (
            tuple(in_dtypes), scalar_types,
            tuple(ti.shape for ti in t_list), tuple(ti.stride() for ti in t_list),
            prefer_bptr,
        )
        cached_fn = self.l1_nd_cache.get_lru(nd_l1_key)
        if cached_fn is not None:
            return cached_fn(*args)

        if len(t_list) == 1:
            task_shape, task_numel = t0.shape, t0.numel()
            if task_numel == 0 or task_numel > _INT32_MAX:
                return None
            in_dim_maps = (tuple(range(ndim)),)
            size_sources = tuple((0, j) for j in range(ndim))
            like_t: Optional[int] = 0
        else:
            task_shape_list, size_sources_list = [1] * ndim, [None] * ndim
            for tp, ti in enumerate(t_list):
                offset = ndim - in_ndims[tp]
                for sd, sz in enumerate(ti.shape):
                    j = offset + sd
                    if task_shape_list[j] == 1:
                        task_shape_list[j], size_sources_list[j] = sz, (tp, sd)
                    elif sz != 1 and sz != task_shape_list[j]:
                        return None
            task_shape = tuple(task_shape_list)
            task_numel = math.prod(task_shape)
            if task_numel == 0 or task_numel > _INT32_MAX:
                return None
            like_t = next((tp for tp, ti in enumerate(t_list) if ti.shape == task_shape), None)
            size_sources = (
                tuple((like_t, j) for j in range(ndim))
                if like_t is not None
                else tuple(size_sources_list)
            )
            in_dim_maps = tuple(
                tuple(
                    -1 if (j - (ndim - in_ndims[tp]) < 0 or (ti.shape[j - (ndim - in_ndims[tp])] == 1 and task_shape[j] > 1))
                    else j - (ndim - in_ndims[tp])
                    for j in range(ndim)
                )
                for tp, ti in enumerate(t_list)
            )

        out_dtypes = self.owner.promote_dtypes(args)
        if any(dt.is_complex for dt in out_dtypes):
            return None

        tile_sizes = _fast_tile_size(self._max_tile, task_shape)
        num_tiles = math.prod((task_shape[j] + tile_sizes[j] - 1) // tile_sizes[j] for j in range(ndim))
        grid_mode = self._grid_mode(num_tiles)

        c_order = tuple(range(ndim - 1, -1, -1))
        if like_t is not None and t_list[like_t].is_contiguous():
            output_spec, out_order = OutputSpec("alloc_like", like_t), c_order
        elif like_t is not None and _is_dense_non_overlapping(
            t_list[like_t].shape, t_list[like_t].stride(), task_numel
        ):
            output_spec = OutputSpec("alloc_like", like_t)
            out_order = _fast_stride_order(t_list[like_t].stride())
        else:
            output_spec, out_order = OutputSpec("alloc_empty"), c_order

        if prefer_bptr:
            in_stride_orders = tuple(
                _fast_stride_order(tuple(0 if m < 0 else ti.stride()[m] for m in in_dim_maps[tp]))
                for tp, ti in enumerate(t_list)
            )
            out_stride_order = out_order
        else:
            in_stride_orders, out_stride_order = (), ()

        spec = TridentLaunchSpec(
            tuple(in_dtypes), out_dtypes, scalar_types, ndim, tile_sizes, grid_mode,
            output_spec,
            LayoutSpec("dynamic_nd", tuple(in_ndims), in_dim_maps, size_sources, in_stride_orders, out_stride_order),
            prefer_bptr,
        )
        fn = self.generator.get_or_compile(spec)
        self.l1_nd_cache.put_lru(nd_l1_key, fn)
        return fn(*args)

    def resolve_and_call(
        self, args: Tuple[Any, ...], kwargs: Dict[str, Any], *, is_real: bool = False
    ) -> Any:
        if not is_real and self.owner._should_use_complex_path(args):
            return self.owner._call_complex_dispatch(*args, **kwargs)
        if self.owner._capture_output_pool and self.owner._is_capturing():
            return self.fallback.execute(args, kwargs)
        if not self._skip_fast and len(args) == self._num_inputs:
            if not kwargs:
                res = self._try_contiguous(args, None)
                if res is not None:
                    return res
                res = self._try_dynamic_nd(args)
                if res is not None:
                    return res
            elif len(kwargs) == 1 and "out0" in kwargs and kwargs["out0"] is not None:
                res = self._try_contiguous(args, kwargs["out0"])
                if res is not None:
                    return res
        return self.fallback.execute(args, kwargs)


class TridentDispatcherBuilder:
    """Compiles a schema-specialized Python hot-path dispatcher with constants folded into defaults."""

    @staticmethod
    def build(
        owner: PointwiseDynamicFunction,
        l1_alloc: dict, l1_out: dict, l1_nd: LRUDict,
        slow_path: Callable, *, fn_name: str = "_trident_fast_dispatch",
    ) -> Callable:
        schema, config = owner.fx, owner.config
        num_inputs, num_outputs = schema.num_inputs(), schema.num_output_tensors()
        t_indices = [i for i in range(num_inputs) if schema.is_tensor(i)]
        s_indices = [i for i in range(num_inputs) if not schema.is_tensor(i)]
        exp_sd = [
            (i, schema._dtypes[i])
            for i in s_indices
            if schema._dtypes is not None and schema._dtypes[i] is not None
        ]
        if (
            not t_indices or config.prefer_1d_tile or config.balance_grid
            or owner._scalar_fn.__name__.find("fill_scalar") != -1
        ):
            return lambda *args, **kwargs: slow_path(args, kwargs)

        arg_names = [f"a{i}" for i in range(num_inputs)]
        t_names = [f"a{i}" for i in t_indices]
        t0 = t_names[0]
        s_key = [f"_st{i}" for i in s_indices]

        code = IndentedBuffer()
        code.writeline(
            f"def {fn_name}(*args, _Tensor=_Tensor, _MAX_TILE=_MAX_TILE, _HALF_TILE=_HALF_TILE, "
            "_MAX_ONE_TILE=_MAX_ONE_TILE, _PREFER_BPTR=_PREFER_BPTR, _alloc_cache=_alloc_cache, "
            "_out_cache=_out_cache, _nd_cache=_nd_cache, _slow_path=_slow_path, "
            "_pool=_pool, _is_capturing=_is_capturing, **kwargs):"
        )
        with code.indent():
            code.writeline(f"if len(args) == {num_inputs}:")
            with code.indent():
                code.writeline("a0 = args[0]" if num_inputs == 1 else f"{_cs(arg_names)} = args")
                s_conds = []
                for idx in s_indices:
                    code.writeline(f"_st{idx} = type(a{idx})")
                    s_conds.append(
                        f"((_st{idx} is int and {_INT64_MIN} <= a{idx} <= {_INT64_MAX}) "
                        f"or _st{idx} is float or _st{idx} is bool)"
                    )
                for idx, _ in exp_sd:
                    s_conds.append(f"isinstance(a{idx}, _exp_dt_{idx})")
                s_ok = " and ".join(s_conds) if s_conds else "True"

                code.writeline("if not kwargs:")
                with code.indent():
                    t_type = " and ".join(f"type({tn}) is _Tensor" for tn in t_names)
                    t_dev = " and ".join(
                        [f"{t0}.device.type != 'cpu'"] + [f"{tn}.device == {t0}.device" for tn in t_names[1:]]
                    )
                    code.writeline(f"if {t_type} and {t_dev} and {s_ok}:")
                    with code.indent():
                        c_cond = " and ".join(
                            [f"{tn}.is_contiguous()" for tn in t_names]
                            + [f"{tn}.shape == {t0}.shape" for tn in t_names[1:]]
                            + [f"{t0}.ndim > 0"]
                            + [f"not {tn}.is_complex()" for tn in t_names]
                        )
                        code.writeline(f"if {c_cond}:")
                        with code.indent():
                            code.writeline(f"_n = {t0}.numel()")
                            code.writeline("if 0 < _n <= _MAX_ONE_TILE and not (_pool and _is_capturing()):")
                            with code.indent():
                                code.writeline("_tile = _MAX_TILE if _n > _HALF_TILE else (1 if _n <= 1 else (1 << (_n - 1).bit_length()))")
                                k_e = [f"{tn}.dtype" for tn in t_names] + s_key + [f"{t0}.ndim", "_tile"]
                                code.writemultiline(f"_fn = _alloc_cache.get(({_cs(k_e)}))\nif _fn is not None:\n    return _fn({_cs(arg_names)})")
                        code.writeline("elif not (_pool and _is_capturing()):")
                        with code.indent():
                            dt_t = f"({_tuple_content([f'{tn}.dtype' for tn in t_names])})"
                            st_t = f"({_tuple_content(s_key)})" if s_key else "()"
                            sh_t = f"({_tuple_content([f'{tn}.shape' for tn in t_names])})"
                            sd_t = f"({_tuple_content([f'{tn}.stride()' for tn in t_names])})"
                            code.writemultiline(f"_nd_fn = _nd_cache.get_lru(({dt_t}, {st_t}, {sh_t}, {sd_t}, _PREFER_BPTR))\nif _nd_fn is not None:\n    return _nd_fn({_cs(arg_names)})")

                if num_outputs == 1:
                    code.writeline("elif len(kwargs) == 1:")
                    with code.indent():
                        code.writeline("_out0 = kwargs.get('out0')")
                        o_cond = " and ".join(
                            ["type(_out0) is _Tensor", "_out0.is_contiguous()"]
                            + [f"type({tn}) is _Tensor" for tn in t_names]
                            + [f"{tn}.is_contiguous()" for tn in t_names]
                            + [f"{tn}.shape == {t0}.shape" for tn in t_names[1:]]
                            + [f"_out0.shape == {t0}.shape", f"{t0}.device.type != 'cpu'"]
                            + [f"{tn}.device == {t0}.device" for tn in t_names[1:]]
                            + [f"_out0.device == {t0}.device", f"{t0}.ndim > 0", "not _out0.is_complex()"]
                            + [f"not {tn}.is_complex()" for tn in t_names]
                        )
                        code.writeline(f"if {o_cond} and {s_ok}:")
                        with code.indent():
                            code.writemultiline(f"_n = {t0}.numel()\nif 0 < _n <= _MAX_ONE_TILE:")
                            with code.indent():
                                code.writemultiline("_alias = None\n_alias_ok = True")
                                for tp, tn in enumerate(t_names):
                                    code.writemultiline(
                                        f"if _out0 is {tn}:\n"
                                        f"    if _alias is not None: _alias_ok = False\n"
                                        f"    _alias = {tp}\n"
                                        f"elif _out0._base is not None or {tn}._base is not None:\n"
                                        f"    _alias_ok = False"
                                    )
                                code.writeline("if _alias_ok:")
                                with code.indent():
                                    code.writeline("_tile = _MAX_TILE if _n > _HALF_TILE else (1 if _n <= 1 else (1 << (_n - 1).bit_length()))")
                                    ok_e = [f"{tn}.dtype" for tn in t_names] + ["_out0.dtype"] + s_key + ["_alias", f"{t0}.ndim", "_tile"]
                                    code.writemultiline(
                                        f"_fn = _out_cache.get(({_cs(ok_e)}))\n"
                                        f"if _fn is not None:\n"
                                        f"    if _alias is not None: _fn({_cs(arg_names)})\n"
                                        f"    else: _fn({_cs(arg_names)}, _out0)\n"
                                        f"    return _out0"
                                    )
            code.writeline("return _slow_path(args, kwargs)")

        ns: Dict[str, Any] = {
            "_Tensor": torch.Tensor, "_MAX_TILE": config.max_tile_size,
            "_HALF_TILE": config.max_tile_size >> 1,
            "_MAX_ONE_TILE": config.max_tile_size * config.max_grid_size[0],
            "_PREFER_BPTR": config.prefer_block_pointer,
            "_alloc_cache": l1_alloc, "_out_cache": l1_out, "_nd_cache": l1_nd,
            "_slow_path": slow_path, "_pool": owner._capture_output_pool,
            "_is_capturing": owner._is_capturing,
        }
        for idx, dt in exp_sd:
            ns[f"_exp_dt_{idx}"] = dt
        exec(code.getvalue(), ns)
        return ns[fn_name]


class TridentPointwiseBackend:
    """Self-contained Trident backend plugged into PointwiseDynamicFunction."""

    def __init__(self, owner: PointwiseDynamicFunction):
        self.owner = owner
        self._l1_alloc_cache: dict = {}
        self._l1_out_cache: dict = {}
        self._l1_nd_cache: LRUDict = LRUDict(maxsize=512)
        self._generator = TridentWrapperGenerator(owner)
        self._fallback = TridentFallbackExecutor(owner)
        self._resolver = LaunchSpecResolver(
            owner, self._generator, self._fallback,
            self._l1_alloc_cache, self._l1_out_cache, self._l1_nd_cache,
        )
        self.dispatch: Callable = TridentDispatcherBuilder.build(
            owner, self._l1_alloc_cache, self._l1_out_cache, self._l1_nd_cache,
            self._slow_path, fn_name="_trident_fast_dispatch",
        )
        self.dispatch_real: Callable = TridentDispatcherBuilder.build(
            owner, self._l1_alloc_cache, self._l1_out_cache, self._l1_nd_cache,
            self._slow_path_real, fn_name="_trident_fast_dispatch_real",
        )

    def _slow_path(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        return self._resolver.resolve_and_call(args, kwargs, is_real=False)

    def _slow_path_real(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
        return self._resolver.resolve_and_call(args, kwargs, is_real=True)

    def instantiate_fallback(
        self, ndim: int, *, prefer_block_pointer: Optional[bool] = None,
        specialize_contiguous: bool = False,
    ) -> Callable:
        return self._fallback.instantiate_fallback(
            ndim, prefer_block_pointer=prefer_block_pointer,
            specialize_contiguous=specialize_contiguous,
        )
