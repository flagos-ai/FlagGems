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

Migrates pointwise host-wrapper orchestration into Dynamo/Trident-capturable
``@trident.jit`` wrappers operating strictly on raw ``torch.Tensor`` values and
primitive metadata (shapes, strides, scalars) while reusing the unchanged
FlagGems ``KernelGenerator`` GPU kernels.

Key invariants:
- No ``StridedBuffer`` or custom Python layout objects in the Trident path.
- No ``Tensor.expand()`` for broadcasting; broadcasting uses aligned zero strides.
- Explicit pointer convention: raw tensors pass logical ``tensor.data_ptr()``
  semantics directly (storage offset is already reflected in ``data_ptr()``),
  so ``explicit_offsets=False`` and offset is never double-counted.
- Unsupported / unsafe cases fall back explicitly to ``owner.call_native``
  before entering any captured Trident graph.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch

from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.shape_utils import (
    MemOverlap,
    broadcast_shapes,
    has_internal_overlapping,
)

if TYPE_CHECKING:
    from flag_gems.utils.pointwise_dynamic import PointwiseDynamicFunction

logger = logging.getLogger(__name__)

_INT32_MAX = (1 << 31) - 1
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_MAX_TRIDENT_RANK = 8


def comma_sep(items: Iterable[str]) -> str:
    return ", ".join(items)


def dtype_expr(dtype: torch.dtype) -> str:
    return str(dtype)


def is_broadcastable_shapes(t_list: Tuple[torch.Tensor, ...]) -> bool:
    """Fast zero-allocation broadcastability check for pre-capture validation."""
    n = len(t_list)
    if n <= 1:
        return True
    sh0 = t_list[0].shape
    if n == 2:
        sh1 = t_list[1].shape
        if sh0 == sh1:
            return True
        k = min(len(sh0), len(sh1))
        for i in range(1, k + 1):
            a = sh0[-i]
            b = sh1[-i]
            if a != b and a != 1 and b != 1:
                return False
        return True
    try:
        broadcast_shapes([ti.shape for ti in t_list])
        return True
    except Exception:
        return False


def is_storage_aliased(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when ``a`` and ``b`` share underlying storage memory."""
    return (
        a.data_ptr() == b.data_ptr()
        or a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


def align_strides_to_shape(
    bcast_shape: Tuple[Any, ...],
    shape: Tuple[Any, ...],
    stride: Tuple[Any, ...],
) -> Tuple[Any, ...]:
    """Align tensor strides to ``bcast_shape`` with zero-stride broadcasting (no ``expand``)."""
    nd_b = len(bcast_shape)
    pad = nd_b - len(shape)
    return tuple(
        0 if (k < pad or shape[k - pad] == 1) else stride[k - pad] for k in range(nd_b)
    )


def is_non_overlapping_symint(shape: Tuple[Any, ...], stride: Tuple[Any, ...]) -> bool:
    """Pure tuple/SymInt non-overlapping check traceable by TorchDynamo."""
    for s in shape:
        if s == 0:
            return False
    dims = [i for i in range(len(shape)) if shape[i] != 1]
    if not dims:
        return True
    # Insertion sort ascending by stride (no closure/lambda for clean Dynamo tracing)
    for i in range(1, len(dims)):
        kd = dims[i]
        ks = stride[kd]
        j = i - 1
        while j >= 0 and stride[dims[j]] > ks:
            dims[j + 1] = dims[j]
            j -= 1
        dims[j + 1] = kd
    max_off = 0
    for d in dims:
        st = stride[d]
        if st <= max_off:
            return False
        max_off = max_off + (shape[d] - 1) * st
    return True


def canonicalize_pointwise_layout(
    broadcast_shape: Tuple[Any, ...],
    aligned_strides: Tuple[Tuple[Any, ...], ...],
    ref_index: int = -1,
    allow_sort: bool = True,
) -> Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]:
    """Collapse arbitrary ND broadcast/strided tensors to minimal C-order rank.

    Pure tuple/SymInt implementation safe for both host calls and inside
    ``@trident.jit`` Dynamo tracing. Preserves C-ordering (rightmost axis is
    innermost) expected by FlagGems's unchanged ``KernelGenerator``.
    """
    dims = [i for i in range(len(broadcast_shape)) if broadcast_shape[i] != 1]
    if not dims:
        return (1,), tuple((0,) for _ in aligned_strides)

    if allow_sort and len(dims) > 1:
        ref = aligned_strides[ref_index]
        # Insertion sort descending by ref stride so rightmost axis is innermost
        for i in range(1, len(dims)):
            kd = dims[i]
            ks = ref[kd]
            j = i - 1
            while j >= 0 and ref[dims[j]] < ks:
                dims[j + 1] = dims[j]
                j -= 1
            dims[j + 1] = kd

    n_t = len(aligned_strides)
    c_shape: List[Any] = [broadcast_shape[dims[0]]]
    c_strides: List[List[Any]] = [[aligned_strides[t][dims[0]]] for t in range(n_t)]

    for idx in range(1, len(dims)):
        axis = dims[idx]
        si = broadcast_shape[axis]
        can_merge = True
        for t in range(n_t):
            d_prev = c_strides[t][-1]
            d_cur = aligned_strides[t][axis]
            if not ((d_prev == 0 and d_cur == 0) or (d_prev == si * d_cur)):
                can_merge = False
                break
        if can_merge:
            c_shape[-1] = c_shape[-1] * si
            for t in range(n_t):
                c_strides[t][-1] = aligned_strides[t][axis]
        else:
            c_shape.append(si)
            for t in range(n_t):
                c_strides[t].append(aligned_strides[t][axis])

    return tuple(c_shape), tuple(tuple(cs) for cs in c_strides)


def canonicalize_from_raw_metadata(
    bcast_shape: Tuple[Any, ...],
    in_shapes: Tuple[Tuple[Any, ...], ...],
    in_strides: Tuple[Tuple[Any, ...], ...],
    out_strides: Tuple[Tuple[Any, ...], ...],
    allow_sort: bool = True,
) -> Tuple[Tuple[Any, ...], Tuple[Tuple[Any, ...], ...]]:
    """Align input strides with zero-stride broadcasting and canonicalize jointly."""
    aligned = (
        tuple(
            align_strides_to_shape(bcast_shape, sh, st)
            for sh, st in zip(in_shapes, in_strides)
        )
        + out_strides
    )
    return canonicalize_pointwise_layout(
        bcast_shape, aligned, ref_index=-1, allow_sort=allow_sort
    )


def guard_triton_int_spec(val: Any) -> None:
    """Expose Triton's ``== 1`` and ``% 16 == 0`` integer specialization to Dynamo.

    Ensures Trident's outer guard dispatcher matches Triton's compiled kernel
    specialization predicates, preventing ``GuardMatch`` failures when runtime
    shapes/strides alternate between divisible-by-16 and non-divisible values.
    """
    if val == 1:
        pass
    elif val % 16 == 0:
        pass


def emit_trident_imports(
    code: IndentedBuffer, *, need_nd_helpers: bool = False
) -> None:
    code.writemultiline(
        "import math\n"
        "import torch\n"
        "import triton\n"
        "import trident\n"
        "from flag_gems.utils.shape_utils import heuristics_for_num_warps\n"
    )
    if need_nd_helpers:
        code.writemultiline(
            "from flag_gems.utils.shape_utils import heuristics_for_tile_size\n"
            "from flag_gems.utils.pointwise_trident import (\n"
            "    canonicalize_from_raw_metadata,\n"
            "    guard_triton_int_spec,\n"
            "    is_non_overlapping_symint,\n"
            ")\n"
        )


def emit_grid_partition(
    code: IndentedBuffer,
    *,
    mode: str,
    max_grid0: int,
) -> None:
    if mode == "balanced":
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
    bindings: Dict[str, Any],
    cache_tag: str,
) -> Callable:
    """Write generated Trident wrapper to code_cache_dir, import, and bind Triton JITs."""
    h = hashlib.sha1(code_str.encode()).hexdigest()[:12]
    mod_name = f"_trident_pw_{owner._scalar_fn_cache_key}_{cache_tag}_{h}"
    file_path = str(code_cache_dir() / f"{mod_name}.py")
    write_atomic(file_path, code_str)
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name, fn in bindings.items():
        mod.__dict__[name] = fn
    return getattr(mod, entry_name)


def build_contiguous_1d_wrapper(
    owner: PointwiseDynamicFunction,
    *,
    out_mode: str,
    alias_index: Optional[int] = None,
    out_dtypes: Optional[Tuple[torch.dtype, ...]] = None,
) -> Callable:
    """Compile a ``@trident.jit`` contiguous 1D fast-path wrapper using unchanged KernelGenerator.

    ``out_mode`` is one of ``"alloc_like"``, ``"external_out"``, ``"inplace_alias"``.
    ``out_dtypes`` is ``None`` when allocating same-dtype as ``t_names[0]`` (enabling
    dtype-polymorphic reuse), or an explicit tuple of dtypes for promoted / multi-output ops.
    """
    from flag_gems.utils.pointwise_dynamic import KernelABI

    schema, config = owner.fx, owner.config
    num_inputs = schema.num_inputs()
    num_outputs = schema.num_output_tensors()
    in_names = [f"in{i}" for i in range(num_inputs)]
    t_indices = [i for i in range(num_inputs) if schema.is_tensor(i)]
    t_names = [f"in{i}" for i in t_indices]
    out_names = [f"out{k}" for k in range(num_outputs)]
    tile_size = config.max_tile_size
    max_grid0 = config.max_grid_size[0]
    mode = "balanced" if config.balance_grid else "dynamic"

    abi = KernelABI(
        emit_libentry=False,
        runtime_strides=False,
        explicit_offsets=False,
        prefer_block_pointer=config.prefer_block_pointer,
    )
    mat = owner.materialize_kernel(1, abi)
    jit_fn_name = mat.kernel_info.kernel_name
    entry_name = f"trident_c1d_{out_mode}" + (
        f"_{alias_index}" if alias_index is not None else ""
    )
    ret_expr = out_names[0] if num_outputs == 1 else f"({comma_sep(out_names)})"

    code = IndentedBuffer()
    emit_trident_imports(code)
    code.writeline(
        "@trident.jit" if config.trident_dynamic else "@trident.jit(dynamic=False)"
    )
    params = list(in_names) + (list(out_names) if out_mode == "external_out" else [])
    code.writeline(f"def {entry_name}({comma_sep(params)}):")
    with code.indent():
        if out_mode == "alloc_like":
            for k in range(num_outputs):
                if out_dtypes is None:
                    code.writeline(f"out{k} = torch.empty_like({t_names[0]})")
                else:
                    code.writeline(
                        f"out{k} = torch.empty_like({t_names[0]}, dtype={dtype_expr(out_dtypes[k])})"
                    )
        elif out_mode == "inplace_alias":
            assert alias_index is not None and num_outputs == 1
            code.writeline(f"out0 = {t_names[alias_index]}")

        code.writemultiline(
            f"num_tasks = {t_names[0]}.numel()\n"
            "if num_tasks % 16 == 0:\n"
            "    pass\n"
            f"tile_size = {tile_size}\n"
            "num_tiles = triton.cdiv(num_tasks, tile_size)\n"
            "num_warps = heuristics_for_num_warps(tile_size)"
        )
        emit_grid_partition(code, mode=mode, max_grid0=max_grid0)
        code.writemultiline(
            "if tiles_per_cta == 1:\n"
            "    pass\n"
            "elif tiles_per_cta % 16 == 0:\n"
            "    pass"
        )

        ones = comma_sep(
            ("1, 0" if config.prefer_block_pointer else "1")
            for _ in range(len(t_names) + num_outputs)
        )
        launch_lines = [
            f"{comma_sep(in_names + out_names)},",
            f"{ones},",
            "num_tasks, num_tasks,",
            "tiles_per_cta=tiles_per_cta, tile_size0=tile_size, one_tile_per_cta=one_tile_per_cta,",
            "num_warps=num_warps,",
        ]
        emit_kernel_launch(
            code,
            jit_fn_name,
            launch_lines,
            ret_expr if out_mode == "alloc_like" else None,
        )

    return compile_and_bind(
        owner,
        code_str=code.getvalue(),
        entry_name=entry_name,
        bindings={jit_fn_name: mat.jit_function},
        cache_tag=entry_name,
    )


def build_nd_trident_wrapper(
    owner: PointwiseDynamicFunction,
    *,
    out_mode: str,
    alias_index: Optional[int],
    in_ndims: Tuple[int, ...],
    in_dtypes: Tuple[torch.dtype, ...],
    out_dtypes: Tuple[torch.dtype, ...],
) -> Callable:
    """Compile a ``@trident.jit`` general ND/0D wrapper driving unchanged KernelGenerator kernels.

    All host wrapper orchestration — broadcast shape calculation, output allocation
    with non-overlapping memory-format preservation, empty-tensor fast exit,
    zero-stride broadcasting (without ``expand``), layout canonicalization,
    tile/grid/warp heuristics, and kernel launch — runs inside ``@trident.jit``
    operating solely on raw tensors and primitive metadata.
    """
    from flag_gems.utils.pointwise_dynamic import KernelABI

    schema, config = owner.fx, owner.config
    num_inputs = schema.num_inputs()
    num_outputs = schema.num_output_tensors()
    in_names = [f"in{i}" for i in range(num_inputs)]
    t_indices = [i for i in range(num_inputs) if schema.is_tensor(i)]
    t_names = [f"in{i}" for i in t_indices]
    out_names = [f"out{k}" for k in range(num_outputs)]
    n_tensors_total = len(t_names) + num_outputs
    max_rank = max(in_ndims) if in_ndims else 0
    max_tile = config.max_tile_size
    max_grid0 = config.max_grid_size[0]
    mode = "balanced" if config.balance_grid else "dynamic"
    prefer_1d = config.prefer_1d_tile
    ret_expr = out_names[0] if num_outputs == 1 else f"({comma_sep(out_names)})"

    bindings: Dict[str, Any] = {}
    if max_rank == 0:
        abi0 = KernelABI(
            emit_libentry=False,
            runtime_strides=False,
            explicit_offsets=False,
            prefer_block_pointer=False,
        )
        mat0 = owner.materialize_kernel(0, abi0)
        k0_name = "_k_rank_0"
        bindings[k0_name] = mat0.jit_function
    else:
        if not prefer_1d:
            abi_c1d = KernelABI(
                emit_libentry=False,
                runtime_strides=False,
                explicit_offsets=False,
                prefer_block_pointer=config.prefer_block_pointer,
            )
            mat_c1d = owner.materialize_kernel(1, abi_c1d)
            bindings["_k_rank_1_c1d"] = mat_c1d.jit_function
        abi_nd = KernelABI(
            emit_libentry=False,
            runtime_strides=True,
            explicit_offsets=False,
            prefer_block_pointer=False,
        )
        for r in range(1, max_rank + 1):
            mat_r = owner.materialize_kernel(r, abi_nd)
            bindings[f"_k_rank_{r}"] = mat_r.jit_function

    entry_name = f"trident_nd_{out_mode}_r{max_rank}" + (
        f"_a{alias_index}" if alias_index is not None else ""
    )
    params = list(in_names) + (list(out_names) if out_mode == "external_out" else [])

    code = IndentedBuffer()
    emit_trident_imports(code, need_nd_helpers=(max_rank > 0))
    code.writeline(
        "@trident.jit" if config.trident_dynamic else "@trident.jit(dynamic=False)"
    )
    code.writeline(f"def {entry_name}({comma_sep(params)}):")
    with code.indent():
        # 1. 0D tensor path (rank == 0)
        if max_rank == 0:
            if out_mode == "alloc_inside":
                for k in range(num_outputs):
                    dt = out_dtypes[k]
                    code.writeline(
                        f"out{k} = torch.empty((), dtype={dtype_expr(dt)}, device={t_names[0]}.device)"
                    )
            elif out_mode == "inplace_alias":
                assert alias_index is not None and num_outputs == 1
                code.writeline(f"out0 = {t_names[alias_index]}")
            code.writemultiline("grid = (1, 1, 1)\nnum_warps = 1")
            launch_lines = [
                f"{comma_sep(in_names + out_names)},",
                "num_warps=num_warps,",
            ]
            emit_kernel_launch(
                code,
                "_k_rank_0",
                launch_lines,
                ret_expr if out_mode == "alloc_inside" else None,
            )
        else:
            # 2. Output allocation / aliasing inside @trident.jit
            if out_mode == "alloc_inside":
                if len(t_names) == 1:
                    code.writeline(f"bcast_shape = {t_names[0]}.shape")
                else:
                    sh_args = comma_sep(f"{tn}.shape" for tn in t_names)
                    code.writeline(f"bcast_shape = torch.broadcast_shapes({sh_args})")

                # Match FlagGems prepare_args: preserve layout of first non-overlapping
                # full-shape input (e.g. NHWC, transposed), otherwise contiguous empty.
                for idx, tn in enumerate(t_names):
                    kw = "if" if idx == 0 else "elif"
                    code.writeline(
                        f"{kw} {tn}.shape == bcast_shape and is_non_overlapping_symint({tn}.shape, {tn}.stride()):"
                    )
                    with code.indent():
                        for k in range(num_outputs):
                            dt = out_dtypes[k]
                            if dt == in_dtypes[idx]:
                                code.writeline(f"out{k} = torch.empty_like({tn})")
                            else:
                                code.writeline(
                                    f"out{k} = torch.empty_like({tn}, dtype={dtype_expr(dt)})"
                                )
                code.writeline("else:")
                with code.indent():
                    for k in range(num_outputs):
                        dt = out_dtypes[k]
                        code.writeline(
                            f"out{k} = torch.empty(bcast_shape, dtype={dtype_expr(dt)}, device={t_names[0]}.device)"
                        )
            elif out_mode == "inplace_alias":
                assert alias_index is not None and num_outputs == 1
                code.writeline(f"out0 = {t_names[alias_index]}")
                code.writeline("bcast_shape = out0.shape")
            else:
                code.writeline("bcast_shape = out0.shape")

            # 3. Empty tensor fast exit
            code.writeline("num_tasks = out0.numel()")
            code.writeline("if num_tasks == 0:")
            with code.indent():
                if out_mode == "alloc_inside":
                    code.writeline(f"return {ret_expr}")
                else:
                    code.writeline("return")

            # 4. Zero-stride broadcast alignment + layout canonicalization inside @trident.jit
            in_shapes_tuple = (
                f"({t_names[0]}.shape,)"
                if len(t_names) == 1
                else f"({comma_sep(f'{tn}.shape' for tn in t_names)})"
            )
            in_strides_tuple = (
                f"({t_names[0]}.stride(),)"
                if len(t_names) == 1
                else f"({comma_sep(f'{tn}.stride()' for tn in t_names)})"
            )
            out_strides_tuple = (
                f"({out_names[0]}.stride(),)"
                if num_outputs == 1
                else f"({comma_sep(f'{on}.stride()' for on in out_names)})"
            )
            allow_sort_str = "False" if out_mode == "inplace_alias" else "True"
            code.writeline(
                f"c_shape, c_strides = canonicalize_from_raw_metadata("
                f"bcast_shape, {in_shapes_tuple}, {in_strides_tuple}, {out_strides_tuple}, {allow_sort_str})"
            )
            code.writeline("rank = len(c_shape)")

            # 5. Static per-rank dispatch to unchanged KernelGenerator kernels
            for r in range(1, max_rank + 1):
                kw = "if" if r == 1 else "elif"
                code.writeline(f"{kw} rank == {r}:")
                with code.indent():
                    for j in range(r):
                        code.writeline(f"s{j} = c_shape[{j}]")
                        code.writeline(f"guard_triton_int_spec(s{j})")
                    code.writeline("guard_triton_int_spec(num_tasks)")

                    if prefer_1d:
                        code.writemultiline(
                            f"tile_size = min(triton.next_power_of_2(num_tasks), {max_tile})\n"
                            "num_tiles = triton.cdiv(num_tasks, tile_size)"
                        )
                    else:
                        s_args = comma_sep(f"s{j}" for j in range(r))
                        code.writeline(
                            f"tile_sizes = heuristics_for_tile_size({max_tile}, {s_args})"
                        )
                        for j in range(r):
                            code.writeline(f"tile_size{j} = tile_sizes[{j}]")
                        ts_prod = " * ".join(f"tile_size{j}" for j in range(r))
                        nt_prod = " * ".join(
                            f"triton.cdiv(s{j}, tile_size{j})" for j in range(r)
                        )
                        code.writeline(f"tile_size = {ts_prod}")
                        code.writeline(f"num_tiles = {nt_prod}")

                    emit_grid_partition(
                        code,
                        mode=mode,
                        max_grid0=max_grid0,
                    )
                    code.writeline("guard_triton_int_spec(tiles_per_cta)")
                    code.writeline("num_warps = heuristics_for_num_warps(tile_size)")

                    shape_args = comma_sep(f"s{j}" for j in range(r))
                    t_kw = (
                        "tile_size=tile_size"
                        if prefer_1d
                        else comma_sep(f"tile_size{j}=tile_size{j}" for j in range(r))
                    )

                    if r == 1 and not prefer_1d:
                        expected_strides = [
                            (0 if t < len(in_ndims) and in_ndims[t] == 0 else 1)
                            for t in range(n_tensors_total)
                        ]
                        all_ones_cond = " and ".join(
                            f"c_strides[{t}][0] == {st}"
                            for t, st in enumerate(expected_strides)
                        )
                        if config.prefer_block_pointer:
                            all_ones_cond += f" and num_tasks <= {_INT32_MAX}"
                        ones = comma_sep(
                            (f"{st}, 0" if config.prefer_block_pointer else f"{st}")
                            for st in expected_strides
                        )
                        code.writeline(f"if {all_ones_cond}:")
                        with code.indent():
                            launch_c1d = [
                                f"{comma_sep(in_names + out_names)},",
                                f"{ones},",
                                f"{shape_args}, num_tasks,",
                                f"tiles_per_cta=tiles_per_cta, {t_kw}, one_tile_per_cta=one_tile_per_cta,",
                                "num_warps=num_warps,",
                            ]
                            emit_kernel_launch(code, "_k_rank_1_c1d", launch_c1d, None)
                        code.writeline("else:")
                        with code.indent():
                            for t in range(n_tensors_total):
                                code.writeline(
                                    f"guard_triton_int_spec(c_strides[{t}][0])"
                                )
                            st_args = comma_sep(
                                f"c_strides[{t}][0]" for t in range(n_tensors_total)
                            )
                            launch_r1 = [
                                f"{comma_sep(in_names + out_names)},",
                                f"{st_args},",
                                f"{shape_args}, num_tasks,",
                                f"tiles_per_cta=tiles_per_cta, {t_kw}, one_tile_per_cta=one_tile_per_cta,",
                                "num_warps=num_warps,",
                            ]
                            emit_kernel_launch(code, "_k_rank_1", launch_r1, None)
                    else:
                        stride_exprs: List[str] = []
                        for t in range(n_tensors_total):
                            for j in range(r):
                                code.writeline(
                                    f"guard_triton_int_spec(c_strides[{t}][{j}])"
                                )
                                stride_exprs.append(f"c_strides[{t}][{j}]")
                        launch_r = [
                            f"{comma_sep(in_names + out_names)},",
                            f"{comma_sep(stride_exprs)},",
                            f"{shape_args}, num_tasks,",
                            f"tiles_per_cta=tiles_per_cta, {t_kw}, one_tile_per_cta=one_tile_per_cta,",
                            "num_warps=num_warps,",
                        ]
                        emit_kernel_launch(code, f"_k_rank_{r}", launch_r, None)

            if out_mode == "alloc_inside":
                code.writeline(f"return {ret_expr}")

    return compile_and_bind(
        owner,
        code_str=code.getvalue(),
        entry_name=entry_name,
        bindings=bindings,
        cache_tag=f"nd_{out_mode}_r{max_rank}",
    )


class TridentPointwiseBackend:
    """Trident backend plugged into PointwiseDynamicFunction.

    Delegates layout analysis, zero-stride broadcasting, output allocation, and
    tile/grid/warp planning to ``@trident.jit`` wrappers while driving the
    unchanged FlagGems ``KernelGenerator`` GPU kernels.
    """

    def __init__(self, owner: PointwiseDynamicFunction):
        self.owner = owner
        schema, config = owner.fx, owner.config
        self._num_inputs = schema.num_inputs()
        self._num_outputs = schema.num_output_tensors()
        self._tensor_indices = tuple(
            i for i in range(self._num_inputs) if schema.is_tensor(i)
        )
        self._scalar_indices = tuple(
            i for i in range(self._num_inputs) if not schema.is_tensor(i)
        )
        self._expected_scalar_dtypes = tuple(
            (i, schema._dtypes[i])
            for i in self._scalar_indices
            if schema._dtypes is not None and schema._dtypes[i] is not None
        )
        self._out_keys = tuple(f"out{k}" for k in range(self._num_outputs))
        self._out_key_set = frozenset(self._out_keys)
        self._enable_c1d = (
            bool(self._tensor_indices)
            and not config.prefer_1d_tile
            and "fill_scalar" not in owner._scalar_fn.__name__
        )
        pm0 = schema._promotion_methods[0][-1] if self._num_outputs == 1 else None
        self._promo_kind = getattr(pm0, "name", None)
        self._is_default_promo = self._promo_kind == "DEFAULT"
        self._is_always_bool = self._promo_kind == "ALWAYS_BOOL"
        self._is_int_to_float = self._promo_kind == "INT_TO_FLOAT"

        # Shape/stride-independent wrapper caches:
        # _c1d: (out_mode, alias_index, ndim, out_dtypes_or_None, scalar_types)
        # _nd:  (out_mode, alias_index, in_ndims, in_dtypes, out_dtypes, scalar_types)
        self._c1d: Dict[Tuple[Any, ...], Callable] = {}
        self._nd: Dict[Tuple[Any, ...], Callable] = {}
        self.dispatch: Callable = self.dispatch_call

    def _fallback(
        self, reason: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]
    ) -> Any:
        logger.debug("Trident pointwise fallback (%s)", reason)
        return self.owner.call_native(*args, **kwargs)

    def validate_scalars(self, args: Tuple[Any, ...]) -> Optional[Tuple[type, ...]]:
        if not self._scalar_indices:
            return ()
        stypes: List[type] = []
        for i in self._scalar_indices:
            v = args[i]
            tv = type(v)
            if tv is int:
                if not (_INT64_MIN <= v <= _INT64_MAX):
                    return None
            elif tv is float:
                if not math.isfinite(v):
                    return None
            elif tv is not bool:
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
        out_dtypes: Optional[Tuple[torch.dtype, ...]] = None,
    ) -> Callable:
        key = (out_mode, alias_index, ndim, out_dtypes, stypes)
        fn = self._c1d.get(key)
        if fn is None:
            fn = build_contiguous_1d_wrapper(
                self.owner,
                out_mode=out_mode,
                alias_index=alias_index,
                out_dtypes=out_dtypes,
            )
            self._c1d[key] = fn
        return fn

    def get_nd(
        self,
        out_mode: str,
        alias_index: Optional[int],
        in_ndims: Tuple[int, ...],
        in_dtypes: Tuple[torch.dtype, ...],
        out_dtypes: Tuple[torch.dtype, ...],
        stypes: Tuple[type, ...],
    ) -> Callable:
        key = (out_mode, alias_index, in_ndims, in_dtypes, out_dtypes, stypes)
        fn = self._nd.get(key)
        if fn is None:
            fn = build_nd_trident_wrapper(
                self.owner,
                out_mode=out_mode,
                alias_index=alias_index,
                in_ndims=in_ndims,
                in_dtypes=in_dtypes,
                out_dtypes=out_dtypes,
            )
            self._nd[key] = fn
        return fn

    def resolve_alias(
        self, t_list: Tuple[torch.Tensor, ...], out0: torch.Tensor
    ) -> Tuple[bool, Optional[int]]:
        alias_index: Optional[int] = None
        for pos, ti in enumerate(t_list):
            if out0 is ti:
                if alias_index is not None:
                    return False, None
                alias_index = pos
            elif is_storage_aliased(out0, ti):
                return False, None
        return True, alias_index

    def _fast_out_dtypes_single(
        self,
        t0: torch.Tensor,
        t_list: Tuple[torch.Tensor, ...],
        args: Tuple[Any, ...],
        stypes: Tuple[type, ...],
    ) -> Tuple[torch.dtype, ...]:
        if self._is_always_bool:
            return (torch.bool,)
        if not stypes:
            dt0 = t0.dtype
            if all(ti.dtype == dt0 for ti in t_list[1:]):
                if self._is_default_promo or self._promo_kind == "COMPLEX_TO_FLOAT":
                    return (dt0,)
                if self._is_int_to_float and t0.is_floating_point():
                    return (dt0,)
        return tuple(self.owner.promote_dtypes(args))

    def dispatch_call(self, *args: Any, **kwargs: Any) -> Any:
        # ------------------------------------------------------------------
        # Tier 0: Ultra-thin contiguous 1D fast path (single-output common case)
        # ------------------------------------------------------------------
        if (
            self._enable_c1d
            and self._num_outputs == 1
            and len(args) == self._num_inputs
            and not (self.owner._capture_output_pool and self.owner._is_capturing())
        ):
            t0 = args[self._tensor_indices[0]]
            if (
                type(t0) is torch.Tensor
                and t0.is_contiguous()
                and t0.device.type not in ("cpu", "meta")
                and (t0.data_ptr() & 15) == 0
                and not t0.is_complex()
                and not t0.is_neg()
                and not t0.is_conj()
            ):
                numel = t0.numel()
                ndim = t0.ndim
                if 0 < numel <= _INT32_MAX and ndim >= 1:
                    all_ok = True
                    if len(self._tensor_indices) > 1:
                        t0_shape = t0.shape
                        t0_dev = t0.device
                        for idx in self._tensor_indices[1:]:
                            ti = args[idx]
                            if (
                                type(ti) is not torch.Tensor
                                or not ti.is_contiguous()
                                or ti.shape != t0_shape
                                or ti.device != t0_dev
                                or (ti.data_ptr() & 15) != 0
                                or ti.is_complex()
                                or ti.is_neg()
                                or ti.is_conj()
                            ):
                                all_ok = False
                                break
                    if all_ok:
                        stypes = self.validate_scalars(args)
                        if stypes is not None:
                            if not kwargs:
                                t0_dt = t0.dtype
                                if self._is_always_bool:
                                    return self.get_c1d(
                                        "alloc_like",
                                        ndim,
                                        stypes,
                                        out_dtypes=(torch.bool,),
                                    )(*args)
                                if not stypes and all(
                                    args[idx].dtype == t0_dt
                                    for idx in self._tensor_indices[1:]
                                ):
                                    if self._is_default_promo or (
                                        self._is_int_to_float and t0.is_floating_point()
                                    ):
                                        return self.get_c1d("alloc_like", ndim, stypes)(
                                            *args
                                        )
                                out_dt = self.owner.promote_dtypes(args)[0]
                                if out_dt == t0_dt:
                                    return self.get_c1d("alloc_like", ndim, stypes)(
                                        *args
                                    )
                                return self.get_c1d(
                                    "alloc_like", ndim, stypes, out_dtypes=(out_dt,)
                                )(*args)
                            elif len(kwargs) == 1:
                                out0 = kwargs.get("out0")
                                if out0 is t0:
                                    no_other = True
                                    for idx in self._tensor_indices[1:]:
                                        if is_storage_aliased(t0, args[idx]):
                                            no_other = False
                                            break
                                    if no_other:
                                        self.get_c1d("inplace_alias", ndim, stypes, 0)(
                                            *args
                                        )
                                        return t0
                                elif (
                                    type(out0) is torch.Tensor
                                    and out0.is_contiguous()
                                    and out0.shape == t0.shape
                                    and out0.device == t0.device
                                    and (out0.data_ptr() & 15) == 0
                                    and not out0.is_complex()
                                    and not out0.is_neg()
                                    and not out0.is_conj()
                                ):
                                    t_list = tuple(
                                        args[i] for i in self._tensor_indices
                                    )
                                    ok, alias_idx = self.resolve_alias(t_list, out0)
                                    if ok:
                                        if alias_idx is not None:
                                            self.get_c1d(
                                                "inplace_alias", ndim, stypes, alias_idx
                                            )(*args)
                                        else:
                                            self.get_c1d("external_out", ndim, stypes)(
                                                *args, out0
                                            )
                                        return out0

        # ------------------------------------------------------------------
        # General migrated ND / 0D / broadcast / multi-output Trident path
        # (pre-capture safety checks only; all layout/tile/grid inside @trident.jit)
        # ------------------------------------------------------------------
        if not self._tensor_indices:
            return self._fallback("no_tensor_inputs", args, kwargs)
        if len(args) != self._num_inputs:
            return self._fallback("arity_mismatch", args, kwargs)
        if self.owner._capture_output_pool and self.owner._is_capturing():
            return self._fallback("graph_capture_pool", args, kwargs)

        outs: Optional[Tuple[torch.Tensor, ...]] = None
        if kwargs:
            if not self._out_key_set.issuperset(kwargs):
                return self._fallback("unsupported_kwargs", args, kwargs)
            present = [kwargs.get(k) for k in self._out_keys]
            if any(o is not None for o in present):
                if any(o is None for o in present):
                    return self._fallback("partial_out_kwargs", args, kwargs)
                outs = tuple(present)  # type: ignore[arg-type]

        stypes = self.validate_scalars(args)
        if stypes is None:
            return self._fallback("unsupported_scalar", args, kwargs)

        t_list = tuple(args[i] for i in self._tensor_indices)
        t0 = t_list[0]
        if type(t0) is not torch.Tensor:
            return self._fallback("non_tensor_input", args, kwargs)
        dev0 = t0.device
        if dev0.type in ("cpu", "meta"):
            return self._fallback("unsupported_device", args, kwargs)

        max_nd = t0.ndim
        for ti in t_list:
            if (
                type(ti) is not torch.Tensor
                or ti.device != dev0
                or (ti.data_ptr() & 15) != 0
                or ti.is_complex()
                or ti.is_neg()
                or ti.is_conj()
            ):
                return self._fallback(
                    "unsupported_or_unaligned_input_tensor", args, kwargs
                )
            if ti.ndim > max_nd:
                max_nd = ti.ndim

        if max_nd > _MAX_TRIDENT_RANK:
            return self._fallback("rank_exceeds_limit", args, kwargs)

        in_ndims = tuple(ti.ndim for ti in t_list)
        in_dtypes = tuple(ti.dtype for ti in t_list)

        if outs is None:
            out_mode = "alloc_inside"
            alias_index: Optional[int] = None
            if self._num_outputs == 1:
                out_dtypes = self._fast_out_dtypes_single(t0, t_list, args, stypes)
            else:
                out_dtypes = tuple(self.owner.promote_dtypes(args))

            # Multi-output contiguous fast path (e.g., add_sub)
            if (
                self._enable_c1d
                and self._num_outputs > 1
                and max_nd >= 1
                and 0 < t0.numel() <= _INT32_MAX
                and t0.is_contiguous()
                and all(
                    ti.is_contiguous() and ti.shape == t0.shape for ti in t_list[1:]
                )
            ):
                return self.get_c1d(
                    "alloc_like", max_nd, stypes, out_dtypes=out_dtypes
                )(*args)

            # Verify shapes are broadcastable before capture so invalid shapes
            # raise the exact original ValueError outside Trident.
            if not is_broadcastable_shapes(t_list):
                return self._fallback("broadcast_error", args, kwargs)

            fn = self.get_nd(
                out_mode, alias_index, in_ndims, in_dtypes, out_dtypes, stypes
            )
            return fn(*args)

        # External out= / in-place validation before capture
        t0_shape = t0.shape
        same_shape = all(ti.shape == t0_shape for ti in t_list[1:])
        if same_shape:
            expected_shape = t0_shape
        else:
            try:
                expected_shape = tuple(broadcast_shapes([ti.shape for ti in t_list]))
            except Exception:
                return self._fallback("broadcast_error", args, kwargs)

        for ok_t in outs:
            if (
                type(ok_t) is not torch.Tensor
                or ok_t.device != dev0
                or ok_t.shape != expected_shape
                or (ok_t.data_ptr() & 15) != 0
                or ok_t.is_complex()
                or ok_t.is_neg()
                or ok_t.is_conj()
                or (
                    not ok_t.is_contiguous()
                    and has_internal_overlapping(ok_t) == MemOverlap.Yes
                )
            ):
                return self._fallback("unsupported_or_invalid_out", args, kwargs)

        if self._num_outputs == 1:
            ok, alias_index = self.resolve_alias(t_list, outs[0])
            if not ok:
                return self._fallback("aliased_out_storage", args, kwargs)
            out_mode = "inplace_alias" if alias_index is not None else "external_out"
        else:
            for i in range(self._num_outputs):
                oi = outs[i]
                for j in range(i + 1, self._num_outputs):
                    if is_storage_aliased(oi, outs[j]):
                        return self._fallback("aliased_multi_out", args, kwargs)
                for ti in t_list:
                    if is_storage_aliased(oi, ti):
                        return self._fallback("aliased_multi_out_in", args, kwargs)
            alias_index = None
            out_mode = "external_out"

        out_dtypes = tuple(ok_t.dtype for ok_t in outs)
        fn = self.get_nd(out_mode, alias_index, in_ndims, in_dtypes, out_dtypes, stypes)
        if out_mode == "inplace_alias":
            assert alias_index is not None
            fn(*args)
            return t_list[alias_index]
        fn(*args, *outs)
        return outs[0] if self._num_outputs == 1 else outs
