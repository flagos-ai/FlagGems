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

"""EVAS pointwise launch geometry, constexpr/stride lowering, and complex output allocation."""

import hashlib

import torch
import triton
import triton.language as tl

from flag_gems.utils import triton_lang_extension as ext

from .inference_views import materialize_detached_inference_view

_orig = None


@triton.jit
def _evas_program_id(axis: int) -> tl.tensor:
    return tl.program_id(axis).to(tl.int32)


@triton.jit
def _evas_num_programs(axis: int) -> tl.tensor:
    return tl.num_programs(axis).to(tl.int32)


def _coalesce(shape, strides):
    shape, strides = list(shape), [list(s) for s in strides]
    i = 0
    while i < len(shape) - 1:
        s0, s1 = shape[i], shape[i + 1]
        if not (s0 == 1 or s1 == 1 or all(st[i] == st[i + 1] * s1 for st in strides)):
            i += 1
            continue
        shape[i] = s0 * s1
        for st in strides:
            st[i] = st[i] if s1 == 1 else st[i + 1]
            del st[i + 1]
        del shape[i + 1]
    return tuple(shape), [tuple(s) for s in strides]


def _materialize_detached_inference(x, out_tensors):
    if isinstance(x, torch.Tensor) and all(x is not out for out in out_tensors):
        return materialize_detached_inference_view(x)
    return x


def prepare_args(self, *args, _skip_tensor_check=False, **kwargs):
    from flag_gems.utils.tensor_wrapper import StridedBuffer

    out_tensors = [
        v
        for k, v in kwargs.items()
        if k.startswith("out") and isinstance(v, torch.Tensor)
    ]
    args = tuple(_materialize_detached_inference(x, out_tensors) for x in args)
    ndim, args, kwargs = _orig(
        self, *args, _skip_tensor_check=_skip_tensor_check, **kwargs
    )
    bufs = [x for x in (*args, *kwargs.values()) if isinstance(x, StridedBuffer)]
    if len(bufs) < 1 or len(bufs[0].shape) < 2:
        return ndim, args, kwargs
    shape, strides = _coalesce(bufs[0].shape, [b.stride() for b in bufs])
    for b, st in zip(bufs, strides):
        b.shape, b._strides, b.ndim = shape, st, len(shape)
    return len(shape), args, kwargs


def _complex_elementwise(self, operands, others, result_dtype, kwargs):
    """Elementwise: view_as_real -> call real kernel -> view_as_complex."""
    real_tensors = {i: torch.view_as_real(t) for (i, t) in operands.items()}
    dtypes = [t.dtype for t in real_tensors.values()]
    common_dtype = dtypes[0]
    for d in dtypes[1:]:
        common_dtype = torch.promote_types(common_dtype, d)
    real_tensors = {i: t.to(common_dtype) for (i, t) in real_tensors.items()}
    new_args = self._merge_args(real_tensors, others)
    if "out0" not in kwargs:
        kwargs = dict(kwargs)
        shape = torch.broadcast_shapes(*(t.shape for t in real_tensors.values()))
        kwargs["out0"] = torch.empty(
            shape, dtype=common_dtype, device=next(iter(real_tensors.values())).device
        )
    out_real = self._call_real_impl(*new_args, **kwargs)
    return torch.view_as_complex(out_real.contiguous()).to(result_dtype)


def _install_codegen_patches():
    import importlib

    pd = importlib.import_module("flag_gems.utils.pointwise_dynamic")

    if getattr(pd.KernelGenerator, "_evas_codegen_patched", False):
        return

    def _evas_gen_signature(self, code, with_block_pointer=False):
        code.writeline(f"def {self.name}(")
        with code.indent():
            input_tensor_index = 0
            non_tensor_index = 0
            output_tensor_index = 0

            schema = self.fx
            for i in range(schema.num_inputs()):
                if schema.is_tensor(i):
                    code.writeline(
                        f"in{input_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                    )
                    input_tensor_index += 1
                else:
                    if i in self.fn.constexprs:
                        code.writeline(f"val{non_tensor_index}: tl.constexpr,")
                    elif schema.input_type(i) is not None:
                        code.writeline(
                            f"val{non_tensor_index}: {pd._type_name(schema.input_type(i))},"
                        )
                    else:
                        code.writeline(f"val{non_tensor_index},")
                    non_tensor_index += 1

            for i in range(schema.num_outputs()):
                code.writeline(
                    f"out{output_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                )
                output_tensor_index += 1

            ndim = self.ndim
            if ndim > 0:
                for i in range(schema.num_input_tensors()):
                    stride_args = pd._cs(
                        f"in{i}_stride{j}: tl.constexpr" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for in{i}")
                    if with_block_pointer:
                        stride_order_args = pd._cs(
                            f"in{i}_stride_order{j}: tl.constexpr" for j in range(ndim)
                        )
                        code.writeline(f"{stride_order_args}, # stride order for in{i}")

                for i in range(schema.num_output_tensors()):
                    stride_args = pd._cs(
                        f"out{i}_stride{j}: tl.constexpr" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for out{i}")
                    if with_block_pointer:
                        stride_order_args = pd._cs(
                            f"out{i}_stride_order{j}: tl.constexpr" for j in range(ndim)
                        )
                        code.writeline(
                            f"{stride_order_args}, # stride order for out{i}"
                        )

                task_space_args = pd._cs(f"s{i}" for i in range(ndim))
                code.writeline(f"{task_space_args}, # task_space")
                code.writeline("num_tasks,")

            if ndim > 0:
                code.writeline("tiles_per_cta: int,")
                tile_sizes = pd._cs(f"tile_size{i}: tl.constexpr" for i in range(ndim))
                code.writeline(f"{tile_sizes},")
                code.writeline("one_tile_per_cta: tl.constexpr,")
        code.writeline("):")

    def _evas_gen_signature_1d_tile(self, code):
        code.writeline(f"def {self.name}(")
        with code.indent():
            input_tensor_index = 0
            non_tensor_index = 0
            output_tensor_index = 0

            schema = self.fx
            for i in range(schema.num_inputs()):
                if schema.is_tensor(i):
                    code.writeline(
                        f"in{input_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                    )
                    input_tensor_index += 1
                else:
                    if i in self.fn.constexprs:
                        code.writeline(f"val{non_tensor_index}: tl.constexpr,")
                    elif schema.input_type(i) is not None:
                        code.writeline(
                            f"val{non_tensor_index}: {pd._type_name(schema.input_type(i))},"
                        )
                    else:
                        code.writeline(f"val{non_tensor_index},")
                    non_tensor_index += 1

            for i in range(schema.num_outputs()):
                code.writeline(
                    f"out{output_tensor_index}_ptr: tl.tensor, # of tl.pointer_type"
                )
                output_tensor_index += 1

            ndim = self.ndim
            if ndim > 0:
                # EVAS requires static strides to lower non-unit accesses accurately.
                for i in range(schema.num_input_tensors()):
                    stride_args = pd._cs(
                        f"in{i}_stride{j}: tl.constexpr" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for in{i}")

                for i in range(schema.num_output_tensors()):
                    stride_args = pd._cs(
                        f"out{i}_stride{j}: tl.constexpr" for j in range(ndim)
                    )
                    code.writeline(f"{stride_args}, # strides for out{i}")

                task_space_args = pd._cs(f"s{i}" for i in range(ndim))
                code.writeline(f"{task_space_args}, # task_space")
                code.writeline("num_tasks,")

            if ndim > 0:
                code.writeline("tiles_per_cta: int,")
                code.writeline("tile_size: tl.constexpr,")
                code.writeline("one_tile_per_cta: tl.constexpr,")
        code.writeline("):")

    def _evas_gen_decorators(self, code):
        code.writeline("@libentry()")
        non_specialize_arg_names = [
            f"val{self.fx.input_index(i)}"
            for i in range(self.fx.num_inputs())
            if not self.fx.is_tensor(i) and i not in self.fn.constexprs
        ]
        if non_specialize_arg_names:
            code.writeline(f"@triton.jit(do_not_specialize={non_specialize_arg_names})")
        else:
            code.writeline("@triton.jit")

    class _EvasInt32CodeProxy:
        def __init__(self, buf):
            self._buf = buf

        def writeline(self, line=""):
            line = line.replace("tl.program_id(0).to(tl.int64)", "tl.program_id(0)")
            line = line.replace("tl.num_programs(0).to(tl.int64)", "tl.num_programs(0)")
            return self._buf.writeline(line)

        def __getattr__(self, name):
            return getattr(self._buf, name)

    def _wrap_codegen(orig_fn):
        def _wrapped(self, code):
            orig_fn(self, _EvasInt32CodeProxy(code))
            return code

        return _wrapped

    pd.KernelGenerator.gen_decorators = _evas_gen_decorators
    pd.KernelGenerator.gen_signature = _evas_gen_signature
    pd.KernelGenerator.gen_signature_1d_tile = _evas_gen_signature_1d_tile
    pd.KernelGenerator.codegen_1d_tile = _wrap_codegen(
        pd.KernelGenerator.codegen_1d_tile
    )
    pd.KernelGenerator.codegen_nd_tile_with_bptr = _wrap_codegen(
        pd.KernelGenerator.codegen_nd_tile_with_bptr
    )
    pd.KernelGenerator.codegen_nd_tile_without_bptr = _wrap_codegen(
        pd.KernelGenerator.codegen_nd_tile_without_bptr
    )
    pd.KernelGenerator._evas_codegen_patched = True

    orig_compute_names = pd.PointwiseDynamicFunction._compute_kernel_names
    orig_instantiate = pd.PointwiseDynamicFunction.instantiate
    orig_get_kernel_info = pd.PointwiseDynamicFunction.get_kernel_info
    orig_materialize = pd.PointwiseDynamicFunction.materialize

    def _evas_cfg_hash(config):
        return hashlib.sha256(repr(config).encode()).hexdigest()[:12]

    def _evas_select_cache_bucket(fn_obj):
        cfg_hash = _evas_cfg_hash(fn_obj.config)
        buckets = getattr(fn_obj, "_evas_config_buckets", None)
        if buckets is None:
            buckets = {}
            fn_obj._evas_config_buckets = buckets
        slot = buckets.get(cfg_hash)
        if slot is None:
            slot = ({}, {}, {})
            buckets[cfg_hash] = slot
        (
            fn_obj.overloads,
            fn_obj._kernel_info_cache,
            fn_obj._materialization_cache,
        ) = slot

    def _evas_compute_kernel_names(self, ndim):
        kernel_name, wrapper_name, file_path = orig_compute_names(self, ndim)
        cfg_hash = _evas_cfg_hash(self.config)
        if file_path.endswith(".py") and f"_evas3_{cfg_hash}.py" not in file_path:
            file_path = file_path[:-3] + f"_evas3_{cfg_hash}.py"
        return kernel_name, wrapper_name, file_path

    def _evas_instantiate(self, ndim):
        _evas_select_cache_bucket(self)
        return orig_instantiate(self, ndim)

    def _evas_get_kernel_info(self, ndim):
        _evas_select_cache_bucket(self)
        return orig_get_kernel_info(self, ndim)

    def _evas_materialize(self, ndim):
        _evas_select_cache_bucket(self)
        return orig_materialize(self, ndim)

    pd.PointwiseDynamicFunction._compute_kernel_names = _evas_compute_kernel_names
    pd.PointwiseDynamicFunction.instantiate = _evas_instantiate
    pd.PointwiseDynamicFunction.get_kernel_info = _evas_get_kernel_info
    pd.PointwiseDynamicFunction.materialize = _evas_materialize


def install_dim_coalesce():
    global _orig
    from flag_gems.utils.pointwise_dynamic import PointwiseDynamicFunction

    PointwiseDynamicFunction._call_complex_elementwise = _complex_elementwise
    _install_codegen_patches()

    if PointwiseDynamicFunction.prepare_args is prepare_args:
        return
    _orig = PointwiseDynamicFunction.prepare_args
    PointwiseDynamicFunction.prepare_args = prepare_args
    ext.program_id = _evas_program_id
    ext.num_programs = _evas_num_programs
