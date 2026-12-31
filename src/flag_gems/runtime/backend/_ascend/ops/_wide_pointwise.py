# Copyright 2026, The FlagOS Contributors.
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

"""Wider pointwise tiles for Ascend's light-weight streaming operators.

The shared Ascend ``CodeGenConfig`` keeps ``max_tile_size=512``: heavy
kernels (erf, exp, lgamma, the special functions...) nearly fill the 192 KiB
unified buffer at that tile once automatic multi-buffering is on, so the
default has to stay small for them.

Kernels whose body is a single compare, a logical op or one select have no
such pressure.  At 512 elements per CTA they leave the vector pipe underfed:
on 4096x4096 float32 they land at 0.30-0.60x of ATen, while a 4096-element
tile reaches the memory-bandwidth ceiling (0.9-1.2x).  This module rebinds the
config of the ops that were verified to compile and stay inside UB at the
wider tile for every dtype they accept.  The shared default is left untouched
for everything else.

Each entry is a generic ``PointwiseDynamicFunction`` created by
``flag_gems.ops.<module>``.  Its public wrapper resolves the module attribute
on every call, so replacing ``kernel.config`` before the first launch is
enough; any overload materialised under the old config is dropped so the next
launch regenerates with the new tile.

A backend override replaces the public ``flag_gems.<op>`` entry point, not the
generic module's kernel, so an op that Ascend overrides with its own kernel
(``less_equal``, ``logical_xor_``, ``log1p``, ``ge_scalar``, ``exp_out``, ...)
is skipped: widening its generic kernel would only touch dead code.  The skip
is decided from the same override set the backend registers (the ops package
``__all__``), not from a hand-maintained list.
"""

import importlib
from dataclasses import replace

WIDE_TILE = 4096

# ``flag_gems.ops.<module>`` -> the kernel attributes that get the wider tile.
_WIDE_POINTWISE_OPS = {
    # comparisons (dp: fp16/bf16/fp32/fp64/int8/uint8/int16/int32/int64/bool)
    "eq": ("eq_func", "eq_func_scalar"),
    "ge": ("ge_func", "ge_func_scalar"),
    "gt": ("gt_func", "gt_func_scalar"),
    "ne": ("ne_func", "ne_func_scalar"),
    "lt": ("lt_func", "lt_func_scalar"),
    "le": ("le_func", "le_func_scalar"),
    "greater": ("greater_func", "greater_func_scalar"),
    # predicates and logical ops
    "isnan": ("isnan_func",),
    "isinf": ("isinf_func",),
    "isneginf": ("isneginf_func",),
    "logical_and": ("logical_and_func", "logical_and_func_"),
    "logical_or": ("logical_or_func",),
    "logical_xor": ("logical_xor_func",),
    # selects and simple unary
    "relu": ("relu_forward", "_relu_backward_func"),
    "abs": ("abs_func",),
    "neg": ("neg_func",),
    "ceil": ("ceil_func",),
    "signbit": ("signbit_func",),
    "minimum": ("minimum_kernel",),
    "maximum": ("maximum_kernel", "maximum_kernel_tensor_scalar"),
    # elementary pointwise math
    "exp": ("exp_func",),
    "exp2": ("exp2_func",),
    "expm1": ("expm1_func",),
    "log": ("log_func",),
    "logaddexp": ("logaddexp_func",),
    "sqrt": ("sqrt_func",),
    "rsqrt": ("rsqrt_func",),
    "square": ("square_func", "square_func_hp"),
    "reciprocal": ("reciprocal_func",),
    "sigmoid": ("sigmoid_forward", "sigmoid_backward_kernel"),
    "tanh": ("tanh_kernel", "tanh_backward_kernel"),
    "erf": ("erf_func",),
    "sin": ("sin_func",),
    "cos": ("cos_func",),
    "elu": ("elu_forward_kernel",),
    "celu": ("celu_forward_kernel",),
    "asinh": ("asinh_func",),
    "atanh": ("atanh_func",),
    "copysign": ("copysign_func",),
    # heaviside stays on the shared 512 default: at the wide tile the int8
    # rank-2 kernels with a row/col-broadcast values operand fail BiShengHIR
    # compilation with "ub overflow" (test_heaviside_byte_broadcast_big,
    # PR #12905), so the all-dtype compile precondition for this list does
    # not hold for it.
}


def _widen(kernel, tile):
    """Give ``kernel`` a wider tile unless it already has one that wide."""
    if getattr(kernel, "_ascend_wide_tile", None) == tile:
        return
    if kernel.config.max_tile_size >= tile:
        return
    kernel.config = replace(kernel.config, max_tile_size=tile)
    # Anything materialised under the old config must be regenerated.
    kernel.overloads = {}
    kernel._kernel_info_cache = {}
    kernel._materialization_cache = {}
    kernel._ascend_wide_tile = tile


def _overridden_names():
    """Names the Ascend ops package exports as its own overrides.

    ``SpecOpRegistrar`` binds these onto ``flag_gems`` (and the package
    ``__all__`` is what it reads), so any ``flag_gems.<name>`` whose module is
    not ``flag_gems.ops.<name>`` is an Ascend implementation.
    """
    package = importlib.import_module(__package__)
    return set(getattr(package, "__all__", ()) or ())


def apply():
    """Rebind the config of every kernel listed above to ``WIDE_TILE``."""
    overridden = _overridden_names()
    for module_name, attrs in _WIDE_POINTWISE_OPS.items():
        if module_name in overridden:
            # Ascend serves this op from its own kernel; the generic one is dead.
            continue
        try:
            module = importlib.import_module(f"flag_gems.ops.{module_name}")
        except ImportError:
            # Operator not loaded on this build; nothing to widen.
            continue
        for attr in attrs:
            kernel = getattr(module, attr, None)
            if kernel is None:
                continue
            _widen(kernel, WIDE_TILE)
