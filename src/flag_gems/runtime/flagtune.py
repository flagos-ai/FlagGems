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

import os
import warnings
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType

USE_FLAGTUNE_ENV = "USE_FLAGTUNE"
USE_FLAGTUNE_COST_MODEL_ENV = "USE_FLAGTUNE_COST_MODEL"
FLAGTUNE_INCLUDE_ENV = "FLAGTUNE_INCLUDE"

_flagtune_op_registry = {}
_include_ops = None
_registry_revision = 0


def _flagtune_state_key():
    """Track inputs to mode selection without parsing them on each launch."""
    get = os.environ.get
    use_flagtune = get(USE_FLAGTUNE_ENV)
    if use_flagtune is not None and use_flagtune.strip() == "0":
        return (use_flagtune,)
    return (
        _registry_revision,
        _include_ops,
        use_flagtune,
        get(USE_FLAGTUNE_COST_MODEL_ENV),
        get(FLAGTUNE_INCLUDE_ENV),
    )


class TuningMode(str, Enum):
    """Runtime configuration-selection path for one LibTuner operator."""

    DEFAULT = "default"
    EXPANDED = "expanded"
    COST_MODEL = "cost_model"


class CostModelIntent(str, Enum):
    DISABLED = "disabled"
    AUTO = "auto"
    REQUIRED = "required"


def resolve_cost_model_intent(*, supports_cost_model=False):
    """Parse user intent without importing or probing the model runtime."""
    if _use_flagtune_setting_from_env() is False or not supports_cost_model:
        return CostModelIntent.DISABLED
    setting = _optional_binary_environment(USE_FLAGTUNE_COST_MODEL_ENV)
    if setting is False:
        return CostModelIntent.DISABLED
    return CostModelIntent.REQUIRED if setting else CostModelIntent.AUTO


@dataclass(frozen=True)
class FlagTuneOpSpec:
    name: str
    default_enabled: bool = False
    description: str = ""
    include_group: str | None = None


def _normalize_op_name(op_name):
    if not isinstance(op_name, str):
        raise TypeError("op_name must be a string")
    op_name = op_name.strip()
    if not op_name:
        raise ValueError("op_name must not be empty")
    return op_name


def register_flagtune_op(
    op_name,
    *,
    default=False,
    description="",
    include_group=None,
    replace=False,
):
    """Register a selector, optionally enabled by explicitly including its group.

    Register the group first. Each member can also be selected individually.
    """
    global _registry_revision
    name = _normalize_op_name(op_name)
    if include_group is not None:
        include_group = _normalize_op_name(include_group)
        if include_group not in _flagtune_op_registry:
            raise ValueError(f"Unknown FlagTune include group {include_group!r}")
    spec = FlagTuneOpSpec(
        name=name,
        default_enabled=bool(default),
        description=str(description or ""),
        include_group=include_group,
    )

    existing = _flagtune_op_registry.get(name)
    if existing is not None and not replace:
        if existing == spec:
            return existing
        raise ValueError(f"FlagTune op {name!r} is already registered")

    _flagtune_op_registry[name] = spec
    _registry_revision += 1
    return spec


def get_flagtune_registry():
    return MappingProxyType(dict(_flagtune_op_registry))


def get_supported_flagtune_ops():
    return frozenset(_flagtune_op_registry)


def get_default_flagtune_include():
    return frozenset(
        name for name, spec in _flagtune_op_registry.items() if spec.default_enabled
    )


def _split_include(include):
    if include is None:
        return get_default_flagtune_include()
    if isinstance(include, str):
        include = include.replace(";", ",").split(",")

    try:
        ops = [str(op).strip() for op in include]
    except TypeError as err:
        raise TypeError(
            "include must be a comma-separated string or an iterable"
        ) from err

    return frozenset(op for op in ops if op)


def _normalize_include(include):
    ops = _split_include(include)
    supported_ops = get_supported_flagtune_ops()
    unsupported = sorted(ops - supported_ops)
    if unsupported:
        supported = ", ".join(sorted(supported_ops)) or "<none>"
        raise ValueError(
            f"Unsupported flagtune op(s): {', '.join(unsupported)}. "
            f"Supported ops: {supported}"
        )
    return ops


def _optional_binary_environment(name):
    """Return an optional 0/1 environment setting with strict validation."""
    value = os.environ.get(name)
    if value is None:
        return None
    value = value.strip()
    if value not in {"0", "1"}:
        raise ValueError(f"{name} must be 0 or 1 when set")
    return value == "1"


def _use_flagtune_setting_from_env():
    """Return whether FlagTune is explicitly disabled or enabled."""
    return _optional_binary_environment(USE_FLAGTUNE_ENV)


def flagtune(include=None):
    """Enable runtime FlagTune for selected operators.

    Passing include=None enables the registry's default operators. Passing a
    string or iterable selects registered operators for capability-appropriate
    tuning: Expanded for an unadapted operator and Cost Model for an adapted
    operator. Including a group also selects its registered kernel selectors.
    This API only updates the explicit include list; setting
    ``USE_FLAGTUNE=1`` enables every registered FlagTune operator.
    """
    global _include_ops
    _include_ops = _normalize_include(include)
    os.environ[FLAGTUNE_INCLUDE_ENV] = ",".join(sorted(_include_ops))


def _include_from_env():
    include = os.environ.get(FLAGTUNE_INCLUDE_ENV)
    if include is None:
        return frozenset()
    try:
        return _normalize_include(include)
    except (TypeError, ValueError) as err:
        warnings.warn(f"Invalid FlagGems FlagTune include list: {err}")
        return frozenset()


def get_flagtune_include():
    if _include_ops is not None:
        return _include_ops
    return _include_from_env()


def resolve_tuning_mode(op_name, *, supports_cost_model=False):
    """Resolve Default, Expanded, or Cost Model tuning for one operator.

    ``USE_FLAGTUNE=0`` selects the default config space. ``USE_FLAGTUNE=1``
    enables Expanded tuning for an unadapted operator and Cost Model tuning for
    an adapted operator. With neither switch set, unadapted operators default to
    Default and adapted operators default to Cost Model. ``FLAGTUNE_INCLUDE``
    applies the same capability-based selection to individual operators. An
    adapted operator uses Expanded only when ``USE_FLAGTUNE_COST_MODEL=0``. If
    a model cannot be loaded, the policy handles AUTO fallback. Mode resolution
    is deliberately independent of device discovery and model availability.
    """
    try:
        name = _normalize_op_name(op_name)
    except (TypeError, ValueError):
        return TuningMode.DEFAULT

    use_flagtune_setting = _use_flagtune_setting_from_env()
    if use_flagtune_setting is False:
        return TuningMode.DEFAULT

    if supports_cost_model:
        intent = resolve_cost_model_intent(supports_cost_model=True)
        if intent is CostModelIntent.DISABLED:
            return TuningMode.EXPANDED
        return TuningMode.COST_MODEL
    if use_flagtune_setting is True:
        return TuningMode.EXPANDED
    include = get_flagtune_include()
    spec = _flagtune_op_registry.get(name)
    if name in include or (spec is not None and spec.include_group in include):
        return TuningMode.EXPANDED
    return TuningMode.DEFAULT


def flagtune_enabled(op_name):
    if op_name not in get_supported_flagtune_ops():
        return False
    return (
        resolve_tuning_mode(op_name, supports_cost_model=False) is TuningMode.EXPANDED
    )


register_flagtune_op("mm", default=False, description="matrix multiplication")
register_flagtune_op(
    "mm_w8a8_fp8", default=False, description="FP8 W8A8 matrix multiplication"
)
register_flagtune_op("bmm", default=False, description="batched matrix multiplication")
register_flagtune_op("router_gemm", default=False, description="MoE router GEMM")
register_flagtune_op("mv", default=False, description="matrix-vector multiplication")
register_flagtune_op(
    "mv_row",
    default=False,
    include_group="mv",
    description="matrix-vector multiplication over a row-major matrix",
)
register_flagtune_op(
    "mv_column",
    default=False,
    include_group="mv",
    description="matrix-vector multiplication over a column-major matrix",
)
register_flagtune_op(
    "mv_reduce",
    default=False,
    include_group="mv",
    description="split-K partial reduction for matrix-vector multiplication",
)
register_flagtune_op(
    "addmm",
    default=False,
    description="matrix multiplication with bias",
)
register_flagtune_op(
    "baddbmm",
    default=False,
    description="batched matrix multiplication with bias",
)
register_flagtune_op(
    "fused_marlin_moe_w4a16_int4",
    default=False,
    description="W4A16 INT4 fused Marlin MoE GEMM",
)
register_flagtune_op(
    "fused_marlin_moe_w4a16_int4_gemm_silu",
    default=False,
    description="W4A16 INT4 fused Marlin MoE GEMM with SiLU",
)
register_flagtune_op(
    "fused_marlin_moe_w4a16_mxfp4",
    default=False,
    description="MXFP4 fused Marlin MoE GEMM",
)
register_flagtune_op(
    "fused_marlin_moe_w4a16_mxfp4_gemm_silu",
    default=False,
    description="MXFP4 fused Marlin MoE GEMM with SiLU",
)
register_flagtune_op(
    "mul",
    default=False,
    description="elementwise multiplication",
)
register_flagtune_op(
    "compute_global_topk_indices_and_lens",
    default=False,
    description="DeepSeekV4 global top-k index conversion and length computation",
)
register_flagtune_op(
    "w8a8_block_fp8_matmul",
    default=False,
    description="W8A8 block FP8 matrix multiplication",
)
register_flagtune_op(
    "w8a8_block_fp8_bmm",
    default=False,
    description="W8A8 block FP8 batched matrix multiplication",
)

__all__ = [
    "FLAGTUNE_INCLUDE_ENV",
    "FlagTuneOpSpec",
    "TuningMode",
    "USE_FLAGTUNE_COST_MODEL_ENV",
    "USE_FLAGTUNE_ENV",
    "flagtune",
    "flagtune_enabled",
    "get_default_flagtune_include",
    "get_flagtune_include",
    "get_flagtune_registry",
    "get_supported_flagtune_ops",
    "register_flagtune_op",
    "resolve_tuning_mode",
]
