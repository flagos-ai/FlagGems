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

"""Regression coverage for operator-name based pytest test discovery."""

import ast
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.ci_checks.check_operator_markers import (  # noqa: E402
    build_marker_index,
    expected_marker,
)

OPERATOR_DISCOVERY_NAMES = (
    "_assert_async",
    "_efficient_attention_forward",
    "_fft_c2r",
    "_fft_r2c",
    "add",
    "apply_repetition_penalties",
    "bitwise_and",
    "bitwise_and_",
    "bitwise_or",
    "bitwise_or_",
    "bitwise_xor",
    "bitwise_xor_",
    "cross_entropy_loss",
    "cutlass_scaled_mm",
    "diagonal",
    "div",
    "div_",
    "fill",
    "fill_",
    "float_power",
    "floor_divide",
    "floor_divide_",
    "fmod",
    "foreach_add",
    "foreach_add_",
    "foreach_addcdiv",
    "foreach_addcdiv_",
    "foreach_addcmul",
    "foreach_addcmul_",
    "foreach_clamp_max",
    "foreach_clamp_max_",
    "foreach_clamp_min",
    "foreach_clamp_min_",
    "foreach_div",
    "foreach_div_",
    "foreach_lerp",
    "foreach_lerp_",
    "foreach_maximum",
    "foreach_maximum_",
    "foreach_minimum",
    "foreach_minimum_",
    "foreach_mul",
    "foreach_mul_",
    "foreach_norm",
    "foreach_pow",
    "foreach_pow_",
    "foreach_sub",
    "foreach_sub_",
    "get_scheduler_metadata",
    "grouped_topk",
    "gt_",
    "iand",
    "ior",
    "lerp",
    "lerp_",
    "max_pool2d",
    "moe_align_block_size",
    "nll_loss",
    "nll_loss_nd",
    "normal",
    "normal_",
    "or",
    "per_token_group_quant_fp8",
    "pow",
    "pow_",
    "remainder_",
    "repeat_interleave",
    "rshift",
    "rsub",
    "scaled_dot_product_attention",
    "scatter",
    "scatter_",
    "silu_and_mul",
    "skip_layer_norm",
    "sort",
    "topk_softmax",
    "unique",
    "upsample_bicubic2d",
    "where",
)

MARKER_INDEX = build_marker_index(ROOT / "tests")
for marker, files in build_marker_index(ROOT / "tests" / "deprecated").items():
    MARKER_INDEX.setdefault(marker, []).extend(files)

BENCHMARK_MARKER_INDEX = build_marker_index(ROOT / "benchmark")
for marker, files in build_marker_index(ROOT / "benchmark" / "deprecated").items():
    BENCHMARK_MARKER_INDEX.setdefault(marker, []).extend(files)


def _load_operator_ids():
    ids = set()
    for yaml_name in ("operators.yaml", "deprecated_operators.yaml"):
        data = yaml.safe_load((ROOT / "conf" / yaml_name).read_text())
        ids.update(op["id"] for op in data.get("ops", []) if "id" in op)
    return ids


ALL_OP_IDS = _load_operator_ids()


# ``or`` is a Python keyword, so its overload tests use the concrete
# ``or_tensor`` / ``or_scalar`` markers and getattr(pytest.mark, "or") cannot be
# expressed as a Python attribute; pytest's -m parser also rejects the bare
# keyword.  Treat the overload markers as covering the operator family.
KEYWORD_MARKER_ALIASES = {
    "or": ("or_tensor", "or_scalar"),
}

# Marker-selected benchmarks are keyed by their latency record's op_name, and
# tools/run_tests.py looks that key up by the operator id.  For these private
# ATen entries the op_name must keep the leading underscore instead of dropping
# it from the marker name.
UNDERSCORE_BENCHMARK_OP_NAMES = {
    "underscore_assert_async": "_assert_async",
    "efficient_attention_forward": "_efficient_attention_forward",
    "fft_c2r": "_fft_c2r",
    "fft_r2c": "_fft_r2c",
}


def _benchmark_op_names_by_marker():
    """Map benchmark marker names to op_name literals used by their tests."""
    result = {marker: set() for marker in UNDERSCORE_BENCHMARK_OP_NAMES}
    for folder in (ROOT / "benchmark", ROOT / "benchmark" / "deprecated"):
        for filepath in folder.glob("test_*.py"):
            try:
                tree = ast.parse(filepath.read_text())
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                markers = {
                    decorator.attr
                    for decorator in node.decorator_list
                    if isinstance(decorator, ast.Attribute)
                    and isinstance(decorator.value, ast.Attribute)
                    and decorator.value.attr == "mark"
                }
                op_names = {
                    keyword.value.value
                    for call in ast.walk(node)
                    if isinstance(call, ast.Call)
                    for keyword in call.keywords
                    if keyword.arg == "op_name"
                    and isinstance(keyword.value, ast.Constant)
                    and isinstance(keyword.value.value, str)
                }
                for marker in markers & result.keys():
                    result[marker].update(op_names)
    return result


@pytest.mark.parametrize(
    "marker,expected_op_name",
    sorted(UNDERSCORE_BENCHMARK_OP_NAMES.items()),
)
def test_benchmark_op_name_keeps_leading_underscore(marker, expected_op_name):
    actual = _benchmark_op_names_by_marker()[marker]
    assert expected_op_name in actual, (
        f"benchmark marker {marker} must record op_name={expected_op_name!r}; "
        f"found {sorted(actual)}"
    )


@pytest.mark.parametrize("op_name", OPERATOR_DISCOVERY_NAMES)
def test_operator_name_selects_tests(op_name):
    markers = KEYWORD_MARKER_ALIASES.get(
        op_name, (expected_marker(op_name, ALL_OP_IDS),)
    )
    for suite, index in (
        ("tests", MARKER_INDEX),
        ("benchmark", BENCHMARK_MARKER_INDEX),
    ):
        missing = [marker for marker in markers if marker not in index]
        assert not missing, (
            f"{op_name}: pytest -m {markers[0]} would collect no {suite}; "
            f"add this marker to an existing operator {suite.rstrip('s')}"
        )
