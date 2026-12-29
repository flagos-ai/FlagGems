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

"""Generate the gfx938 LibTritonJIT kernels and dispatch table without a GPU."""

import ast
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

from policy import load, select

_FIELDS = (
    "FAMILY",
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "GROUP_M",
    "SPLIT_K",
    "num_warps",
    "num_stages",
)
_IMPORTS = """import triton
import triton.language as tl
import triton.experimental.tle.language as tle
from triton.language.extra.hip import libdevice as hcu_libdevice
"""


class _Record:
    def __getitem__(self, grid):
        return lambda *args, **kwargs: (args, kwargs)


def _plans(root, op, asm):
    """Replace the large string arguments by the index of their emitter inputs."""
    names = [arg.arg for arg in asm.args.args[6:]]
    defaults = dict(
        zip(names[-len(asm.args.defaults) :], map(ast.literal_eval, asm.args.defaults))
    )
    op._asm_gemm = _Record()
    templates = {}
    recipes = []
    projections = {}
    configs = {}
    intervals = []
    for m, n, k, cfg in select(root):
        projection = projections.setdefault((n, k), len(projections))
        values = tuple(cfg[key] for key in _FIELDS)
        family, bm, bn, _, _, sk, waves, stages = values
        recipe = -1
        if family >= op._Algorithm.DIRECT_LDS:
            plan = op._plan(family, bm, bn, cfg.get("LONG_K", 0))
            wb = bool(cfg.get("CACHE_WRITEBACK", 0))
            a, b = SimpleNamespace(shape=(m, k)), SimpleNamespace(shape=(k, n))
            args, kwargs = op._asm_launch(a, b, None, None, None, plan, wb)
            if (kwargs["num_warps"], kwargs["num_stages"]) != (
                waves,
                stages,
            ) or sk != 1:
                raise ValueError(f"Unexpected wave options for {(m,n,k)}")
            params = {**defaults, **kwargs, **dict(zip(names, args[6:]))}
            constants = tuple(params[name] for name in names)
            recipe = templates.setdefault(constants, len(templates))
            if recipe == len(recipes):
                # Only decode uses the exact row count inside assembly text.
                tile = (family, bm, bn, plan.long_k)
                store = plan.compiler_store(m, n, k, wb)
                recipes.append(
                    (
                        m if plan.small_m else None,
                        n,
                        k,
                        tile,
                        wb,
                        store,
                        bool(m % bm),
                        constants[len(args) - 6 :],
                    )
                )
        elif family == op._Algorithm.BUFFERED:
            if cfg["BUFFER_MODE"] != 1:
                raise ValueError("The C++ launcher requires sync buffering")
        elif family == op._Algorithm.INDEXER:
            if op._index_options(cfg) != (cfg["LOOP_UNROLL"], 0, 0, 0, 1, 1, 1):
                raise ValueError("Unsupported indexer options")
        elif family == op._Algorithm.DEFAULT and op._use_stream(m, n, k):
            raise ValueError("Stream-K is outside the built-in JIT policy")
        config = configs.setdefault(
            (*values, cfg.get("LOOP_UNROLL", 0), recipe), len(configs)
        )
        if intervals and intervals[-1][0] == projection and intervals[-1][2] == config:
            intervals.pop()
        intervals.append((projection, m, config))
    return projections, configs, intervals, templates, recipes


def _array(kind, name, rows):
    text = "".join("  {" + ", ".join(map(str, row)) + "},\n" for row in rows)
    return f"constexpr {kind} {name}[] = {{\n{text}}};\n"


def generate(root, out):
    op = load(root)
    source = Path(op.__file__).read_text(encoding="utf-8")
    lines = source.splitlines()
    nodes = ast.parse(source).body
    defs = {node.name: node for node in nodes if hasattr(node, "name")}
    asm = defs["_asm_gemm"]
    projections, configs, intervals, templates, recipes = _plans(root, op, asm)

    def extract(node):
        decorators = getattr(node, "decorator_list", ())
        start = decorators[0].lineno if decorators else node.lineno
        body = lines[start - 1 : node.end_lineno]
        if node == defs["_Plan"]:
            # Store decisions are already in recipes. Omit the host-only YAML check.
            store = next(
                n for n in node.body if getattr(n, "name", "") == "compiler_store"
            )
            del body[store.lineno - start : store.end_lineno - start + 1]
        return "\n".join(body) + "\n"

    # Ship just the emitter and its integer inputs, without importing FlagGems
    # or requiring the original YAML files in a compiler subprocess.
    emitter = """import re
from enum import IntEnum
from functools import lru_cache
from typing import NamedTuple
"""
    emitter += "\n".join(
        extract(node)
        for node in nodes
        if getattr(node, "name", "") in ("_Algorithm", "_Plan", "_plan")
        or (
            defs["_ws_advance"].lineno
            <= node.lineno
            <= defs["_build_asm_constraints"].lineno
            and node != defs["_asm_program"]
        )
    )
    emitter += f"\n_RECIPES = {recipes!r}\n" + """
@lru_cache(maxsize=1)
def _fields(index):
    m, n, k, tile, wb, store, tail, extra = _RECIPES[index]
    asm, con, abi = _asm_template(m, n, k, _plan(*tile), wb, store, tail)
    return (asm, con, *abi, *extra)
"""
    host = {"triton": op.triton}
    exec(emitter, host)
    for constants, index in templates.items():
        if host["_fields"](index) != constants:
            raise ValueError(f"Assembly or ABI mismatch for template {index}")

    # Triton cannot see Python emitter dependencies in a constexpr function.
    # Include their digest directly in the kernel source used for its cache key.
    digest = hashlib.sha256(emitter.encode()).hexdigest()
    kernels = _IMPORTS + emitter + """
@triton.constexpr_function
def _field(index, slot):
    # Resolve in this file's namespace at constexpr evaluation. FlagTree 3.6
    # rejects a direct reference to a Python lru_cache wrapper during its
    # dependency scan. The kernel digest below covers the emitter and recipes.
    return globals()["_fields"](index)[slot]

"""
    kernels += "\n".join(
        extract(node)
        for node in nodes
        if isinstance(node, ast.FunctionDef)
        and (
            node.name
            in (
                "_buffered_gemm",
                "_mm_w8a8_fp8_kernel",
                "_splitk_kernel",
                "_splitk_reduce",
            )
            or defs["_pack_output_vector"].lineno <= node.lineno < asm.lineno
        )
    )
    kernels += "\n".join(
        lines[asm.decorator_list[0].lineno - 1 : asm.args.args[6].lineno - 1]
    )
    kernels += (
        f'\n    TEMPLATE: tl.constexpr,\n):\n    version: tl.constexpr = "{digest}"\n'
    )
    for index, arg in enumerate(asm.args.args[6:]):
        kernels += f"    {arg.arg}: tl.constexpr = _field(TEMPLATE, {index})\n"
    kernels += "\n".join(lines[asm.body[0].lineno - 1 : asm.end_lineno]) + "\n"
    compile(kernels, "hygon_fp8_kernels.py", "exec")
    dispatch = _array("Projection", "projections", projections)
    dispatch += _array("Config", "configs", configs)
    dispatch += _array("Interval", "intervals", intervals)
    out.mkdir(parents=True, exist_ok=True)
    (out / "hygon_fp8_kernels.py").write_text(kernels, encoding="utf-8")
    (out / "hygon_fp8_dispatch.inc").write_text(dispatch, encoding="utf-8")
    print(
        f"gfx938 FP8: {len(projections)} projections, {len(configs)} configs, "
        f"{len(intervals)} intervals, {len(recipes)} assembly templates"
    )


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[2], Path(sys.argv[1]))
