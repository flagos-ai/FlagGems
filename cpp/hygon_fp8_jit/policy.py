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

"""Replay the gfx938 FP8 host policy at build time without initializing a driver."""

import ast
import re
from copy import deepcopy
from enum import IntEnum
from functools import lru_cache
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import NamedTuple

import yaml

_COMPUTE_UNITS = 64


class _Config(NamedTuple):
    kwargs: dict
    num_warps: int
    num_stages: int

    def all_kwargs(self):
        return dict(
            self.kwargs,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            num_ctas=1,
        )


def _expand(rules):
    configs = []
    for rule in rules:
        params = rule["param_map"]
        meta = params["META"]
        axes = [*meta.values(), params["num_warps"], params["num_stages"]]
        for values in product(*(rule[key] for key in axes)):
            configs.append(_Config(dict(zip(meta, values[:-2])), *values[-2:]))
    return configs


def _host_code(path, supplied):
    # Importing flag_gems registers operators and initializes the runtime. Keep
    # just the host definitions reachable from the selector and launch planner.
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    definitions = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            definitions[node.targets[0].id] = node
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            if not any(
                isinstance(ref, ast.Attribute) and ref.attr == "jit"
                for decorator in node.decorator_list
                for ref in ast.walk(decorator)
            ):
                definitions[node.name] = node
    pending = {
        "_shape_groups",
        "_tuned",
        "_extra_configs",
        "_prune",
        "_inference_config",
        "_pipeline",
        "_gfx938_rules",
    }
    needed = set()
    while pending:
        name = pending.pop()
        if name in supplied or name not in definitions or definitions[name] in needed:
            continue
        node = definitions[name]
        needed.add(node)
        pending.update(ref.id for ref in ast.walk(node) if isinstance(ref, ast.Name))
    tree.body = [node for node in tree.body if node in needed]
    return compile(tree, str(path), "exec")


def load(root):
    """Return a fresh host namespace. The caller installs kernel launch recorders."""
    backend = Path(root) / "src/flag_gems/runtime/backend/_hygon"
    path = backend / "ops/mm_w8a8_fp8.py"
    rules = yaml.safe_load((backend / "tune_configs.yaml").read_text(encoding="utf-8"))
    op = ModuleType("hygon_fp8_host_policy")
    device = SimpleNamespace(multi_processor_count=_COMPUTE_UNITS)
    vars(op).update(
        __file__=str(path),
        Path=Path,
        NamedTuple=NamedTuple,
        IntEnum=IntEnum,
        re=re,
        yaml=yaml,
        lru_cache=lru_cache,
        deepcopy=deepcopy,
        runtime=SimpleNamespace(get_tuned_config=lambda name: _expand(rules[name])),
        torch=SimpleNamespace(
            cuda=SimpleNamespace(get_device_properties=lambda _: device)
        ),
        triton=SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            next_power_of_2=lambda x: 1 << (x - 1).bit_length(),
            knobs=SimpleNamespace(hcu=SimpleNamespace(use_async_copy=False)),
        ),
        # Fixed inference contract. The C++ entry checks actual tensors at runtime.
        # Only sync buffering is required. The launcher forwards the wave options.
        _asm_eligible=lambda *args: True,
        _wide_enabled=lambda: True,
        _supports_buffer_mode=lambda: False,
        _supports_asm_launch=lambda waves: waves in (10, 12),
    )
    exec(_host_code(path, vars(op)), vars(op))
    return op


def select(root):
    """Yield (M, N, K, config) in projection and then row order."""
    op = load(root)
    generic = op._tuned("mm_w8a8_fp8")

    @lru_cache(maxsize=None)
    def candidates(families, buffered):
        configs = [*generic, *op._extra_configs(families, buffered)]
        # Match the per-search-space padding in _PipelineTuner. An explicit
        # zero and an omitted optional constexpr can have different ABIs.
        fields = sorted(set().union(*(cfg.kwargs for cfg in configs)))
        defaults = dict.fromkeys(fields, 0)
        defaults["GROUP_M"] = 1
        return [cfg._replace(kwargs={**defaults, **cfg.kwargs}) for cfg in configs]

    tensors = dict.fromkeys(("A", "B", "SA", "SB", "C"), SimpleNamespace(device=0))
    _, ranges = op._gfx938_rules()
    for n, k in sorted(ranges):
        for m in range(1, 1025):
            configs = candidates(*op._shape_groups(m, n, k))
            legal = op._prune(configs, dict(tensors, M=m, N=n, K=k))
            cfg, _ = op._inference_config(legal, m, n, k, True, _COMPUTE_UNITS, None, 0)
            yield m, n, k, cfg.all_kwargs()
