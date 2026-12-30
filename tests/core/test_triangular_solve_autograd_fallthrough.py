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

"""Regression tests for triangular_solve autograd fallthrough handling.

``aten::triangular_solve`` is ``CompositeExplicitAutograd``. The generic
FlagGems wrapper and the Enflame/Kunlunxin overrides attach their own
``autograd.Function`` node, whereas the Ascend, Hygon, Iluvatar, MetaX,
MThreads, and THead overrides are forward-only. Binding
``_ops.triangular_solve`` in ``_FULL_CONFIG`` and marking the autograd-capable
wrappers with ``attaches_autograd = True`` lets ``GeneralOpRegistrar`` keep the
fallthrough only when the selected implementation builds its own gradient node.
"""

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INIT_PATH = REPO_ROOT / "src" / "flag_gems" / "__init__.py"

AUTOGRAD_IMPLS = [
    "src/flag_gems/ops/triangular_solve.py",
    "src/flag_gems/runtime/backend/_enflame/gcu400/ops/triangular_solve.py",
    "src/flag_gems/runtime/backend/_kunlunxin/ops/triangular_solve.py",
]

FORWARD_ONLY_IMPLS = [
    "src/flag_gems/runtime/backend/_ascend/ops/triangular_solve.py",
    "src/flag_gems/runtime/backend/_hygon/ops/triangular_solve.py",
    "src/flag_gems/runtime/backend/_iluvatar/ops/triangular_solve.py",
    "src/flag_gems/runtime/backend/_metax/ops/triangular_solve.py",
    "src/flag_gems/runtime/backend/_mthreads/ops/triangular_solve.py",
    "src/flag_gems/runtime/backend/_thead/ops/triangular_solve.py",
]


def _sets_attaches_autograd(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "triangular_solve"
                and target.attr == "attaches_autograd"
                and isinstance(node.value, ast.Constant)
                and node.value.value is True
            ):
                return True
    return False


@pytest.mark.parametrize("rel_path", AUTOGRAD_IMPLS)
def test_autograd_triangular_solve_impls_declare_marker(rel_path):
    assert _sets_attaches_autograd(REPO_ROOT / rel_path)


@pytest.mark.parametrize("rel_path", FORWARD_ONLY_IMPLS)
def test_forward_only_triangular_solve_impls_omit_marker(rel_path):
    assert not _sets_attaches_autograd(REPO_ROOT / rel_path)


def test_full_config_binds_generic_triangular_solve():
    tree = ast.parse(INIT_PATH.read_text(encoding="utf-8"), filename=str(INIT_PATH))
    matched = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Tuple) and len(node.elts) == 4:
            key_node, fn_node = node.elts[0], node.elts[1]
            if (
                isinstance(key_node, ast.Constant)
                and key_node.value == "triangular_solve"
            ):
                matched.append(fn_node)
    assert len(matched) == 1
    fn_node = matched[0]
    assert isinstance(fn_node, ast.Attribute)
    assert isinstance(fn_node.value, ast.Name)
    assert fn_node.value.id == "_ops"
    assert fn_node.attr == "triangular_solve"


def test_registrar_drops_fallthrough_only_for_forward_only_triangular_solve(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    import flag_gems
    from flag_gems.runtime.op_registrar import GeneralOpRegistrar

    fallthrough = torch.library.fallthrough_kernel

    def generic_ts():
        pass

    generic_ts.__name__ = "triangular_solve"
    generic_ts.attaches_autograd = True

    def forward_only_ts():
        pass

    forward_only_ts.__name__ = "triangular_solve"

    def vendor_autograd_ts():
        pass

    vendor_autograd_ts.__name__ = "triangular_solve"
    vendor_autograd_ts.attaches_autograd = True

    entry = (
        "triangular_solve",
        generic_ts,
        None,
        (("AutogradPrivateUse1", fallthrough),),
    )
    monkeypatch.setattr(flag_gems, "_FULL_CONFIG", (entry,))

    reg = object.__new__(GeneralOpRegistrar)
    reg.reg_key = "PrivateUse1"

    monkeypatch.setattr(flag_gems, "triangular_solve", generic_ts)
    _, fn_generic, extra_generic = reg._normalized_config(entry)
    assert fn_generic is generic_ts
    assert extra_generic == (("AutogradPrivateUse1", fallthrough),)

    monkeypatch.setattr(flag_gems, "triangular_solve", forward_only_ts)
    _, fn_forward_only, extra_forward_only = reg._normalized_config(entry)
    assert fn_forward_only is forward_only_ts
    assert extra_forward_only == ()

    monkeypatch.setattr(flag_gems, "triangular_solve", vendor_autograd_ts)
    _, fn_vendor_ag, extra_vendor_ag = reg._normalized_config(entry)
    assert fn_vendor_ag is vendor_autograd_ts
    assert extra_vendor_ag == (("AutogradPrivateUse1", fallthrough),)
