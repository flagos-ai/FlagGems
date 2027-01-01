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

import ast
from pathlib import Path

import pytest

import flag_gems
from flag_gems.runtime.op_registrar import GeneralOpRegistrar


@pytest.mark.parametrize(
    ("fn_name", "op_key"),
    [
        ("neg", "neg"),
        ("silu", "silu"),
        ("softplus", "softplus"),
        ("softshrink", "softshrink"),
        ("sort", "sort"),
        ("sort_stable", "sort.stable"),
    ],
)
def test_autograd_ops_strip_autograd_key_for_forward_only_override(
    monkeypatch, fn_name, op_key
):
    """Forward-only overrides must not inherit Autograd<DispatchKey>."""
    generic_fn = getattr(flag_gems, f"_generic_{fn_name}")
    assert getattr(generic_fn, "attaches_autograd", False) is True

    def forward_only(*args, **kwargs):
        return args[0]

    registrar = object.__new__(GeneralOpRegistrar)
    registrar.reg_key = "PrivateUse1"
    monkeypatch.setattr(flag_gems, fn_name, forward_only)

    # _FULL_CONFIG must retain the generic autograd-owning callable even on
    # vendor backends whose SpecOpRegistrar replaced flag_gems.<fn_name>.
    config_entry = next(
        entry
        for entry in flag_gems._FULL_CONFIG
        if len(entry) >= 2 and entry[0] == op_key
    )
    assert config_entry[1] is generic_fn

    _, resolved, extra = registrar._normalized_config(
        (op_key, generic_fn, None, ("AutogradPrivateUse1",))
    )
    assert resolved is forward_only
    assert "AutogradPrivateUse1" not in extra


def test_autograd_override_preserves_autograd_key(monkeypatch):
    """Vendor overrides that own autograd must keep Autograd<DispatchKey>."""
    generic_fn = flag_gems._generic_neg

    def vendor_autograd(x):
        return x

    vendor_autograd.attaches_autograd = True

    registrar = object.__new__(GeneralOpRegistrar)
    registrar.reg_key = "PrivateUse1"
    monkeypatch.setattr(flag_gems, "neg", vendor_autograd)

    _, resolved, extra = registrar._normalized_config(
        ("neg", generic_fn, None, ("AutogradPrivateUse1",))
    )
    assert resolved is vendor_autograd
    assert "AutogradPrivateUse1" in extra


def test_vendor_autograd_ops_keep_flag():
    """Confirm generic and vendor overrides that own autograd stay tagged."""
    # Avoid importing optional vendor runtime packages when running on CPU/CUDA.
    root = Path(flag_gems.__file__).resolve().parent
    expected = {
        root / "ops/neg.py": {"neg"},
        root / "ops/silu.py": {"silu"},
        root / "ops/softplus.py": {"softplus"},
        root / "ops/softshrink.py": {"softshrink"},
        root / "ops/sort.py": {"sort", "sort_stable"},
        root / "runtime/backend/_ascend/ops/silu.py": {"silu"},
        root / "runtime/backend/_ascend/ops/sort.py": {"sort", "sort_stable"},
        root / "runtime/backend/_enflame/gcu400/ops/neg.py": {"neg"},
        root / "runtime/backend/_enflame/gcu400/ops/silu.py": {"silu"},
        root / "runtime/backend/_enflame/gcu400/ops/softplus.py": {"softplus"},
        root / "runtime/backend/_enflame/gcu400/ops/softshrink.py": {"softshrink"},
        root / "runtime/backend/_enflame/gcu400/ops/sort.py": {"sort", "sort_stable"},
        root / "runtime/backend/_kunlunxin/ops/sort.py": {"sort", "sort_stable"},
        root / "runtime/backend/_nvidia/ops/bf16_sort.py": {"sort_stable"},
        root / "runtime/backend/_nvidia/hopper/ops/sort.py": {"sort", "sort_stable"},
        root / "runtime/backend/_spacemit/ops/silu.py": {"silu"},
    }
    for path, names in expected.items():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        tagged = {
            node.targets[0].value.id
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == "attaches_autograd"
            and isinstance(node.targets[0].value, ast.Name)
            and isinstance(node.value, ast.Constant)
            and node.value.value is True
        }
        assert names.issubset(
            tagged
        ), f"{path} missing attaches_autograd for {names - tagged}"
