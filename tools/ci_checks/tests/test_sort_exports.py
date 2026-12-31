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
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CI_CHECKS_DIR = REPO_ROOT / "tools" / "ci_checks"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


sort_exports = _load_module("sort_exports", CI_CHECKS_DIR / "sort_exports.py")
check_init_exports = _load_module(
    "check_init_exports", CI_CHECKS_DIR / "check_init_exports.py"
)


def _count_full_config_elts(source: str) -> int:
    tree = ast.parse(source)
    node = sort_exports._find_full_config_node(tree)
    assert node is not None
    return len(node.value.elts)


def test_sort_full_config_preserves_dynamic_and_starred_entries(tmp_path):
    init_file = tmp_path / "__init__.py"
    source = """if vendor_name == "nvidia":
    _quantile_config = (
        ("quantile", quantile, None, _quantile_dispatch),
        ("quantile.scalar", quantile, None, _quantile_dispatch),
    )
else:
    _quantile_config = (("quantile", quantile),)

_cos_config = (("cos", _cos_generic),)

_FULL_CONFIG = (
    ("zzz", zzz),
    # comment attached to cos unpack
    *_cos_config,
    (
        ("asinh", asinh, None, (f"Autograd{key}",))
        if vendor_name == "nvidia"
        else ("asinh", asinh)
    ),
    *_quantile_config,
    *(
        (
            ("bernoulli_.float", bernoulli_, None, (f"Autograd{key}",)),
            ("bernoulli_.Tensor", bernoulli_, None, (f"Autograd{key}",)),
        )
        if bernoulli_.__module__ == "flag_gems.ops.bernoulli_"
        else (("bernoulli_.float", bernoulli_),)
    ),
    ("asinh.out", asinh_out),
    (
        ("asinh_", asinh_, None, (f"Autograd{key}",))
        if vendor_name == "nvidia"
        else ("asinh_", asinh_)
    ),
    ("aaa", aaa)  # trailing entry without comma
)
"""
    init_file.write_text(source)
    orig_count = _count_full_config_elts(source)

    assert sort_exports.sort_full_config(init_file, fix=False) is False
    assert sort_exports.sort_full_config(init_file, fix=True) is True

    sorted_source = init_file.read_text()
    assert _count_full_config_elts(sorted_source) == orig_count
    assert "# comment attached to cos unpack" in sorted_source
    assert "*_cos_config," in sorted_source
    assert "*_quantile_config," in sorted_source
    assert '("aaa", aaa),  # trailing entry without comma' in sorted_source

    errors = check_init_exports.check_single_file(init_file)
    assert errors == []

    keys = [k for k, _ in check_init_exports.extract_full_config_keys(sorted_source)]
    assert keys == [
        "aaa",
        "asinh",
        "asinh.out",
        "asinh_",
        "bernoulli_.float",
        "bernoulli_.Tensor",
        "cos",
        "quantile",
        "quantile.scalar",
        "zzz",
    ]


def test_sort_full_config_fails_closed_on_unrecognized_entry(tmp_path):
    init_file = tmp_path / "__init__.py"
    source = """_FULL_CONFIG = (
    ("z_op", z_op),
    *unknown_config_fn(),
    ("a_op", a_op),
)
"""
    init_file.write_text(source)

    assert sort_exports.sort_full_config(init_file, fix=True) is False
    assert init_file.read_text() == source

    errors = check_init_exports.check_single_file(init_file)
    assert any("unrecognized entry" in err for err in errors)


def test_sort_exports_cli_exits_nonzero_on_unrecognized_entry(tmp_path, monkeypatch):
    init_dir = tmp_path / "src" / "flag_gems"
    init_dir.mkdir(parents=True)
    init_file = init_dir / "__init__.py"
    source = """_FULL_CONFIG = (
    ("z_op", z_op),
    *unknown_config_fn(),
    ("a_op", a_op),
)
"""
    init_file.write_text(source)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["sort_exports.py", "--fix", "--files", "src/flag_gems/__init__.py"],
    )
    try:
        sort_exports.main()
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("Expected sort_exports.main() to exit with code 1")
    assert init_file.read_text() == source


def test_real_init_preserves_all_entries_when_resorted(tmp_path):
    real_init = REPO_ROOT / "src" / "flag_gems" / "__init__.py"
    real_source = real_init.read_text()

    real_keys = {k for k, _ in check_init_exports.extract_full_config_keys(real_source)}
    expected_dynamic_keys = {
        "asinh",
        "asinh_",
        "bernoulli_.float",
        "bernoulli_.Tensor",
        "cos",
        "quantile",
        "quantile.scalar",
    }
    assert expected_dynamic_keys.issubset(real_keys)
    assert check_init_exports.check_single_file(real_init) == []

    tree = ast.parse(real_source)
    config_node = sort_exports._find_full_config_node(tree)
    assert config_node is not None
    orig_count = len(config_node.value.elts)

    lines = real_source.splitlines()
    close_idx = config_node.end_lineno - 1
    mutated_lines = lines[:close_idx] + ['    ("_aaa_dummy", cos),'] + lines[close_idx:]
    tmp_init = tmp_path / "__init__.py"
    tmp_init.write_text("\n".join(mutated_lines) + "\n")

    assert sort_exports.sort_full_config(tmp_init, fix=True) is True
    resorted_source = tmp_init.read_text()
    assert _count_full_config_elts(resorted_source) == orig_count + 1
    assert check_init_exports.check_single_file(tmp_init) == []

    resorted_keys = {
        k for k, _ in check_init_exports.extract_full_config_keys(resorted_source)
    }
    assert expected_dynamic_keys.issubset(resorted_keys)
    assert "_aaa_dummy" in resorted_keys
