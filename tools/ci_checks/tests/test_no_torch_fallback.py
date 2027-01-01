import pytest

from tools.ci_checks.check_no_torch_fallback import (
    FILE_ALLOWLIST,
    check_file,
    default_files,
    in_scope,
)


@pytest.mark.parametrize(
    "name",
    [
        "torch.nested.nested_tensor_from_jagged",
        "torch.cat",
        "torch.concat",
        "torch.concatenate",
        "torch.ops.aten.cat.default",
        "torch.atleast_1d",
        "torch.atleast_2d",
        "torch.atleast_3d",
        "torch.broadcast_tensors",
        "torch.view_as_complex",
        "torch.view_as_real",
        "torch.ops.aten._conj.default",
        "torch.ops.aten._neg_view.default",
        "torch.ops.aten._reshape_alias.default",
        "torch.ops.aten.alias.default",
        "torch.ops.aten.expand.default",
        "torch.ops.aten.expand_as.default",
        "torch.ops.aten.slice.Tensor",
        "torch.ops.aten.unfold.default",
        "torch.ops.aten.view.default",
        "torch.ops.aten.view_as.default",
        "torch.ops.aten.view_as_complex.default",
        "torch.ops.aten.view_as_real.default",
    ],
)
def test_allowed_layout_calls(tmp_path, name):
    path = tmp_path / "op.py"
    path.write_text(f"{name}()\n", encoding="utf-8")
    assert check_file(path) == []


@pytest.mark.parametrize(
    "name",
    [
        "torch.nested.nested_tensor",
        "torch.nested.as_nested_tensor",
        "torch.nested.nested_tensor_from_jagged_extra",
        "torch.stack",
        "torch.add",
        "torch._refs.sin",
        "torch._refs.empty_like",
        "torch._refs._conversions._to_copy",
        "torch._refs.nn.functional.relu",
        "torch.nn.functional.unfold",
        "torch.ops.aten.slice_copy.Tensor",
        "torch.ops.aten.view_as_complex_copy.default",
        "torch.ops.aten.view_as_real_copy.default",
        "torch.ops.aten.view_copy.default",
    ],
)
def test_other_compute_calls_remain_flagged(tmp_path, name):
    path = tmp_path / "op.py"
    path.write_text(f"{name}()\n", encoding="utf-8")
    assert check_file(path) == [f"{path}:1: forbidden torch compute call {name}()"]


@pytest.mark.parametrize(
    "import_line,name",
    [
        ("import torch as th", "th._refs.sin"),
        ("import torch._refs as refs", "refs.sin"),
        ("import torch._refs.nn.functional as refs", "refs.relu"),
        ("from torch import _refs", "_refs.sin"),
        ("from torch import _refs as refs", "refs.sin"),
        ("from torch._refs import sin", "sin"),
        ("from torch._refs import sin as reference_sin", "reference_sin"),
        ("from torch._refs.nn import functional as refs", "refs.relu"),
        ("from torch.nn import functional as fn", "fn.relu"),
    ],
)
def test_imported_compute_aliases_are_flagged(tmp_path, import_line, name):
    path = tmp_path / "op.py"
    path.write_text(f"def op():\n    {import_line}\n    {name}()\n", encoding="utf-8")
    assert check_file(path, only_lines={3}) == [
        f"{path}:3: forbidden torch compute call {name}()"
    ]
    assert check_file(path, only_lines={2}) == []


def test_unrelated_ref_alias_and_torch_metadata_remain_allowed(tmp_path):
    path = tmp_path / "op.py"
    path.write_text(
        "from local import _refs as refs\nimport torch as th\n"
        "refs.sin()\nth.empty_like()\n",
        encoding="utf-8",
    )
    assert check_file(path) == []


def test_torch_refs_cannot_be_exempted(tmp_path, monkeypatch):
    path = tmp_path / "op.py"
    path.write_text(
        "from torch._refs import empty_like as allocate\n"
        "allocate()  # allow-torch-compute\n"
        "torch._refs.sin()\n"
        "torch.sin()  # allow-torch-compute\n"
        "torch.cos()\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(FILE_ALLOWLIST, "op.py", {"torch._refs.sin", "torch.cos"})
    assert check_file(path) == [
        f"{path}:2: forbidden torch compute call allocate()",
        f"{path}:3: forbidden torch compute call torch._refs.sin()",
    ]


@pytest.mark.parametrize("operator_dir", ["fused", "runtime/backend/_vendor/fused"])
def test_fused_operator_files_are_checked(tmp_path, operator_dir):
    path = tmp_path / "src" / "flag_gems" / operator_dir / "op.py"
    path.parent.mkdir(parents=True)
    path.touch()
    assert in_scope(path)
    assert default_files(tmp_path) == [path]


def test_renamed_file_checks_only_newly_added_lines(tmp_path, monkeypatch):
    import subprocess
    from pathlib import Path

    from tools.ci_checks import check_no_torch_fallback as mod

    monkeypatch.chdir(tmp_path)
    mod._RENAME_CACHE.clear()
    old = tmp_path / "src/flag_gems/ops/_demo.py"
    old.parent.mkdir(parents=True)
    old.write_text(
        "import torch\n"
        "def _demo(x):\n"
        "    a = 1\n"
        "    b = 2\n"
        "    c = 3\n"
        "    return torch.stack([x, x])\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "config", "core.autocrlf", "false"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "base",
        ],
        cwd=tmp_path,
        check=True,
    )
    base = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()

    new = tmp_path / "src/flag_gems/ops/demo.py"
    subprocess.run(
        ["git", "mv", "src/flag_gems/ops/_demo.py", "src/flag_gems/ops/demo.py"],
        cwd=tmp_path,
        check=True,
    )
    new.write_text(
        "import torch\n"
        "def demo(x):\n"
        "    a = 1\n"
        "    b = 2\n"
        "    c = 3\n"
        "    return torch.stack([x, x])\n",
        encoding="utf-8",
    )
    mod._RENAME_CACHE.clear()
    rel = Path("src/flag_gems/ops/demo.py")
    assert check_file(rel, mod.added_lines(rel, base, None)) == []

    new.write_text(
        "import torch\n"
        "def demo(x):\n"
        "    a = 1\n"
        "    b = 2\n"
        "    c = 3\n"
        "    _ = torch.add(x, x)\n"
        "    return torch.stack([x, x])\n",
        encoding="utf-8",
    )
    mod._RENAME_CACHE.clear()
    assert check_file(rel, mod.added_lines(rel, base, None)) == [
        f"{rel}:6: forbidden torch compute call torch.add()"
    ]
