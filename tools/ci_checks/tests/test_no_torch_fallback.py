import pytest

from tools.ci_checks.check_no_torch_fallback import check_file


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
        "torch.ops.aten._reshape_alias.default",
        "torch.ops.aten.alias.default",
        "torch.ops.aten.expand.default",
        "torch.ops.aten.expand_as.default",
        "torch.ops.aten.unfold.default",
        "torch.ops.aten.view.default",
        "torch.ops.aten.view_as.default",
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
        "torch._refs.nn.functional.relu",
        "torch.nn.functional.unfold",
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
