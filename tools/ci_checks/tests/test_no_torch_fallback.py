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
        "torch.nn.functional.unfold",
        "torch.ops.aten.view_copy.default",
    ],
)
def test_other_compute_calls_remain_flagged(tmp_path, name):
    path = tmp_path / "op.py"
    path.write_text(f"{name}()\n", encoding="utf-8")
    assert check_file(path) == [f"{path}:1: forbidden torch compute call {name}()"]
