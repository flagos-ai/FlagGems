import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.device != "cuda"
    or not torch.cuda.is_available()
    or torch.cuda.mem_get_info()[0] < 6 * 2**30,
    reason="needs CUDA with >6 GiB free for >2**31-element tensors",
)


def _run_activation_op(op_name: str, x: torch.Tensor) -> torch.Tensor:
    if op_name == "hardswish":
        return flag_gems.hardswish(x)
    if op_name == "hardsigmoid":
        return flag_gems.hardsigmoid(x)
    if op_name == "selu":
        return flag_gems.selu(x)
    raise ValueError(f"Unsupported activation op: {op_name}")


def _run_copy_op(op_name: str, x: torch.Tensor, n: int) -> torch.Tensor:
    if op_name == "view_copy":
        return flag_gems.view_copy(x, (n,))
    if op_name == "squeeze_copy":
        return flag_gems.squeeze_copy(x.unsqueeze(0))
    if op_name == "t_copy":
        return flag_gems.t_copy(x)
    raise ValueError(f"Unsupported copy op: {op_name}")


@pytest.mark.parametrize("op_name", ["hardswish", "hardsigmoid", "selu"])
def test_activation_ops_int64_offsets(op_name):
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 10 * 2**30:
        pytest.skip("needs >10 GiB free CUDA memory for >2**31-element float16 tensors")
    n = 2**31 + 1024
    x = torch.full((n,), 3.0, dtype=torch.float16, device="cuda")
    out = None
    try:
        out = _run_activation_op(op_name, x)
        torch.cuda.synchronize()
        assert out[-1].item() != 0
    finally:
        del x, out
        torch.cuda.empty_cache()


@pytest.mark.parametrize("op_name", ["view_copy", "squeeze_copy", "t_copy"])
def test_copy_ops_int64_offsets(op_name):
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("needs >6 GiB free CUDA memory for >2**31-element uint8 tensors")
    n = 2**31 + 1024
    x = torch.full((n,), 3, dtype=torch.uint8, device="cuda")
    out = None
    try:
        out = _run_copy_op(op_name, x, n)
        torch.cuda.synchronize()
        assert out[-1].item() == 3
    finally:
        del x, out
        torch.cuda.empty_cache()
