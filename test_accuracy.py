import pytest
import torch

from pointwise_dynamic import add, gelu, mul, silu


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("layout", ["contiguous", "both_transposed", "one_transposed", "broadcast"])
@pytest.mark.parametrize("name", ["add", "mul"])
def test_binary(name, layout, dtype):
    torch.manual_seed(0)
    a = torch.randn((67, 59), device="cuda", dtype=dtype)
    b = torch.randn_like(a)
    if layout == "both_transposed":
        a, b = a.t(), b.t()
    elif layout == "one_transposed":
        a, b = a.t(), b.t().contiguous()
    elif layout == "broadcast":
        b = b[:1]
    fn = add if name == "add" else mul
    ref = a + b if name == "add" else a * b
    torch.testing.assert_close(fn(a, b), ref, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("name", ["gelu", "silu"])
def test_unary(name, dtype):
    x = torch.randn((67, 59), device="cuda", dtype=dtype).t()
    fn = gelu if name == "gelu" else silu
    ref = torch.nn.functional.gelu(x) if name == "gelu" else torch.nn.functional.silu(x)
    torch.testing.assert_close(fn(x), ref, rtol=2e-3, atol=2e-3)
