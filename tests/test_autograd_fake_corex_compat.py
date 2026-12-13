import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import flag_gems


@pytest.mark.cat
@pytest.mark.neg
@pytest.mark.parametrize("op", ["cat", "neg"])
def test_autograd_registration_keeps_fake_propagation_metadata_only(op):
    with flag_gems.use_gems(include=[op]):
        with FakeTensorMode():
            x = torch.empty(3, 5, device=flag_gems.device)
            y = torch.cat((x, x), dim=-1) if op == "cat" else torch.neg(x)
            assert y.shape == ((3, 10) if op == "cat" else (3, 5))
            assert y.device == x.device


@pytest.mark.cat
@pytest.mark.neg
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_dynamic_compilation_with_autograd_device_overrides(backend):
    def fn(x):
        return torch.cat((x, -x), dim=-1)

    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
    for n in [3, 9]:
        x = torch.randn(n, 5, device=flag_gems.device, requires_grad=True)
        expected = fn(x)
        with flag_gems.use_gems(include=["cat", "neg"]):
            actual = compiled(x)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual.square().sum().backward()
        torch.testing.assert_close(x.grad, 4 * x, atol=0, rtol=0)
