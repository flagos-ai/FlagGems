import sys

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# A mix of orders (including the trivial 1x1), batches, and a 4-D batch.  The
# kernel keeps the whole matrix register-resident and the forward supports
# N <= 64, so larger orders are deliberately out of scope here.
BACKWARD_SHAPES = [
    (1, 1),
    (3, 3),
    (8, 8),
    (16, 16),
    (40, 40),
    (2, 8, 8),
    (2, 2, 5, 5),
]


DEVICE = flag_gems.device


# Native CUDA linear algebra supports float32/float64, not float16/bfloat16.
DTYPES = [torch.float32, torch.float64]


DEVICE = flag_gems.device


def _skip_unsupported(dtype):
    if dtype == torch.float64 and not utils.fp64_is_supported:
        pytest.skip("float64 is not supported by this device")


def _gradients(inp, ref_inp, grad_out, upper):
    """Run both autograd chains from the same upstream gradient."""
    ref_grad_out = utils.to_reference(grad_out, True)
    ref_L, _ = torch.linalg.cholesky_ex(ref_inp, upper=upper)
    L, info = flag_gems.linalg_cholesky_ex(inp, upper=upper)
    (ref_grad,) = torch.autograd.grad(ref_L, (ref_inp,), (ref_grad_out,))
    (grad,) = torch.autograd.grad(L, (inp,), (grad_out,))
    assert not info.requires_grad
    return grad, ref_grad


def _spd(shape, dtype, seed=0):
    """Symmetric positive-definite matrices with a modest condition number."""
    torch.manual_seed(seed)
    n = shape[-1]
    raw = torch.randn(shape, dtype=dtype, device=DEVICE)
    eye = torch.eye(n, dtype=dtype, device=DEVICE)
    return raw @ raw.transpose(-1, -2) + n * eye


@pytest.mark.linalg_cholesky_ex_backward
@pytest.mark.parametrize("upper", [False, True])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", BACKWARD_SHAPES)
def test_linalg_cholesky_ex_backward(shape, dtype, upper):
    """Matrix gradients match native autograd for both triangle conventions."""
    _skip_unsupported(dtype)
    inp = _spd(shape, dtype)
    ref_inp = utils.to_reference(inp, True).requires_grad_()
    inp = inp.clone().requires_grad_()

    torch.manual_seed(1)
    grad_out = torch.randn(shape, dtype=dtype, device=DEVICE)

    grad, ref_grad = _gradients(inp, ref_inp, grad_out, upper)

    utils.gems_assert_close(grad, ref_grad, dtype)
    assert grad.shape == inp.shape
    assert grad.dtype == dtype
    # The gradient of a symmetric input is symmetrized.
    atol = 1e-5 if dtype == torch.float32 else 1e-12
    utils.gems_assert_close(
        grad, utils.to_reference(grad.transpose(-2, -1)), dtype, atol=atol
    )


@pytest.mark.linalg_cholesky_ex_backward
@pytest.mark.parametrize("dtype", DTYPES)
def test_linalg_cholesky_ex_backward_single_element(dtype):
    """1x1 closed form: d sqrt(a) / da = 1 / (2 sqrt(a))."""
    _skip_unsupported(dtype)
    inp = torch.full((1, 1), 4.0, dtype=dtype, device=DEVICE).requires_grad_()
    ref_inp = utils.to_reference(inp, True).requires_grad_()
    torch.manual_seed(2)
    grad_out = torch.randn((1, 1), dtype=dtype, device=DEVICE)

    for upper in (False, True):
        grad, ref_grad = _gradients(inp, ref_inp, grad_out, upper)
        utils.gems_assert_close(grad, ref_grad, dtype)
        expected = utils.to_reference(grad_out / (2.0 * torch.sqrt(inp.detach())))
        utils.gems_assert_close(grad, expected, dtype)


@pytest.mark.linalg_cholesky_ex_backward
@pytest.mark.parametrize("upper", [False, True])
def test_linalg_cholesky_ex_backward_noncontiguous(upper):
    """A transposed SPD view and a strided upstream gradient both flow through."""
    base = _spd((2, 6, 6), torch.float32)
    view = base.transpose(-1, -2)
    assert not view.is_contiguous()

    ref_inp = utils.to_reference(view, True).requires_grad_()
    inp = view.detach().requires_grad_()

    torch.manual_seed(3)
    grad_out = torch.randn((2, 6, 6), dtype=torch.float32, device=DEVICE)
    # A transposed upstream gradient is non-contiguous; the kernel materialises
    # its own working buffers, so this must still match.
    grad_out_strided = grad_out.transpose(-1, -2)
    assert not grad_out_strided.is_contiguous()

    ref_grad_out = utils.to_reference(grad_out_strided, True)
    ref_L, _ = torch.linalg.cholesky_ex(ref_inp, upper=upper)
    L, _ = flag_gems.linalg_cholesky_ex(inp, upper=upper)
    (ref_grad,) = torch.autograd.grad(ref_L, (ref_inp,), (ref_grad_out,))
    (grad,) = torch.autograd.grad(L, (inp,), (grad_out_strided,))

    utils.gems_assert_close(grad, ref_grad, torch.float32)


@pytest.mark.linalg_cholesky_ex_backward
def test_linalg_cholesky_ex_backward_uses_autograd_function():
    """The Gems forward builds the custom node and routes to the Triton kernel."""
    inp = _spd((8, 8), torch.float32).requires_grad_()
    ref_inp = utils.to_reference(inp.detach(), True).requires_grad_()
    L, info = flag_gems.linalg_cholesky_ex(inp)
    ref_L, _ = torch.linalg.cholesky_ex(ref_inp)
    assert L.requires_grad and L.grad_fn is not None
    if flag_gems.vendor_name == "kunlunxin":
        assert type(L.grad_fn).__name__ == "_CholeskyExAutogradBackward"
    else:
        assert type(L.grad_fn).__name__.startswith("_CholeskyExBackward")
    assert not info.requires_grad

    torch.manual_seed(4)
    grad_out = torch.randn((8, 8), dtype=torch.float32, device=DEVICE)
    ref_grad_out = utils.to_reference(grad_out, True)

    if flag_gems.vendor_name == "kunlunxin":
        module = sys.modules[flag_gems.linalg_cholesky_ex.__module__]
    else:
        module = sys.modules["flag_gems.ops.linalg_cholesky_ex"]
    original = module.linalg_cholesky_ex_backward
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    module.linalg_cholesky_ex_backward = counting
    try:
        (grad,) = torch.autograd.grad(L, (inp,), (grad_out,))
    finally:
        module.linalg_cholesky_ex_backward = original

    (ref_grad,) = torch.autograd.grad(ref_L, (ref_inp,), (ref_grad_out,))

    assert calls == [1], f"backward kernel launched {len(calls)} times"
    assert grad.shape == inp.shape and grad.dtype == torch.float32
    utils.gems_assert_close(grad, ref_grad, torch.float32)


@pytest.mark.linalg_cholesky_ex_backward
def test_linalg_cholesky_ex_backward_requires_grad_mode():
    """No autograd node without grad mode or without requires_grad."""
    inp = _spd((6, 6), torch.float32)
    L, _ = flag_gems.linalg_cholesky_ex(inp)
    assert L.grad_fn is None and not L.requires_grad

    with torch.no_grad():
        L2, _ = flag_gems.linalg_cholesky_ex(inp.clone().requires_grad_())
    assert L2.grad_fn is None and not L2.requires_grad

    # With grad mode enabled and requires_grad set, the custom node is built and
    # its Triton backward still produces the reference input gradient.
    grad_inp = inp.clone().requires_grad_()
    ref_inp = utils.to_reference(inp, True).requires_grad_()
    torch.manual_seed(5)
    grad_out = torch.randn((6, 6), dtype=torch.float32, device=DEVICE)
    ref_grad_out = utils.to_reference(grad_out, True)

    ref_L, _ = torch.linalg.cholesky_ex(ref_inp)
    L3, _ = flag_gems.linalg_cholesky_ex(grad_inp)
    assert L3.requires_grad and L3.grad_fn is not None

    (ref_grad,) = torch.autograd.grad(ref_L, (ref_inp,), (ref_grad_out,))
    (grad,) = torch.autograd.grad(L3, (grad_inp,), (grad_out,))
    utils.gems_assert_close(grad, ref_grad, torch.float32)


@pytest.mark.linalg_cholesky_ex_backward
@pytest.mark.parametrize("shape", [(0, 3, 3), (2, 0, 0), (0, 0)])
def test_linalg_cholesky_ex_backward_empty(shape):
    """Empty batches and 0x0 matrices produce an empty gradient, never a launch."""
    inp = torch.zeros(shape, dtype=torch.float32, device=DEVICE).requires_grad_()
    ref_inp = utils.to_reference(inp.detach(), True).requires_grad_()
    L, info = flag_gems.linalg_cholesky_ex(inp)
    ref_L, _ = torch.linalg.cholesky_ex(ref_inp)
    (grad,) = torch.autograd.grad(L.sum(), (inp,), allow_unused=True)
    # The reference backward is a best-effort cross-check: the vendor
    # cholesky_ex backward launches a bmm that rejects an empty batch paired
    # with a non-empty matrix (e.g. (0, 3, 3)) on XPU, so only compare against
    # the reference when every batch dim is non-empty.
    ref_grad = None
    if all(d > 0 for d in shape[:-2]):
        (ref_grad,) = torch.autograd.grad(ref_L.sum(), (ref_inp,), allow_unused=True)
    assert grad is None or grad.shape == shape
    assert ref_grad is None or ref_grad.shape == shape
    assert info.shape == shape[:-2]
    if all(d > 0 for d in shape[:-2]):
        if ref_grad is None:
            assert grad is None
        else:
            assert grad is not None
            utils.gems_assert_close(grad, ref_grad, torch.float32)
