import sys
from unittest.mock import patch

import pytest
import torch

import flag_gems
from flag_gems.runtime import torch_device_fn

from . import accuracy_utils as utils

# Square, tall, wide, degenerate (single row/column) and 3-D shapes; the
# off-diagonal extents exercise both sides of every diagonal offset.
SHAPES = [(1, 1), (2, 2), (4, 7), (33, 17), (8, 1), (1, 9), (3, 5, 7)]


@pytest.mark.tril_backward
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("diagonal", [-2, -1, 0, 1, 3])
def test_tril_backward(shape, dtype, diagonal):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x, True).requires_grad_(True)
    (ref_grad,) = torch.autograd.grad(
        torch.tril(ref_x, diagonal), ref_x, utils.to_reference(grad)
    )

    res_grad = flag_gems.tril_backward(grad, x, diagonal)
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.tril_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_tril_backward_noncontiguous(dtype):
    x = torch.randn((7, 5), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn((7, 5), dtype=dtype, device=flag_gems.device).t()
    ref_x = utils.to_reference(x.detach(), True).requires_grad_(True)
    (ref_grad,) = torch.autograd.grad(
        torch.tril(ref_x, 1), ref_x, utils.to_reference(grad)
    )
    res_grad = flag_gems.tril_backward(grad, x, 1)
    utils.gems_assert_close(res_grad, ref_grad, dtype)


@pytest.mark.tril_backward
@pytest.mark.parametrize("layout", ["permuted", "sliced", "expanded"])
def test_tril_backward_strided_batch_single_launch(layout):
    grad = torch.randn((3, 4, 33, 17), device=flag_gems.device)
    if layout == "permuted":
        grad = grad.transpose(0, 1)
    elif layout == "sliced":
        grad = grad[::2]
    else:
        grad = grad[:, :1].expand(-1, 4, -1, -1)

    expected = torch.tril(utils.to_reference(grad), -1)
    kernel = sys.modules["flag_gems.ops.tril_backward"]._tril_backward_kernel
    with patch.object(kernel, "run", wraps=kernel.run) as launch:
        actual = flag_gems.tril_backward(grad, None, -1)
    launch.assert_called_once()
    utils.gems_assert_equal(actual, expected)


@pytest.mark.tril_backward
@pytest.mark.skipif(
    torch_device_fn.device_count() < 2, reason="requires two visible devices"
)
@pytest.mark.parametrize("permuted", [False, True])
def test_tril_backward_non_current_device(permuted):
    kind = torch.device(flag_gems.device).type
    target = torch.device(kind, 1)
    with torch_device_fn.device(torch.device(kind, 0)):
        grad = torch.randn((3, 4, 33, 17), device=target)
        if permuted:
            grad = grad.transpose(0, 1)
        expected = torch.tril(utils.to_reference(grad), 1)
        actual = flag_gems.tril_backward(grad, None, 1)
        assert torch_device_fn.current_device() == 0
        assert actual.device == target
        utils.gems_assert_equal(actual, expected)


@pytest.mark.tril_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("diagonal", [-2, -1, 0, 1, 3])
def test_tril_backward_empty(dtype, diagonal):
    """Empty tensors with a valid rank keep returning an empty gradient."""
    for shape in [(0, 3), (3, 0), (2, 0, 4)]:
        grad = torch.empty(shape, dtype=dtype, device=flag_gems.device)
        res_grad = flag_gems.tril_backward(grad, None, diagonal)
        assert res_grad.shape == grad.shape
        assert res_grad.dtype == dtype
        assert res_grad.device == grad.device


@pytest.mark.tril_backward
@pytest.mark.parametrize("shape", [(5,), (0,)])
def test_tril_backward_rejects_low_rank(shape):
    """Too-few-dims input raises, before the empty-tensor fast path.

    ``(0,)`` is the important case: its ``numel() == 0``, so a check that ran
    after the empty shortcut would silently return an empty tensor instead of
    matching ATen's ``tril`` contract.
    """
    grad = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.tril_backward(grad, None, 0)


@pytest.mark.tril_backward
def test_tril_backward_forward_only_override(monkeypatch):
    forward = flag_gems.tril
    calls = []

    def forward_only(input, diagonal=0):
        calls.append(diagonal)
        return forward(input.detach(), diagonal)

    x = torch.randn((4, 6), device=flag_gems.device, requires_grad=True)
    expected = torch.tril(torch.ones_like(utils.to_reference(x)), diagonal=1)
    monkeypatch.setattr(flag_gems, "tril", forward_only)
    monkeypatch.setattr(flag_gems, "current_work_registrar", None)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["tril"])
        out = torch.tril(x, diagonal=1)
        assert calls == [1]
        out.sum().backward()
    finally:
        lib._destroy()

    utils.gems_assert_equal(x.grad, expected)


@pytest.mark.tril_backward
def test_tril_backward_wired_into_autograd():
    """All backends must differentiate tril. The generic path uses TrilFunction."""
    tb = sys.modules["flag_gems.ops.tril_backward"]
    launches = []

    class _Spy:
        # Triton exposes the kernel as ``kernel[grid](...)``; count and delegate.
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                launches.append(grid)
                return real[grid](*args, **kwargs)

            return run

    x = torch.randn((32, 48), dtype=torch.float32, device=flag_gems.device)
    grad = torch.randn_like(x)
    ref_x = utils.to_reference(x.detach().clone()).requires_grad_()
    (ref_dx,) = torch.autograd.grad(
        torch.tril(ref_x, 1), (ref_x,), (utils.to_reference(grad),)
    )

    real = tb._tril_backward_kernel
    tb._tril_backward_kernel = _Spy()
    try:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["tril"])
            inp = x.clone().requires_grad_()
            out = torch.tril(inp, 1)
            if flag_gems.tril is flag_gems.ops.tril:
                assert type(out.grad_fn).__name__ == "TrilFunctionBackward"
            (dx,) = torch.autograd.grad(out, (inp,), (grad,))
        finally:
            lib._destroy()
    finally:
        tb._tril_backward_kernel = real

    if flag_gems.tril is flag_gems.ops.tril:
        assert launches, "tril_backward Triton kernel was never launched"
    assert dx.dtype == torch.float32
    assert dx.shape == x.shape
    assert dx.device == x.device
    utils.gems_assert_close(dx, ref_dx, torch.float32)


@pytest.mark.tril_backward
@pytest.mark.parametrize("diagonal", [-3, -1, 0, 2, 5])
def test_tril_backward_wired_into_autograd_diagonal(diagonal):
    """The wired backward must see the forward's ``diagonal`` argument."""
    tb = sys.modules["flag_gems.ops.tril_backward"]
    launches = []

    class _Spy:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                launches.append(grid)
                return real[grid](*args, **kwargs)

            return run

    x = torch.randn((11, 13), dtype=torch.float32, device=flag_gems.device)
    grad = torch.randn_like(x)
    ref_x = utils.to_reference(x.detach().clone()).requires_grad_()
    (ref_dx,) = torch.autograd.grad(
        torch.tril(ref_x, diagonal), (ref_x,), (utils.to_reference(grad),)
    )

    real = tb._tril_backward_kernel
    tb._tril_backward_kernel = _Spy()
    try:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["tril"])
            inp = x.clone().requires_grad_()
            out = torch.tril(inp, diagonal)
            (dx,) = torch.autograd.grad(out, (inp,), (grad,))
        finally:
            lib._destroy()
    finally:
        tb._tril_backward_kernel = real

    if flag_gems.tril is flag_gems.ops.tril:
        assert launches, "tril_backward Triton kernel was never launched"
    utils.gems_assert_close(dx, ref_dx, torch.float32)


@pytest.mark.tril_backward
def test_tril_backward_keeps_cpu_autograd():
    """Enabling one operator must not strip CPU autograd from unrelated ops.

    A *generic* ``Autograd`` fallthrough is a catch-all that every backend hits,
    so it also replaces ``AutogradCPU``'s formula and CPU leaves silently lose
    their autograd node -- ``torch.sin(cpu_leaf)` would return ``grad_fn=None``.
    The fallthrough must target the backend-specific Autograd key instead
    (``AutogradCUDA`` on NVIDIA). Regression guard for exactly that.
    """
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["tril"])
        cpu_leaf = torch.randn(8, requires_grad=True)
        out = torch.sin(cpu_leaf)
        assert type(out.grad_fn).__name__ == "SinBackward0", (
            f"CPU autograd was lost for torch.sin while only the target op "
            f"was enabled: grad_fn={out.grad_fn!r}"
        )
    finally:
        lib._destroy()


@pytest.mark.tril_backward
@pytest.mark.parametrize(
    "M, N, BLOCK_M, BLOCK_N, B",
    [
        (1, 1, 16, 16, 1),
        (33, 17, 16, 16, 1),
        (33, 17, 16, 16, 70000),  # grid.z would have been 70000
        (2, 3, 4, 8, 65536),
        (5, 7, 32, 32, 3),
    ],
)
def test_tril_backward_grid_decomposition(M, N, BLOCK_M, BLOCK_N, B):
    """The folded grid x recovers every (pid_n, pid_m, pb) exactly once.

    CUDA caps ``gridDim.y``/``.z`` at 65535, so the batch count is folded into
    ``gridDim.x`` and the block index is decomposed in-kernel. This recomputes
    the same decomposition on the host for a synthetic, large ``B`` -- it is a
    pure index-mapping check and runs no kernel.
    """
    num_n = -(-N // BLOCK_N)
    num_m = -(-M // BLOCK_M)
    total = num_n * num_m * B
    seen = set()
    for pid in range(total):
        pid_n = pid % num_n
        rest = pid // num_n
        pid_m = rest % num_m
        pb = rest // num_m
        assert 0 <= pid_n < num_n
        assert 0 <= pid_m < num_m
        assert 0 <= pb < B
        key = (pid_n, pid_m, pb)
        assert key not in seen, f"block {key} visited twice"
        seen.add(key)
    assert len(seen) == total
    # These logical tile IDs also fit the uncapped CUDA x-axis.
    assert total < 2**31


@pytest.mark.tril_backward
@pytest.mark.parametrize("shape", [(65536, 1, 1), (65536, 2, 2), (70000, 2, 3)])
def test_tril_backward_large_batch_launch(shape):
    """A real launch whose batch count exceeds the 65535 grid.y/.z cap.

    These shapes are tiny in bytes (65536 * 4 B), so this is a genuine
    end-to-end launch, not just an index check: it fails with "invalid argument"
    if the launch still puts the batch on grid.z.
    """
    grad = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ref_grad = utils.to_reference(grad)
    res_grad = flag_gems.tril_backward(grad, None, 0)
    utils.gems_assert_close(res_grad, torch.tril(ref_grad, 0), torch.float32)


@pytest.mark.tril_backward
@pytest.mark.parametrize("shape", [(129, 129), (3, 4, 33, 131)])
def test_tril_backward_capped_grid(monkeypatch, shape):
    """Force several grid strides and a partial final wave on CUDA too."""
    module = sys.modules["flag_gems.ops.tril_backward"]
    monkeypatch.setattr(module, "_GRID_LIMIT", 5)
    grad = torch.randn(shape, device=flag_gems.device).transpose(0, 1)
    expected = torch.tril(utils.to_reference(grad), -1)
    kernel = module._tril_backward_kernel
    with patch.object(kernel, "run", wraps=kernel.run) as launch:
        actual = module.tril_backward(grad, None, -1)
    grid = launch.call_args.kwargs["grid"]
    assert grid({"BLOCK_M": 32, "BLOCK_N": 32}) == (5,)
    utils.gems_assert_equal(actual, expected)


@pytest.mark.tril_backward
@pytest.mark.parametrize("batch", [65534, 65535, 65536])
def test_tril_backward_ascend_grid_boundary(monkeypatch, batch):
    # One tile per matrix for every autotune candidate. At 65536 the
    # first program must also handle the last matrix in a second wave.
    module = sys.modules["flag_gems.ops.tril_backward"]
    monkeypatch.setattr(module, "_GRID_LIMIT", 65535)
    grad = torch.randn((batch, 2, 3), device=flag_gems.device)
    expected = torch.tril(utils.to_reference(grad))
    kernel = module._tril_backward_kernel
    with patch.object(kernel, "run", wraps=kernel.run) as launch:
        actual = module.tril_backward(grad, None, 0)
    grid = launch.call_args.kwargs["grid"]
    assert grid({"BLOCK_M": 32, "BLOCK_N": 32}) == (min(batch, 65535),)
    utils.gems_assert_equal(actual, expected)
