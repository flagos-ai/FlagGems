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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _generic_impl_attaches_autograd():
    """Whether the resolved ``cos`` is the generic wrapper-owned implementation.

    ``_FULL_CONFIG`` registers an Autograd fallthrough for ``cos`` so that
    ``torch.cos`` runs ``CosFunction`` (and with it the Triton backward
    kernel). A backend that only overrides the forward -- ``_kunlunxin``,
    ``_cambricon``, ``_spacemit``, ``_sunrise``, ``_enflame``, ``_tsingmicro``
    -- keeps ATen's ``CosBackward0`` instead, so the FlagGems node and kernel
    assertions below do not describe that path.
    """
    return bool(getattr(flag_gems.cos, "attaches_autograd", False))


# Assertions that only hold when ``CosFunction`` owns the differentiable path:
# the ``grad_fn`` is the FlagGems node and the Triton backward kernel launches.
needs_generic_autograd = pytest.mark.skipif(
    not _generic_impl_attaches_autograd(),
    reason="cos is a forward-only backend override here; ATen owns the backward",
)


@pytest.mark.cos
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.cos(ref_inp)
    res_out = flag_gems.cos(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.cos_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.cos_(ref_inp)
    res_out = flag_gems.cos_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.cos_backward
@needs_generic_autograd
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos_backward(shape, dtype):
    """Drive the gradient through the autograd of the forward ``cos``."""
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    ref_grad = utils.to_reference(out_grad)

    (res_in_grad,) = torch.autograd.grad(flag_gems.cos(inp), inp, out_grad)
    (ref_in_grad,) = torch.autograd.grad(torch.cos(ref_inp), ref_inp, ref_grad)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.cos_backward
@needs_generic_autograd
@pytest.mark.parametrize("grad_requires_grad", [False, True])
def test_cos_backward_double_backward(grad_requires_grad):
    x = torch.tensor([0.0, 0.75, -2.0], device=flag_gems.device)
    grad = x.new_tensor([1.0, -0.5, 3.0])
    grad_grad = x.new_tensor([2.0, 1.5, -1.0])

    def double_backward(op, inp, g, gg):
        inp = inp.detach().requires_grad_()
        g = g.detach().requires_grad_(grad_requires_grad)
        (dx,) = torch.autograd.grad(op(inp), inp, g, create_graph=True)
        targets = (inp, g) if grad_requires_grad else (inp,)
        return torch.autograd.grad(dx, targets, gg)

    ref = double_backward(
        torch.cos,
        utils.to_reference(x),
        utils.to_reference(grad),
        utils.to_reference(grad_grad),
    )
    result = double_backward(flag_gems.cos, x, grad, grad_grad)
    for actual, expected in zip(result, ref):
        utils.gems_assert_close(actual, expected, x.dtype)


@pytest.mark.cos_backward
def test_cos_backward_high_rank_mixed_dtype():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side native aten cos backward aborts on rank-9 "
            "transposed fp16 input before flag_gems.cos_backward runs; "
            "the kernel is validated with --ref cpu"
        )
    # Ascend's aclnnInplaceNormal caps rank at 8. Rank 9 exercises the fallback elsewhere.
    rank = 8 if flag_gems.vendor_name == "ascend" else 9
    x = torch.randn((2,) * rank, dtype=torch.float16, device=flag_gems.device)
    x = x.transpose(0, -1)
    grad = torch.randn((2, 1), dtype=torch.float32, device=x.device).expand_as(x)
    ref_x = utils.to_reference(x).float().requires_grad_()
    (ref,) = torch.autograd.grad(torch.cos(ref_x), ref_x, utils.to_reference(grad))
    utils.gems_assert_close(flag_gems.cos_backward(grad, x), ref, torch.float32)


@pytest.mark.cos_backward
@needs_generic_autograd
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos_backward_expanded_grad(dtype):
    """An expanded upstream gradient is non-contiguous and must not be read linearly."""
    x = torch.randn((7, 13), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_x = utils.to_reference(x.detach()).requires_grad_()
    grad = torch.randn((7, 1), dtype=dtype, device=x.device).expand_as(x)

    (dx,) = torch.autograd.grad(flag_gems.cos(x), x, grad)
    (ref_dx,) = torch.autograd.grad(torch.cos(ref_x), ref_x, utils.to_reference(grad))
    utils.gems_assert_close(dx, ref_dx, dtype)


@pytest.mark.cos_backward
@needs_generic_autograd
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos_backward_noncontiguous_input(dtype):
    x = torch.randn((7, 13), dtype=dtype, device=flag_gems.device).t().requires_grad_()
    ref_x = utils.to_reference(x.detach()).requires_grad_()
    grad = torch.randn(x.shape, dtype=dtype, device=x.device)

    (dx,) = torch.autograd.grad(flag_gems.cos(x), x, grad)
    (ref_dx,) = torch.autograd.grad(torch.cos(ref_x), ref_x, utils.to_reference(grad))
    utils.gems_assert_close(dx, ref_dx, dtype)


@pytest.mark.cos_backward
@needs_generic_autograd
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos_backward_broadcast_grad(dtype):
    """A broadcast upstream gradient (1, N) against (M, N) must expand correctly."""
    x = torch.randn((5, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_x = utils.to_reference(x.detach()).requires_grad_()
    grad = torch.randn((1, 4), dtype=dtype, device=x.device).expand(5, 4)

    (dx,) = torch.autograd.grad(flag_gems.cos(x), x, grad)
    (ref_dx,) = torch.autograd.grad(torch.cos(ref_x), ref_x, utils.to_reference(grad))
    utils.gems_assert_close(dx, ref_dx, dtype)


@pytest.mark.cos_backward
@needs_generic_autograd
@pytest.mark.parametrize("shape", [(0,), (4, 0), (2, 0, 3)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos_backward_empty(shape, dtype):
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_x = utils.to_reference(x.detach()).requires_grad_()
    grad = torch.empty(shape, dtype=dtype, device=flag_gems.device)

    (dx,) = torch.autograd.grad(flag_gems.cos(x), x, grad)
    (ref_dx,) = torch.autograd.grad(torch.cos(ref_x), ref_x, utils.to_reference(grad))
    utils.gems_assert_close(dx, ref_dx, dtype)


@pytest.mark.cos_backward
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="fp64 not supported on this backend"
)
def test_cos_backward_fp64_keeps_double_precision():
    """A float64 input must reach ``sin`` as float64, not rounded to float32.

    The kernel used to do an unconditional ``x.to(tl.float32)``, which rounds
    the argument before ``sin``. At ``x = 16777217`` (exactly representable in
    fp64, one above the fp32 integer range) the fp32 rounding moves the
    argument by half a period: ATen returns ``-0.10583`` while the kernel
    returned ``+0.77956`` -- the wrong sign. The remaining values are chosen so
    the eighth significant digit differs between an fp32 and an fp64 ``sin``,
    which makes any silent downcast visible even without a sign flip.
    """
    vals = [16777217.0, 1e8 + 0.5, 123456789.123456, 1.23456789012345]
    x = torch.tensor(vals, dtype=torch.float64, device=flag_gems.device)
    grad = torch.ones_like(x)
    ref_x = utils.to_reference(x.detach().clone()).requires_grad_()

    res = flag_gems.cos_backward(grad, x)
    (ref,) = torch.autograd.grad(
        torch.cos(ref_x), (ref_x,), (utils.to_reference(grad),)
    )

    utils.gems_assert_close(res, ref, torch.float64, atol=1e-14)
    # Compare the error to zero so the helper's fp64 rtol (1e-7) cannot hide a downcast.
    error = utils.to_reference(res) - ref
    utils.gems_assert_close(error, torch.zeros_like(ref), torch.float64, atol=1e-14)
    # ``16777217`` rounds to ``16777216`` in fp32 and ``-sin`` of that is
    # *positive*, so a silent downcast flips the sign. ATen returns ``-0.10583``.
    assert res[0].item() < 0
    expected = utils.to_reference(x.new_tensor([-0.10583256734754364]))
    utils.gems_assert_close(res[:1], expected, torch.float64, atol=1e-14)


@pytest.mark.cos_backward
def test_cos_backward_large_argument():
    """``-sin(x)`` must stay accurate for large |x|.

    Regression for the previous inline-PTX ``sin.approx.f32`` path, which does
    no argument reduction and returned 0.4713967 at ``x = 1e6`` where the exact
    value is 0.3499935. That approximation is only valid on the NVIDIA hardware
    instruction and additionally failed to compile on Hygon ``gfx936``.
    """
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip(
            "sin argument reduction for large arguments is not supported now on this backend"
        )
    x = torch.tensor([1e6], dtype=torch.float32, device=flag_gems.device)
    grad = torch.ones_like(x)
    ref_x = utils.to_reference(x.detach().clone())
    ref_grad = utils.to_reference(grad)

    res = flag_gems.cos_backward(grad, x)
    (ref,) = torch.autograd.grad(
        torch.cos(ref_x.requires_grad_()), (ref_x,), (ref_grad,)
    )

    # Pin the expected value so a future approximation cannot silently reappear
    # behind a loose tolerance.
    expected = utils.to_reference(torch.full_like(x, 0.3499935))
    utils.gems_assert_close(res, expected, torch.float32)
    utils.gems_assert_close(res, ref, torch.float32)


@pytest.mark.cos_backward
def test_cos_backward_large_argument_noncontiguous():
    """Same accuracy check on the non-contiguous path (the strided kernel)."""
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip(
            "sin argument reduction for large arguments is not supported now on this backend"
        )
    base = torch.tensor([[1e6, 1e6], [1e6, 1e6]], dtype=torch.float32)
    x = base.to(flag_gems.device).t()
    assert not x.is_contiguous()
    grad = torch.ones_like(x)
    ref_x = utils.to_reference(x.detach().clone()).t()
    ref_grad = utils.to_reference(grad)

    res = flag_gems.cos_backward(grad, x)
    (ref,) = torch.autograd.grad(
        torch.cos(ref_x.requires_grad_()), (ref_x,), (ref_grad,)
    )

    expected = utils.to_reference(torch.full_like(x, 0.3499935))
    utils.gems_assert_close(res, expected, torch.float32)
    utils.gems_assert_close(res, ref, torch.float32)


@pytest.mark.cos_backward
@needs_generic_autograd
def test_cos_backward_large_argument_autograd():
    """End-to-end: ``torch.cos`` under the FlagGems registration, ``x = 1e6``."""
    if flag_gems.vendor_name == "tsingmicro":
        pytest.skip(
            "sin argument reduction for large arguments is not supported now on this backend"
        )
    x = torch.tensor([1e6], dtype=torch.float32, device=flag_gems.device)
    grad = torch.ones_like(x)
    ref_x = utils.to_reference(x.detach().clone()).requires_grad_()
    (ref_dx,) = torch.autograd.grad(
        torch.cos(ref_x), (ref_x,), (utils.to_reference(grad),)
    )

    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["cos"])
        inp = x.clone().requires_grad_()
        out = torch.cos(inp)
        assert type(out.grad_fn).__name__ == "CosFunctionBackward", type(
            out.grad_fn
        ).__name__
        (dx,) = torch.autograd.grad(out, (inp,), (grad,))
    finally:
        lib._destroy()

    expected = utils.to_reference(torch.full_like(x, 0.3499935))
    utils.gems_assert_close(dx, expected, torch.float32)
    utils.gems_assert_close(dx, ref_dx, torch.float32)


@pytest.mark.cos_backward
@needs_generic_autograd
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cos_backward_dispatch_uses_gems_kernel(dtype):
    """``torch.cos`` under ``only_enable`` must run the FlagGems backward kernel.

    Two pieces of evidence are required, because a matching number alone would
    also be produced by ATen's own ``CosBackward0``: the ``grad_fn`` must be the
    FlagGems autograd node, and the Triton kernel launch counter must advance.
    """
    import sys

    cb = sys.modules["flag_gems.ops.cos_backward"]
    launches = []

    class _Spy:
        # ``launch[grid](...)`` is the Triton call form; count and delegate.
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launches.append(grid)
                return real[grid](*args, **kwargs)

            return launch

    x = torch.randn((64, 48), dtype=dtype, device=flag_gems.device)
    grad = torch.randn_like(x)
    ref_x = utils.to_reference(x.detach().clone()).requires_grad_()
    (ref_dx,) = torch.autograd.grad(
        torch.cos(ref_x), (ref_x,), (utils.to_reference(grad),)
    )

    real = cb._cos_backward_flat
    cb._cos_backward_flat = _Spy()
    try:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["cos"])
            inp = x.clone().requires_grad_()
            out = torch.cos(inp)
            assert type(out.grad_fn).__name__ == "CosFunctionBackward", type(
                out.grad_fn
            ).__name__
            (dx,) = torch.autograd.grad(out, (inp,), (grad,))
        finally:
            lib._destroy()
    finally:
        cb._cos_backward_flat = real

    assert len(launches) == 1, f"expected one Triton launch, got {len(launches)}"
    utils.gems_assert_close(dx, ref_dx, dtype)


@pytest.mark.cos_backward
@needs_generic_autograd
def test_cos_backward_keeps_cpu_autograd():
    """Enabling one operator must not strip CPU autograd from unrelated ops.

    A *generic* ``Autograd`` fallthrough is a catch-all that every backend hits,
    so it also replaces ``AutogradCPU``'s formula and CPU leaves silently lose
    their autograd node -- ``torch.sin(cpu_leaf)` would return ``grad_fn=None``.
    The fallthrough must target the backend-specific Autograd key instead
    (``AutogradCUDA`` on NVIDIA). Regression guard for exactly that.
    """
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["cos"])
        # Native CPU autograd also passes this check if nothing was registered.
        assert "cos" in flag_gems.current_work_registrar.get_all_keys()
        cpu_leaf = torch.randn(8, requires_grad=True)
        out = torch.sin(cpu_leaf)
        assert type(out.grad_fn).__name__ == "SinBackward0", (
            f"CPU autograd was lost for torch.sin while only the target op "
            f"was enabled: grad_fn={out.grad_fn!r}"
        )
    finally:
        lib._destroy()


@pytest.mark.cos_backward
def test_cos_backward_forward_only_override_keeps_aten_autograd():
    """A forward-only override must not inherit the Autograd fallthrough.

    ``_FULL_CONFIG`` declares the fallthrough for the generic ``cos`` so that
    ``CosFunction`` owns the differentiable path. Several backends
    (``_kunlunxin``, ``_cambricon``, ``_spacemit``, ``_sunrise``, ``_enflame``,
    ``_tsingmicro``) override only the forward and rely on ATen's
    ``CosBackward0`` -- they publish no ``CosFunction``. Applying the
    fallthrough to them dropped that formula, so ``torch.cos`` returned a
    tensor with ``grad_fn=None`` and training silently lost the gradient.

    The override is installed the way ``SpecOpRegistrar`` does it: the module
    global ``flag_gems.cos`` is replaced while ``_FULL_CONFIG`` keeps the
    generic entry, which is what ``_resolve_live_override`` resolves against.
    """
    import sys

    generic_cos = flag_gems.cos
    forward_only_impl = sys.modules["flag_gems.ops.cos"].cos_func

    # A backend override is a plain function that launches the tuned kernel and
    # builds no autograd node -- the shape of ``_kunlunxin/ops/cos.py``:
    # ``def cos(A): return cos_func(A)``.
    def cos(A):
        return forward_only_impl(A)

    x = torch.randn((16, 8), dtype=torch.float32, device=flag_gems.device)
    grad = torch.randn_like(x)
    ref_inp = utils.to_reference(x.detach().clone()).requires_grad_()
    (ref_dx,) = torch.autograd.grad(
        torch.cos(ref_inp), ref_inp, utils.to_reference(grad)
    )

    flag_gems.cos = cos
    try:
        lib = torch.library.Library("aten", "IMPL")
        try:
            flag_gems.only_enable(lib=lib, include=["cos"])
            assert "cos" in flag_gems.current_work_registrar.get_all_keys(), (
                "the forward-only override was not registered at all, so this "
                "test would not exercise the fallthrough"
            )
            inp = x.detach().clone().requires_grad_()
            out = torch.cos(inp)
            assert type(out.grad_fn).__name__ == "CosBackward0", (
                "the Autograd fallthrough leaked onto a forward-only override: "
                f"grad_fn={out.grad_fn!r}"
            )
            (dx,) = torch.autograd.grad(out, inp, grad)
        finally:
            lib._destroy()
    finally:
        flag_gems.cos = generic_cos

    utils.gems_assert_close(dx, ref_dx, torch.float32)
