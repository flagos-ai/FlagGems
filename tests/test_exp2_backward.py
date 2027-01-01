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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

_M_LN2 = math.log(2.0)

# The bit-exact comparison against the eager autograd chain is validated on
# NVIDIA, where the kernel's libdevice ``exp2`` matches ATen's ``exp2f``
# bitwise. Other vendors' libdevice implementations round differently, so the
# exactness contract only holds there; fall back to a tolerance comparison.
_IS_NVIDIA = flag_gems.vendor_name == "nvidia"


def _exp2_backward_reference(grad_output, x):
    """Gradient of ``exp2``, reproducing ATen's per-op rounding order.

    ATen has no dedicated backward kernel for ``exp2``: the autograd formula is
    ``grad * result.conj() * M_LN2``, where ``result`` is the forward output
    already rounded to the storage dtype. Every step of that formula is a
    separate elementwise kernel whose result is written back in the storage
    dtype (fp16/bf16 included), so the reference below rounds at the same
    places and is bit-exact against ``torch.autograd.grad(torch.exp2(x), x)``.
    """
    if x.numel() == 0:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    # The forward result is materialised in the storage dtype first.
    y = torch.exp2(x)
    return (grad_output * y) * _M_LN2


@pytest.mark.exp2_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp2_backward_bit_exact(shape, dtype):
    """Bit-exactness against the eager on-device autograd chain (NVIDIA).

    The kernel rounds each intermediate (exp2, grad mul, constant mul) to
    the storage dtype, the same places ATen's two-kernel chain does, so the
    comparison is exact rather than tolerance based. On other vendors the
    libdevice ``exp2`` rounding differs from ATen's CUDA ``exp2f``, so the
    assert drops to a tolerance-based close check instead of an equality.
    """
    torch.manual_seed(0)
    grad_output = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_grad = _exp2_backward_reference(grad_output, x)
    res_grad = flag_gems.exp2_backward(grad_output, x)

    # The reference is built on ``flag_gems.device`` from the on-device inputs,
    # so move both sides to the CPU explicitly: in ``--ref=cpu`` mode
    # ``utils.to_cpu`` only relocates ``res`` and would otherwise leave ``ref``
    # on the accelerator.
    res_ref = utils.to_reference(res_grad)
    ref_ref = utils.to_reference(ref_grad)
    if _IS_NVIDIA:
        utils.gems_assert_equal(res_ref, ref_ref)
    else:
        utils.gems_assert_close(res_ref, ref_ref, dtype)


@pytest.mark.exp2_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp2_backward_autograd(dtype):
    # ``aten::exp2`` keeps ATen's own autograd formula node, so the gradient has
    # to be driven through the FlagGems autograd bridge explicitly; otherwise
    # this would exercise the native chain instead of the Triton kernel.
    torch.manual_seed(0)
    inp = torch.randn((1024,), dtype=dtype, device=flag_gems.device, requires_grad=True)
    out = flag_gems.Exp2Function.apply(inp)
    assert out.requires_grad and out.grad_fn is not None

    grad_output = torch.randn_like(out)
    (res_grad,) = torch.autograd.grad(out, (inp,), (grad_output,))

    ref_grad = _exp2_backward_reference(grad_output, inp)
    res_ref = utils.to_reference(res_grad)
    ref_ref = utils.to_reference(ref_grad)
    # Same contract as ``test_exp2_backward_bit_exact``: exact on NVIDIA, where
    # libdevice ``exp2`` rounds like ATen's ``exp2f``; other vendors (Ascend)
    # round differently, so use a tolerance comparison there.
    if _IS_NVIDIA:
        utils.gems_assert_equal(res_ref, ref_ref)
    else:
        utils.gems_assert_close(res_ref, ref_ref, dtype)


@pytest.mark.exp2_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp2_backward_non_contiguous(dtype):
    torch.manual_seed(0)
    base = torch.randn((64, 64), dtype=dtype, device=flag_gems.device)
    x = base.t()
    assert not x.is_contiguous()
    grad_output = torch.randn_like(x)

    ref_grad = _exp2_backward_reference(grad_output, x)
    res_grad = flag_gems.exp2_backward(grad_output, x)

    res_ref = utils.to_reference(res_grad)
    ref_ref = utils.to_reference(ref_grad)
    # Same contract as ``test_exp2_backward_bit_exact``: exact on NVIDIA, where
    # libdevice ``exp2`` rounds like ATen's ``exp2f``; other vendors (Ascend)
    # round differently, so use a tolerance comparison there.
    if _IS_NVIDIA:
        utils.gems_assert_equal(res_ref, ref_ref)
    else:
        utils.gems_assert_close(res_ref, ref_ref, dtype)


@pytest.mark.exp2_backward
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="FP64 is not supported on this backend"
)
@pytest.mark.parametrize("shape", [(2, 19, 7), (1024,)])
def test_exp2_backward_fp64(shape):
    """fp64 keeps the whole backward chain in double precision.

    The low-precision kernel computes in fp32; with ``x=0`` and
    ``grad_output=1e40`` that cast overflows to ``inf`` while ATen (and this
    fp64 path) return ``grad * exp2(0) * ln(2)`` exactly.
    """
    torch.manual_seed(0)
    grad_output = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)
    x = torch.randn(shape, dtype=torch.float64, device=flag_gems.device)
    # Force an extreme magnitude so an fp32 recompute would overflow.
    grad_output.view(-1)[0] = 1e40
    x.view(-1)[0] = 0.0

    ref_grad = _exp2_backward_reference(grad_output, x)
    res_grad = flag_gems.exp2_backward(grad_output, x)

    assert res_grad.dtype == torch.float64
    utils.gems_assert_equal(utils.to_reference(res_grad), utils.to_reference(ref_grad))


@pytest.mark.exp2_backward
def test_exp2_backward_dispatch():
    """The registered forward and the bridge share one gradient.

    ``flag_gems.only_enable`` installs the same registration the public enable
    path uses, so the forward that runs here is the FlagGems ``exp2`` kernel.
    Comparing its gradient against the fp64 autograd reference taken before the
    registration proves the bridge is reachable from a dispatched forward.
    """
    x = torch.randn((32, 48), dtype=torch.float32, device=flag_gems.device)
    grad_output = torch.randn_like(x)

    ref_inp = utils.to_reference(x, True).requires_grad_(True)
    ref_grad = utils.to_reference(grad_output, True)
    (ref_grad_in,) = torch.autograd.grad(torch.exp2(ref_inp), (ref_inp,), (ref_grad,))

    lib = torch.library.Library("aten", "IMPL")
    try:
        # Scoped registration: unlike the global ``flag_gems.use_gems()`` context
        # manager, a private Library tears the override down in ``finally`` and
        # leaves the native ``torch.exp2`` measured above untouched elsewhere.
        flag_gems.only_enable(lib=lib, include=["exp2"])
        inp = x.clone().requires_grad_(True)
        # Drive the public entry point: the device-key registration must be
        # paired with an Autograd fallthrough for ``torch.exp2`` to keep the
        # FlagGems node; calling ``Exp2Function.apply`` directly would bypass
        # the dispatcher and hide a dead bridge.
        out = torch.exp2(inp)
        assert type(out.grad_fn).__name__ == "Exp2FunctionBackward"
        (res_grad,) = torch.autograd.grad(out, (inp,), (grad_output,))
    finally:
        lib._destroy()

    utils.gems_assert_close(res_grad, ref_grad_in, torch.float32)
