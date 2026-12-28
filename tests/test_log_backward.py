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

# Vendor backends can replace ``flag_gems.log`` with a forward-only kernel,
# which replaces the generic implementation that carries the autograd bridge.
# Those backends keep the native ATen backward, so the backward cases below do
# not apply to them.
_BACKWARD_BRIDGE = "runtime.backend" not in flag_gems.log.__module__
_needs_bridge = pytest.mark.skipif(
    not _BACKWARD_BRIDGE,
    reason="this backend's log has no generic autograd bridge (#11821)",
)

# The bit-exact special-value table cannot be met on the enflame backend: its
# Triton float32 divide is one ulp away from the divider the native log kernel
# uses, so a division-based gradient differs in the last bit for the exactly
# representable inputs of the table.  The non-finite pattern assertions still
# hold; the tolerance-based backward cases pass with zero violations.
_skip_exact_rounding = pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="enflame Triton divide differs by one ulp from the native divider (#11821)",
)

# ``d/dx log(x) = g / x`` keeps a finite gradient for negative inputs even
# though the forward value is NaN, and both zeros and the infinities have to
# keep their sign.  The table below pins those cases against native autograd.
_SPECIAL_X = [
    0.0,
    -0.0,
    -1.0,
    -2.0,
    -0.5,
    -1e-30,
    1e-30,
    1.0,
    2.0,
    0.5,
    1e30,
    -1e30,
    float("inf"),
    float("-inf"),
    float("nan"),
]
_SPECIAL_GRAD = [1.0, -1.0, 0.0, 2.5, float("inf"), float("nan")]


@pytest.mark.log_backward
@_needs_bridge
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_backward(shape, dtype):
    """Compare the input gradient of ``log`` through the full autograd graph."""
    # Positive inputs keep the forward finite; the negative/zero/NaN domain is
    # covered by the special-value case below.
    res_inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.25
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(res_inp, True).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad, True)
    ref_out = torch.log(ref_inp)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]

    res_inp = res_inp.clone().requires_grad_(True)
    res_out = flag_gems.log(res_inp)
    assert "_LogFunction" in type(res_out.grad_fn).__name__
    res_in_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_backward
@_needs_bridge
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_backward_direct(shape, dtype):
    """``flag_gems.log`` called directly backpropagates through its bridge.

    The registered forward op is exercised without ``torch.log`` on the gems
    side, and the exported backward entry point is checked against the same
    native reference.
    """
    x = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.25
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(x, True).requires_grad_(True)
    ref_grad = utils.to_reference(grad, True)
    ref_in_grad = torch.autograd.grad(torch.log(ref_inp), ref_inp, ref_grad)[0]

    # Call the registered FlagGems forward op directly and let autograd drive
    # its Triton backward kernel.
    res_inp = x.clone().requires_grad_(True)
    res_out = flag_gems.log(res_inp)
    res_in_grad = torch.autograd.grad(res_out, res_inp, grad)[0]
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)

    # The exported backward entry point must agree with the graded path.
    helper_in_grad = flag_gems.log_backward(grad, x)
    utils.gems_assert_close(helper_in_grad, ref_in_grad, dtype)


@pytest.mark.log_backward
@_needs_bridge
@_skip_exact_rounding
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_backward_special_values(dtype):
    """Signed zeros, negative inputs, extremes, NaN and Inf in both arguments."""
    x = torch.tensor(_SPECIAL_X, dtype=dtype, device=flag_gems.device)
    grad = torch.tensor(_SPECIAL_GRAD, dtype=dtype, device=flag_gems.device)
    # Full cartesian product so every upstream gradient meets every input.
    x = x.repeat_interleave(grad.numel())
    grad = grad.repeat(x.numel() // grad.numel())

    # This case pins the in-dtype rounding, not a wider-type value, so the
    # reference is native autograd in the same dtype on the same device.
    ref_inp = x.clone().requires_grad_(True)
    ref_in_grad = torch.autograd.grad(torch.log(ref_inp), ref_inp, grad)[0]

    res_inp = x.clone().requires_grad_(True)
    res_out = flag_gems.log(res_inp)
    res_in_grad = torch.autograd.grad(res_out, res_inp, grad)[0]

    # Same dtype and a bit-exact match: NaN pairs compare NaN-aware, and
    # signed infinities must keep their sign (torch.testing distinguishes
    # +inf from -inf).
    assert res_in_grad.dtype == ref_in_grad.dtype
    utils.gems_assert_equal(
        res_in_grad, utils.to_reference(ref_in_grad), equal_nan=True
    )


@pytest.mark.log_backward
@_needs_bridge
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_backward_non_contiguous(dtype):
    """Strided input and a stride-0 (broadcast) upstream gradient."""
    base = torch.rand(48, 64, dtype=dtype, device=flag_gems.device) + 0.25
    x = base.t()
    assert not x.is_contiguous()

    out_grad = torch.randn(1, 48, dtype=dtype, device=flag_gems.device).expand(64, 48)
    assert out_grad.stride() == (0, 1)

    ref_inp = utils.to_reference(x, True).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad, True)
    ref_out = torch.log(ref_inp)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]

    res_inp = x.clone().requires_grad_(True)
    res_out = flag_gems.log(res_inp)
    res_in_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]

    assert res_in_grad.shape == ref_in_grad.shape
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_backward
@_needs_bridge
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_backward_permuted_3d(dtype):
    """A three-axis permutation keeps three independent strides."""
    base = torch.rand(8, 12, 16, dtype=dtype, device=flag_gems.device) + 0.25
    x = base.permute(2, 0, 1)
    out_grad = torch.randn(16, 8, 12, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(x, True).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad, True)
    ref_in_grad = torch.autograd.grad(torch.log(ref_inp), ref_inp, ref_grad)[0]

    res_inp = x.clone().requires_grad_(True)
    res_out = flag_gems.log(res_inp)
    res_in_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_backward
@_needs_bridge
@pytest.mark.parametrize("shape", [(0,), (5, 0, 0), (0, 7)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_backward_empty(shape, dtype):
    """Zero-sized inputs produce an empty gradient without launching work."""
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.empty_like(x)

    ref_inp = utils.to_reference(x, True).requires_grad_(True)
    ref_out = torch.log(ref_inp)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad, True))[
        0
    ]

    res_inp = x.clone().requires_grad_(True)
    res_out = flag_gems.log(res_inp)
    res_in_grad = torch.autograd.grad(res_out, res_inp, grad)[0]

    assert res_in_grad.shape == ref_in_grad.shape
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_backward_reused_graph_unaligned_gradient(dtype):
    # A cached launch must consume each runtime gradient, including an aligned
    # tensor followed by a contiguous storage-offset view on the same graph.
    shape = (8, 16)
    x = (
        torch.rand(shape, device=flag_gems.device, dtype=dtype) + 0.25
    ).requires_grad_()
    ref_x = utils.to_reference(x.detach().clone(), True).requires_grad_()
    out = flag_gems.log(x)
    ref_out = torch.log(ref_x)
    for offset in (0, 1):
        storage = torch.randn(x.numel() + offset, device=x.device, dtype=dtype)
        grad = storage[offset:].reshape(shape)
        actual = torch.autograd.grad(out, x, grad, retain_graph=True)[0]
        expected = torch.autograd.grad(
            ref_out, ref_x, utils.to_reference(grad, True), retain_graph=True
        )[0]
        utils.gems_assert_close(actual, expected, dtype)
