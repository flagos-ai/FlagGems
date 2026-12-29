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

import inspect

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# A backend may replace ``flag_gems.log_normal`` with its own kernel.  The
# backward cases below need that implementation to carry an autograd bridge,
# i.e. to wrap the forward in a ``torch.autograd.Function``; a forward-only
# override returns a tensor with no ``grad_fn`` and the cases cannot apply.
# Look for the bridge in whichever module the exported function comes from, so
# both the generic and a bridged vendor override run, and only a forward-only
# override skips.
_LOG_NORMAL_MODULE = inspect.getmodule(flag_gems.log_normal)
_BACKWARD_BRIDGE = _LOG_NORMAL_MODULE is not None and any(
    isinstance(value, type) and issubclass(value, torch.autograd.Function)
    for value in vars(_LOG_NORMAL_MODULE).values()
)
_needs_bridge = pytest.mark.skipif(
    not _BACKWARD_BRIDGE,
    reason="this backend's log_normal has no autograd bridge",
)


@pytest.mark.log_normal_backward_
@_needs_bridge
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_normal_backward_(shape, dtype):
    """Input gradient of ``log_normal`` through the full autograd graph.

    ``aten::log_normal`` samples ``exp(mean + std * z)`` from the generator and
    only reads ``self`` for its shape/dtype/device, so native autograd returns
    a zero input gradient.  The FlagGems backward must match it exactly.
    """
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_inp = res_inp.requires_grad_(True)
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(res_inp.detach(), False).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad, False)
    ref_out = torch.ops.aten.log_normal(ref_inp)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]

    res_out = flag_gems.log_normal(res_inp)
    assert "_LogNormalFunction" in type(res_out.grad_fn).__name__
    res_in_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_normal_backward_
@_needs_bridge
@pytest.mark.parametrize("shape", [(1024,), (64, 128), (20, 320, 15)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("mean,std", [(1.0, 2.0), (0.0, 0.5), (-1.0, 3.0)])
def test_log_normal_backward_params(shape, dtype, mean, std):
    """The scalar mean/std parameters do not change the zero input gradient."""
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_inp = res_inp.requires_grad_(True)
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(res_inp.detach(), False).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad, False)
    ref_out = torch.ops.aten.log_normal(ref_inp, mean, std)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]

    res_out = flag_gems.log_normal(res_inp, mean=mean, std=std)
    res_in_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_normal_backward_
@_needs_bridge
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_normal_backward_non_contiguous(dtype):
    """A strided input and a stride-0 upstream gradient keep the zero grad."""
    base = torch.randn(48, 64, dtype=dtype, device=flag_gems.device)
    res_inp = base.t().requires_grad_(True)
    assert not res_inp.is_contiguous()
    out_grad = torch.randn(1, 48, dtype=dtype, device=flag_gems.device).expand(64, 48)
    assert out_grad.stride() == (0, 1)

    ref_inp = utils.to_reference(base.t().detach(), False).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad.detach(), False)
    ref_out = torch.ops.aten.log_normal(ref_inp)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]

    res_out = flag_gems.log_normal(res_inp)
    res_in_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_normal_backward_
@_needs_bridge
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_normal_backward_empty(dtype):
    """Empty inputs must not launch a zero-sized grid."""
    res_inp = torch.randn(5, 0, 0, dtype=dtype, device=flag_gems.device)
    res_inp = res_inp.requires_grad_(True)
    out_grad = torch.randn(5, 0, 0, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(res_inp.detach(), False).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad, False)
    ref_out = torch.ops.aten.log_normal(ref_inp)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]

    res_out = flag_gems.log_normal(res_inp)
    res_in_grad = torch.autograd.grad(res_out, res_inp, out_grad)[0]

    assert res_in_grad.shape == ref_in_grad.shape
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.log_normal_backward_
@_needs_bridge
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_log_normal_backward_direct(dtype):
    """The exported entry point materialises the same zero gradient."""
    # A compact matrix validates the public zero-gradient entry point.
    shape = (64, 128)
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_inp = res_inp.requires_grad_(True)
    out_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(res_inp.detach(), False).requires_grad_(True)
    ref_grad = utils.to_reference(out_grad, False)
    ref_out = torch.ops.aten.log_normal(ref_inp)
    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]

    # The bridge must be installed on the forward wrapper as well.
    res_out = flag_gems.log_normal(res_inp)
    torch.autograd.grad(res_out, res_inp, out_grad)
    res_in_grad = flag_gems.log_normal_backward_(out_grad)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)
