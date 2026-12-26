# Copyright 2026, The FlagOS Contributors.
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


def _target_shape(shape):
    """A legal broadcast target for *shape* (mirrors expand_copy's helper)."""
    ndim = len(shape)
    if ndim == 0:
        return (2, 3)
    if ndim == 1:
        return (2, 3) if shape[0] == 1 else (2, shape[0])
    target = list(shape)
    if target[0] == 1:
        target[0] = 2
    elif target[-1] == 1:
        target[-1] = 2
    elif target[0] > 1:
        target = [2] + target
    else:
        target[-1] = target[-1] * 2 if target[-1] > 1 else 4
    return tuple(target)


@pytest.mark.expand
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_expand(shape, dtype):
    # ``aten::expand`` returns a zero-copy view with broadcast singleton
    # dimensions stretched; the FlagGems entry must alias the same storage.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    target_shape = _target_shape(shape)

    ref_out = ref_inp.expand(target_shape)
    res_out = flag_gems.expand(inp, target_shape)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out.shape == target_shape


@pytest.mark.expand
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_expand_same_shape(shape, dtype):
    # Expanding to the input's own shape is the identity view.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = ref_inp.expand(shape)
    res_out = flag_gems.expand(inp, shape)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.expand
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_expand_autograd_bridge(shape, dtype):
    # Under autograd the entry routes through the ExpandFunction bridge; the
    # backward sums grad_output over every broadcast dimension.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp.detach().clone()).requires_grad_(True)
    target_shape = _target_shape(shape)

    ref_out = ref_inp.expand(target_shape)
    (ref_grad,) = torch.autograd.grad(ref_out.sum(), ref_inp)

    res_out = flag_gems.expand(inp, target_shape)
    assert res_out.grad_fn is not None
    res_out.sum().backward()

    utils.gems_assert_close(inp.grad, ref_grad, dtype)


@pytest.mark.expand
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_expand_inplace_view_semantics(shape, dtype):
    # The returned view aliases the input storage: writes through the view
    # are visible in the base tensor (matching ATen's expand contract).
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    target_shape = _target_shape(shape)

    res_out = flag_gems.expand(inp, target_shape)
    res_out.fill_(0.0)
    assert bool((inp == 0).all().item())
    del ref_inp  # keep symmetric reference handling explicit
