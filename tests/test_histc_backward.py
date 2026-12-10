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

from .accuracy_utils import TO_CPU, gems_assert_close, gems_assert_equal, to_reference


# Keep values deterministic and away from histc bin boundaries, where tiny
# rounding differences can move one element into an adjacent bin.
def make_histc_input(shape, dtype, device, min_val=0.0, max_val=10.0):
    numel = 1
    for dim in shape:
        numel *= dim

    bucket_ids = torch.arange(numel, device=device) % 100
    inp = min_val + (bucket_ids.to(dtype) + 0.5) * ((max_val - min_val) / 100)
    return inp.reshape(shape)


HISTC_SHAPES = [(64,), (1024,), (100, 100)]
HISTC_BINS = [10, 50]
# Match the forward test suite: the histc kernel's atomic counters saturate for
# narrow dtypes with large per-bin counts, so the accuracy sweep uses float32.
HISTC_DTYPES = [torch.float32]


@pytest.mark.histc_backward
@pytest.mark.parametrize("shape", HISTC_SHAPES)
@pytest.mark.parametrize("bins", HISTC_BINS)
@pytest.mark.parametrize("dtype", HISTC_DTYPES)
def test_histc_backward(shape, bins, dtype):
    inp = make_histc_input(shape, dtype, flag_gems.device).requires_grad_()
    ref_inp = to_reference(inp, True)

    # ATen defines no derivative for histc (its output carries no grad_fn).
    # Route both sides through a differentiable consumer so the zero-gradient
    # contribution of histc can be observed by the autograd engine.
    hist_weights = torch.randn(bins, dtype=dtype, device=flag_gems.device)
    hist_weights = hist_weights.requires_grad_()
    ref_hist_weights = to_reference(hist_weights, True)

    ref_hist = torch.histc(ref_inp, bins=bins, min=0, max=10)
    res_hist = flag_gems.histc(inp, bins=bins, min=0, max=10)
    gems_assert_close(res_hist, ref_hist, dtype)

    ref_out = ref_hist * ref_hist_weights
    res_out = res_hist * hist_weights

    out_grad = torch.randn_like(res_out)
    ref_grad = to_reference(out_grad, True)

    ref_inp_grad, _ = torch.autograd.grad(
        ref_out, (ref_inp, ref_hist_weights), ref_grad, allow_unused=True
    )
    res_inp_grad, _ = torch.autograd.grad(
        res_out, (inp, hist_weights), out_grad, allow_unused=True
    )

    # The histogram contributes zero gradient, so the input gradient is zero exactly.
    gems_assert_equal(res_inp_grad, to_reference(torch.zeros_like(inp)))


@pytest.mark.histc_backward
@pytest.mark.parametrize("dtype", HISTC_DTYPES)
def test_histc_backward_empty(dtype):
    if TO_CPU:
        pytest.skip("histc empty-input edge needs a device reduction")
    inp = torch.empty((0,), dtype=dtype, device=flag_gems.device).requires_grad_()

    hist_weights = torch.randn(10, dtype=dtype, device=flag_gems.device)
    hist_weights = hist_weights.requires_grad_()

    ref_hist = torch.histc(to_reference(inp), bins=10, min=0, max=10)
    res_hist = flag_gems.histc(inp, bins=10, min=0, max=10)
    gems_assert_close(res_hist, ref_hist, dtype)

    ref_out = ref_hist * to_reference(hist_weights)
    res_out = res_hist * hist_weights

    out_grad = torch.randn_like(res_out)
    (res_w_grad,) = torch.autograd.grad(res_out, hist_weights, out_grad)
    (ref_w_grad,) = torch.autograd.grad(
        ref_out, to_reference(hist_weights), to_reference(out_grad)
    )
    gems_assert_close(res_w_grad, ref_w_grad, dtype)
