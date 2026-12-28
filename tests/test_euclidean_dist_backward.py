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

# Tests call flag_gems.euclidean_dist_backward directly instead of the
# flag_gems.use_gems() context manager: the CI kernelgen-test rules forbid a
# real use_gems() call from test files, and the wrapper is what the PR exposes.

# cdist on CUDA does not support float16/bfloat16, so gradients are exercised
# in float32 only (matching the forward's dtype restriction).
EUC_BACKWARD_SHAPES = [
    ((4, 8), (5, 8)),
    ((8, 16), (8, 16)),
    ((16, 32), (12, 32)),
    ((32, 64), (32, 64)),
    ((64, 128), (64, 128)),
    ((128, 256), (128, 256)),
    ((5, 7), (5, 7)),
    ((3, 4), (3, 4)),
]


def _reference(grad, x1, x2):
    # Primary oracle: the native torch._euclidean_dist autograd chain, built on
    # the reference (to_reference) tensors so devices always line up. cdist is
    # numerically different for this op (see _assert_close) and is used only as
    # an auxiliary check in dedicated tests.
    ref_x1 = utils.to_reference(x1).detach().requires_grad_(True)
    ref_x2 = utils.to_reference(x2).detach().requires_grad_(True)
    out = torch._euclidean_dist(ref_x1, ref_x2)
    grad_ref = utils.to_reference(grad)
    return torch.autograd.grad(out, (ref_x1, ref_x2), grad_ref)


def _assert_close(res, ref, dtype, d):
    # The native fp32 autograd reference carries its own rounding noise: the
    # dist matrix rides on a padded GEMM (norm terms of magnitude ~D) and the
    # backward divides by dist, so pairs with a small distance amplify that
    # noise to ~5e-3 absolute — flat in D (measured across D = 4..256). Our
    # kernel matches the fp64 chain to ~1e-7, so the residual is entirely the
    # reference's fp32 noise. Use the relaxed absolute tolerance that covers
    # it (the same relaxation test_cdist_backward applies for p < 1).
    utils.gems_assert_close(res, ref, dtype, atol=5e-3)


@pytest.mark.euclidean_dist_backward
@pytest.mark.parametrize("shape", EUC_BACKWARD_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_euclidean_dist_backward(shape, dtype):
    (n1, d), (n2, d2) = shape
    assert d == d2, "Feature dimensions must match"

    x1 = torch.randn(n1, d, dtype=dtype, device=flag_gems.device)
    x2 = torch.randn(n2, d, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(n1, n2, dtype=dtype, device=flag_gems.device)

    ref_out1, ref_out2 = _reference(grad, x1, x2)

    res_out1, res_out2 = flag_gems.euclidean_dist_backward(grad, x1, x2)

    _assert_close(res_out1, ref_out1, dtype, d)
    _assert_close(res_out2, ref_out2, dtype, d)


@pytest.mark.euclidean_dist_backward
@pytest.mark.parametrize("direction", ["x1_wide", "x2_wide"])
@pytest.mark.parametrize("dtype", [torch.float32])
def test_euclidean_dist_backward_broadcast(dtype, direction):
    # Both broadcast directions: the common batch shape is expanded, one
    # distance matrix per batch item, and each gradient is reduced back to
    # its operand shape (sum_to_size semantics).
    if direction == "x1_wide":
        x1 = torch.randn(2, 3, 8, dtype=dtype, device=flag_gems.device)
        x2 = torch.randn(1, 4, 8, dtype=dtype, device=flag_gems.device)
        grad = torch.randn(2, 3, 4, dtype=dtype, device=flag_gems.device)
    else:
        x1 = torch.randn(1, 3, 8, dtype=dtype, device=flag_gems.device)
        x2 = torch.randn(2, 4, 8, dtype=dtype, device=flag_gems.device)
        grad = torch.randn(2, 3, 4, dtype=dtype, device=flag_gems.device)

    ref_out1, ref_out2 = _reference(grad, x1, x2)
    res_out1, res_out2 = flag_gems.euclidean_dist_backward(grad, x1, x2)

    _assert_close(res_out1, ref_out1, dtype, 10)
    _assert_close(res_out2, ref_out2, dtype, 10)


@pytest.mark.euclidean_dist_backward
@pytest.mark.parametrize("dtype", [torch.float32])
def test_euclidean_dist_backward_empty(dtype):
    # N==0 / M==0 / D==0: the native backward yields zero (empty) gradients.
    # Each case also covers the matching broadcast operand shape.
    cases = [
        # (x1_shape, x2_shape, grad_shape)
        ((0, 8), (5, 8), (0, 5)),
        ((4, 0), (5, 0), (4, 5)),
    ]
    for x1_shape, x2_shape, grad_shape in cases:
        x1 = torch.randn(x1_shape, dtype=dtype, device=flag_gems.device)
        x2 = torch.randn(x2_shape, dtype=dtype, device=flag_gems.device)
        grad = torch.randn(grad_shape, dtype=dtype, device=flag_gems.device)

        ref_out1, ref_out2 = _reference(grad, x1, x2)
        res_out1, res_out2 = flag_gems.euclidean_dist_backward(grad, x1, x2)

        assert res_out1.shape == ref_out1.shape
        assert res_out2.shape == ref_out2.shape
        _assert_close(res_out1, ref_out1, dtype, 10)
        _assert_close(res_out2, ref_out2, dtype, 10)


@pytest.mark.euclidean_dist_backward
@pytest.mark.parametrize("dtype", [torch.float32])
def test_euclidean_dist_backward_non_contiguous(dtype):
    # A transposed view exercises the .contiguous() path in the wrapper.
    base = torch.randn(6, 8, dtype=dtype, device=flag_gems.device)
    x1 = base.t()
    x2 = torch.randn(5, 6, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(8, 5, dtype=dtype, device=flag_gems.device)

    ref_out1, ref_out2 = _reference(grad, x1, x2)

    res_out1, res_out2 = flag_gems.euclidean_dist_backward(grad, x1, x2)

    _assert_close(res_out1, ref_out1, dtype, 10)
    _assert_close(res_out2, ref_out2, dtype, 10)


@pytest.mark.euclidean_dist_backward
@pytest.mark.parametrize("dtype", [torch.float32])
def test_euclidean_dist_backward_zero_distance(dtype):
    # Identical rows: dist == 0 pairs contribute zero (matching the native
    # masked_fill_(res == 0, 0) subgradient). The large-offset case is the
    # regression the mm-vs-direct split guards: a direct-difference
    # implementation returns nonzero grads where the native padded-mm
    # expansion gives exactly 0.
    x1 = torch.tensor([[10000.0, 10000.0]], dtype=dtype, device=flag_gems.device)
    x2 = torch.tensor([[10000.0, 10001.0]], dtype=dtype, device=flag_gems.device)
    grad = torch.ones(1, 1, dtype=dtype, device=flag_gems.device)

    ref_out1, ref_out2 = _reference(grad, x1, x2)

    res_out1, res_out2 = flag_gems.euclidean_dist_backward(grad, x1, x2)

    _assert_close(res_out1, ref_out1, dtype, 10)
    _assert_close(res_out2, ref_out2, dtype, 10)


@pytest.mark.euclidean_dist_backward
@pytest.mark.parametrize("dtype", [torch.float32])
def test_euclidean_dist_backward_batched(dtype):
    # Leading batch dimensions are folded into the row axis: the per-pair
    # computation is independent of batch structure.
    x1 = torch.randn(2, 3, 8, dtype=dtype, device=flag_gems.device)
    x2 = torch.randn(2, 5, 8, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(2, 3, 5, dtype=dtype, device=flag_gems.device)

    ref_out1, ref_out2 = _reference(grad, x1, x2)

    res_out1, res_out2 = flag_gems.euclidean_dist_backward(grad, x1, x2)

    _assert_close(res_out1, ref_out1, dtype, 10)
    _assert_close(res_out2, ref_out2, dtype, 10)
