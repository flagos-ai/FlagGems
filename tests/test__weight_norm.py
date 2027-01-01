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
from . import conftest as cfg

# Use smaller shapes to avoid Triton autotuning timeout on large reductions
WEIGHT_NORM_SHAPES = [(1, 2), (4096, 256), (4, 256, 3)]

if cfg.QUICK_MODE:
    # Quick mode intentionally limits the fused reduction to float32.
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [-1]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIM_LIST = [0, -1]


# ``_weight_norm`` is a distinct operator from ``weight_norm``. Its id cannot be
# used verbatim as a pytest marker, for two independent reasons:
#
#  1. pytest rejects the attribute form outright: MarkGenerator.__getattr__
#     raises ``AttributeError("Marker name must NOT start with underscore")``.
#  2. check_operator_markers derives the required marker from the operator id by
#     stripping the leading underscore and -- because ``weight_norm`` is already
#     a registered operator id, so the stripped name would collide -- prefixing
#     ``underscore_``, giving ``underscore_weight_norm``. Its AST scan accepts
#     only a literal ``pytest.mark.<that name>`` attribute, so hand-building a
#     MarkDecorator to dodge (1) would read as "no marker" and fail the gate.
#
# Hence ``underscore_weight_norm``, mirroring op_marker() in tools/run_tests.py.
@pytest.mark.underscore_weight_norm
# @pytest.mark.skip(reason="Issue #2860: fails assertion")
@pytest.mark.parametrize("shape", WEIGHT_NORM_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_underscore_weight_norm(shape, dtype, dim):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    dim = dim % len(shape)
    v = torch.randn(shape, dtype=dtype, device=flag_gems.device, requires_grad=True)
    g = torch.randn(
        [1 if i != dim else shape[i] for i in range(v.ndim)],
        dtype=dtype,
        device=flag_gems.device,
        requires_grad=True,
    )
    reduce_size = v.numel() // shape[dim]

    ref_v = utils.to_reference(v, True)
    ref_g = utils.to_reference(g, True)
    ref_w_out = torch.ops.aten._weight_norm(ref_v, ref_g, dim)
    res_w_out = flag_gems._weight_norm(v, g, dim)
    utils.gems_assert_close(res_w_out, ref_w_out, dtype, reduce_dim=reduce_size)

    res_w_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_w_grad = utils.to_reference(res_w_grad, True)

    ref_v_grad, ref_g_grad = torch.autograd.grad(
        ref_w_out, (ref_v, ref_g), grad_outputs=ref_w_grad
    )
    res_v_grad, res_g_grad = torch.autograd.grad(
        res_w_out, (v, g), grad_outputs=res_w_grad
    )
    if reduce_size == 1 and dim == v.ndim - 1:
        # The native FP32 backward can also suffer cancellation. For finite
        # random inputs the derivative of g * sign(v) is zero away from v=0.
        ref_v_grad = torch.where(ref_v == 0, torch.full_like(ref_v, float("nan")), 0.0)
    utils.gems_assert_close(
        res_v_grad, ref_v_grad, dtype, reduce_dim=reduce_size, equal_nan=True
    )
    utils.gems_assert_close(
        res_g_grad, ref_g_grad, dtype, reduce_dim=reduce_size, equal_nan=True
    )


@pytest.mark.underscore_weight_norm
def test_underscore_weight_norm_singleton_backward():
    v = torch.tensor(
        [[0.00013, -0.00023, 0.0]],
        device=flag_gems.device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    g = torch.full_like(v, 3.5, requires_grad=True)
    grad = torch.full_like(v, 1.75)
    out = flag_gems._weight_norm(v, g, 1)
    dv, dg = torch.autograd.grad(out, (v, g), grad)
    torch.testing.assert_close(dv[:, :2], torch.zeros_like(dv[:, :2]), rtol=0, atol=0)
    torch.testing.assert_close(dg[:, :2], grad[:, :2] * v[:, :2].sign())
    assert dv[0, 2].isnan() and dg[0, 2].isnan()
