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

import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

if flag_gems.vendor_name == "cambricon":
    DIM_LIST = [0, 1]
else:
    DIM_LIST = [1]


random.seed(time.time() // 100)


@pytest.mark.log_softmax
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dim", DIM_LIST)
def test_log_softmax(shape, dtype, dim):
    if flag_gems.vendor_name == "sunrise" and shape == (200, 40999, 3):
        pytest.skip("Issue #3836: Skip for big shape, '--ref cpu' too slow.")
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch._log_softmax(ref_inp, dim=dim, half_to_float=False)
    res_out = flag_gems.log_softmax(inp, dim=dim)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.log_softmax_out
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dim", [0, 1] if flag_gems.vendor_name == "cambricon" else [1])
def test_accuracy_log_softmax_out(shape, dtype, dim):
    if flag_gems.vendor_name == "sunrise" and shape == (200, 40999, 3):
        pytest.skip("Issue #3836: Skip for big shape, '--ref cpu' too slow.")
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.empty(shape, dtype=ref_inp.dtype, device=ref_inp.device)
    torch._log_softmax(ref_inp, dim, False, out=ref_out)

    res_out = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    flag_gems.log_softmax_out(inp, dim, out=res_out)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.log_softmax_backward_data
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dim", DIM_LIST)
def test_log_softmax_backward_data(shape, dtype, dim):
    if flag_gems.vendor_name == "sunrise" and shape == (200, 40999, 3):
        pytest.skip("Issue #3836: Skip for big shape, '--ref cpu' too slow.")
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    res_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_out = torch.randn_like(res_grad)

    ref_grad = utils.to_reference(res_grad, True)
    ref_out = utils.to_reference(res_out, True)

    ref_in_grad = torch._log_softmax_backward_data(
        ref_grad, ref_out, dim, ref_grad.dtype
    )
    res_in_grad = flag_gems.log_softmax_backward(res_grad, res_out, dim, dtype)

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.log_softmax_backward_data
@pytest.mark.parametrize("shape", [(4, 1024), (2, 513, 3)])
def test_log_softmax_backward_data_large_reduction(shape):
    """Regression: N larger than one BLOCK_N tile must update every element."""
    dtype = torch.float32
    dim = 1
    res_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_out = torch.randn_like(res_grad)
    ref_grad = utils.to_reference(res_grad, True)
    ref_out = utils.to_reference(res_out, True)
    ref_in_grad = torch._log_softmax_backward_data(
        ref_grad, ref_out, dim, ref_grad.dtype
    )
    res_in_grad = flag_gems.log_softmax_backward(res_grad, res_out, dim, dtype)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.log_softmax_backward_data_out
@pytest.mark.log_softmax_backward_out
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dim", [0, 1] if flag_gems.vendor_name == "cambricon" else [1])
def test_accuracy_log_softmax_backward_out(shape, dtype, dim):
    if flag_gems.vendor_name == "sunrise" and shape == (200, 40999, 3):
        pytest.skip("Issue #3836: Skip for big shape, '--ref cpu' too slow.")
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)
    res_grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_out = torch.randn_like(res_grad)
    ref_grad = utils.to_reference(res_grad, True)
    ref_out = utils.to_reference(res_out, True)

    ref_in_grad = torch.empty(shape, dtype=ref_grad.dtype, device=ref_grad.device)
    torch._log_softmax_backward_data(
        ref_grad, ref_out, dim, ref_grad.dtype, out=ref_in_grad
    )

    res_in_grad = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    flag_gems.log_softmax_backward_out(res_grad, res_out, dim, dtype, out=res_in_grad)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=shape[dim])


@pytest.mark.log_softmax_out
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_log_softmax_out_non_contiguous(dtype):
    torch.manual_seed(42)
    inp = torch.randn((4, 8), dtype=dtype, device=flag_gems.device).t()
    ref_out = torch._log_softmax(
        utils.to_reference(inp, True), dim=-1, half_to_float=False
    )
    res_out = torch.empty((4, 8), dtype=dtype, device=flag_gems.device).t()
    assert not res_out.is_contiguous()
    flag_gems.log_softmax_out(inp, -1, out=res_out)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.log_softmax_backward_data
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_log_softmax_backward_non_contiguous(dtype):
    torch.manual_seed(42)
    out = torch.randn((4, 8), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn_like(out)
    ref_in_grad = torch._log_softmax_backward_data(grad, out, -1, out.dtype)
    res_in_grad = flag_gems.log_softmax_backward(grad, out, -1, dtype)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=out.shape[-1])


@pytest.mark.log_softmax_backward_out
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_log_softmax_backward_out_non_contiguous(dtype):
    torch.manual_seed(42)
    out = torch.randn((4, 8), dtype=dtype, device=flag_gems.device).t()
    grad = torch.randn_like(out)
    ref_in_grad = torch.empty(out.shape, dtype=out.dtype, device=flag_gems.device)
    torch._log_softmax_backward_data(grad, out, -1, out.dtype, out=ref_in_grad)
    res_in_grad = torch.empty((4, 8), dtype=dtype, device=flag_gems.device).t()
    assert not res_in_grad.is_contiguous()
    flag_gems.log_softmax_backward_out(grad, out, -1, dtype, out=res_in_grad)
    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype, reduce_dim=out.shape[-1])
