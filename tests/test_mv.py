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
from .gemm_utils import GEMM_DTYPES, accuracy_dtype_cases, check_gemm_replay


@pytest.mark.mv
@pytest.mark.op_timeout(7200)
@pytest.mark.parametrize(
    "dtype, N, K, column_major", accuracy_dtype_cases("mv", cfg.QUICK_MODE)
)
def test_mv(N, K, dtype, column_major):
    matrix = (
        torch.randn((K, N), dtype=dtype, device=flag_gems.device).t()
        if column_major
        else torch.randn((N, K), dtype=dtype, device=flag_gems.device)
    )
    vector = torch.randn((K,), dtype=dtype, device=flag_gems.device)
    ref_matrix = utils.to_reference(matrix, True)
    ref_vector = utils.to_reference(vector, True)

    ref_out = torch.mv(ref_matrix, ref_vector)
    res_out = flag_gems.mv(matrix, vector)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)


@pytest.mark.mv
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon graph replay")
@pytest.mark.parametrize("dtype", GEMM_DTYPES)
@pytest.mark.parametrize(
    "m,k,column_major", [(300, 1536, False), (157, 2053, False), (97, 3967, True)]
)
def test_hygon_mv_replay(m, k, column_major, dtype):
    matrix = torch.randn(
        (k, m) if column_major else (m, k), device=flag_gems.device, dtype=dtype
    )
    if column_major:
        matrix = matrix.t()
    vector = torch.randn(k, device=flag_gems.device, dtype=dtype)
    check_gemm_replay(lambda: flag_gems.mv(matrix, vector), matrix, vector, torch.mv)


# Odd sizes exercise partial row/column tiles; both layouts cover explicit
# non-contiguous matrix strides without making the matrix contiguous first.
@pytest.mark.mv_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("N,K", [(7, 11), (33, 65)])
@pytest.mark.parametrize("column_major", [False, True])
def test_mv_backward(N, K, dtype, column_major):
    matrix = (
        torch.randn((K, N), dtype=dtype, device=flag_gems.device).t()
        if column_major
        else torch.randn((N, K), dtype=dtype, device=flag_gems.device)
    )
    vector_storage = torch.randn((K * 2,), dtype=dtype, device=flag_gems.device)
    vector = vector_storage[::2]
    grad = torch.randn((N,), dtype=dtype, device=flag_gems.device)

    ref_matrix = utils.to_reference(matrix, True).requires_grad_()
    ref_vector = utils.to_reference(vector, True).requires_grad_()
    ref_grad = utils.to_reference(grad, True)
    ref_out = torch.mv(ref_matrix, ref_vector)
    ref_matrix_grad, ref_vector_grad = torch.autograd.grad(
        ref_out, (ref_matrix, ref_vector), ref_grad
    )

    matrix.requires_grad_()
    vector.requires_grad_()
    out = flag_gems.mv(matrix, vector)
    matrix_grad, vector_grad = torch.autograd.grad(out, (matrix, vector), grad)

    utils.gems_assert_close(matrix_grad, ref_matrix_grad, dtype)
    utils.gems_assert_close(vector_grad, ref_vector_grad, dtype, reduce_dim=N)


@pytest.mark.mv_backward
@pytest.mark.parametrize("input_name", ["matrix", "vector"])
def test_mv_backward_selective_gradient(input_name):
    dtype = torch.float32
    matrix = torch.randn((17, 31), dtype=dtype, device=flag_gems.device)
    vector = torch.randn((31,), dtype=dtype, device=flag_gems.device)
    selected = matrix if input_name == "matrix" else vector
    selected.requires_grad_()
    out = flag_gems.mv(matrix, vector)
    (gradient,) = torch.autograd.grad(out, (selected,), torch.randn_like(out))
    assert gradient.shape == selected.shape


@pytest.mark.mv_backward
def test_mv_backward_empty_matrix_vector_gradient_is_zero():
    dtype = torch.float32
    matrix = torch.empty(
        (0, 17), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    vector = torch.randn(
        (17,), dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    output = flag_gems.mv(matrix, vector)

    matrix_grad, vector_grad = torch.autograd.grad(
        output, (matrix, vector), torch.empty_like(output)
    )

    assert matrix_grad.shape == matrix.shape
    torch.testing.assert_close(vector_grad, torch.zeros_like(vector_grad))


@pytest.mark.mv_backward
def test_mv_backward_single_kernel():
    from torch.profiler import ProfilerActivity, profile, supported_activities

    if flag_gems.vendor_name == "ascend":
        pytest.skip("CUDA kernel profiling is unavailable on Ascend")
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "torch.profiler does not populate GCU device_time_total on enflame backend"
        )
    if ProfilerActivity.CUDA not in supported_activities():
        pytest.skip("CUDA kernel profiling is unavailable")

    matrix = torch.randn(
        (64, 257), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    vector = torch.randn(
        (257,), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn((64,), dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.mv(matrix, vector)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, (matrix, vector), grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    backward = [item for item in launches if "mv_backward_kernel" in item[0]]
    assert len(backward) == 1 and backward[0][1] == 1, launches


@pytest.mark.mv_backward
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is unavailable")
def test_mv_backward_undefined_gradcheck():
    inp = torch.ones(
        (2, 3), device=flag_gems.device, dtype=torch.float64, requires_grad=True
    )
    vec = torch.ones(
        3, device=flag_gems.device, dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(
        flag_gems.mv, (inp, vec), eps=2**-10, check_undefined_grad=True
    )
