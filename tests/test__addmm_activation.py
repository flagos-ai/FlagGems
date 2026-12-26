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
from .conftest import QUICK_MODE

if QUICK_MODE:
    MNK_SHAPES = [
        (1, 1, 32),
    ]
    FLOAT_DTYPES = [torch.float32]
else:
    MNK_SHAPES = [
        (1, 1, 32),
        (15, 160, 1024),
        (495, 5333, 71),
    ]
    FLOAT_DTYPES = utils.ALL_FLOAT_DTYPES


@pytest.mark.addmm_activation
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("use_gelu", [False, True])
def test_addmm_activation(M, N, K, scalar, dtype, use_gelu):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)

    alpha = beta = scalar

    ref_out = torch._addmm_activation(
        ref_bias, ref_mat1, ref_mat2, alpha=alpha, beta=beta, use_gelu=use_gelu
    )
    bias_before = bias.clone()
    res_out = flag_gems._addmm_activation(
        bias, mat1, mat2, alpha=alpha, beta=beta, use_gelu=use_gelu
    )

    assert res_out.device == bias.device
    assert torch.equal(bias, bias_before)
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_activation
@utils.beta_zero_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("use_gelu", [False, True])
def test_addmm_activation_beta_zero_ignores_bias(dtype, use_gelu):
    M, N, K = 17, 19, 23
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.full((N,), float("nan"), dtype=dtype, device=flag_gems.device)

    ref_out = torch._addmm_activation(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
        beta=0,
        use_gelu=use_gelu,
    )
    res_out = flag_gems._addmm_activation(bias, mat1, mat2, beta=0, use_gelu=use_gelu)

    assert torch.isfinite(res_out).all()
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_activation
def test_addmm_activation_exports_follow_the_backend_override():
    """The exported ids name the kernels registered for the ATen overload."""
    assert flag_gems.addmm_activation is flag_gems._addmm_activation
    assert flag_gems.addmm_activation_out is flag_gems._addmm_activation_out


@pytest.mark.addmm_activation_out
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("use_gelu", [False, True])
def test_addmm_activation_out(M, N, K, scalar, dtype, use_gelu):
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.randn((N,), dtype=dtype, device=flag_gems.device)
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_bias = utils.to_reference(bias, True)
    ref_out = utils.to_reference(out, True).clone()

    alpha = beta = scalar

    torch.ops.aten._addmm_activation.out(
        ref_bias,
        ref_mat1,
        ref_mat2,
        alpha=alpha,
        beta=beta,
        use_gelu=use_gelu,
        out=ref_out,
    )
    out_pointer = out.data_ptr()
    result = flag_gems._addmm_activation_out(
        bias, mat1, mat2, alpha=alpha, beta=beta, use_gelu=use_gelu, out=out
    )

    assert result is out
    assert result.device == bias.device
    assert result.data_ptr() == out_pointer
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)


@pytest.mark.addmm_activation_out
@utils.beta_zero_only
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("use_gelu", [False, True])
def test_addmm_activation_out_beta_zero_ignores_bias(dtype, use_gelu):
    M, N, K = 17, 19, 23
    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    bias = torch.full((N,), float("nan"), dtype=dtype, device=flag_gems.device)
    out = torch.empty((M, N), dtype=dtype, device=flag_gems.device)

    ref_out = torch._addmm_activation(
        utils.to_reference(bias, True),
        utils.to_reference(mat1, True),
        utils.to_reference(mat2, True),
        beta=0,
        use_gelu=use_gelu,
    )
    flag_gems._addmm_activation_out(
        bias, mat1, mat2, beta=0, use_gelu=use_gelu, out=out
    )

    assert torch.isfinite(out).all()
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=K)
