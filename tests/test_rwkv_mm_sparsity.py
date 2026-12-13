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


@pytest.mark.rwkv_mm_sparsity
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rwkv_mmsparsity(dtype):
    n = 16384
    embedding_dim = 4096

    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3796: not working")

    k = torch.randn(n, dtype=dtype, device=flag_gems.device)
    k = torch.relu(k)
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(42)
        # kunlunxin sparsity test require 90% sparsity
        sparsity_levels = [0.9]
        for target_sparsity in sparsity_levels:
            threshold = torch.quantile(k.abs().to(torch.float32), target_sparsity).to(
                dtype
            )
            k = torch.relu(k - threshold)

    V_ = torch.randn(n, embedding_dim, dtype=dtype, device=flag_gems.device)

    res = flag_gems.rwkv_mm_sparsity(k, V_)

    ref_k = utils.to_reference(k, True)
    ref_V_ = utils.to_reference(V_, True)
    ref_res = ref_k @ ref_V_

    # Cambricon accumulates a length-n dot product, so scale tolerance by the reduction size.
    if flag_gems.vendor_name == "cambricon":
        utils.gems_assert_close(res, ref_res, dtype, equal_nan=True, reduce_dim=n)
    else:
        utils.gems_assert_close(res, ref_res, dtype, equal_nan=True)


@pytest.mark.rwkv_mm_sparsity
@pytest.mark.parametrize("k_len", [33, 64, 513])
def test_rwkv_mm_sparsity_strided_and_non_pow2_k(k_len):
    torch.manual_seed(0)
    n_cols = 32
    dtype = torch.float32

    k_buf = torch.full((k_len * 2 + 17,), 555.0, dtype=dtype, device=flag_gems.device)
    k_vals = torch.randn(k_len, dtype=dtype, device=flag_gems.device)
    k_buf[: k_len * 2 : 2] = k_vals
    k_strided = k_buf[: k_len * 2 : 2]

    v_buf = torch.full(
        (k_len * 2 + 17, n_cols * 2), 999.0, dtype=dtype, device=flag_gems.device
    )
    v_vals = torch.randn(k_len, n_cols, dtype=dtype, device=flag_gems.device)
    v_buf[: k_len * 2 : 2, ::2] = v_vals
    v_strided = v_buf[: k_len * 2 : 2, ::2]

    res = flag_gems.rwkv_mm_sparsity(k_strided, v_strided)
    ref = utils.to_reference(k_strided, True) @ utils.to_reference(v_strided, True)
    utils.gems_assert_close(res, ref, dtype, equal_nan=True)

    # Also test contiguous prefix slice with poison tail beyond k_len.
    k_pad = torch.full((1024,), 100.0, dtype=dtype, device=flag_gems.device)
    k_pad[:k_len] = k_vals
    v_pad = torch.full((1024, n_cols), 10.0, dtype=dtype, device=flag_gems.device)
    v_pad[:k_len] = v_vals
    res_pad = flag_gems.rwkv_mm_sparsity(k_pad[:k_len], v_pad[:k_len])
    utils.gems_assert_close(res_pad, ref, dtype, equal_nan=True)

    # Transposed v view.
    v_t = torch.randn(n_cols, k_len, dtype=dtype, device=flag_gems.device).t()
    res_t = flag_gems.rwkv_mm_sparsity(k_strided, v_t)
    ref_t = utils.to_reference(k_strided, True) @ utils.to_reference(v_t, True)
    utils.gems_assert_close(res_t, ref_t, dtype, equal_nan=True)
