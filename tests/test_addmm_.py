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

import os

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

if QUICK_MODE:
    # Reduced shapes to speed up CI smoke/runtime tests
    MNK_SHAPES = [
        (1, 1, 32),
    ]
    # Keep only float32 in quick mode for faster test execution
    FLOAT_DTYPES = [torch.float32]
else:
    # Small/medium/large shapes covering different BLOCK granularities
    MNK_SHAPES = [
        (1, 1, 32),
        (15, 160, 1024),
        (495, 5333, 71),
    ]
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@pytest.mark.addmm_
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_addmm_(M, N, K, scalar, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skiping fp32 addmm_ test on tsingmicro platform")

    if flag_gems.vendor_name == "mthreads":
        os.environ["MUSA_ENABLE_SQMMA"] = "1"

    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    inp1 = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_inp1 = utils.to_reference(inp1, True)

    alpha = beta = scalar

    ref_out1 = ref_inp1.addmm_(ref_mat1, ref_mat2, alpha=alpha, beta=beta)
    res_out1 = flag_gems.addmm_(inp1, mat1, mat2, alpha=alpha, beta=beta)

    utils.gems_assert_close(res_out1, ref_out1, dtype, reduce_dim=K)
    utils.gems_assert_close(inp1, ref_out1, dtype, reduce_dim=K)
    assert res_out1 is inp1

    if flag_gems.vendor_name == "mthreads":
        del os.environ["MUSA_ENABLE_SQMMA"]


@pytest.mark.addmm_
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_addmm__beta_alpha_zero_and_empty(dtype):
    # beta=0 must ignore NaN/Inf in self
    inp = torch.full((16, 24), float("nan"), dtype=dtype, device=flag_gems.device)
    mat1 = torch.randn((16, 32), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((32, 24), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_out = ref_inp.addmm_(ref_mat1, ref_mat2, beta=0, alpha=1.5)
    res_out = flag_gems.addmm_(inp, mat1, mat2, beta=0, alpha=1.5)
    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=32)

    # alpha=0 ignores mat1 @ mat2 contribution (finite inputs on all backends)
    inp2 = torch.randn((17, 19), dtype=dtype, device=flag_gems.device)
    m1_fin = torch.randn((17, 16), dtype=dtype, device=flag_gems.device)
    m2_fin = torch.randn((16, 19), dtype=dtype, device=flag_gems.device)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out2 = ref_inp2.addmm_(
        utils.to_reference(m1_fin, True),
        utils.to_reference(m2_fin, True),
        beta=2.0,
        alpha=0,
    )
    res_out2 = flag_gems.addmm_(inp2, m1_fin, m2_fin, beta=2.0, alpha=0)
    assert res_out2 is inp2
    utils.gems_assert_close(res_out2, ref_out2, dtype)

    # Ascend backend additionally short-circuits alpha=0 to ignore NaN/Inf in mat1/mat2
    if flag_gems.vendor_name == "ascend":
        inp2_nan = torch.randn((17, 19), dtype=dtype, device=flag_gems.device)
        nan_m1 = torch.full(
            (17, 16), float("nan"), dtype=dtype, device=flag_gems.device
        )
        inf_m2 = torch.full(
            (16, 19), float("inf"), dtype=dtype, device=flag_gems.device
        )
        ref_inp2_nan = utils.to_reference(inp2_nan, True)
        ref_out2_nan = ref_inp2_nan.addmm_(
            utils.to_reference(nan_m1, True),
            utils.to_reference(inf_m2, True),
            beta=2.0,
            alpha=0,
        )
        res_out2_nan = flag_gems.addmm_(inp2_nan, nan_m1, inf_m2, beta=2.0, alpha=0)
        assert res_out2_nan is inp2_nan
        utils.gems_assert_close(res_out2_nan, ref_out2_nan, dtype)

    # K=0 empty reduction
    inp3 = torch.randn((16, 16), dtype=dtype, device=flag_gems.device)
    e1 = torch.empty((16, 0), dtype=dtype, device=flag_gems.device)
    e2 = torch.empty((0, 16), dtype=dtype, device=flag_gems.device)
    ref_out3 = utils.to_reference(inp3, True).addmm_(
        utils.to_reference(e1, True), utils.to_reference(e2, True), beta=1.5, alpha=2.0
    )
    res_out3 = flag_gems.addmm_(inp3, e1, e2, beta=1.5, alpha=2.0)
    assert res_out3 is inp3
    utils.gems_assert_close(res_out3, ref_out3, dtype)


@pytest.mark.addmm_
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_addmm__alias_and_non_contiguous(dtype):
    # Alias: self shares storage with mat1 (compare against out-of-place mathematical reference
    # to avoid CPU BLAS in-place aliasing hazards while verifying exact alias-safe semantics)
    x = torch.randn((32, 32), dtype=dtype, device=flag_gems.device)
    y = torch.randn((32, 32), dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.addmm(ref_x, ref_x, ref_y, beta=0.5, alpha=0.25)
    res_out = flag_gems.addmm_(x, x, y, beta=0.5, alpha=0.25)
    assert res_out is x
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=32)

    # Alias: self shares storage with mat2
    x2 = torch.randn((32, 32), dtype=dtype, device=flag_gems.device)
    y2 = torch.randn((32, 32), dtype=dtype, device=flag_gems.device)
    ref_x2 = utils.to_reference(x2, True)
    ref_y2 = utils.to_reference(y2, True)
    ref_out2 = torch.addmm(ref_x2, ref_y2, ref_x2, beta=0.5, alpha=0.25)
    res_out2 = flag_gems.addmm_(x2, y2, x2, beta=0.5, alpha=0.25)
    assert res_out2 is x2
    utils.gems_assert_close(res_out2, ref_out2, dtype, reduce_dim=32)

    # Transposed mat2 (NT layout) and strided self view
    buf = torch.randn((48, 48), dtype=dtype, device=flag_gems.device)
    ref_buf = utils.to_reference(buf, True)
    s_view = buf[:24:2, :32:2]
    ref_s = ref_buf[:24:2, :32:2]
    m1 = torch.randn((12, 20), dtype=dtype, device=flag_gems.device)
    m2_t = torch.randn((16, 20), dtype=dtype, device=flag_gems.device).t()
    ref_out_v = ref_s.addmm_(
        utils.to_reference(m1, True), utils.to_reference(m2_t, True)
    )
    res_out_v = flag_gems.addmm_(s_view, m1, m2_t)
    assert res_out_v is s_view
    utils.gems_assert_close(res_out_v, ref_out_v, dtype, reduce_dim=20)

    # Column-major mat1 exercises the A_COL_MAJOR pointer and transpose path.
    col_self = torch.randn((16, 24), dtype=dtype, device=flag_gems.device)
    col_mat1 = torch.randn((32, 16), dtype=dtype, device=flag_gems.device).t()
    col_mat2 = torch.randn((24, 32), dtype=dtype, device=flag_gems.device)
    ref_col = utils.to_reference(col_self, True).addmm_(
        utils.to_reference(col_mat1, True), utils.to_reference(col_mat2, True)
    )
    res_col = flag_gems.addmm_(col_self, col_mat1, col_mat2)
    assert res_col is col_self
    utils.gems_assert_close(res_col, ref_col, dtype, reduce_dim=24)

    # An even-shaped row-unit view with padded rows exercises the TLE bias
    # block pointer when stride(0) is greater than N.
    padded_base = torch.randn((32, 64), dtype=dtype, device=flag_gems.device)
    padded_self = padded_base[::2, :]
    padded_m1 = torch.randn((16, 24), dtype=dtype, device=flag_gems.device)
    padded_m2 = torch.randn((24, 64), dtype=dtype, device=flag_gems.device)
    ref_padded = utils.to_reference(padded_self, True).addmm_(
        utils.to_reference(padded_m1, True), utils.to_reference(padded_m2, True)
    )
    res_padded = flag_gems.addmm_(padded_self, padded_m1, padded_m2)
    assert res_padded is padded_self
    utils.gems_assert_close(res_padded, ref_padded, dtype, reduce_dim=24)

    # beta=0 with a transposed self must use an uninitialized contiguous target
    # and scatter it back without reading the original strided values.
    trans_base = torch.randn((24, 16), dtype=dtype, device=flag_gems.device)
    trans_self = trans_base.t()
    trans_m1 = torch.randn((16, 24), dtype=dtype, device=flag_gems.device)
    trans_m2 = torch.randn((24, 24), dtype=dtype, device=flag_gems.device)
    ref_trans = utils.to_reference(trans_self, True).addmm_(
        utils.to_reference(trans_m1, True),
        utils.to_reference(trans_m2, True),
        beta=0.0,
        alpha=1.25,
    )
    res_trans = flag_gems.addmm_(
        trans_self, trans_m1, trans_m2, beta=0.0, alpha=1.25
    )
    assert res_trans is trans_self
    utils.gems_assert_close(res_trans, ref_trans, dtype, reduce_dim=24)


@pytest.mark.addmm_
def test_addmm__log(caplog):
    inp = torch.randn((16, 16), dtype=torch.float32, device=flag_gems.device)
    mat1 = torch.randn((16, 16), dtype=torch.float32, device=flag_gems.device)
    mat2 = torch.randn((16, 16), dtype=torch.float32, device=flag_gems.device)
    ref = utils.to_reference(inp, True).addmm_(
        utils.to_reference(mat1, True), utils.to_reference(mat2, True)
    )
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.addmm_)):
        res = flag_gems.addmm_(inp, mat1, mat2)
    assert f"{utils.gems_log_prefix(flag_gems.addmm_)} ADDMM_" in caplog.text
    assert res is inp
    utils.gems_assert_close(res, ref, torch.float32, reduce_dim=16)
