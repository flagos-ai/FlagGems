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


@pytest.mark.exp
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.exp(ref_inp)
    res_out = flag_gems.exp(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.exp_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.exp_(ref_inp)
    res_out = flag_gems.exp_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.exp_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_exp_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.empty_like(ref_inp)
    torch.exp(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.exp_out(inp, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.exp
@pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="Requires native FP64; an FP32 fallback cannot validate FP64 precision",
)
def test_exp_float64_precision():
    if flag_gems.vendor_name == "enflame":
        pytest.skip("enflame GCU has no native FP64 arithmetic")
    if flag_gems.vendor_name == "ascend":
        # The CANN fp64 exp_func kernel fails BiShengHIR verification with
        # 'hivm.hir.vbrc' op failed to verify ... (backend-tests /
        # ascend-cann900 / test, job 160117550030). The forward exp_func fp64
        # branch is master's, unchanged here; the compile failure is a CANN
        # MLIR lowering bug, so skip until the vendor compiler fixes it.
        pytest.skip("CANN fp64 exp_func hits an MLIR vbrc verification error")
    # FP64 must not be downcast to FP32 during computation.
    ref_inp = torch.tensor(
        [0.3, 90.0, 700.0],
        dtype=torch.float64,
    )
    inp = ref_inp.to(flag_gems.device)

    expected = torch.exp(ref_inp)

    actual = flag_gems.exp(inp)

    assert actual.dtype == torch.float64
    utils.gems_assert_close(actual, expected, torch.float64, atol=1e-12)
    # Enforce the tighter FP64 precision contract for this regression.
    allowed = 1e-12 + 1e-12 * expected.abs()
    normalized_error = (actual.cpu() - expected) / allowed
    utils.gems_assert_close(
        normalized_error, torch.zeros_like(normalized_error), torch.float64, atol=1
    )


@pytest.mark.exp
@pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="Requires native FP64; an FP32 fallback cannot validate FP64 precision",
)
def test_exp_float64_numerical_derivative():
    if flag_gems.vendor_name == "enflame":
        pytest.skip("enflame GCU has no native FP64 arithmetic")
    if flag_gems.vendor_name == "ascend":
        # Same CANN fp64 exp_func MLIR vbrc verification failure as
        # test_exp_float64_precision (job 160117550030): the fp64 exp_func
        # forward kernel this PR leaves identical to master fails BiShengHIR
        # verification on Ascend 910B3. Skip until the vendor compiler fixes it.
        pytest.skip("CANN fp64 exp_func hits an MLIR vbrc verification error")
    ref_inp = torch.tensor(
        [[0.1, 0.3, 0.7], [1.0, 2.0, 10.0]],
        dtype=torch.float64,
    )
    step = 1e-6
    lower = flag_gems.exp((ref_inp - step).to(flag_gems.device)).cpu()
    upper = flag_gems.exp((ref_inp + step).to(flag_gems.device)).cpu()
    derivative = (upper - lower) / (2 * step)
    utils.gems_assert_close(derivative, torch.exp(ref_inp), torch.float64, atol=1e-5)
