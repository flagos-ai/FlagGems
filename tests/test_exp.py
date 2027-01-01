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
    ref_inp = torch.tensor(
        [[0.1, 0.3, 0.7], [1.0, 2.0, 10.0]],
        dtype=torch.float64,
    )
    step = 1e-6
    lower = flag_gems.exp((ref_inp - step).to(flag_gems.device)).cpu()
    upper = flag_gems.exp((ref_inp + step).to(flag_gems.device)).cpu()
    derivative = (upper - lower) / (2 * step)
    utils.gems_assert_close(derivative, torch.exp(ref_inp), torch.float64, atol=1e-5)


def _skip_if_unsupported_exp_out():
    if flag_gems.exp_out.__module__ not in (
        "flag_gems.ops.exp",
        "flag_gems.runtime.backend._enflame.gcu300.ops.exp",
    ):
        pytest.skip(f"{flag_gems.exp_out.__module__} overrides generic exp_out")


@pytest.mark.exp_out
def test_exp_out_resizes_empty_output():
    _skip_if_unsupported_exp_out()
    ref_inp = torch.tensor([[0.3, 1.5, -2.0], [3.0, 0.0, 4.0]], dtype=torch.float32)
    inp = ref_inp.to(flag_gems.device)
    ref_out = torch.empty(0, dtype=torch.float32)
    torch.exp(ref_inp, out=ref_out)
    res_out = torch.empty(0, dtype=torch.float32, device=flag_gems.device)

    returned = flag_gems.exp_out(inp, out=res_out)

    assert returned is res_out
    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.exp_out
def test_exp_out_resizes_empty_output_fp64_to_fp32():
    _skip_if_unsupported_exp_out()
    if flag_gems.vendor_name == "enflame":
        pytest.skip("enflame GCU has no native FP64 arithmetic")
    ref_inp = torch.tensor([0.3, 20.0, 90.0], dtype=torch.float64)
    inp = ref_inp.to(flag_gems.device)
    ref_out = torch.empty(0, dtype=torch.float32)
    torch.exp(ref_inp, out=ref_out)
    res_out = torch.empty(0, dtype=torch.float32, device=flag_gems.device)

    returned = flag_gems.exp_out(inp, out=res_out)

    assert returned is res_out
    assert res_out.shape == inp.shape
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.exp_out
def test_exp_out_resizes_empty_input_shape():
    _skip_if_unsupported_exp_out()
    inp = torch.empty((0, 3), dtype=torch.float32, device=flag_gems.device)
    res_out = torch.empty(0, dtype=torch.float32, device=flag_gems.device)

    returned = flag_gems.exp_out(inp, out=res_out)

    assert returned is res_out
    assert res_out.shape == inp.shape


@pytest.mark.exp_out
def test_exp_out_stages_resized_alias_with_strided_input():
    _skip_if_unsupported_exp_out()
    base = (
        torch.arange(12, dtype=torch.float32, device=flag_gems.device).reshape(4, 3)
        / 4.0
    )
    inp = base.t()
    ref_out = torch.exp(utils.to_reference(inp.clone(), True))
    res_out = base.reshape(-1)[:0]

    returned = flag_gems.exp_out(inp, out=res_out)

    assert returned is res_out
    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.exp_out
def test_exp_out_warns_and_resizes_nonempty_mismatch():
    _skip_if_unsupported_exp_out()
    ref_inp = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float32)
    inp = ref_inp.to(flag_gems.device)
    ref_out = torch.exp(ref_inp)
    res_out = torch.empty(2, dtype=torch.float32, device=flag_gems.device)

    with pytest.warns(UserWarning, match="deprecated"):
        returned = flag_gems.exp_out(inp, out=res_out)

    assert returned is res_out
    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.exp_out
def test_exp_out_rejects_overlapping_mismatch_without_resizing():
    _skip_if_unsupported_exp_out()
    inp = torch.zeros(3, dtype=torch.float32, device=flag_gems.device)
    res_out = torch.zeros(1, dtype=torch.float32, device=flag_gems.device).expand(2)

    with pytest.raises(RuntimeError, match="overlapping"):
        flag_gems.exp_out(inp, out=res_out)

    assert res_out.shape == (2,)
