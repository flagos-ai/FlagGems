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

BINCOUNT_SIZES = [16, 100, 1024, 10000] if not QUICK_MODE else [100, 1024]
BINCOUNT_MAXVALS = [10, 100, 1000] if not QUICK_MODE else [100]


def _reference_weighted_bincount(inp, weights):
    ref_inp = utils.to_reference(inp)
    ref_weights = utils.to_reference(weights)
    if flag_gems.vendor_name == "ascend" and ref_weights.dtype == torch.bfloat16:
        # aclnnBincount does not support BF16 weights.
        return torch.bincount(ref_inp.cpu(), weights=ref_weights.cpu().float())
    return torch.bincount(ref_inp, weights=ref_weights)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5253: Not supported"
)
@pytest.mark.bincount
@pytest.mark.parametrize("size", BINCOUNT_SIZES)
@pytest.mark.parametrize("max_val", BINCOUNT_MAXVALS)
def test_accuracy_bincount(size, max_val):
    """Test bincount without weights."""
    inp = torch.randint(0, max_val, (size,), dtype=torch.int64, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.bincount(ref_inp)
    res_out = flag_gems.bincount(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5253: Not supported"
)
@pytest.mark.bincount
@pytest.mark.parametrize("size", BINCOUNT_SIZES)
@pytest.mark.parametrize("max_val", BINCOUNT_MAXVALS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_bincount_with_weights(size, max_val, dtype):
    """Test bincount with weights."""
    if flag_gems.vendor_name == "enflame" and dtype in (torch.float16, torch.bfloat16):
        pytest.skip(
            "enflame GCU native bincount accumulates fp16/bf16 weights at low "
            "precision, so the fp32-accumulated gems result cannot match it "
            "within the 1-ulp rtol"
        )
    inp = torch.randint(0, max_val, (size,), dtype=torch.int64, device=flag_gems.device)
    weights = torch.randn(size, dtype=dtype, device=flag_gems.device)

    ref_out = _reference_weighted_bincount(inp, weights)
    res_out = flag_gems.bincount(inp, weights=weights)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5253: Not supported"
)
@pytest.mark.bincount
@pytest.mark.parametrize("size", BINCOUNT_SIZES)
@pytest.mark.parametrize("max_val", BINCOUNT_MAXVALS)
@pytest.mark.parametrize("minlength", [0, 50, 2000])
def test_accuracy_bincount_with_minlength(size, max_val, minlength):
    """Test bincount with minlength parameter."""
    inp = torch.randint(0, max_val, (size,), dtype=torch.int64, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.bincount(ref_inp, minlength=minlength)
    res_out = flag_gems.bincount(inp, minlength=minlength)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.bincount
def test_accuracy_bincount_empty():
    """Test bincount with empty input."""
    inp = torch.tensor([], dtype=torch.int64, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.bincount(ref_inp)
    res_out = flag_gems.bincount(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5253: Not supported"
)
@pytest.mark.bincount
def test_accuracy_bincount_single():
    """Test bincount with single element."""
    inp = torch.tensor([5], dtype=torch.int64, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.bincount(ref_inp)
    res_out = flag_gems.bincount(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "cambricon", reason="Issue #5253: Not supported"
)
@pytest.mark.bincount
def test_accuracy_bincount_all_zeros():
    """Test bincount with all zeros."""
    inp = torch.zeros(100, dtype=torch.int64, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.bincount(ref_inp)
    res_out = flag_gems.bincount(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.bincount
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_accuracy_bincount_weights_edge_cases(dtype):
    """Test bincount with edge case weights."""
    inp = torch.tensor([0, 1, 2, 1, 0], dtype=torch.int64, device=flag_gems.device)
    weights = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0], dtype=dtype, device=flag_gems.device
    )

    ref_out = _reference_weighted_bincount(inp, weights)
    res_out = flag_gems.bincount(inp, weights=weights)

    utils.gems_assert_close(res_out, ref_out, dtype)
