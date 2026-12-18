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

# ``_softmax`` collides with the existing ``softmax`` operator id, so the
# pytest marker keeps the ``underscore_`` prefix (``pytest -m underscore_softmax``).

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [1]
    SHAPES = [(1, 256)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIM_LIST = [0, 1]
    SHAPES = [(1, 256), (4096, 256), (200, 2560, 3), (1, 0, 128, 512)]

LOW_DTYPES = [dt for dt in utils.FLOAT_DTYPES if dt in (torch.float16, torch.bfloat16)]


def _run_softmax(inp, dim, half_to_float, caplog):
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.nn.functional.softmax(ref_inp, dim=dim)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems._softmax)):
        res_out = flag_gems._softmax(inp, dim, half_to_float)

    assert f"{utils.gems_log_prefix(flag_gems._softmax)} _SOFTMAX" in caplog.text
    expected_dtype = torch.float32 if half_to_float else inp.dtype
    assert res_out.dtype == expected_dtype
    utils.gems_assert_close(res_out, ref_out, res_out.dtype, equal_nan=True)
    return res_out


@pytest.mark.underscore_softmax
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("neg_inf", [True, False])
def test_underscore_softmax(shape, dtype, dim, neg_inf, caplog):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if neg_inf:
        inp = torch.where(inp < 0.0, float("-inf"), inp)
    _run_softmax(inp, dim, False, caplog)


@pytest.mark.underscore_softmax
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("neg_inf", [True, False])
def test_underscore_softmax_1d(dtype, dim, neg_inf, caplog):
    # The 2D/3D grid uses dim 0 and 1. Rank-1 only has dim 0 and -1.
    inp = torch.randn((256,), dtype=dtype, device=flag_gems.device)
    if neg_inf:
        inp = torch.where(inp < 0.0, float("-inf"), inp)
    _run_softmax(inp, dim, False, caplog)


@pytest.mark.underscore_softmax
@pytest.mark.skipif(not LOW_DTYPES, reason="half_to_float requires float16 or bfloat16")
@pytest.mark.parametrize("dtype", LOW_DTYPES or [torch.float16])
@pytest.mark.parametrize("neg_inf", [True, False])
def test_underscore_softmax_half_to_float(dtype, neg_inf, caplog):
    inp = torch.randn((32, 256), dtype=dtype, device=flag_gems.device)
    if neg_inf:
        inp = torch.where(inp < 0.0, float("-inf"), inp)
    _run_softmax(inp, -1, True, caplog)
