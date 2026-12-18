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

if cfg.QUICK_MODE:
    DIMS = [None, -1]
    KEEPDIM = [False]
    DTYPES = [torch.float32]
    SHAPES = [(2, 32)]
else:
    DIMS = [None, 0, -1]
    KEEPDIM = [False, True]
    DTYPES = utils.FLOAT_DTYPES
    SHAPES = utils.REDUCTION_SHAPES


def _run_aminmax_out(inp, dim, keepdim, caplog):
    ref_inp = utils.to_reference(inp)
    ref_min, ref_max = torch.aminmax(ref_inp, dim=dim, keepdim=keepdim)
    min_out = torch.empty(ref_min.shape, dtype=inp.dtype, device=inp.device)
    max_out = torch.empty(ref_max.shape, dtype=inp.dtype, device=inp.device)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.aminmax_out)):
        res_min, res_max = flag_gems.aminmax_out(
            inp, dim=dim, keepdim=keepdim, min=min_out, max=max_out
        )

    assert f"{utils.gems_log_prefix(flag_gems.aminmax_out)} AMINMAX_OUT" in caplog.text
    assert res_min is min_out and res_max is max_out
    utils.gems_assert_close(res_min, ref_min, inp.dtype, equal_nan=True)
    utils.gems_assert_close(res_max, ref_max, inp.dtype, equal_nan=True)


@pytest.mark.aminmax_out
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_aminmax_out(shape, dtype, dim, keepdim, caplog):
    if dim is not None and len(shape) == 0:
        pytest.skip("scalar input has no dim to reduce")
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    _run_aminmax_out(inp, dim, keepdim, caplog)


@pytest.mark.aminmax_out
@pytest.mark.parametrize("dtype", DTYPES)
def test_aminmax_out_resizes(dtype):
    inp = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    min_out = torch.empty((2, 2), dtype=dtype, device=flag_gems.device)
    max_out = torch.empty((2, 2), dtype=dtype, device=flag_gems.device)
    res_min, res_max = flag_gems.aminmax_out(
        inp, dim=-1, keepdim=False, min=min_out, max=max_out
    )
    assert res_min is min_out and res_max is max_out
    assert tuple(min_out.shape) == (4,) and tuple(max_out.shape) == (4,)
    ref_min, ref_max = torch.aminmax(utils.to_reference(inp), dim=-1, keepdim=False)
    utils.gems_assert_close(res_min, ref_min, dtype, equal_nan=True)
    utils.gems_assert_close(res_max, ref_max, dtype, equal_nan=True)
