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

DTYPES = [torch.float32] if cfg.QUICK_MODE else utils.ALL_FLOAT_DTYPES + [torch.int32]
if not cfg.QUICK_MODE and utils.int64_is_supported:
    DTYPES.append(torch.int64)


@pytest.mark.aminmax_out
@pytest.mark.parametrize("shape", [(128,), *utils.REDUCTION_SHAPES])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", [None, 0, -1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_aminmax_out(shape, dtype, dim, keepdim, caplog):
    if dtype.is_floating_point:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype).to(flag_gems.device)
    # CUDA drops singleton dimensions on a full reduction, even with keepdim.
    ref_keepdim = keepdim and not (
        flag_gems.device == "cuda" and dim is None and utils.TO_CPU
    )
    ref = torch.aminmax(utils.to_reference(inp), dim=dim, keepdim=ref_keepdim)
    # Exercise both a supplied buffer and one requiring resize.
    lo, hi = inp.new_empty(ref[0].shape), inp.new_empty(0)
    op = flag_gems.aminmax_out
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(op)):
        result = op(inp, dim=dim, keepdim=keepdim, min=lo, max=hi)
    assert f"{utils.gems_log_prefix(op)} AMINMAX_OUT" in caplog.messages
    assert result[0] is lo and result[1] is hi
    for value, expected in zip(result, ref):
        utils.gems_assert_equal(value, expected)


@pytest.mark.aminmax_out
@pytest.mark.parametrize("dim", [None, 0, -1])
def test_aminmax_out_scalar(dim):
    x = torch.randn((), device=flag_gems.device)
    lo, hi = flag_gems.aminmax_out(
        x, dim=dim, keepdim=True, min=x.new_empty(0), max=x.new_empty(0)
    )
    ref = utils.to_reference(x)
    utils.gems_assert_equal(lo, ref)
    utils.gems_assert_equal(hi, ref)


@pytest.mark.aminmax_out
def test_aminmax_out_strided():
    x = torch.randn(4, 8, device=flag_gems.device)
    buf = x.new_zeros((4, 3))
    lo, hi = buf[:, 0], buf[:, 2]
    flag_gems.aminmax_out(x, dim=-1, min=lo, max=hi)
    ref = torch.aminmax(utils.to_reference(x), dim=-1)
    utils.gems_assert_equal(lo, ref[0])
    utils.gems_assert_equal(hi, ref[1])
    utils.gems_assert_equal(buf[:, 1], torch.zeros(4))


@pytest.mark.aminmax_out
def test_aminmax_out_validation():
    x = torch.randn(8, device=flag_gems.device)
    lo, hi = x.new_empty(()), x.new_empty(())
    with pytest.raises(IndexError, match="Dimension out of range"):
        flag_gems.aminmax_out(x, dim=1, min=lo, max=hi)
    with pytest.raises(IndexError, match="non-zero size"):
        flag_gems.aminmax_out(x[:0], dim=0, min=lo, max=hi)
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems.aminmax_out(x, min=lo.half(), max=hi)
    if x.device.type != "cpu":
        with pytest.raises(RuntimeError, match="device"):
            flag_gems.aminmax_out(x, min=lo.cpu(), max=hi)
