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
    REPEAT_SIZES = [(2, 3, 4, 5)]
else:
    REPEAT_SIZES = [(2, 3, 4, 5), (5, 0, 4)]


@pytest.mark.repeat
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("sizes", REPEAT_SIZES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_repeat(shape, sizes, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    sizes = utils.unsqueeze_tuple(sizes, inp.ndim)

    ref_out = ref_inp.repeat(*sizes)
    res_out = flag_gems.repeat(inp, sizes)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.repeat
def test_scalar_repeat_has_fresh_storage():
    x = torch.tensor(7.0, device=flag_gems.device)
    out = flag_gems.repeat(x, ())
    assert out.shape == ()
    assert out.data_ptr() != x.data_ptr()
    torch.testing.assert_close(out.cpu(), torch.tensor(7.0))


@pytest.mark.repeat
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="THead Python entry")
def test_thead_scalar_repeat_integer_count():
    import inspect

    # FlagGems already imports the vendor under its dispatcher alias.
    # Re-importing the fully qualified package re-runs its ATen registrations.
    thead_repeat = flag_gems.repeat
    source = inspect.getsourcefile(thead_repeat)
    assert source is not None and source.endswith("/_thead/ops/repeat.py")

    x = torch.tensor(7.0, device=flag_gems.device)
    result = thead_repeat(x, 2)
    utils.gems_assert_equal(result, torch.full((2,), 7.0))


@pytest.mark.repeat
@pytest.mark.skipif(flag_gems.vendor_name != "iluvatar", reason="Iluvatar repeat")
@pytest.mark.parametrize("sizes", [(2, 3, 1, 2, 1), (2, 1, 2, 1, 1, 2)])
def test_iluvatar_repeat_high_rank(sizes):
    host = torch.arange(2 * 3 * 5 * 7 * 11, dtype=torch.float32).reshape(2, 3, 5, 7, 11)
    x = host.to(flag_gems.device).transpose(1, 4)
    actual = flag_gems.repeat(x, sizes)
    utils.gems_assert_equal(actual.cpu(), host.transpose(1, 4).repeat(sizes))
