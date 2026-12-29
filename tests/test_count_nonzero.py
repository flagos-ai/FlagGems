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

import logging
import random
import time
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES

random.seed(time.time() // 100)


@pytest.mark.count_nonzero
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend" or "910B2" not in torch.npu.get_device_name(),
    reason="Ascend 910B2 count_nonzero last-dimension reduction",
)
@pytest.mark.parametrize("dtype", [torch.int32, torch.float32])
@pytest.mark.parametrize(
    "width,step,fast",
    [
        (511, 1, False),
        (512, 1, True),
        (1025, 1, True),
        (4096, 1, True),
        (8192, 1, True),
        (8193, 1, False),
        (4096, 2, False),
    ],
)
def test_count_nonzero_ascend_rows(dtype, width, step, fast, caplog):
    cpu = torch.randint(-1, 2, (2, 3, width * step)).to(dtype)
    cpu[0, 0].zero_()
    cpu[0, 1].fill_(1)
    if dtype.is_floating_point:
        cpu[1, 0, :4] = torch.tensor([0.0, -0.0, torch.nan, torch.inf], dtype=dtype)
    x = cpu.to(flag_gems.device)[..., ::step]
    expected = torch.count_nonzero(cpu[..., ::step], dim=-1)
    op = flag_gems.count_nonzero
    backend = import_module(op.__module__)
    assert backend.__name__.endswith("_ascend.ops.count_nonzero")
    with patch.object(backend, "_count_rows", wraps=backend._count_rows) as run:
        with caplog.at_level(logging.DEBUG, logger=utils.gems_log_logger(op)):
            actual = op(x, dim=-1)
    assert f"{utils.gems_log_prefix(op)} COUNT_NONZERO" in caplog.messages
    assert run.call_count == int(fast)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    if fast and width == 1025:
        # A reused plan must read the new input. An offset must not reuse
        # a kernel specialized for aligned pointers.
        for offset in (0, 1):
            data = torch.full((x.numel() + offset,), offset, dtype=dtype)
            other = data.to(x.device)[offset:].view(x.shape)
            result = flag_gems.count_nonzero(other, dim=2)
            ref = torch.full_like(expected, offset * width)
            torch.testing.assert_close(result.cpu(), ref, atol=0, rtol=0)


@pytest.mark.count_nonzero
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES + [torch.bool])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="Issues #3861: some ops hang in op tests",
)
def test_count_nonzero(shape, dtype):
    if dtype == torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.int, device=flag_gems.device).to(
            dtype
        )
    elif dtype in utils.INT_DTYPES:
        inp = torch.randint(-3, 3, shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, False)
    dim = random.choice([None] + list(range(inp.ndim)))
    ref_out = torch.count_nonzero(ref_inp, dim)

    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((2, 0), 1),
        ((2, 0), 0),
        ((2, 0), -1),
        ((0, 2), 0),
        ((0, 2), 1),
        ((0, 2), -1),
        ((0,), 0),
        ((0,), -1),
        ((2, 0, 3), 1),
        ((2, 0, 3), -2),
        ((2, 0, 3), -1),
        ((2, 3, 0), -1),
        ((0, 2, 3), 1),
        ((0, 2, 3), -1),
    ],
)
def test_count_nonzero_empty_dim(shape, dim):
    inp = torch.empty(shape, dtype=torch.bool, device=flag_gems.device)

    ref_inp = utils.to_reference(inp, False)
    ref_out = torch.count_nonzero(ref_inp, dim)

    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU and ref_out.numel() > 0:
        pytest.skip(
            "device-side aten::count_nonzero on an empty tensor leaves the int64 output "
            "uninitialized on GCU; --ref cpu covers it"
        )

    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize(
    "shape",
    [(0,), (2, 0), (0, 2), (2, 0, 3), (0, 2, 3)],
)
@pytest.mark.parametrize("dtype", [torch.bool, torch.int32, torch.float32])
def test_count_nonzero_empty_no_dim(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.count_nonzero(utils.to_reference(inp, False))
    res_out = flag_gems.count_nonzero(inp)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((2, 2, 3), -1),
        ((2, 2, 3), -2),
        ((2, 2, 3), -3),
        ((2, 9000), -1),
    ],
)
def test_count_nonzero_negative_dim(shape, dim):
    inp = torch.randint(-2, 3, shape, device=flag_gems.device).to(torch.int32)

    ref_out = torch.count_nonzero(utils.to_reference(inp, False), dim=dim)
    res_out = flag_gems.count_nonzero(inp, dim=dim)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.count_nonzero
@pytest.mark.parametrize("value", [0, 5])
@pytest.mark.parametrize("dim", [None, 0, -1])
def test_count_nonzero_scalar(value, dim):
    inp = torch.tensor(value, dtype=torch.int32, device=flag_gems.device)

    ref_out = torch.count_nonzero(utils.to_reference(inp, False), dim)
    res_out = flag_gems.count_nonzero(inp, dim)

    utils.gems_assert_equal(res_out, ref_out)
