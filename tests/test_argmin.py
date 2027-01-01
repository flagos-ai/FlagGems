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
import math
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems
from flag_gems.ops.argmin import argmin as common_argmin  # noqa: flag_gems_dispatch

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [1]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    DIM_LIST = [0, 1]


@pytest.mark.argmin
@pytest.mark.parametrize("shape", utils.REDUCTION_SMALL_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST + [None])
@pytest.mark.parametrize("keepdim", [True, False])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES + utils.INT_DTYPES)
def test_argmin(shape, dim, keepdim, dtype):
    if dtype in utils.INT_DTYPES:
        inp = torch.randint(-1024, 1024, size=shape, device=flag_gems.device).to(dtype)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # Ascend native argmin flattens the result to a scalar when dim=None,
    # even with keepdim=True. The reference must retain every reduced axis.
    ref_inp = (
        inp.cpu()
        if flag_gems.vendor_name == "ascend" and dim is None and keepdim
        else utils.to_reference(inp)
    )
    ref_out = torch.argmin(ref_inp, dim=dim, keepdim=keepdim)

    res_out = flag_gems.argmin(inp, dim=dim, keepdim=keepdim)

    utils.gems_assert_equal(res_out, ref_out)


requires_common_or_mthreads_argmin = pytest.mark.skipif(
    flag_gems.argmin is not common_argmin
    and flag_gems.vendor_name not in ("metax", "mthreads"),
    reason="Regression coverage for the common and MThreads argmin implementations",
)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("m,n", [(1, 17), (3, 33), (17, 257), (3, 4097)])
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmin_tail_masks(m, n, keepdim):
    # Negative guard values expose reads beyond the final valid reduction row.
    backing = torch.full((m * n + 4096,), -1e20, device=flag_gems.device)
    x = backing[: m * n].view(m, n)
    x.copy_(torch.arange(n, 0, -1, device=flag_gems.device).expand(m, n))
    reference = torch.argmin(x.cpu(), dim=1, keepdim=keepdim)
    result = flag_gems.argmin(x, dim=1, keepdim=keepdim)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("n", [17, 257, 4097])
def test_argmin_nan_across_tiles(n):
    x = torch.arange(3 * n, dtype=torch.float32).reshape(3, n)
    x[0, -2] = float("nan")
    x[1, 1] = float("nan")
    x[1, -1] = float("nan")
    x[2].fill_(float("inf"))
    reference = torch.argmin(x, dim=-1)
    result = flag_gems.argmin(x.to(flag_gems.device), dim=-1)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("dim", [None, 0, 1])
@pytest.mark.parametrize("keepdim", [False, True])
def test_argmin_noncontiguous(dim, keepdim):
    x = (
        torch.arange(11 * 19, dtype=torch.float32, device=flag_gems.device)
        .reshape(11, 19)
        .t()
    )
    reference = torch.argmin(x.cpu(), dim=dim, keepdim=keepdim)
    result = flag_gems.argmin(x, dim=dim, keepdim=keepdim)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("shape,dim", [((), 0), ((0, 3), 1), ((2, 3, 0), 1)])
def test_argmin_scalar_empty_outer(shape, dim):
    x = torch.ones(shape, device=flag_gems.device)
    reference = torch.argmin(x.cpu(), dim=dim)
    result = flag_gems.argmin(x, dim=dim)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("shape,dim", [((0,), None), ((3, 0), 1), ((3,), 1)])
def test_argmin_invalid(shape, dim):
    with pytest.raises(IndexError):
        flag_gems.argmin(torch.empty(shape, device=flag_gems.device), dim=dim)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
def test_argmin_int64_nonlast():
    x = (torch.arange(8 * 64 * 32, dtype=torch.int64) + 2**40).reshape(8, 64, 32)
    reference = torch.argmin(x, dim=1)
    result = flag_gems.argmin(x.to(flag_gems.device), dim=1)
    utils.gems_assert_close(result, reference, torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_argmin_flat_nan_precedes_neg_inf(dtype):
    data = torch.zeros(8193, dtype=dtype)
    data[1] = -float("inf")
    data[1031] = float("nan")
    data[4097] = float("nan")
    result = flag_gems.argmin(data.to(flag_gems.device))
    utils.gems_assert_close(result, torch.argmin(data), torch.int64, atol=0)


@pytest.mark.argmin
@requires_common_or_mthreads_argmin
@pytest.mark.parametrize("shape", [(3, 17, 5), (8, 64, 32)])
def test_argmin_fp16_nonlast_dimension(shape):
    values = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    values = ((values % 31) - 15).to(torch.float16)
    expected = torch.argmin(values, dim=1, keepdim=True)
    actual = flag_gems.argmin(values.to(flag_gems.device), dim=1, keepdim=True)
    utils.gems_assert_close(actual, expected, torch.int64, atol=0)


@pytest.mark.argmin
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax" or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 argmin last-dimension reduction",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width", [128000, 128001, 151936, 262144])
@pytest.mark.parametrize("keepdim", [True, False])
def test_argmin_metax_wide(dtype, width, keepdim, caplog):
    cpu = torch.full((2, 3, width), torch.inf, dtype=dtype)
    cpu[0, 0, -1] = -torch.inf
    cpu[0, 1, 2047] = cpu[0, 1, -1] = -2
    cpu[0, 2, 0] = -torch.inf
    cpu[0, 2, 2048] = cpu[0, 2, -1] = torch.nan
    cpu[1, 0, 0] = 0.0
    cpu[1, 0, -1] = -0.0
    cpu[1, 1, :] = torch.nan
    expected = torch.argmin(cpu, dim=-1, keepdim=keepdim)
    x = cpu.to(flag_gems.device)
    op = flag_gems.argmin
    backend = import_module(op.__module__)
    assert backend.__name__.endswith("xcore1089.ops.argmin")
    with patch.object(backend, "_wide_argmax", wraps=backend._wide_argmax) as run:
        with caplog.at_level(logging.DEBUG, logger=utils.gems_log_logger(op)):
            actual = op(x, dim=2, keepdim=keepdim)
    assert f"{utils.gems_log_prefix(op)} ARGMIN" in caplog.messages
    run.assert_called_once_with(x, keepdim, minimum=True)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


@pytest.mark.argmin
@pytest.mark.skipif(
    flag_gems.vendor_name != "metax" or "C588" not in torch.cuda.get_device_name(),
    reason="MetaX C588 argmin last-dimension reduction",
)
@pytest.mark.parametrize(
    "rows,width,step", [(1, 127999, 1), (33, 128000, 1), (2, 128001, 2), (1, 262145, 1)]
)
def test_argmin_metax_fallback(rows, width, step, caplog):
    cpu = torch.randn(rows, width * step)
    x = cpu.to(flag_gems.device)[:, ::step]
    op = flag_gems.argmin
    backend = import_module(op.__module__)
    with patch.object(backend, "_wide_argmax", wraps=backend._wide_argmax) as run:
        with caplog.at_level(logging.DEBUG, logger=utils.gems_log_logger(op)):
            actual = op(x, -1)
    assert f"{utils.gems_log_prefix(op)} ARGMIN" in caplog.messages
    run.assert_not_called()
    torch.testing.assert_close(
        actual.cpu(), torch.argmin(cpu[:, ::step], -1), atol=0, rtol=0
    )
