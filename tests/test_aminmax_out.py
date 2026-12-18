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
    # 1D / 2D / 3D. ``REDUCTION_SHAPES`` is 2D and 3D; ``(128,)`` is the 1D case.
    DIMS = [None, 0, -1]
    KEEPDIM = [False, True]
    DTYPES = list(utils.FLOAT_DTYPES)
    if utils.fp64_is_supported:
        DTYPES.append(torch.float64)
    DTYPES.append(torch.int32)
    if utils.int64_is_supported:
        DTYPES.append(torch.int64)
    SHAPES = [(128,), *utils.REDUCTION_SHAPES]


def _make_input(shape, dtype):
    if dtype.is_floating_point:
        return torch.randn(shape, dtype=dtype, device=flag_gems.device)
    return torch.randint(-100, 100, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )


def _assert_minmax(res, ref, dtype):
    if dtype.is_floating_point:
        utils.gems_assert_close(res, ref, dtype, equal_nan=True)
    else:
        utils.gems_assert_equal(res, ref)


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
    _assert_minmax(res_min, ref_min, inp.dtype)
    _assert_minmax(res_max, ref_max, inp.dtype)


@pytest.mark.aminmax_out
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("keepdim", KEEPDIM)
def test_aminmax_out(shape, dtype, dim, keepdim, caplog):
    inp = _make_input(shape, dtype)
    _run_aminmax_out(inp, dim, keepdim, caplog)


@pytest.mark.aminmax_out
def test_aminmax_out_scalar_tensor(caplog):
    """A 0-d tensor reduces to a scalar. ATen ignores ``keepdim`` on that path."""
    inp = torch.randn((), dtype=torch.float32, device=flag_gems.device)
    _run_aminmax_out(inp, None, True, caplog)


@pytest.mark.aminmax_out
def test_aminmax_out_rejects_bad_dim():
    """Out-of-range and scalar-tensor dims are rejected by the operator."""
    inp = torch.randn(8, dtype=torch.float32, device=flag_gems.device)
    min_out = torch.empty((), dtype=inp.dtype, device=inp.device)
    max_out = torch.empty((), dtype=inp.dtype, device=inp.device)
    with pytest.raises(IndexError, match="Dimension out of range"):
        flag_gems.aminmax_out(inp, dim=3, min=min_out, max=max_out)

    scalar = torch.randn((), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(IndexError, match="Dimension out of range"):
        flag_gems.aminmax_out(scalar, dim=0, min=min_out, max=max_out)


@pytest.mark.aminmax_out
def test_aminmax_out_rejects_dtype_mismatch():
    inp = torch.randn(32, dtype=torch.float32, device=flag_gems.device)
    min_out = torch.empty((), dtype=torch.float16, device=flag_gems.device)
    max_out = torch.empty((), dtype=torch.float32, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="dtype"):
        flag_gems.aminmax_out(inp, min=min_out, max=max_out)


@pytest.mark.aminmax_out
def test_aminmax_out_rejects_device_mismatch():
    if utils.TO_CPU:
        return
    inp = torch.randn(32, dtype=torch.float32, device=flag_gems.device)
    min_out = torch.empty((), dtype=torch.float32, device="cpu")
    max_out = torch.empty((), dtype=torch.float32, device="cpu")
    with pytest.raises(RuntimeError, match="device"):
        flag_gems.aminmax_out(inp, min=min_out, max=max_out)


@pytest.mark.aminmax_out
@pytest.mark.parametrize("dtype", DTYPES)
def test_aminmax_out_resizes(dtype):
    inp = _make_input((4, 8), dtype)
    min_out = torch.empty((2, 2), dtype=dtype, device=flag_gems.device)
    max_out = torch.empty((2, 2), dtype=dtype, device=flag_gems.device)
    res_min, res_max = flag_gems.aminmax_out(
        inp, dim=-1, keepdim=False, min=min_out, max=max_out
    )
    assert res_min is min_out and res_max is max_out
    assert tuple(min_out.shape) == (4,) and tuple(max_out.shape) == (4,)
    ref_min, ref_max = torch.aminmax(utils.to_reference(inp), dim=-1, keepdim=False)
    _assert_minmax(res_min, ref_min, dtype)
    _assert_minmax(res_max, ref_max, dtype)
