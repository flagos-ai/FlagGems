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

from importlib import import_module

import pytest
import torch
import triton

import flag_gems
from tests import accuracy_utils as utils

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin"
    or triton.runtime.driver.active.get_current_target().arch != 3,
    reason="requires Kunlunxin KL3",
)


@pytest.mark.msort
@pytest.mark.msort_out
@pytest.mark.parametrize("rows", [17, 513, 1025])
@pytest.mark.parametrize("use_out", [False, True])
def test_msort_kl3_wide_integer_columns(rows, use_out):
    # Adjacent values at these offsets would collide after a float64 conversion.
    offsets = torch.tensor([-(2**60), 0, 2**60], dtype=torch.int64, device="cpu")
    source = torch.arange(rows, 0, -1, device="cpu")[:, None] + offsets
    inp = source.to(flag_gems.device)
    if use_out:
        storage = torch.full((rows + 2, 3), -1, dtype=inp.dtype, device=inp.device)
        out = storage[1:-1]
        ptr = out.data_ptr()
        result = flag_gems.msort_out(inp, out=out)
        assert result is out and result.data_ptr() == ptr
        assert (storage.cpu()[[0, -1]] == -1).all()
    else:
        result = flag_gems.msort(inp)
    utils.gems_assert_equal(result, torch.msort(source))
    utils.gems_assert_equal(inp, source)


@pytest.fixture
def _register_msort():
    # Keep both ATen overrides local so later reference calls stay native.
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(
            lib=library,
            include=["msort", "msort_out"],
            registrar=flag_gems.GeneralOpRegistrar,
        )
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous


@pytest.mark.msort
@pytest.mark.msort_out
@pytest.mark.parametrize("shape", [(17, 3, 5), (513, 5, 3), (33, 1, 2)])
def test_msort_kl3_strided_out_dispatch(shape, caplog, _register_msort):
    source = (
        torch.randn(shape, device="cpu", generator=torch.Generator().manual_seed(0))
        .transpose(0, 1)
        .contiguous()
        .transpose(0, 1)
    )
    expected = torch.sort(source, dim=0).values
    inp = source.to(flag_gems.device)
    storage = torch.full((*shape[:-1], 2 * shape[-1]), -190.0, device=inp.device)
    out = storage[..., ::2]
    assert not out.is_contiguous()
    ptr = out.data_ptr()
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.msort)):
        values = torch.msort(inp)
        assert "GEMS_KUNLUNXIN MSORT" in caplog.messages
        # msort itself calls msort_out. Check the out overload independently.
        caplog.clear()
        result = torch.msort(inp, out=out)
        assert "GEMS_KUNLUNXIN MSORT.OUT" in caplog.messages
    assert result is out and out.data_ptr() == ptr
    utils.gems_assert_equal(values, expected)
    utils.gems_assert_equal(result, expected)
    assert (storage.cpu()[..., 1::2] == -190.0).all()
    utils.gems_assert_equal(inp, source)


@pytest.mark.msort
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
def test_msort_kl3_column_batches(dtype, monkeypatch):
    kl3 = import_module(flag_gems.msort.__module__)
    assert kl3._columns_per_batch(2) * 64 <= (1 << 31) - 1
    # Reduce the limit so two columns fit per histogram, with one left over.
    monkeypatch.setattr(kl3, "_INT32_MAX", 128)
    batches = []
    sort_stable = kl3.sort_stable

    def record(columns, **kwargs):
        batches.append(columns.shape[0])
        return sort_stable(columns, **kwargs)

    monkeypatch.setattr(kl3, "sort_stable", record)
    source = torch.arange(10, 0, -1, dtype=dtype, device="cpu").view(2, 5)
    result = flag_gems.msort(source.to(flag_gems.device))
    assert batches == [2, 2, 1]
    utils.gems_assert_equal(result, torch.msort(source))
