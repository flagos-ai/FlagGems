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


@pytest.mark.sort
@pytest.mark.parametrize("batch_size", [4, 8])
@pytest.mark.parametrize(
    "hiddensize", [1, 256, 2048, 9333, 65536, 32768, 128 * 1024, 256 * 1024]
)
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("dim", [0, -1])
def test_sort(batch_size, hiddensize, descending, dtype, dim):
    if dtype in utils.BOOL_TYPES:
        y = torch.randint(
            0, 2, (batch_size, hiddensize), dtype=dtype, device=flag_gems.device
        )
    elif dtype in utils.ALL_INT_DTYPES:
        min_v, max_v = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        y = torch.randint(
            min_v, max_v, (batch_size, hiddensize), dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    else:
        y = torch.randn((batch_size, hiddensize), dtype=dtype, device=flag_gems.device)

    ref_y = utils.to_reference(y)
    # we only implement stable sort, non-stable sort is undefined
    ref_value, ref_index = torch.sort(
        ref_y, dim=dim, stable=True, descending=descending
    )

    res_value, res_index = flag_gems.sort(y, dim=dim, descending=descending)

    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)


@pytest.mark.sort_stable
@pytest.mark.parametrize("batch_size", [4, 8])
@pytest.mark.parametrize(
    "hiddensize", [1, 256, 2048, 9333, 65536, 32768, 128 * 1024, 256 * 1024]
)
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.INT_DTYPES)
@pytest.mark.parametrize("dim", [0, -1])
def test_sort_stable(batch_size, hiddensize, descending, dtype, dim):
    if dtype in utils.BOOL_TYPES:
        y = torch.randint(
            0, 2, (batch_size, hiddensize), dtype=dtype, device=flag_gems.device
        )
    elif dtype in utils.ALL_INT_DTYPES:
        min_v, max_v = torch.iinfo(dtype).min, torch.iinfo(dtype).max
        y = torch.randint(
            min_v, max_v, (batch_size, hiddensize), dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    else:
        y = torch.randn((batch_size, hiddensize), dtype=dtype, device=flag_gems.device)

    ref_y = utils.to_reference(y)
    ref_value, ref_index = torch.sort(
        ref_y, dim=dim, stable=True, descending=descending
    )

    res_value, res_index = flag_gems.sort(y, dim=dim, descending=descending)

    utils.gems_assert_close(res_value, ref_value, dtype)
    utils.gems_assert_equal(res_index, ref_index)


@pytest.mark.sort
@pytest.mark.sort_stable
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend UB-safe radix sort regression tests",
)
@pytest.mark.parametrize("size", [0, 1, 129, 512, 2048])
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int32,
        torch.int64,
        torch.bool,
    ],
)
def test_ascend_sort_no_recursive_fallback_and_stable(
    size, descending, dtype, monkeypatch
):
    import importlib.util
    import pathlib
    import sys

    ascend_sort = sys.modules.get("_ascend_sort_ut")
    if ascend_sort is None:
        sort_path = (
            pathlib.Path(flag_gems.__file__).resolve().parent
            / "runtime"
            / "backend"
            / "_ascend"
            / "ops"
            / "sort.py"
        )
        spec = importlib.util.spec_from_file_location("_ascend_sort_ut", sort_path)
        ascend_sort = importlib.util.module_from_spec(spec)
        sys.modules["_ascend_sort_ut"] = ascend_sort
        spec.loader.exec_module(ascend_sort)

    if dtype == torch.bool:
        inp = torch.randint(0, 2, (3, size), dtype=dtype, device=flag_gems.device)
    elif dtype in (torch.int32, torch.int64):
        inp = torch.randint(-8, 8, (3, size), dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randn((3, size), dtype=dtype, device=flag_gems.device)
        if size >= 4:
            inp[:, 1] = inp[:, 0]

    ref_val, ref_idx = torch.sort(
        utils.to_reference(inp), dim=-1, stable=True, descending=descending
    )

    def _forbid_torch_sort(*args, **kwargs):
        raise AssertionError("Ascend sort must not recursively call torch.sort")

    monkeypatch.setattr(torch, "sort", _forbid_torch_sort)
    res_val, res_idx = ascend_sort.sort(inp, dim=-1, descending=descending)
    res_sval, res_sidx = ascend_sort.sort_stable(
        inp, stable=True, dim=-1, descending=descending
    )
    monkeypatch.undo()

    assert res_val.data_ptr() != inp.data_ptr() or size == 0
    utils.gems_assert_close(res_val, ref_val, dtype)
    utils.gems_assert_equal(res_idx, ref_idx)
    utils.gems_assert_close(res_sval, ref_val, dtype)
    utils.gems_assert_equal(res_sidx, ref_idx)
