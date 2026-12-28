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

import os
import tempfile

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.addmm
@pytest.mark.skipif(
    flag_gems.vendor_name != "iluvatar",
    reason="Iluvatar addmm autotune shortlist regression",
)
@pytest.mark.parametrize("dtype", [torch.float16])
@pytest.mark.parametrize("M,N,K", [(96, 4096, 4096)])
def test_addmm_iluvatar_tuning_shape(M, N, K, dtype):
    from flag_gems.runtime.backend._iluvatar.ops.addmm import addmm_kernel

    tuner = addmm_kernel.fn
    # isolate config/dispatch caches so autotune really runs
    if hasattr(tuner, "cache"):
        tuner.cache.clear()
    tuner.cache_results = False

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    old_db = os.environ.get("FLAGGEMS_DB_URL")
    os.environ["FLAGGEMS_DB_URL"] = f"sqlite:///{db_path}"

    try:
        mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
        mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
        bias = torch.randn((M, N), dtype=dtype, device=flag_gems.device)

        ref_out = torch.addmm(
            utils.to_reference(bias, True),
            utils.to_reference(mat1, True),
            utils.to_reference(mat2, True),
        )
        res_out = flag_gems.addmm(bias, mat1, mat2)

        utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)

        best = tuner.best_config
        assert best is not None
        assert best.kwargs.get("BLOCK_M") == 128
        assert best.kwargs.get("BLOCK_N") == 128
        assert best.kwargs.get("BLOCK_K") == 128
    finally:
        if old_db is None:
            os.environ.pop("FLAGGEMS_DB_URL", None)
        else:
            os.environ["FLAGGEMS_DB_URL"] = old_db
        try:
            os.remove(db_path)
        except OSError:
            pass
