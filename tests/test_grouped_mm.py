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

import random

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    GNK_SHAPES = [(2, 64, 128)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    GNK_SHAPES = [(16, 512, 2048), (16, 2560, 2048), (64, 2048, 128)]

_DEVICE_GROUPED_MM_AVAILABLE = None


def _device_grouped_mm_available():
    """Whether the installed ATen ships a device torch._grouped_mm kernel.

    MACA registers the Python entry but raises "grouped mm is not supported
    on your system"; the CPU kernel still serves the --ref cpu lane. Probe
    once so the default lane skips only when no device reference exists.
    """
    global _DEVICE_GROUPED_MM_AVAILABLE
    if _DEVICE_GROUPED_MM_AVAILABLE is None:
        mat_a = torch.zeros((2, 8), dtype=torch.bfloat16, device=flag_gems.device)
        mat_b = torch.zeros((1, 8, 8), dtype=torch.bfloat16, device=flag_gems.device)
        offs = torch.tensor([2], dtype=torch.int32, device=flag_gems.device)
        try:
            torch._grouped_mm(mat_a, mat_b, offs)
        except RuntimeError as exc:
            if "grouped mm is not supported on your system" not in str(exc):
                raise
            _DEVICE_GROUPED_MM_AVAILABLE = False
        else:
            _DEVICE_GROUPED_MM_AVAILABLE = True
    return _DEVICE_GROUPED_MM_AVAILABLE


@pytest.mark.grouped_mm
@pytest.mark.skipif(
    utils.SkipVersion("torch", "<2.8"),
    reason="torch._grouped_mm requires PyTorch >= 2.8.0.",
)
@pytest.mark.parametrize("groups, N, K", GNK_SHAPES)
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_grouped_mm(groups, N, K, dtype):
    assert dtype == torch.bfloat16
    if not utils.TO_CPU and not _device_grouped_mm_available():
        pytest.skip(
            "device torch._grouped_mm is unavailable on this build; "
            "the reference only runs on CPU (--ref cpu)"
        )
    group_A_list = []
    group_B_list = []
    M_list = []
    A_offs = 0
    B_offs = 0

    for _ in range(groups):
        M_g = random.randint(1, 16384)
        N_g = N
        K_g = K
        A_g = torch.rand([M_g, K_g], device=flag_gems.device, dtype=dtype)
        B_g = torch.rand([K_g, N_g], device=flag_gems.device, dtype=dtype)
        group_A_list.append(A_g)
        group_B_list.append(B_g)
        M_list.append(M_g)
        A_offs += M_g
        B_offs += K_g

    mat_a = torch.cat([x for x in group_A_list], dim=0)
    mat_b = torch.stack([x for x in group_B_list], dim=0)
    offs = torch.tensor(
        [sum(M_list[: i + 1]) for i in range(groups)],
        dtype=torch.int32,
        device=flag_gems.device,
    )

    if utils.TO_CPU:
        ref_out = torch._grouped_mm(mat_a.cpu(), mat_b.cpu(), offs.cpu())
    else:
        ref_out = torch._grouped_mm(mat_a, mat_b, offs)
    res_out = flag_gems.group_mm(mat_a, mat_b, offs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=K)
