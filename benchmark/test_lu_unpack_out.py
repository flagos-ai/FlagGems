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

from . import base

LU_UNPACK_DTYPES = [torch.float32]
if flag_gems.runtime.device.support_fp64:
    LU_UNPACK_DTYPES.append(torch.float64)

_ENFLAME_LU_FACTOR_MAX_DIM = 32768


def _lu_factor_supported(m, n):
    if flag_gems.vendor_name != "enflame":
        return True
    return max(m, n) <= _ENFLAME_LU_FACTOR_MAX_DIM


def _lu_unpack_out_input_fn(shape, dtype, device):
    # ``lu_unpack.out`` shares the unpack kernels with ``lu_unpack`` and
    # differs only by writing into pre-allocated buffers, so the same
    # packed LU input drives both. The out buffers must match the shapes
    # that the unpack produces: P is (m, m), L is (m, k) and U is (k, n)
    # with k = min(m, n).
    m, n = shape
    if not _lu_factor_supported(m, n):
        return
    A = torch.randn(m, n, dtype=dtype, device=device)
    LU, pivots = torch.linalg.lu_factor(A)
    k = min(m, n)
    yield LU, pivots, {
        "P": torch.empty((m, m), dtype=dtype, device=device),
        "L": torch.empty((m, k), dtype=dtype, device=device),
        "U": torch.empty((k, n), dtype=dtype, device=device),
    }


# The native out overload exists on NVIDIA and other vendors; enflame keeps
# the skip_native guard because its torch_gcu fallback measures a CPU path.
@pytest.mark.lu_unpack_out
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "torch_gcu has no PrivateUse1 kernel for aten::lu_unpack.out; the "
        "native baseline falls back to a CPU path, which measures nothing "
        "useful"
    ),
)
def test_lu_unpack_out():
    bench = base.GenericBenchmark2DOnly(
        input_fn=_lu_unpack_out_input_fn,
        op_name="lu_unpack_out",
        torch_op=torch.ops.aten.lu_unpack.out,
        # torch.linalg.lu_factor only supports float32/float64; half/bfloat16 not supported
        dtypes=LU_UNPACK_DTYPES,
    )
    bench.set_gems(flag_gems.lu_unpack_out)
    bench.run()
