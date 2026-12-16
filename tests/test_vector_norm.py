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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    DIM_LIST = [1]
    KEEP_DIM = [True]
    ORD_LIST = [2]
else:
    FLOAT_DTYPES = utils.ALL_FLOAT_DTYPES
    DIM_LIST = [0, 1, [0, 1], [1, 0]]
    KEEP_DIM = [True, False]
    ORD_LIST = [2, float("inf"), -float("inf"), 0, 1, -1, -2]


def _get_reduce_dim(shape, dim):
    if dim is None:
        return math.prod(shape)

    dims = dim if isinstance(dim, (list, tuple)) else [dim]
    reduce_dim = 1
    for d in dims:
        reduce_dim *= shape[d % len(shape)]
    return reduce_dim


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("shape", utils.REDUCTION_SHAPES)
@pytest.mark.parametrize("ord", ORD_LIST)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_vectornorm(shape, ord, dim, keepdim, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    if flag_gems.vendor_name == "tsingmicro" and dtype in (
        torch.float16,
        torch.float32,
    ):
        pytest.skip("Issue #3796: not working")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.linalg.vector_norm(ref_inp, ord, dim, keepdim)
    # flag_gems.vector_norm expects the reduced dims as a list (the aten python
    # binding converts the scalar dim form automatically).
    gems_dim = [dim] if isinstance(dim, int) else dim
    res_out = flag_gems.vector_norm(inp, ord, gems_dim, keepdim)

    # On mthreads with --ref cpu (TO_CPU=True), the reference is computed on CPU.
    # For large reduce_dim (e.g. 8M elements with ord=1), torch GPU (mthreads native)
    # and FlagGems Triton kernel produce consistent results, but both diverge from
    # torch CPU due to float32 accumulation precision differences between CPU and
    # GPU implementations. This is not a Triton kernel correctness issue.
    # Relax atol from default 1e-4 to 5e-3 only in this scenario.
    atol = 5e-3 if (flag_gems.vendor_name == "mthreads" and cfg.TO_CPU) else 1e-4

    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=_get_reduce_dim(shape, dim), atol=atol
    )


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("dim", [None, 1])
@pytest.mark.parametrize("ord", [2, float("inf"), -float("inf"), 0, -2.1])
def test_vector_norm_fp64_precision(dim, ord):
    if torch.float64 not in utils.ALL_FLOAT_DTYPES:
        pytest.skip("FP64 is not supported on this device")

    values = 1 + torch.arange(64, dtype=torch.float64, device="cpu") * 2**-30
    cpu_input = values.reshape(2, 32)
    if ord == 0:
        cpu_input *= 2**-200

    expected = torch.linalg.vector_norm(cpu_input, ord, dim, keepdim=True)
    gems_dim = [dim] if dim is not None else None
    actual = flag_gems.vector_norm(
        cpu_input.to(flag_gems.device), ord, gems_dim, keepdim=True
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-12, atol=0)
