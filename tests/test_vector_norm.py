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


def _assert_vectornorm_close(res_out, ref_out, inp, dtype, reduce_dim, atol=1e-4):
    if flag_gems.vendor_name == "kunlunxin":
        assert res_out.device == inp.device
        assert res_out.dtype == inp.dtype
        if not utils.TO_CPU:
            # When the reference is still on the device (no --ref cpu), the
            # comparison would run through XPU eager kernels
            # (torch.testing.assert_close / isclose), which is the limited
            # device-side path on this backend: dtype support and half/bfloat16
            # comparison precision are not guaranteed to match the CPU
            # reference. Compare CPU copies of both results instead, after
            # asserting the result stayed on the device with the input dtype.
            # Under --ref cpu the reference is already on CPU and
            # gems_assert_close moves the result to the CPU itself, so the
            # shared path is kept unchanged.
            utils.gems_assert_close(
                res_out.cpu(),
                ref_out.cpu(),
                dtype,
                reduce_dim=reduce_dim,
                atol=atol,
            )
            return
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=reduce_dim, atol=atol)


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

    _assert_vectornorm_close(
        res_out, ref_out, inp, dtype, _get_reduce_dim(shape, dim), atol=atol
    )


# Full-dimension L2 sizes >= 4M: the flat reduction path picks a variable
# phase-1 width ncols = min(4096, max(512, ...)) and splits n = R * ncols + r,
# so these cases cover lengths divisible by ncols (4M, 4096x4096, 4M+2048) and
# a non-zero residue tail (4M+1); they also include lengths not divisible by
# 8192. The previous matrix only reached 1M elements for full-dimension
# reductions.
_FULL_L2_LARGE_SHAPES = [
    (2048, 2048),
    (2048, 2049),
    (4 * 1024 * 1024,),
    (4 * 1024 * 1024 + 1,),
    (4096, 4096),
]


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("shape", _FULL_L2_LARGE_SHAPES)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_vectornorm_full_l2_large(shape, keepdim, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    dim = list(range(inp.ndim))

    ref_out = torch.linalg.vector_norm(ref_inp, 2, dim, keepdim)
    res_out = flag_gems.vector_norm(inp, 2, dim, keepdim)

    _assert_vectornorm_close(
        res_out, ref_out, inp, dtype, _get_reduce_dim(shape, dim), atol=1e-4
    )


# ord == -2 is passed as a Python number; `ord == -2` on the host is True for
# both the integer -2 and the float -2.0, so both must take the same
# reciprocal-square kernel path and match torch.
@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize(
    "shape,dim", [((1, 2), 1), ((4096, 256), 1), ((200, 2560, 3), 1)]
)
@pytest.mark.parametrize("ord", [-2, -2.0])
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_vectornorm_negative2(shape, dim, ord, keepdim, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.linalg.vector_norm(ref_inp, ord, dim, keepdim)
    res_out = flag_gems.vector_norm(inp, ord, [dim], keepdim)

    _assert_vectornorm_close(
        res_out, ref_out, inp, dtype, _get_reduce_dim(shape, dim), atol=1e-4
    )


_WIDE_ROW_SHAPES_AND_DIMS = [
    ((1, 32768), 1),
    ((4, 32768), 1),
    ((17, 20003), 1),
    ((64, 16384), 1),
    ((32768, 4), 0),
]


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("shape,dim", _WIDE_ROW_SHAPES_AND_DIMS)
@pytest.mark.parametrize("ord", [2, 1, 0, float("inf"), -float("inf"), -1, -2, 3])
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_vectornorm_wide_split(shape, dim, ord, keepdim, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.linalg.vector_norm(ref_inp, ord, dim, keepdim)
    res_out = flag_gems.vector_norm(inp, ord, [dim], keepdim)

    _assert_vectornorm_close(
        res_out, ref_out, inp, dtype, _get_reduce_dim(shape, dim), atol=1e-4
    )
