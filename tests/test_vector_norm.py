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


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend split-N reduction regression",
)
@pytest.mark.parametrize("shape,dim", [((1, 262145), 1), ((2, 262145), 1)])
@pytest.mark.parametrize("ord", ORD_LIST)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_vectornorm_wide_splitn(shape, dim, ord, keepdim, dtype):
    # Scale inputs so L1 norms over 262,145 elements stay finite in float16.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 0.1
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.linalg.vector_norm(ref_inp, ord, dim, keepdim)
    res_out = flag_gems.vector_norm(inp, ord, [dim], keepdim)

    utils.gems_assert_close(
        res_out, ref_out, dtype, reduce_dim=_get_reduce_dim(shape, dim), atol=1e-4
    )


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend empty-reduction ATen semantics regression",
)
@pytest.mark.parametrize(
    "shape,dim,ord",
    [
        ((2, 0), 1, 2),
        ((2, 0), 1, 1),
        ((2, 0), 1, 0),
        ((2, 0), 1, 3),
        ((0, 0), 1, 2),
        ((0, 0), 1, 0),
        ((2, 0), None, 2),
        ((2, 0), [0, 1], 1),
        ((0, 3), 1, 2),
        ((0, 3), 1, float("inf")),
        ((0, 3), 1, -float("inf")),
        ((0, 3), 1, -1),
        ((0, 3), 1, -2),
        ((2, 0), 0, float("inf")),
        ((2, 0), 0, -1),
    ],
)
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_vectornorm_empty_reduction_valid(shape, dim, ord, keepdim, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True).cpu()
    gems_dim = [dim] if isinstance(dim, int) else dim

    ref_out = torch.linalg.vector_norm(ref_inp, ord, dim, keepdim)
    res_out = flag_gems.vector_norm(inp, ord, gems_dim, keepdim)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype, atol=1e-4)


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend empty-reduction ATen error semantics regression",
)
@pytest.mark.parametrize(
    "shape,dim",
    [
        ((2, 0), 1),
        ((0, 0), 1),
        ((0, 0), 0),
        ((2, 0), None),
        ((2, 0), []),
        ((2, 0), [0, 1]),
    ],
)
@pytest.mark.parametrize("ord", [float("inf"), -float("inf"), -1, -2, -0.5])
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_vectornorm_empty_reduction_invalid_ord_raises(shape, dim, ord, keepdim, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    gems_dim = [dim] if isinstance(dim, int) else dim

    with pytest.raises(RuntimeError):
        flag_gems.vector_norm(inp, ord, gems_dim, keepdim)


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend NaN-propagating inf norm regression",
)
@pytest.mark.parametrize(
    "shape,dim,nan_index,inf_index",
    [
        ((8,), None, (0,), (1,)),
        ((8,), None, (7,), None),
        ((262145,), None, (0,), None),
        ((262145,), None, (262144,), None),
        ((4, 16), 1, (0, 0), (0, 1)),
        ((320, 16), 1, (100, 15), None),
        ((2, 8192), 1, (0, 5000), None),
        ((1, 262145), 1, (0, 0), None),
        ((1, 262145), 1, (0, 262144), None),
    ],
)
@pytest.mark.parametrize("ord", [float("inf"), -float("inf")])
@pytest.mark.parametrize("keepdim", KEEP_DIM)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_vectornorm_inf_nan_propagation(
    shape, dim, nan_index, inf_index, ord, keepdim, dtype
):
    inp = torch.full(shape, 2.0, dtype=dtype, device=flag_gems.device)
    if inf_index is not None:
        inp[inf_index] = float("inf")
    inp[nan_index] = float("nan")
    ref_inp = utils.to_reference(inp, True).cpu()
    gems_dim = [dim] if isinstance(dim, int) else dim

    ref_out = torch.linalg.vector_norm(ref_inp, ord, dim, keepdim)
    res_out = flag_gems.vector_norm(inp, ord, gems_dim, keepdim)

    assert torch.isnan(res_out.cpu()).any()
    assert torch.equal(torch.isnan(res_out.cpu()), torch.isnan(ref_out))
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True, atol=1e-4)


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend dim and dtype validation regression",
)
def test_vectornorm_dim_and_dtype_validation():
    x = torch.randn((2, 3), dtype=torch.float32, device=flag_gems.device)

    for dup_dim in [(0, 0), (0, -2), [1, -1]]:
        with pytest.raises(RuntimeError):
            flag_gems.vector_norm(x, 2, dup_dim)

    for bad_dim in [2, -3, (0, 2), (0, -3)]:
        with pytest.raises(IndexError):
            flag_gems.vector_norm(x, 2, bad_dim)

    scalar = torch.tensor(-3.0, dtype=torch.float32, device=flag_gems.device)
    ref_scalar = utils.to_reference(scalar, True)
    for valid_dim in [None, [], 0, -1]:
        ref_out = torch.linalg.vector_norm(ref_scalar, 2, valid_dim)
        res_out = flag_gems.vector_norm(scalar, 2, valid_dim)
        utils.gems_assert_close(res_out, ref_out, torch.float32, atol=1e-4)
    for bad_scalar_dim in [1, -2]:
        with pytest.raises(IndexError):
            flag_gems.vector_norm(scalar, 2, bad_scalar_dim)
    for dup_scalar_dim in [(0, 0), (0, -1)]:
        with pytest.raises(RuntimeError):
            flag_gems.vector_norm(scalar, 2, dup_scalar_dim)

    # Reject dtype narrowing and cross-16-bit casts, matching ATen.
    x_fp16 = torch.randn((4, 8), dtype=torch.float16, device=flag_gems.device)
    x_bf16 = torch.randn((4, 8), dtype=torch.bfloat16, device=flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.vector_norm(x, 2, [1], dtype=torch.float16)
    with pytest.raises(RuntimeError):
        flag_gems.vector_norm(x, 2, [1], dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        flag_gems.vector_norm(x_fp16, 2, [1], dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        flag_gems.vector_norm(x_bf16, 2, [1], dtype=torch.float16)

    # Preserve valid dtype widening (fp16/bf16 -> fp32).
    for low_x in (x_fp16, x_bf16):
        ref_low = utils.to_reference(low_x, False)
        ref_wide = torch.linalg.vector_norm(ref_low, 2, [1], False, dtype=torch.float32)
        res_wide = flag_gems.vector_norm(low_x, 2, [1], False, dtype=torch.float32)
        assert res_wide.dtype == torch.float32
        utils.gems_assert_close(
            res_wide, ref_wide, torch.float32, reduce_dim=low_x.shape[1], atol=1e-4
        )
