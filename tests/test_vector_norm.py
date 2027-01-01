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


# |x|^ord leaves the float32 range long before the norm does (issue #13047): with
# ord 20 the forward overflowed for an input of 100 and the gradient was NaN.
_LARGE_ORD_FORWARD_CASES = [
    ((8, 256), [1], 20.0, 100.0, False),
    ((8, 256), None, 20.0, 100.0, False),
    ((8, 256), [1], 20.0, 1e-3, False),
    ((8, 256), None, 20.0, 1e-3, False),
    ((8, 256), [1], 3.0, 1e-20, False),
    # Every partial sum of the whole-tensor reduction is finite; only their total is not.
    ((4096,), None, 20.0, 64.0, False),
    # Above 128 even the largest power leaves the float32 range unless it is taken of
    # |x| / max(|x|) itself: 2.0001 ** 200 is over the range and 0.50005 ** 200 under it.
    ((8, 256), [1], 200.0, 2.0001, False),
    ((8, 256), [1], 200.0, 0.50005, False),
    ((8, 256), None, 200.0, 0.50005, False),
    # 19200 entries make 75 blocks, not a power of two: the lanes past the last block must not
    # decide the largest scale.
    ((64, 300), None, 200.0, 0.5, False),
    ((64, 300), None, 20.0, 0.01, False),
    ((32, 256), [1], 20.0, 1.0, True),
    ((2, 8192), [1], 20.0, 1e-10, True),
    ((2, 8192), None, 20.0, 1e-10, True),
]


def _ramped_input(shape, scale, dtype):
    """Random values whose magnitude grows by eight decades along the last axis."""
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    ramp = torch.linspace(0.0, 8.0, shape[-1], device=flag_gems.device)
    return (inp * scale * torch.pow(10.0, ramp)).to(dtype)


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("shape,dim,ord,value,ramped", _LARGE_ORD_FORWARD_CASES)
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_accuracy_vectornorm_large_ord(shape, dim, ord, value, ramped, dtype):
    if dtype == torch.float16 and (ramped or value == 1e-20):
        pytest.skip("outside the float16 range")
    if ramped:
        inp = _ramped_input(shape, value, dtype)
    else:
        inp = torch.full(shape, value, dtype=dtype, device=flag_gems.device)
    # The reference is taken on the CPU in float64, which survives every case here.
    ref_inp = inp.cpu().to(torch.float64)
    ref_out = torch.linalg.vector_norm(ref_inp, ord, dim, True)
    res_out = flag_gems.vector_norm(inp, ord, dim, True)
    assert torch.isfinite(res_out).all()
    # float64 inputs are reduced in float32, as before, so the float32 resolution applies.
    rtol = None if dtype != torch.float64 else 1.3e-6
    utils.gems_assert_close(
        res_out,
        ref_out,
        dtype,
        reduce_dim=_get_reduce_dim(shape, dim),
        atol=0,
        rtol=rtol,
    )


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("value", [128.0, 300.0])
@pytest.mark.parametrize("dtype", utils.ALL_FLOAT_DTYPES)
def test_accuracy_vectornorm_large_ord_single_entry(value, dtype):
    inp = torch.tensor([[value, 0.0]], dtype=dtype, device=flag_gems.device)
    inp.requires_grad_(True)
    grad = torch.ones((1, 1), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.vector_norm(inp, 20.0, [1], True)
    res_grad = torch.autograd.grad(res_out, inp, grad)[0]
    assert torch.isfinite(res_grad).all()
    utils.gems_assert_close(res_grad, torch.tensor([[1.0, 0.0]]), dtype, reduce_dim=1)


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize(
    "ord,scale", [(3.0, 1e20), (3.0, 1e-20), (20.0, 1e4), (20.0, 1e-10)]
)
@pytest.mark.parametrize("dim", [1, None])
def test_accuracy_vectornorm_large_ord_grad(ord, scale, dim):
    inp = _ramped_input((32, 256), scale, torch.float32)
    dims = [dim] if dim == 1 else None
    grad = torch.randn((32,) if dim == 1 else (), device=flag_gems.device)
    ref_inp = inp.cpu().to(torch.float64).requires_grad_(True)
    ref_out = torch.linalg.vector_norm(ref_inp, ord, dims)
    ref_grad = torch.autograd.grad(ref_out, ref_inp, grad.cpu().to(torch.float64))[0]
    inp.requires_grad_(True)
    res_out = flag_gems.vector_norm(inp, ord, dims)
    res_grad = torch.autograd.grad(res_out, inp, grad)[0]
    assert torch.isfinite(res_out).all()
    assert torch.isfinite(res_grad).all()
    utils.gems_assert_close(res_out, ref_out, torch.float32, reduce_dim=1, atol=0)
    # The gradient of the entries far below the maximum is below the float32 range.
    utils.gems_assert_close(
        res_grad, ref_grad, torch.float32, reduce_dim=1, atol=1e-6, rtol=1e-5
    )


# An entry far below the norm of its row: |x| / norm loses its significant bits below FLT_MIN,
# and its (ord - 1)-th power is subnormal or zero long before, although the gradient is a normal
# float32 once the upstream gradient is large enough. (ord, small entry, large entry, upstream)
_SMALL_ENTRY_GRAD_CASES = [
    (1.5, 1.3 * 2.0**-80, 2.0**60, 1.0),
    (1.5, 1.3 * 2.0**-92, 2.0**60, 1.0),
    (1.9, 1.3 * 2.0**-80, 2.0**60, 1.0),
    (2.5, 1.3 * 2.0**-20, 2.0**50, 2.0**14),
    (3.0, 1.3 * 2.0**-20, 2.0**50, 2.0**14),
    (20.0, 2.0**20, 2.0**30, 2.0**70),
    # The power of the quotient is subnormal here and rounds to zero one binade further down.
    (20.0, 2.0**-6.79, 1.0, 2.0**10),
]


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("ord,small,large,upstream", _SMALL_ENTRY_GRAD_CASES)
def test_accuracy_vectornorm_large_ord_grad_small_entry(ord, small, large, upstream):
    inp = torch.tensor(
        [[small, large], [large, small], [1.0, -2.0], [-small, 2.0 * small]],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    grad = torch.tensor([upstream, 0.75, 1.0, upstream], device=flag_gems.device)
    ref_inp = inp.cpu().to(torch.float64).requires_grad_(True)
    ref_grad = torch.autograd.grad(
        torch.linalg.vector_norm(ref_inp, ord, [1]),
        ref_inp,
        grad.cpu().to(torch.float64),
    )[0]
    inp.requires_grad_(True)
    res_grad = torch.autograd.grad(flag_gems.vector_norm(inp, ord, [1]), inp, grad)[0]
    assert torch.isfinite(res_grad).all()
    normal = ref_grad.abs() >= torch.finfo(torch.float32).tiny
    utils.gems_assert_close(
        res_grad.cpu()[normal].double() / ref_grad[normal],
        torch.ones_like(ref_grad[normal]),
        torch.float64,
        reduce_dim=1,
        atol=1e-5,
    )


@pytest.mark.vector_norm
@pytest.mark.linalg_vector_norm
@pytest.mark.parametrize("shape", [(1, 1), (1000, 1)])
def test_accuracy_vectornorm_tiny_order(shape):
    # An order below the float32 range reaches the kernels as 0.0 and pow(0.0, 0.0) is 1, so
    # the padded lanes of a one-element row must stay out of the sum.
    inp = torch.ones(shape, device=flag_gems.device)
    ref_out = torch.linalg.vector_norm(inp.cpu().to(torch.float64), 1e-50, [-1])
    res_out = flag_gems.vector_norm(inp, 1e-50, [-1])
    utils.gems_assert_close(res_out, ref_out, torch.float32, reduce_dim=1)
