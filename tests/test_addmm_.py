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
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

if QUICK_MODE:
    # Reduced shapes to speed up CI smoke/runtime tests
    MNK_SHAPES = [
        (1, 1, 32),
    ]
    # Keep only float32 in quick mode for faster test execution
    FLOAT_DTYPES = [torch.float32]
else:
    # Small/medium/large shapes covering different BLOCK granularities
    MNK_SHAPES = [
        (1, 1, 32),
        (15, 160, 1024),
        (495, 5333, 71),
    ]
    FLOAT_DTYPES = utils.FLOAT_DTYPES


@pytest.mark.addmm_
@pytest.mark.parametrize("M, N, K", MNK_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_addmm_(M, N, K, scalar, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skiping fp32 addmm_ test on tsingmicro platform")

    if flag_gems.vendor_name == "mthreads":
        os.environ["MUSA_ENABLE_SQMMA"] = "1"

    mat1 = torch.randn((M, K), dtype=dtype, device=flag_gems.device)
    mat2 = torch.randn((K, N), dtype=dtype, device=flag_gems.device)
    inp1 = torch.randn((M, N), dtype=dtype, device=flag_gems.device)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref_inp1 = utils.to_reference(inp1, True)

    alpha = beta = scalar

    ref_out1 = ref_inp1.addmm_(ref_mat1, ref_mat2, alpha=alpha, beta=beta)
    res_out1 = flag_gems.addmm_(inp1, mat1, mat2, alpha=alpha, beta=beta)

    utils.gems_assert_close(res_out1, ref_out1, dtype, reduce_dim=K)
    utils.gems_assert_close(inp1, ref_out1, dtype, reduce_dim=K)

    if flag_gems.vendor_name == "mthreads":
        del os.environ["MUSA_ENABLE_SQMMA"]


@pytest.fixture
def mthreads_addmm(monkeypatch):
    if flag_gems.vendor_name != "mthreads":
        pytest.skip("MThreads addmm_ fast paths")
    monkeypatch.setenv("MUSA_ENABLE_SQMMA", "1")
    return import_module(flag_gems.addmm_.__module__)


def _inputs(shape, dtype, nt=False):
    m, n, k = shape
    kwargs = {"device": flag_gems.device, "dtype": dtype}
    x = torch.randn((m, n), **kwargs)
    a = torch.randn((m, k), **kwargs)
    b = torch.randn((n, k) if nt else (k, n), **kwargs)
    return x, a, b.t() if nt else b


def _check_addmm(x, a, b):
    # Snapshot all operands before mutation, including aliased inputs.
    rx, ra, rb = (utils.to_reference(t, True).clone() for t in (x, a, b))
    expected = rx.addmm_(ra, rb, alpha=1, beta=1)
    version = x._version
    result = flag_gems.addmm_(x, a, b, alpha=1, beta=1)
    assert result is x
    assert x._version == version + 1
    utils.gems_assert_close(result, expected, x.dtype, reduce_dim=a.shape[1])


@pytest.mark.addmm_
@pytest.mark.parametrize("nt", [False, True], ids=["NN", "NT"])
@pytest.mark.parametrize(
    "shape,dtype,path",
    [
        ((2, 64, 512), torch.float32, "_small_fp32"),
        ((32, 256, 512), torch.float32, "mm_fp32"),
        ((256, 256, 256), torch.float16, "_addmm_half"),
        ((256, 256, 256), torch.bfloat16, "_addmm_half"),
        ((8, 1, 65536), torch.float32, "gemv_mm"),
        ((4096, 4096, 4096), torch.float16, "_addmm_slabs"),
        ((4096, 4096, 4096), torch.bfloat16, "_launch"),
    ],
)
def test_mthreads_addmm_fast(mthreads_addmm, shape, dtype, path, nt, monkeypatch):
    op = mthreads_addmm
    if dtype != torch.float32 and not op.TLE_MM_ON:
        pytest.skip("Requires the MThreads TLE backend")
    if path == "_addmm_slabs":
        # Exercise the real slab kernels even on a template-capable build.
        monkeypatch.setattr(op, "_launch", lambda *args: False)
    inputs = _inputs(shape, dtype, nt)
    with patch.object(op, path, wraps=getattr(op, path)) as spy:
        with patch.object(op, "_fallback", side_effect=AssertionError("fallback")):
            _check_addmm(*inputs)
    spy.assert_called_once()


@pytest.mark.addmm_
@pytest.mark.parametrize("index", [0, 1, 2], ids=["self", "mat1", "mat2"])
def test_mthreads_addmm_negative(mthreads_addmm, index):
    args = list(_inputs((2, 64, 512), torch.float32))
    args[index] = torch._neg_view(args[index])
    assert args[index].is_neg()
    _check_addmm(*args)


@pytest.mark.addmm_
@pytest.mark.parametrize("index", [1, 2])
def test_mthreads_addmm_alias(mthreads_addmm, index):
    args = list(_inputs((256, 256, 256), torch.float16))
    args[index] = args[0]
    _check_addmm(*args)


@pytest.mark.addmm_
def test_mthreads_addmm_leaf(mthreads_addmm):
    x, a, b = _inputs((2, 64, 512), torch.float32)
    before = x.clone()
    with torch.enable_grad():
        x.requires_grad_()
        with pytest.raises(RuntimeError, match="leaf Variable"):
            flag_gems.addmm_(x, a, b)
    assert torch.equal(x, before)


@pytest.mark.addmm_
def test_mthreads_addmm_grad_inputs(mthreads_addmm):
    x, a, b = _inputs((2, 64, 512), torch.float32)
    with torch.enable_grad():
        a.requires_grad_()
        b.requires_grad_()
        with patch.object(
            mthreads_addmm, "_fallback", wraps=mthreads_addmm._fallback
        ) as spy:
            flag_gems.addmm_(x, a, b)
        spy.assert_called_once()
        x.sum().backward()
    assert a.grad is not None and b.grad is not None


@pytest.mark.addmm_
def test_mthreads_addmm_saved_version(mthreads_addmm):
    x, a, b = _inputs((2, 64, 512), torch.float32)
    with torch.enable_grad():
        x.requires_grad_()
        loss = x.square().sum()
        with torch.no_grad():
            _check_addmm(x, a, b)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            loss.backward()


@pytest.mark.addmm_
def test_mthreads_addmm_aten_version(mthreads_addmm, dispatch_through_gems):
    x, a, b = _inputs((2, 64, 512), torch.float32)
    version = x._version
    with patch.object(
        mthreads_addmm, "_small_fp32", wraps=mthreads_addmm._small_fp32
    ) as spy:
        with dispatch_through_gems("addmm_", "addmm_"):
            x.addmm_(a, b)
    spy.assert_called_once()
    assert x._version == version + 1
