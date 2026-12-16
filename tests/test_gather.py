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

import importlib
import random
import time

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

if cfg.QUICK_MODE:
    FLOAT_DTYPES = [torch.float32]
    INPUT_SHAPES = [(32, 8, 4)]
else:
    FLOAT_DTYPES = utils.FLOAT_DTYPES
    INPUT_SHAPES = [(512, 128, 32), (1024, 64, 16), (128, 32, 256)]

random.seed(time.time() // 100)


@pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise", reason="Issues #3835: LLVM ERROR"
)
@pytest.mark.gather
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_gather(inp_shape, dim, dtype):
    # Test ndim mismatch raises IndexError (only once to avoid redundant checks)
    if dim == 0 and dtype == torch.float32:
        mismatch_inp = torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)
        mismatch_index = torch.zeros(
            inp_shape[:2], dtype=torch.long, device=flag_gems.device
        )
        with pytest.raises(IndexError):
            flag_gems.gather(mismatch_inp, 0, mismatch_index)

    inp = torch.randn(
        inp_shape, dtype=dtype, device=flag_gems.device, requires_grad=True
    )
    size_dim = inp_shape[dim]

    index_shape = [
        random.randint(1, inp_shape[0]),
        random.randint(1, inp_shape[1]),
        random.randint(1, inp_shape[2]),
    ]
    index = torch.empty(tuple(index_shape), dtype=torch.long, device=flag_gems.device)

    m, n, o = index_shape

    index_size_dim = index_shape[dim]
    # make unique indices
    for i in range(1 if dim == 0 else m):
        for j in range(1 if dim == 1 else n):
            for k in range(1 if dim == 2 else o):
                ii = [i, j, k]
                ii[dim] = slice(0, index.size(dim) + 1)
                index[tuple(ii)] = torch.randperm(size_dim)[0:index_size_dim]

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index)
    ref_out = torch.gather(ref_inp, dim, ref_index)

    res_out = flag_gems.gather(inp, dim, index)

    utils.gems_assert_equal(res_out, ref_out)

    if dtype in (torch.bfloat16,):
        return

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad)

    (ref_in_grad,) = torch.autograd.grad(ref_out, ref_inp, ref_grad)
    # The GEMS forward is called directly (no dispatcher), so the backward is
    # exercised through the explicit gather_backward entry point.
    res_in_grad = flag_gems.gather_backward(out_grad, inp, dim, index, False)

    res_in_grad = utils.to_reference(res_in_grad)
    utils.gems_assert_equal(res_in_grad, ref_in_grad)


def _strided_index(kind):
    if kind == "expand_last_axis":
        # The reporter's index: `full((B, 1, 1), S - 1).expand(B, 1, H)`.
        idx = torch.full((4, 1, 1), 15, dtype=torch.int64, device=flag_gems.device)
        return idx.expand(4, 1, 384)
    if kind.startswith("expand_dim"):
        shape = [4, 16, 384]
        shape[int(kind[-1])] = 1
        idx = torch.full(shape, 0, dtype=torch.int64, device=flag_gems.device)
        return idx.expand(4, 16, 384)
    base = torch.randint(0, 16, (4, 1, 768), dtype=torch.int64, device=flag_gems.device)
    return base[:, :, ::2]


_STRIDED_INDEX_CASES = [
    ("expand_last_axis", 1),
    ("expand_dim0", 0),
    ("expand_dim1", 1),
    ("expand_dim2", 2),
    ("sliced_last_axis", 1),
]


# Regression test for issue #5746: a strided `index` (an `expand`ed one is the
# usual source -- the broadcast axis gets stride 0, e.g. an attention gather
# with `index.expand(B, 1, H)`) used to fault the device with
# "AclrtSynchronizeStreamWithTimeout ... error code is 507035" on Ascend.
@pytest.mark.gather
@pytest.mark.parametrize("kind,dim", _STRIDED_INDEX_CASES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_gather_strided_index(kind, dim, dtype):
    inp = torch.randn((4, 16, 384), dtype=dtype, device=flag_gems.device)
    index = _strided_index(kind)
    assert not index.is_contiguous()

    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index.contiguous())
    ref_out = torch.gather(ref_inp, dim, ref_index)

    res_out = flag_gems.gather(inp, dim, index)

    utils.gems_assert_equal(res_out, ref_out)


def _make_gather_backward_index(inp_shape, dim, duplicate_indices):
    index_shape = list(inp_shape)
    index_shape[dim] = max(1, inp_shape[dim] // 2)
    index = torch.empty(tuple(index_shape), dtype=torch.long, device=flag_gems.device)

    m, n, o = index_shape
    if duplicate_indices:
        index.fill_(0)
        return index

    index_size_dim = index_shape[dim]
    size_dim = inp_shape[dim]
    for i in range(1 if dim == 0 else m):
        for j in range(1 if dim == 1 else n):
            for k in range(1 if dim == 2 else o):
                ii = [i, j, k]
                ii[dim] = slice(0, index_size_dim)
                index[tuple(ii)] = torch.randperm(size_dim, device=flag_gems.device)[
                    :index_size_dim
                ]
    return index


@pytest.mark.gather_backward
@pytest.mark.parametrize("inp_shape", INPUT_SHAPES)
@pytest.mark.parametrize("dim", [0, 1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("duplicate_indices", [False, True])
def test_gather_backward(inp_shape, dim, dtype, duplicate_indices):
    inp = torch.randn(inp_shape, dtype=dtype, device=flag_gems.device)
    index = _make_gather_backward_index(inp_shape, dim, duplicate_indices)
    grad = torch.ones(index.shape, dtype=dtype, device=flag_gems.device)

    ref_grad = utils.to_reference(grad)
    ref_inp = utils.to_reference(inp)
    ref_index = utils.to_reference(index)
    ref_out = torch.ops.aten.gather_backward.default(
        ref_grad, ref_inp, dim, ref_index, False
    )

    res_out = flag_gems.gather_backward(grad, inp, dim, index, False)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.gather
@pytest.mark.parametrize(
    "inp_shape,dim,index_shape",
    [
        ((2, 4), 1, (2, 0)),
        ((2, 4), -1, (2, 0)),
        ((2, 4), 0, (0, 4)),
        ((0, 4), 1, (0, 2)),
        ((4,), 0, (0,)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.int64])
def test_gather_empty_index(inp_shape, dim, index_shape, dtype, monkeypatch):
    # Regression test for issue #11877: empty index tensors must return an
    # empty output without launching a zero-grid kernel.
    ops = importlib.import_module(flag_gems.gather.__module__)

    class NoLaunch:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            pytest.fail(f"gather must not launch {self.name} for empty index")

        def __call__(self, *args, **kwargs):
            pytest.fail(f"gather must not launch {self.name} for empty index")

    for attr in ("_gather_func", "_gather_flat_kernel_fixed"):
        if hasattr(ops, attr):
            monkeypatch.setattr(ops, attr, NoLaunch(attr))

    inp = torch.empty(inp_shape, dtype=dtype, device=flag_gems.device)
    index = torch.empty(index_shape, dtype=torch.long, device=flag_gems.device)

    ref_out = torch.gather(utils.to_reference(inp), dim, utils.to_reference(index))
    res_out = flag_gems.gather(inp, dim, index)

    assert res_out.shape == ref_out.shape
    assert res_out.dtype == ref_out.dtype
    assert res_out.stride() == ref_out.stride()
    utils.gems_assert_equal(res_out, ref_out)

    # Also verify out= argument, dim validation, and gather_backward on empty index.
    out_buf = torch.empty(0, dtype=dtype, device=flag_gems.device)
    res_with_out = flag_gems.gather(inp, dim, index, out=out_buf)
    assert res_with_out is out_buf
    assert res_with_out.shape == ref_out.shape

    with pytest.raises(IndexError):
        flag_gems.gather(inp, inp.ndim + 1, index)

    if dtype.is_floating_point:
        grad = torch.empty(index_shape, dtype=dtype, device=flag_gems.device)
        res_grad = flag_gems.gather_backward(grad, inp, dim, index, False)
        ref_grad = torch.zeros(inp_shape, dtype=dtype)
        utils.gems_assert_equal(res_grad, ref_grad)
