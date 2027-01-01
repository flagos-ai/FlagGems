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
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="Ascend 3D device-side strided gather tests",
)
@pytest.mark.parametrize("dim", [0, 1, 2, -1])
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float16, torch.bfloat16, torch.int64]
)
def test_gather_ascend_3d_strided_without_cpu_base_offset(dim, dtype, monkeypatch):
    import importlib.util
    import pathlib
    import sys

    ascend_gather = sys.modules.get("_ascend_gather_ut")
    if ascend_gather is None:
        gather_path = (
            pathlib.Path(flag_gems.__file__).resolve().parent
            / "runtime"
            / "backend"
            / "_ascend"
            / "ops"
            / "gather.py"
        )
        spec = importlib.util.spec_from_file_location("_ascend_gather_ut", gather_path)
        ascend_gather = importlib.util.module_from_spec(spec)
        sys.modules["_ascend_gather_ut"] = ascend_gather
        spec.loader.exec_module(ascend_gather)

    def _forbid_cpu_offset(*args, **kwargs):
        raise AssertionError(
            "3D gather fast path must not invoke CPU compute_base_offset"
        )

    monkeypatch.setattr(ascend_gather, "compute_base_offset", _forbid_cpu_offset)

    if dtype == torch.int64:
        base = torch.randint(
            -100, 100, (5, 7, 11), dtype=dtype, device=flag_gems.device
        )
    else:
        base = torch.randn((5, 7, 11), dtype=dtype, device=flag_gems.device)
    # Non-contiguous input via transpose + slice
    inp = base.transpose(0, 2)[::2, :, :]  # (6, 7, 5)
    norm_dim = dim % 3
    idx_shape = [inp.shape[0], inp.shape[1], inp.shape[2]]
    idx_shape[norm_dim] = 1
    idx_base = torch.randint(
        0,
        inp.shape[norm_dim],
        tuple(idx_shape),
        dtype=torch.int64,
        device=flag_gems.device,
    )
    # Expanded zero-stride index along gather axis
    exp_shape = list(idx_shape)
    exp_shape[norm_dim] = 3
    index = idx_base.expand(*exp_shape)

    # Non-contiguous output buffer
    out_backing = torch.empty(
        (exp_shape[0], exp_shape[1], exp_shape[2] * 2),
        dtype=dtype,
        device=flag_gems.device,
    )
    out = out_backing[:, :, ::2]

    res = ascend_gather.gather(inp, dim, index, out=out)
    ref = torch.gather(utils.to_reference(inp), dim, utils.to_reference(index))
    utils.gems_assert_close(res, ref, dtype)

    # Empty 3D gather must return cleanly without launching a zero grid
    empty_idx = torch.empty(
        (0, inp.shape[1], inp.shape[2]), dtype=torch.int64, device=flag_gems.device
    )
    empty_res = ascend_gather.gather(inp, dim, empty_idx)
    assert empty_res.shape == empty_idx.shape
