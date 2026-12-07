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

from .accuracy_utils import gems_assert_close, to_reference
from .conftest import QUICK_MODE

DIM_LIST = [1] if QUICK_MODE else [0, 1]
INDEX_COPY_SHAPES = [(2, 32)] if QUICK_MODE else [(1, 2), (4096, 256), (200, 40999, 3)]


@pytest.mark.index_copy
@pytest.mark.parametrize("shape", INDEX_COPY_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_copy(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    src_shape = list(inp.shape)
    index_len = src_shape[dim]
    index = torch.randperm(index_len, device=flag_gems.device)
    src_shape[dim] = index_len
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)
    ref_src = to_reference(src)
    ref_index = to_reference(index)
    ref_out = torch.index_copy(ref_inp, dim, ref_index, ref_src)
    res_out = flag_gems.index_copy(inp, dim, index, src)
    gems_assert_close(res_out, ref_out, dtype=dtype, reduce_dim=dim)


@pytest.mark.index_copy_
@pytest.mark.parametrize("shape", INDEX_COPY_SHAPES)
@pytest.mark.parametrize("dim", DIM_LIST)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_index_copy_(shape, dim, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    src_shape = list(inp.shape)
    index_len = src_shape[dim]
    index = torch.randperm(index_len, device=flag_gems.device)
    src_shape[dim] = index_len
    src = torch.randn(src_shape, dtype=dtype, device=flag_gems.device)
    ref_inp = to_reference(inp)
    ref_src = to_reference(src)
    ref_index = to_reference(index)
    ref_inp.index_copy_(dim, ref_index, ref_src)
    flag_gems.index_copy_(inp, dim, index, src)
    gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=dim)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_index_copy_noncontiguous_4d_kv_cache(inplace, dtype):
    """Regression test for 4D KV-cache StaticLayer update with transposed K/V src."""
    inp = torch.zeros((2, 4, 32, 16), dtype=dtype, device=flag_gems.device)
    raw_src = torch.randn((2, 12, 4, 16), dtype=dtype, device=flag_gems.device)
    src = raw_src.transpose(1, 2)  # shape (2, 4, 12, 16), non-contiguous
    index = torch.arange(12, dtype=torch.long, device=flag_gems.device)

    ref_inp = to_reference(inp.clone())
    ref_src = to_reference(src)
    ref_index = to_reference(index)

    if inplace:
        ref_inp.index_copy_(2, ref_index, ref_src)
        flag_gems.index_copy_(inp, 2, index, src)
        gems_assert_close(inp, ref_inp, dtype=dtype, reduce_dim=2)
    else:
        ref_out = torch.index_copy(ref_inp, 2, ref_index, ref_src)
        res_out = flag_gems.index_copy(inp, 2, index, src)
        gems_assert_close(res_out, ref_out, dtype=dtype, reduce_dim=2)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dim", [0, 1, 2, 3])
def test_index_copy_strided_inp_src_index(inplace, dim):
    """Verify non-contiguous inp, non-contiguous src, and strided index across 4D dims."""
    base_inp = torch.randn((4, 8, 6, 10), dtype=torch.float32, device=flag_gems.device)
    inp = base_inp.transpose(1, 2)  # shape (4, 6, 8, 10), non-contiguous
    src_shape = list(inp.shape)
    src_shape[dim] = max(1, src_shape[dim] // 2)
    # Build non-contiguous src by permuting a contiguous buffer
    perm_src = torch.randn(
        (src_shape[0], src_shape[2], src_shape[1], src_shape[3]),
        dtype=torch.float32,
        device=flag_gems.device,
    ).transpose(1, 2)
    full_idx = torch.randperm(inp.shape[dim], device=flag_gems.device)
    index = full_idx[::2][: src_shape[dim]]  # strided index (stride=2)

    ref_inp = to_reference(inp.clone())
    ref_src = to_reference(perm_src)
    ref_index = to_reference(index)

    if inplace:
        ref_inp.index_copy_(dim, ref_index, ref_src)
        flag_gems.index_copy_(inp, dim, index, perm_src)
        gems_assert_close(inp, ref_inp, dtype=torch.float32, reduce_dim=dim)
    else:
        ref_out = torch.index_copy(ref_inp, dim, ref_index, ref_src)
        res_out = flag_gems.index_copy(inp, dim, index, perm_src)
        gems_assert_close(res_out, ref_out, dtype=torch.float32, reduce_dim=dim)


@pytest.mark.index_copy
@pytest.mark.index_copy_
@pytest.mark.parametrize("inplace", [False, True])
def test_index_copy_1d_strided(inplace):
    """Verify 1D non-contiguous src, inp, and index (covers Hygon 1D kernel)."""
    inp_buf = torch.randn(20, dtype=torch.float32, device=flag_gems.device)
    inp = inp_buf[::2]  # shape (10,), stride 2
    src_buf = torch.randn(10, dtype=torch.float32, device=flag_gems.device)
    src = src_buf[::2]  # shape (5,), stride 2
    idx_buf = torch.randperm(10, device=flag_gems.device)
    index = idx_buf[::2]  # shape (5,), stride 2

    ref_inp = to_reference(inp.clone())
    ref_src = to_reference(src)
    ref_index = to_reference(index)

    if inplace:
        ref_inp.index_copy_(0, ref_index, ref_src)
        flag_gems.index_copy_(inp, 0, index, src)
        gems_assert_close(inp, ref_inp, dtype=torch.float32, reduce_dim=0)
    else:
        ref_out = torch.index_copy(ref_inp, 0, ref_index, ref_src)
        res_out = flag_gems.index_copy(inp, 0, index, src)
        gems_assert_close(res_out, ref_out, dtype=torch.float32, reduce_dim=0)
