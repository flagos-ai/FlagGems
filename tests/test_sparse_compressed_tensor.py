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

import sys

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _compressed_components(sp):
    """Return the (compressed, plain, values) component buffers of ``sp``."""
    if sp.layout in (torch.sparse_csr, torch.sparse_bsr):
        return sp.crow_indices(), sp.col_indices(), sp.values()
    return sp.ccol_indices(), sp.row_indices(), sp.values()


def _make_compressed_components(shape, dtype, layout, blocksize=(16, 16)):
    """Build compressed fixtures and return their components on the test device."""
    # Ascend's native sparse conversion falls back to CPU. Build the fixture
    # there directly and transfer only the dense component buffers to the NPU.
    device = "cpu" if flag_gems.vendor_name == "ascend" else flag_gems.device
    values = torch.randn(shape, dtype=dtype, device=device)
    mask = torch.rand(shape, device=device) < 0.3
    if layout in (torch.sparse_bsr, torch.sparse_bsc):
        sparse = (values * mask).to_sparse(layout=layout, blocksize=blocksize)
    else:
        sparse = (values * mask).to_sparse(layout=layout)
    components = _compressed_components(sparse)
    if flag_gems.vendor_name == "ascend":
        components = tuple(tensor.to(flag_gems.device) for tensor in components)
    return components


def _sparse_compressed_tensor_ref(c_indices, p_indices, values, size, layout):
    """CPU reference for ``sparse_compressed_tensor``."""
    return torch.ops.aten.sparse_compressed_tensor(
        c_indices.cpu(),
        p_indices.cpu(),
        values.cpu(),
        list(size),
        dtype=values.dtype,
        layout=layout,
    )


def _assert_compressed_close(res_out, ref_out, dtype):
    assert res_out.layout == ref_out.layout
    assert res_out.shape == ref_out.shape

    if flag_gems.vendor_name == "ascend":
        # Native NPU to_dense() segfaulted in daily CI (run 50864673398).
        # Check the constructor's index and value buffers directly instead.
        for actual, expected in zip(
            _compressed_components(res_out), _compressed_components(ref_out)
        ):
            utils.gems_assert_equal(actual, expected)
        return

    res_dense = res_out.to_dense()
    ref_dense = ref_out.to_dense()
    if not utils.TO_CPU:
        ref_dense = ref_dense.to(flag_gems.device)
    utils.gems_assert_close(res_dense, ref_dense, dtype)


@pytest.mark.sparse_compressed_tensor
@pytest.mark.parametrize(
    "layout", [torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc]
)
@pytest.mark.parametrize("shape", [(256, 256), (512, 128), (1024, 1024)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sparse_compressed_tensor_explicit_size(shape, dtype, layout):
    """Reconstruct a compressed sparse tensor from its components, all layouts."""
    c_indices, p_indices, values = _make_compressed_components(shape, dtype, layout)

    ref_out = _sparse_compressed_tensor_ref(c_indices, p_indices, values, shape, layout)
    res_out = flag_gems.sparse_compressed_tensor(
        c_indices, p_indices, values, size=shape, dtype=dtype, layout=layout
    )

    _assert_compressed_close(res_out, ref_out, dtype)


@pytest.mark.sparse_compressed_tensor
@pytest.mark.parametrize(
    "layout", [torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc]
)
@pytest.mark.parametrize("shape", [(256, 256), (512, 128)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sparse_compressed_tensor_infer_size(shape, dtype, layout):
    """Dense extents are inferred from the component buffers (size omitted)."""
    c_indices, p_indices, values = _make_compressed_components(shape, dtype, layout)

    ref_out = torch.ops.aten.sparse_compressed_tensor(
        c_indices.cpu(),
        p_indices.cpu(),
        values.cpu(),
        dtype=values.dtype,
        layout=layout,
    )
    res_out = flag_gems.sparse_compressed_tensor(
        c_indices, p_indices, values, dtype=dtype, layout=layout
    )

    _assert_compressed_close(res_out, ref_out, dtype)


@pytest.mark.sparse_compressed_tensor
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sparse_compressed_tensor_rejects_bad_layout(dtype):
    """A missing or non-compressed layout is rejected, as in the native op."""
    c_indices, p_indices, values = _make_compressed_components(
        (256, 256), dtype, torch.sparse_csr
    )

    with pytest.raises(RuntimeError):
        flag_gems.sparse_compressed_tensor(
            c_indices, p_indices, values, size=(256, 256), layout=torch.sparse_coo
        )


@pytest.mark.sparse_compressed_tensor
@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason=(
        "enflame infers the plain extent with a dense max reduction instead of "
        "the grid-capped Triton atomic kernel, so _MAX_BLOCK/_BLOCK_ELEMS do "
        "not exist in that backend"
    ),
)
def test_sparse_compressed_tensor_infer_size_scans_past_the_grid_cap(monkeypatch):
    """The size-inference scan reads every plain index, not just the first
    ``_MAX_BLOCK * _BLOCK_ELEMS`` of them.

    The launcher caps the grid so the reduction cannot oversubscribe the
    device. A kernel that visits only its own block then stops scanning at the
    cap and infers an extent that is too small. Shrinking the two constants
    makes the same defect reachable with 20 elements instead of 4,194,305.
    """
    mod = sys.modules["flag_gems.ops.sparse_compressed_tensor"]
    monkeypatch.setattr(mod, "_MAX_BLOCK", 2)
    monkeypatch.setattr(mod, "_BLOCK_ELEMS", 4)

    nnz, rows, cols = 20, 2, 27
    device = flag_gems.device
    crow = torch.tensor([0, nnz // 2, nnz], dtype=torch.int64, device=device)
    col = torch.arange(nnz, dtype=torch.int64, device=device) % 8
    # The only index past the two-program cap: missing it shrinks cols to 8.
    col[nnz - 1] = cols - 1
    values = torch.ones(nnz, dtype=torch.float32, device=device)

    out = flag_gems.sparse_compressed_tensor(
        crow, col, values, dtype=values.dtype, layout=torch.sparse_csr
    )

    assert tuple(out.shape) == (rows, cols)
