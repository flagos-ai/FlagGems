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

from . import accuracy_utils as utils

# Sparse CSC matrix configurations (rows, cols, nnz). row_indices_copy extracts
# the row_indices buffer from a column-compressed sparse tensor (sparse_csc /
# sparse_bsc), so each case exercises a different sparsity pattern / size.
CSC_SHAPES = [
    (4, 4, 6),  # small square
    (8, 16, 20),  # tall
    (16, 8, 20),  # wide
    (32, 32, 256),  # dense-ish
    (1024, 1024, 4096),  # large
    (1, 1, 1),  # minimal
    (3, 3, 0),  # fully empty
]

# Index dtypes supported for sparse buffers.
INDEX_DTYPES = [torch.int32, torch.int64]


def _make_csc(shape, index_dtype, device):
    rows, cols, nnz = shape
    if nnz == 0:
        ccol = torch.zeros(cols + 1, dtype=index_dtype, device=device)
        row = torch.empty(0, dtype=index_dtype, device=device)
        vals = torch.empty(0, dtype=torch.float32, device=device)
    else:
        # Build a valid compressed column structure: distribute nnz across the
        # columns, then choose sorted row indices per column.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(1024)
        per_col = torch.randint(0, max(nnz, 1) * 2, (cols,), generator=gen).tolist()
        if sum(per_col) == 0:
            per_col = [1] * min(cols, nnz) if cols else []
        scale = nnz / max(sum(per_col), 1)
        per_col = [max(int(round(c * scale)), 0) for c in per_col]
        if per_col:
            per_col[-1] = max(per_col[-1] + (nnz - sum(per_col)), 0)
        else:
            per_col = [nnz]
        ccol = torch.zeros(cols + 1, dtype=index_dtype, device="cpu")
        acc = 0
        for i in range(cols):
            acc += per_col[i]
            ccol[i + 1] = acc
        ccol = ccol.to(device).to(index_dtype)
        row_list = []
        for i in range(cols):
            n = int(ccol[i + 1].item() - ccol[i].item())
            if n > 0:
                rs = torch.randperm(rows, generator=gen)[:n]
                rs, _ = torch.sort(rs)
                row_list.append(rs)
        if row_list:
            row = torch.cat(row_list).to(index_dtype).to(device)
        else:
            row = torch.empty(0, dtype=index_dtype, device=device)
        vals = torch.randn(row.numel(), dtype=torch.float32, device=device)
    return torch.sparse_csc_tensor(ccol, row, vals, size=(rows, cols))


def _make_bsc(shape, blocksize, index_dtype, device):
    rows, cols = shape
    nblock_rows = rows // blocksize
    nblock_cols = cols // blocksize
    # simple: one block per compressed column, dense
    nblocks = nblock_cols
    ccol = torch.empty(nblock_cols + 1, dtype=index_dtype, device=device)
    for i in range(nblock_cols + 1):
        ccol[i] = i
    row = torch.zeros(nblocks, dtype=index_dtype, device=device)
    # alternate row block indices to be non-trivial
    for i in range(nblocks):
        row[i] = i % nblock_rows
    # sort row indices per column (single block per column, already sorted)
    vals = torch.randn(
        nblocks, blocksize, blocksize, dtype=torch.float32, device=device
    )
    return torch.sparse_bsc_tensor(
        ccol, row, vals, size=(nblock_rows * blocksize, nblock_cols * blocksize)
    )


@pytest.mark.row_indices_copy
@pytest.mark.parametrize("shape", CSC_SHAPES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_row_indices_copy_csc(shape, index_dtype):
    device = flag_gems.device
    csc = _make_csc(shape, index_dtype, device)
    ref_csc = csc.to("cpu")

    ref_out = torch.row_indices_copy(ref_csc)
    res_out = flag_gems.row_indices_copy(csc)

    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    assert res_out.is_contiguous()
    utils.gems_assert_equal(res_out.to("cpu"), ref_out)


@pytest.mark.row_indices_copy
def test_row_indices_copy_bsc():
    device = flag_gems.device
    bsc = _make_bsc((8, 8), 2, torch.int64, device)
    ref_bsc = bsc.to("cpu")

    ref_out = torch.row_indices_copy(ref_bsc)
    res_out = flag_gems.row_indices_copy(bsc)

    assert res_out.dtype == ref_out.dtype
    assert res_out.is_contiguous()
    utils.gems_assert_equal(res_out.to("cpu"), ref_out)


@pytest.mark.row_indices_copy
@pytest.mark.row_indices_copy_out
def test_row_indices_copy_batched():
    # Batched CSC/BSC: row_indices() is a multi-dimensional buffer (e.g. shape
    # (2, nnz), stride (nnz, 1)). The copy must read its row-major *logical*
    # order; a per-first-dimension stride (or any stride(0) shortcut) reads
    # out of bounds and returns zeros.
    device = flag_gems.device
    rows, cols, batches, nnz = 8, 16, 2, 20

    def _make_batched(index_dtype):
        ccol = torch.zeros(batches, cols + 1, dtype=index_dtype, device="cpu")
        row = torch.zeros(batches, nnz, dtype=index_dtype, device="cpu")
        gen = torch.Generator(device="cpu")
        gen.manual_seed(7)
        for b in range(batches):
            # same nnz per column is required for a batched sparse tensor
            per_col = nnz // cols
            leftover = nnz - per_col * cols
            ccol[b, 1:] = torch.tensor(
                [per_col * (i + 1) + min(i + 1, leftover) for i in range(cols)]
            )
            for c in range(cols):
                lo = int(ccol[b, c])
                hi = int(ccol[b, c + 1])
                if hi > lo:
                    rs, _ = torch.sort(torch.randperm(rows, generator=gen)[: hi - lo])
                    row[b, lo:hi] = rs.to(index_dtype)
        vals = torch.randn(batches, nnz, device="cpu")
        size = (batches, rows, cols)
        return (
            torch.sparse_csc_tensor(
                ccol.to(device), row.to(device), vals.to(device), size=size
            ),
            torch.sparse_csc_tensor(ccol, row, vals, size=size),
        )

    for index_dtype in INDEX_DTYPES:
        bsc_gpu, bsc_cpu = _make_batched(index_dtype)
        ri = bsc_gpu.row_indices()
        assert ri.dim() >= 2, "batched row_indices should be multi-dimensional"

        ref_out = torch.row_indices_copy(bsc_cpu)
        res_out = flag_gems.row_indices_copy(bsc_gpu)

        assert res_out.shape == ref_out.shape
        assert res_out.is_contiguous()
        utils.gems_assert_equal(res_out.to("cpu"), ref_out)

        # out= variant with a strided multi-dimensional destination
        n = ri.numel()
        ref_buf = torch.zeros(n * 2, dtype=index_dtype, device="cpu")
        torch.row_indices_copy(bsc_cpu, out=ref_buf[::2].reshape(tuple(ref_out.shape)))
        res_buf = torch.zeros(n * 2, dtype=index_dtype, device=device)
        flag_gems.row_indices_copy_out(
            bsc_gpu, out=res_buf[::2].reshape(tuple(ref_out.shape))
        )
        utils.gems_assert_equal(res_buf[::2].to("cpu"), ref_buf[::2])


@pytest.mark.row_indices_copy
def test_row_indices_copy_wrong_layout():
    device = flag_gems.device
    # CSR is row-compressed, not column-compressed -> should raise.
    crow = torch.tensor([0, 2, 3, 5], device=device)
    col = torch.tensor([0, 1, 0, 1, 2], device=device)
    vals = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0], device=device)
    csr = torch.sparse_csr_tensor(crow, col, vals, size=(3, 3))

    ref_err = False
    try:
        torch.row_indices_copy(csr.to("cpu"))
    except RuntimeError:
        ref_err = True

    gems_err = False
    try:
        flag_gems.row_indices_copy(csr)
    except RuntimeError:
        gems_err = True

    assert ref_err and gems_err


@pytest.mark.row_indices_copy_out
@pytest.mark.parametrize("shape", CSC_SHAPES)
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_row_indices_copy_out(shape, index_dtype):
    # Exercises the .out ATen overload through the registered FlagGems kernel.
    device = flag_gems.device
    csc = _make_csc(shape, index_dtype, device)
    ref_csc = csc.to("cpu")

    ref_out = torch.empty(csc.row_indices().numel(), dtype=index_dtype, device="cpu")
    torch.row_indices_copy(ref_csc, out=ref_out)

    res_out = torch.empty(csc.row_indices().numel(), dtype=index_dtype, device=device)
    res_result = flag_gems.row_indices_copy_out(csc, out=res_out)

    assert res_result.data_ptr() == res_out.data_ptr()
    utils.gems_assert_equal(res_out.to("cpu"), ref_out)


@pytest.mark.row_indices_copy
@pytest.mark.row_indices_copy_out
def test_row_indices_copy_out_non_contiguous():
    # ATen accepts a non-contiguous out tensor and honours its stride; the
    # kernel must scatter into the strided locations, not assume contiguity.
    device = flag_gems.device
    csc = _make_csc((8, 16, 20), torch.int64, device)
    ref_csc = csc.to("cpu")
    n = csc.row_indices().numel()

    ref_buffer = torch.zeros(n * 2, dtype=torch.int64, device="cpu")
    torch.row_indices_copy(ref_csc, out=ref_buffer[::2])

    res_buffer = torch.zeros(n * 2, dtype=torch.int64, device=device)
    res_out = flag_gems.row_indices_copy_out(csc, out=res_buffer[::2])

    assert res_out.data_ptr() == res_buffer.data_ptr()
    assert not res_out.is_contiguous()
    assert res_out.numel() == n
    utils.gems_assert_equal(res_buffer[::2].to("cpu"), ref_buffer[::2])


@pytest.mark.row_indices_copy
@pytest.mark.row_indices_copy_out
def test_row_indices_copy_out_resize():
    # PyTorch resizes a mismatched-shape out tensor to the required shape.
    device = flag_gems.device
    csc = _make_csc((8, 8, 10), torch.int64, device)
    ref_csc = csc.to("cpu")

    ref_out = torch.empty(0, dtype=torch.int64, device="cpu")
    torch.row_indices_copy(ref_csc, out=ref_out)

    res_out = torch.empty(0, dtype=torch.int64, device=device)
    res_result = flag_gems.row_indices_copy_out(csc, out=res_out)

    assert res_result.data_ptr() == res_out.data_ptr()
    assert res_out.numel() == csc.row_indices().numel()
    utils.gems_assert_equal(res_out.to("cpu"), ref_out)


@pytest.mark.row_indices_copy
@pytest.mark.row_indices_copy_out
def test_row_indices_copy_out_dtype_mismatch_raises():
    device = flag_gems.device
    csc = _make_csc((4, 4, 6), torch.int32, device)

    # PyTorch refuses to copy int32 indices into an int64 out tensor.
    ref_err = False
    try:
        torch.row_indices_copy(
            csc.to("cpu"), out=torch.empty(6, dtype=torch.int64, device="cpu")
        )
    except RuntimeError:
        ref_err = True

    gems_err = False
    try:
        flag_gems.row_indices_copy_out(
            csc, out=torch.empty(6, dtype=torch.int64, device=device)
        )
    except RuntimeError:
        gems_err = True

    assert ref_err and gems_err


@pytest.mark.row_indices_copy
@pytest.mark.row_indices_copy_out
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_row_indices_copy_large_and_ragged(index_dtype):
    device = flag_gems.device
    rows, cols, nnz = 2048, 256, 131077
    base_per_col = nnz // cols
    rem = nnz - base_per_col * cols
    counts = [base_per_col + (1 if i < rem else 0) for i in range(cols)]
    ccol = torch.zeros(cols + 1, dtype=index_dtype, device="cpu")
    ccol[1:] = torch.cumsum(torch.tensor(counts, dtype=index_dtype), dim=0)
    row = torch.cat([torch.arange(c, dtype=index_dtype) for c in counts])
    vals = torch.ones(nnz, dtype=torch.float32)
    csc = torch.sparse_csc_tensor(
        ccol.to(device), row.to(device), vals.to(device), size=(rows, cols)
    )
    ref_csc = utils.to_reference(csc)
    orig_snapshot = utils.to_reference(csc.row_indices().clone())

    ref_out = torch.row_indices_copy(ref_csc)
    res_out = flag_gems.row_indices_copy(csc)
    assert res_out.dtype == ref_out.dtype
    assert res_out.shape == ref_out.shape
    assert res_out.is_contiguous()
    assert res_out.data_ptr() != csc.row_indices().data_ptr()
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(csc.row_indices(), orig_snapshot)

    out_buf = torch.empty(nnz, dtype=index_dtype, device=device)
    res_out2 = flag_gems.row_indices_copy_out(csc, out=out_buf)
    assert res_out2.data_ptr() == out_buf.data_ptr()
    utils.gems_assert_equal(res_out2, ref_out)


@pytest.mark.row_indices_copy
@pytest.mark.row_indices_copy_out
@pytest.mark.parametrize("nnz", [1, 7, 137, 4101])
@pytest.mark.parametrize("index_dtype", INDEX_DTYPES)
def test_row_indices_copy_out_slice_no_clobber(nnz, index_dtype):
    device = flag_gems.device
    ccol = torch.tensor([0, nnz], dtype=index_dtype, device=device)
    row = torch.arange(nnz, dtype=index_dtype, device=device)
    vals = torch.ones(nnz, dtype=torch.float32, device=device)
    csc = torch.sparse_csc_tensor(ccol, row, vals, size=(nnz, 1))
    ref_out = torch.row_indices_copy(utils.to_reference(csc))

    offset, pad = 3, 64
    buf = torch.full((offset + nnz + pad,), 123456, dtype=index_dtype, device=device)
    out_slice = buf[offset : offset + nnz]
    res = flag_gems.row_indices_copy_out(csc, out=out_slice)
    assert res.data_ptr() == out_slice.data_ptr()
    utils.gems_assert_equal(res, ref_out)
    assert torch.all(buf[:offset] == 123456).item()
    assert torch.all(buf[offset + nnz :] == 123456).item()


@pytest.mark.row_indices_copy
@pytest.mark.row_indices_copy_out
def test_row_indices_copy_log_and_dispatch(caplog):
    device = flag_gems.device
    csc = _make_csc((16, 16, 64), torch.int64, device)
    ref_out = torch.row_indices_copy(utils.to_reference(csc))

    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.row_indices_copy)
    ):
        res = flag_gems.row_indices_copy(csc)
    assert (
        f"{utils.gems_log_prefix(flag_gems.row_indices_copy)} ROW_INDICES_COPY"
        in caplog.text
    )
    utils.gems_assert_equal(res, ref_out)

    caplog.clear()
    out_buf = torch.empty_like(res)
    with caplog.at_level(
        "DEBUG", logger=utils.gems_log_logger(flag_gems.row_indices_copy_out)
    ):
        res_out = flag_gems.row_indices_copy_out(csc, out=out_buf)
    assert (
        f"{utils.gems_log_prefix(flag_gems.row_indices_copy_out)} ROW_INDICES_COPY_OUT"
        in caplog.text
    )
    assert res_out.data_ptr() == out_buf.data_ptr()
    utils.gems_assert_equal(res_out, ref_out)
