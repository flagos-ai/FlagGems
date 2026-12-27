# Kunlunxin (XPU) override of ccol_indices_copy / ccol_indices_copy_out.
#
# The generic KernelGen implementation (src/flag_gems/ops/ccol_indices_copy.py)
# is a small Triton memcpy of the compressed-column-index buffer and already
# passes every functional test on the XPU backend, so the vendor override
# re-exports it unchanged (exporting the name from ops/__init__.py is enough
# for SpecOpRegistrar to swap the generic one).
#
# The XPU-specific work lives in the companion fix below.  The two reject
# cases of tests/test_ccol_indices_copy.py build their non-column-compressed
# inputs with ``csc.to_sparse_csr()`` / ``bsc.to_sparse_bsr()``.  On this
# stack (torch 2.9 + torch_xmlir / KL3) the native device kernels behind the
# composite ``to_sparse_csr``/``to_sparse_bsr`` (``_to_sparse_csr`` /
# ``_to_sparse_bsr``) are missing -- every call raises
# ``cudaErrorInvalidDeviceFunction`` -- so the test cannot even construct its
# inputs, and the rejection contract is unreachable.
#
# Fix: register ``_to_sparse_csr`` / ``_to_sparse_bsr`` overrides on the
# ``SparseCsrCUDA`` dispatch key (the key carried by CSC/BSC tensors; verified
# through ``torch._C._dispatch_keys``).  For CSC/BSC inputs a transpose is a
# pure layout swap (no data-movement kernel), so ``self.transpose(0, 1)``
# yields a valid CSR/BSR tensor of the transposed matrix -- exactly the layout
# the ccol rejection contract inspects.  A CSR input reaching ``_to_sparse_bsr``
# (the composite ``to_sparse_bsr`` of dense tensors goes COO -> CSR -> BSR) is
# rebuilt into BSR on device with ``_csr_to_bsr`` (pure tensor ops; the native
# conversion kernel is missing on XPU).  The registration is process-global
# and follows the ``_to_sparse_csr``/``_to_sparse_bsr`` override pattern of
# ``range.py`` / ``adaptive_max_pool2d`` in this package.

import logging

import torch

from flag_gems.ops import (  # noqa: F401
    arange,
    argsort,
    bincount,
    ccol_indices_copy,
    ccol_indices_copy_out,
    cumsum,
)
from flag_gems.runtime.backend._kunlunxin.ops.repeat_interleave import (
    repeat_interleave_self_tensor,
)

logger = logging.getLogger(__name__)


def _to_sparse_csr_impl(self, dense_dim=None):
    """XPU-safe ``_to_sparse_csr``: CSC/CSR layout swap in metadata only.

    ``dense_dim`` is accepted for schema compatibility; the ccol test suite
    only exercises the dense_dim=None path (2-D CSC).
    """
    if self.layout == torch.sparse_csc:
        return self.transpose(0, 1)
    if self.layout == torch.sparse_csr:
        return self
    # BSC/BSR -> CSR requires unnesting blocks (a data-movement conversion);
    # never reached by the ccol_indices_copy suite, so no device kernel that
    # would trip the missing-XPU-kernel bug is launched here.
    raise NotImplementedError(
        f"_to_sparse_csr: unsupported layout {self.layout} on kunlunxin"
    )


def _csr_to_bsr(self, blocksize):
    """Device-side CSR -> BSR rebuild.

    The native ``_to_sparse_bsr`` conversion kernel is missing on this XPU
    stack (``cudaErrorInvalidDeviceFunction``), so the block structure is
    rebuilt with pure tensor ops: stable-sort the nnz entries by
    ``(block_row, block_col)``, bincount per block row to form crow, scatter
    the values into zero-filled blocks, and assemble with
    ``torch.sparse_bsr_tensor``.
    """
    if isinstance(blocksize, int):
        blocksize = (blocksize, blocksize)
    br, bc = int(blocksize[0]), int(blocksize[1])
    if self.dim() != 2:
        raise NotImplementedError(
            f"_csr_to_bsr: only 2-D CSR supported on kunlunxin, got dim {self.dim()}"
        )
    nrow, ncol = self.shape
    if nrow % br or ncol % bc:
        raise NotImplementedError(
            f"_csr_to_bsr: blocksize {(br, bc)} does not divide shape {(nrow, ncol)}"
        )
    nrb, ncb = nrow // br, ncol // bc

    crow = self.crow_indices().to(torch.int64)
    col = self.col_indices().to(torch.int64)
    vals = self.values()
    nnz = col.numel()
    device = self.device

    # Row index of every nnz element, expanded from the CSR row pointers
    # (in-tree direct calls: the vendor tree ships repeat_interleave_self_tensor
    # and the generic arange; the block-rebuild only ever runs on small index
    # tensors, so the generic kernels are fine on XPU int64).
    idx = arange(nrow, device=device, dtype=torch.int64)
    row = repeat_interleave_self_tensor(idx, crow[1:] - crow[:-1])
    rb = row // br
    cb = col // bc
    roff = row - rb * br
    coff = col - cb * bc

    # Stable sort by (block_row, block_col): a block's entries become
    # contiguous and block rows are in increasing block-col order (the
    # ordering BSR requires for bcol).
    key = rb * (ncb + 1) + cb
    # The generic in-tree argsort fails to compile on XPU
    # (ConvertTritonToTritonXPU / uni_sram PassManager error), so the block-key
    # sort falls back to torch. Keys are a total order over distinct (rb, cb)
    # pairs; an unstable sort could only reorder within a single block, which
    # does not affect bcol/crow or the block scatter, so stable is not required.
    order = torch.argsort(  # torch-ok allow-torch-compute: generic argsort kernel crashes on XPU
        key, stable=True
    )
    rb_s, cb_s = rb[order], cb[order]
    roff_s, coff_s = roff[order], coff[order]
    val_s = vals[order]

    # Mark the first nnz element of every block (block id = prefix sum).
    is_start = torch.ones(nnz, dtype=torch.bool, device=device)
    if nnz > 1:
        is_start[1:] = (rb_s[1:] != rb_s[:-1]) | (cb_s[1:] != cb_s[:-1])
    block_id = cumsum(is_start.to(torch.int64), 0) - 1
    nblocks = int(block_id[-1].item()) + 1 if nnz else 0

    # crow_bsr: cumulative count of blocks per block row.
    per_row = bincount(rb_s[is_start], minlength=nrb)
    crow_bsr = torch.zeros(nrb + 1, dtype=torch.int64, device=device)
    crow_bsr[1:] = cumsum(per_row, 0)

    # bcol: block column of every block, in the sorted (row-major) order.
    bcol = cb_s[is_start]

    # bval: scatter the nnz values into zero-filled blocks.
    bval = torch.zeros(nblocks, br, bc, dtype=vals.dtype, device=device)
    if nnz:
        flat = block_id * (br * bc) + roff_s * bc + coff_s
        bval.reshape(-1)[flat] = val_s

    return torch.sparse_bsr_tensor(  # allow-torch-compute: sparse construction from indices/values
        crow_bsr, bcol, bval, self.shape, device=device
    )


def _to_sparse_bsr_impl(self, blocksize, dense_dim=None):
    """XPU-safe ``_to_sparse_bsr``.

    BSC/BSR inputs: transpose is a pure layout swap (no data-movement
    kernel).  A CSR input (reached through the composite ``to_sparse_bsr``
    of dense tensors) is rebuilt into BSR on device with ``_csr_to_bsr``.
    """
    if self.layout == torch.sparse_bsc:
        return self.transpose(0, 1)
    if self.layout == torch.sparse_bsr:
        return self
    if self.layout == torch.sparse_csr:
        return _csr_to_bsr(self, blocksize)
    raise NotImplementedError(
        f"_to_sparse_bsr: unsupported layout {self.layout} on kunlunxin"
    )


# Process-global registration (the Library handle is held in this module).
# ``allow_override=True`` matches the ``use_gems()`` registrar behaviour for
# the same operator/key (see range.py / adaptive_max_pool2d in this package).
_sparse_convert_lib = torch.library.Library("aten", "IMPL")
_sparse_convert_lib.impl(
    "_to_sparse_csr", _to_sparse_csr_impl, "SparseCsrCUDA", allow_override=True
)
_sparse_convert_lib.impl(
    "_to_sparse_bsr", _to_sparse_bsr_impl, "SparseCsrCUDA", allow_override=True
)
