# Kunlunxin (XPU) tuned override of indices_copy_out.
#
# The generic KernelGen implementation copies the flattened (sparse_dim, nnz)
# int64 index buffer with a 2048-element tile. On P800 a wider flat tile
# (BLOCK=8192, same 8 warps) measured faster for large COO index buffers
# (nnz 16K/64K) and neutral for the small ones, so pass a tuned block to the
# shared implementation. The validation, dtype/out contract, resize behaviour
# and the 2-D strided fallback are unchanged from the generic implementation.
#
# Only the task's ``.out`` interface is overridden here. The value-returning
# ``indices_copy`` keeps the generic master implementation (and its default
# 2048 tile), so no extra interface is registered or claimed by this task.

import logging

import torch

from flag_gems.ops.indices_copy import indices_copy_impl

logger = logging.getLogger(__name__)

_FLAT_BLOCK = 8192


def indices_copy_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """``aten::indices_copy.out``: write the indices copy into ``out``."""
    logger.debug("GEMS INDICES_COPY_OUT (kunlunxin)")
    if not isinstance(self, torch.Tensor) or self.layout != torch.sparse_coo:
        raise RuntimeError(
            "indices_copy only supports sparse coordinate (coo) tensors, "
            f"but got layout {getattr(self, 'layout', None)}"
        )
    if out.dtype != torch.int64:
        raise RuntimeError(
            "Expected out tensor to have dtype torch.int64, but got "
            f"{out.dtype} instead"
        )
    sdim, nnz = self._indices().shape
    if tuple(out.shape) != (sdim, nnz):
        out.resize_((sdim, nnz))
    return indices_copy_impl(self, out=out, block=_FLAT_BLOCK)
