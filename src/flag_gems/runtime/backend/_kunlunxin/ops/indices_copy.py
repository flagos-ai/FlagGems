# Kunlunxin (XPU) tuned overrides of indices_copy and indices_copy_out.
#
# The generic KernelGen implementation copies the flattened (sparse_dim, nnz)
# int64 index buffer with a 2048-element tile. On P800 the tuned flat tiles
# measured faster for the large COO index buffers while small buffers keep the
# generic 2048 tile:
#   - value-returning ``indices_copy``: tiered flat tile (2048 for <8192
#     elements, 4096 for 8192..32768, 16384 above 32768; 8 warps) chosen from
#     the (sparse_dim * nnz) element count;
#   - ``.out`` overload: fixed 8192-element flat tile (measured faster for
#     nnz 16K/64K, neutral for small ones).
# Both share ``indices_copy_impl``; validation, the int64 output/out contract,
# resize behaviour and the 2-D strided fallback are unchanged from the generic
# implementation.

import logging

import torch

from flag_gems.ops.indices_copy import indices_copy_impl

logger = logging.getLogger(__name__)

_FLAT_BLOCK_LARGE = 16384
_FLAT_BLOCK_MEDIUM = 4096
_FLAT_BLOCK_SMALL = 2048
_OUT_FLAT_BLOCK = 8192


def _flat_block(numel):
    if numel > 32768:
        return _FLAT_BLOCK_LARGE
    if numel >= 8192:
        return _FLAT_BLOCK_MEDIUM
    return _FLAT_BLOCK_SMALL


def indices_copy(self: torch.Tensor) -> torch.Tensor:
    """``aten::indices_copy``: fresh copy of a sparse COO tensor's indices."""
    logger.debug("GEMS INDICES_COPY (kunlunxin)")
    if not isinstance(self, torch.Tensor) or self.layout != torch.sparse_coo:
        raise RuntimeError(
            "indices_copy only supports sparse coordinate (coo) tensors, "
            f"but got layout {getattr(self, 'layout', None)}"
        )
    numel = self._indices().numel()
    return indices_copy_impl(self, block=_flat_block(numel))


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
    return indices_copy_impl(self, out=out, block=_OUT_FLAT_BLOCK)
