# Kunlunxin (XPU) tuned override of the value-returning ``indices_copy``.
#
# The generic implementation copies the flattened (sparse_dim, nnz) int64
# index buffer with a 2048-element tile. These buffers are small, so launch
# and tile-setup cost dominates the device time; on P800 a wider flat tile
# (up to 16384 elements, same 8 warps) measured faster for the large COO
# buffers, while the small buffers keep the generic tile. Validation, the
# int64 output contract and the 2-D strided fallback are unchanged from the
# generic implementation.
#
# Only the value-returning interface is overridden here; the ``.out``
# overload keeps the generic master path.

import logging

import torch
import triton

from flag_gems.ops.indices_copy import indices_copy_2d, indices_copy_flat

logger = logging.getLogger(__name__)

# Flat-copy tile width tiers. The benchmark's index buffers range from
# 16 to 131072 int64 elements. Wider tiles cut the per-program launch cost
# that dominates the large buffers; small buffers keep the generic 2048 tile
# so the tile is never pathologically wider than the data.
_FLAT_WARPS = 8
# Strided 2-D fallback keeps the generic tile width.
_STRIDED_BLOCK = 2048


def _flat_block(numel):
    if numel > 32768:
        return 16384
    if numel >= 8192:
        return 4096
    return 2048


def indices_copy(self: torch.Tensor) -> torch.Tensor:
    """``aten::indices_copy``: fresh copy of a sparse COO tensor's indices."""
    logger.debug("GEMS INDICES_COPY (kunlunxin)")
    if not isinstance(self, torch.Tensor) or self.layout != torch.sparse_coo:
        raise RuntimeError(
            "indices_copy only supports sparse coordinate (coo) tensors, "
            f"but got layout {getattr(self, 'layout', None)}"
        )
    idx = self._indices()
    sdim, nnz = idx.shape
    out = torch.empty((sdim, nnz), dtype=torch.int64, device=idx.device)
    if nnz > 0:
        if idx.is_contiguous():
            numel = sdim * nnz
            block = _flat_block(numel)
            grid = (triton.cdiv(numel, block),)
            indices_copy_flat[grid](idx, out, numel, BLOCK=block, num_warps=_FLAT_WARPS)
        else:
            s0, s1 = idx.stride()
            grid = (sdim, triton.cdiv(nnz, _STRIDED_BLOCK))
            indices_copy_2d[grid](
                idx, out, nnz, s0, s1, BLOCK=_STRIDED_BLOCK, num_warps=8
            )
    return out
