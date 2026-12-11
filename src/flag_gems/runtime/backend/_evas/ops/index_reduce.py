"""EVAS index reductions through the existing output-owned scatter kernel."""

import logging

from ..utils.indices import checked_indices
from .scatter import _scatter

logger = logging.getLogger(__name__)


def index_reduce_(inp, dim, index, source, reduce, *, include_self=True):
    logger.debug("GEMS_EVAS INDEX_REDUCE_")
    if reduce not in ("prod", "mean", "amax", "amin"):
        raise RuntimeError("index_reduce: reduce must be prod, mean, amax or amin")
    if not -inp.ndim <= dim < inp.ndim:
        raise IndexError("index_reduce dimension out of range")
    dim %= inp.ndim
    if index.ndim != 1:
        raise IndexError("index_reduce index must be a vector")
    if index.device != inp.device:
        raise RuntimeError("index_reduce input and index must share a device")
    if inp.ndim != source.ndim or any(
        inp.size(axis) != source.size(axis) for axis in range(inp.ndim) if axis != dim
    ):
        raise RuntimeError(
            "index_reduce source shape differs outside the index dimension"
        )
    if index.numel() != source.size(dim):
        raise RuntimeError("index_reduce index length must match the source dimension")
    index = checked_indices(index, inp.size(dim), "index_reduce")
    shape = [1] * inp.ndim
    shape[dim] = index.numel()
    expanded = index.reshape(shape).expand(source.shape)
    return _scatter(inp, dim, expanded, source, reduce, include_self, True)
