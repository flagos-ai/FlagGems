"""EVAS IndexCopy metadata validation before the shared copy kernel."""

import logging

import torch

from ..utils.indices import checked_indices
from .index_copy_ import index_copy as _index_copy
from .index_copy_ import index_copy_ as _index_copy_

logger = logging.getLogger(__name__)


def _copy_indices(inp, dim, index):
    # Keep the public Long-only contract. Complete two-word range validation
    # proves that the private int32 coordinates preserve every index value.
    if index.dtype != torch.int64:
        raise RuntimeError("index_copy: expected a long tensor for index")
    return checked_indices(index, inp.size(dim), "index_copy")


def index_copy(inp, dim, index, src):
    logger.debug("GEMS_EVAS INDEX_COPY")
    return _index_copy(inp, dim, _copy_indices(inp, dim, index), src, _validated=True)


def index_copy_(inp, dim, index, src):
    logger.debug("GEMS_EVAS INDEX_COPY_")
    return _index_copy_(inp, dim, _copy_indices(inp, dim, index), src, _validated=True)
