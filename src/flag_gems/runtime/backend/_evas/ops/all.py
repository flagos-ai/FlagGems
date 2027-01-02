"""Logical reductions with lossless truth conversion of 64-bit integers."""

import logging

import torch

from ._all_base import all as _all
from ._all_base import all_dim as _all_dim
from ._all_base import all_dims as _all_dims
from .wide_compare import ne_scalar

logger = logging.getLogger(__name__)


def _truth_input(inp):
    # SDK scalar legalization cannot preserve arbitrary i64 selection payloads.
    # Compare both words before reducing, including high-word-only nonzero values.
    if inp.dtype == torch.int64 and inp.numel():
        return ne_scalar(inp, 0)
    return inp


def all(inp):
    logger.debug("GEMS_EVAS ALL")
    return _all(_truth_input(inp))


def all_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS_EVAS ALL_DIM")
    return _all_dim(_truth_input(inp), dim=dim, keepdim=keepdim)


def all_dims(inp, dim=None, keepdim=False):
    logger.debug("GEMS_EVAS ALL_DIMS")
    return _all_dims(_truth_input(inp), dim=dim, keepdim=keepdim)
