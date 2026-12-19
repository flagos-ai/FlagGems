"""Accurate fp32 argument reduction, including scalar fp16/bf16 inputs."""

import logging
from dataclasses import replace

import torch
import triton
import triton.language as tl
from triton.language.extra.evas import libdevice

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config

from .wide_arithmetic import to_fp32

logger = logging.getLogger(__name__)

# Payne-Hanek reduction in libdevice.sin/cos keeps 9 u32 words live; cap the
# 1D tile below EVAS's default 8192 so fc-opt stays within on-chip SRAM.
_trig_config = replace(get_codegen_config(), max_tile_size=2048, prefer_1d_tile=True)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=_trig_config)
@triton.jit
def _sin_func(x):
    return libdevice.sin(x.to(tl.float32))


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=_trig_config)
@triton.jit
def _cos_func(x):
    return libdevice.cos(x.to(tl.float32))


def sin(A):
    logger.debug("GEMS_EVAS SIN")
    if A.dtype == torch.int64:
        A = to_fp32(A)
    return _sin_func(A)


def sin_(A):
    logger.debug("GEMS_EVAS SIN_")
    if A.dtype == torch.int64:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type Long"
        )
    _sin_func(A, out0=A)
    return A


def cos(A):
    logger.debug("GEMS_EVAS COS")
    if A.dtype == torch.int64:
        A = to_fp32(A)
    return _cos_func(A)


def cos_(A):
    logger.debug("GEMS_EVAS COS_")
    if A.dtype == torch.int64:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type Long"
        )
    _cos_func(A, out0=A)
    return A
