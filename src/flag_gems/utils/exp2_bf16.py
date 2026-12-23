"""BF16 exp2 probability rounding for SM90 numerical comparison."""

import functools
import gzip
import hashlib
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


@functools.lru_cache(maxsize=8)
def exp2_thresholds(device):
    path = Path(__file__).with_name("exp2-bf16-thresholds.gz")
    with gzip.open(path, "rb") as file:
        data = file.read(65033)
    if (
        hashlib.sha256(data).hexdigest()
        != "f56e22313673185c1cf05b5e173a952a81af485cd9a2e44f1bf2f1d7744890e0"
    ):
        raise ValueError("Invalid exp2 rounding table")
    return torch.from_numpy(np.frombuffer(bytearray(data), dtype=np.int32)).to(device)


@triton.jit
def round_exp2_bf16(x, p, table):
    nearest = p.to(tl.bfloat16)
    bits = nearest.to(tl.uint16, bitcast=True).to(tl.int32)
    # A binary search at each BF16 rounding boundary supplies the largest
    # negative FP32 bit pattern that rounds at or above the boundary.
    key = x.to(tl.uint32, bitcast=True)
    valid = (x < 0) & (bits >= 0x80) & (bits <= 0x3F80)
    lower = tl.load(table + bits, valid, 0).to(tl.uint32)
    upper = tl.load(table + bits + 1, valid & (bits < 0x3F80), 0).to(tl.uint32)
    corrected = bits - (valid & (key > lower)).to(tl.int32)
    corrected += (valid & (bits < 0x3F80) & (key <= upper)).to(tl.int32)
    return corrected.to(tl.uint16).to(tl.bfloat16, bitcast=True)
