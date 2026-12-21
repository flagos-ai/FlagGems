"""BF16 probability rounding for SM90 numerical comparison."""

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


@functools.lru_cache(maxsize=8)
def exp2_corrections(device):
    path = Path(__file__).with_name("exp2-fp32-correction.gz")
    with gzip.open(path, "rb") as file:
        data = file.read(4194305)
    if (
        hashlib.sha256(data).hexdigest()
        != "ec9abfbc7eda9675db8e93a7c48037bae4933858491f001ae5427af4cca51ca2"
    ):
        raise ValueError("Invalid exp2 correction table")
    return torch.from_numpy(np.frombuffer(bytearray(data), dtype=np.uint8)).to(device)


@triton.jit
def sm90_exp2(x, table):
    valid = (x >= -126.0) & (x < 128.0)
    safe = tl.where(valid, x, 0.0)
    integer = safe.to(tl.int32)
    fraction = safe - integer.to(tl.float32)
    index = (tl.abs(fraction) * 8388608.0).to(tl.int32)
    # The calibrated SFU truncates its fractional argument on a 23-bit grid.
    normalized = index.to(tl.float64) * tl.where(
        fraction < 0.0, -1.1920928955078125e-7, 1.1920928955078125e-7
    )
    base = tl.math.exp2(normalized).to(tl.float32)
    offset = tl.where(fraction < 0.0, 0, 2097152)
    packed = tl.load(table + offset + (index >> 2)).to(tl.int32)
    correction = ((packed >> (2 * (index & 3))) & 3) - 2
    bits = base.to(tl.int32, bitcast=True) + correction + (integer << 23)
    return tl.where(
        valid,
        bits.to(tl.float32, bitcast=True),
        tl.where(x < -126.0, 0.0, tl.math.exp2(x)),
    )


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
