"""FP32 exp2 rounding for SM90 numerical comparison."""

import functools
import gzip
import hashlib
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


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
