# Copyright 2026, The FlagOS Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pack normalized FP32 rsqrt rounding corrections from a CUDA device."""

import gzip
import hashlib
from pathlib import Path

import numpy as np


def pack(approximate, path):
    # Each positive normal float is 4**k times one of these [1, 4) values.
    bits = np.arange(0x3F800000, 0x40800000, dtype=np.int32)
    values = bits.view(np.float32)
    rounded = (1.0 / np.sqrt(values.astype(np.float64))).astype(np.float32)
    measured = approximate(values)
    delta = measured.view(np.int32) - rounded.view(np.int32)
    if delta.min() < -2 or delta.max() > 1:
        raise ValueError("This device requires more than two bits of correction")
    shifts = np.arange(0, 8, 2, dtype=np.int32)
    packed = np.bitwise_or.reduce((delta.reshape(-1, 4) + 2) << shifts, axis=1).astype(
        np.uint8
    )
    unpacked = ((packed[:, None] >> shifts) & 3).reshape(-1) - 2
    np.testing.assert_array_equal(
        rounded.view(np.int32) + unpacked, measured.view(np.int32)
    )
    path.write_bytes(gzip.compress(packed.tobytes(), mtime=0))
    print(
        "FP32 values verified",
        values.size,
        "SHA256",
        hashlib.sha256(packed).hexdigest(),
    )


if __name__ == "__main__":
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def rsqrt_kernel(x, y):
        i = tl.program_id(0) * 256 + tl.arange(0, 256)
        tl.store(y + i, tl.math.rsqrt(tl.load(x + i)))

    def approximate(values):
        x = torch.from_numpy(values).cuda()
        y = torch.empty_like(x)
        rsqrt_kernel[(x.numel() // 256,)](x, y)
        return y.cpu().numpy()

    pack(approximate, Path("rsqrt-f32.gz"))
