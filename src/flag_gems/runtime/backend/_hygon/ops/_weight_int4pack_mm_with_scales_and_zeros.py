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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._weight_int4pack_mm_with_scales_and_zeros import (
    _weight_int4pack_mm_with_scales_and_zeros as _generic_mm,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_RUNNERS = {}


@libentry()
@triton.jit
def _int4_small_mm(
    A,
    B,
    S,
    Z,
    C,
    M,
    N,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.arange(0, BM)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = tl.load(
        A + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), other=0
    ).to(tl.float32)
    if GROUP >= 4 and GROUP & (GROUP - 1) == 0:
        # Each byte and each pair of quantization parameters is loaded once
        # per tile. Join the nibbles in increasing K order before the dot.
        j = tl.arange(0, BK // 2)
        packed = tl.load(
            B + n[:, None] * (K // 2) + j[None, :],
            (n[:, None] < N) & (j[None, :] < K // 2),
            other=0,
        ).to(tl.int32)
        pairs = tl.join(packed & 15, packed >> 4)
        g = tl.arange(0, BK // GROUP)
        off = g[:, None] * N + n[None, :]
        valid = (g[:, None] < K // GROUP) & (n[None, :] < N)
        scale = tl.trans(tl.load(S + off, valid, other=0)).to(tl.float32)
        zero = tl.trans(tl.load(Z + off, valid, other=0)).to(tl.float32)
        codes = tl.reshape(pairs, (BN, BK // GROUP, GROUP)).to(tl.float32)
        weight = (codes - zero[:, :, None]) * scale[:, :, None]
        w = tl.trans(tl.reshape(weight, (BN, BK)))
    else:
        valid = (k[:, None] < K) & (n[None, :] < N)
        packed = tl.load(
            B + n[None, :] * (K // 2) + k[:, None] // 2, valid, other=0
        ).to(tl.int32)
        value = (packed >> ((k[:, None] & 1) * 4)) & 15
        off = k[:, None] // GROUP * N + n[None, :]
        scale = tl.load(S + off, valid, other=0).to(tl.float32)
        zero = tl.load(Z + off, valid, other=0).to(tl.float32)
        w = (value.to(tl.float32) - zero) * scale
    acc = tl.dot(a, w, input_precision="ieee")
    tl.store(C + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def _weight_int4pack_mm_with_scales_and_zeros(A, mat2, qGroupSize, qScale, qZeros):
    logger.debug("GEMS_HYGON _WEIGHT_INT4PACK_MM_WITH_SCALES_AND_ZEROS")
    m, k = A.shape
    n = mat2.shape[0]
    if not (
        0 < m <= 16
        and 0 < n <= 128
        and 0 < k <= 128
        and k % 2 == 0
        and qGroupSize > 0
        and k % qGroupSize == 0
        and mat2.shape == (n, k // 2)
        and mat2.dtype == torch.uint8
        and A.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and qScale.shape == qZeros.shape == (k // qGroupSize, n)
        and qScale.dtype == qZeros.dtype == A.dtype
        and all(
            t.is_contiguous() and t.device == A.device
            for t in (A, mat2, qScale, qZeros)
        )
    ):
        return _generic_mm(A, mat2, qGroupSize, qScale, qZeros)
    out = A.new_empty((m, n))
    args = (
        A,
        mat2,
        qScale,
        qZeros,
        out,
        m,
        n,
        k,
        qGroupSize,
        16,
        16,
        max(16, triton.next_power_of_2(k)),
    )
    grid = (triton.cdiv(n, 16), 1, 1)
    if A.device.index != torch_device_fn.current_device():
        with torch_device_fn.device(A.device):
            _launch(args, grid)
    else:
        _launch(args, grid)
    return out


def _launch(args, grid):
    A = args[0]
    # Cache only the compiled entry point. Include HCU buffer addressing
    # and alignment specializations even for contiguous storage views.
    key = (
        A.device,
        A.dtype,
        args[5:],
        tuple(
            (t.data_ptr() % 16, t.untyped_storage().nbytes() < 2**31) for t in args[:5]
        ),
    )
    launch = _RUNNERS.get(key)
    if launch is None:
        compiled = _int4_small_mm[grid](*args, num_warps=1)
        kernel = compiled[0] if isinstance(compiled, tuple) else compiled
        if kernel is not None:
            if len(_RUNNERS) >= 128:
                _RUNNERS.clear()
            _RUNNERS[key] = kernel[grid]
    else:
        # Triton's compiled runner queries the current stream on each launch.
        launch(*args)
