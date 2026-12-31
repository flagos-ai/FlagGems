# Copyright 2026 FlagOS Contributors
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
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.ops.upsample_bicubic2d_aa_backward import _get_weight_matrix
from flag_gems.ops.upsample_bicubic2d_aa_backward import (
    _upsample_bicubic2d_aa_backward as generic_backward,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _resample_axis_kernel(
    A,
    B,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A_PLANE: tl.constexpr,
    B_PLANE: tl.constexpr,
    PLANES,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # One operand is a shared interpolation matrix (plane stride zero).
    tiles_m: tl.constexpr = triton.cdiv(M, BM)
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    for tile in range(tl.program_id(0), PLANES * tiles_m * tiles_n, tl.num_programs(0)):
        plane = (tile // (tiles_m * tiles_n)).to(tl.int64)
        rows = tile // tiles_n % tiles_m * BM + tl.arange(0, BM)
        cols = tile % tiles_n * BN + tl.arange(0, BN)
        k = tl.arange(0, BK)
        acc = tl.full((BM, BN), 0, tl.float32)
        for part in range(triton.cdiv(K, BK)):
            kk = part * BK + k
            lhs = tl.load(
                A + plane * A_PLANE + rows[:, None].to(tl.int64) * K + kk[None, :],
                (rows < M)[:, None] & (kk < K)[None, :],
                other=0,
            ).to(tl.float32)
            rhs = tl.load(
                B + plane * B_PLANE + kk[:, None].to(tl.int64) * N + cols[None, :],
                (kk < K)[:, None] & (cols < N)[None, :],
                other=0,
            ).to(tl.float32)
            acc = tl.dot(lhs, rhs, acc, allow_tf32=False)
        tl.store(
            OUT + plane * M * N + rows[:, None].to(tl.int64) * N + cols[None, :],
            acc,
            (rows < M)[:, None] & (cols < N)[None, :],
        )


def _resample_axis(a, b, out, planes, m, n, k, a_plane, b_plane):
    bm = min(64, max(16, triton.next_power_of_2(m)))
    bn = min(64, max(16, triton.next_power_of_2(n)))
    bk = min(32, max(16, triton.next_power_of_2(k)))
    tiles = planes * triton.cdiv(m, bm) * triton.cdiv(n, bn)
    # Mixed Cube/Vector programs must stride over tiles within a single wave.
    cores = triton.runtime.driver.active.utils.get_device_properties(a.device.index)[
        "num_aicore"
    ]
    _resample_axis_kernel[(min(tiles, cores),)](
        a,
        b,
        out,
        m,
        n,
        k,
        a_plane,
        b_plane,
        planes,
        bm,
        bn,
        bk,
        enable_auto_blockify=True,
    )


def upsample_bicubic2d_aa_backward(
    grad_output, output_size, input_size, align_corners, scales_h=None, scales_w=None
):
    logger.debug("GEMS_ASCEND UPSAMPLE_BICUBIC2D_AA_BACKWARD")
    n, c, hi, wi = input_size
    ho, wo = output_size
    assert grad_output.shape == (n, c, ho, wo)
    if min(n, c, hi, wi, ho, wo) == 0 or (align_corners and min(ho, wo) == 1):
        return generic_backward(
            grad_output, output_size, input_size, align_corners, scales_h, scales_w
        )

    device = grad_output.device
    wx = _get_weight_matrix(wi, wo, align_corners, scales_w, torch.float32, device)
    wy = _get_weight_matrix(
        hi, ho, align_corners, scales_h, torch.float32, device, transpose=True
    )
    grad = grad_output.contiguous().view(n * c, ho, wo)
    result = torch.empty((n * c, hi, wi), device=device, dtype=grad.dtype)
    # Bound the FP32 intermediate while keeping complete spatial planes together.
    planes_per_chunk = min(n * c, max(1, (1 << 25) // (ho * wi)))
    tmp = torch.empty((planes_per_chunk, ho, wi), device=device, dtype=torch.float32)
    with torch_device_fn.device(device):
        for start in range(0, n * c, planes_per_chunk):
            count = min(planes_per_chunk, n * c - start)
            _resample_axis(grad[start:], wx, tmp, 1, count * ho, wi, wo, 0, 0)
            _resample_axis(wy, tmp, result[start:], count, hi, wi, ho, 0, ho * wi)
    return result.view(n, c, hi, wi)


def _upsample_bicubic2d_aa_backward(
    grad_output, output_size, input_size, align_corners, scales_h=None, scales_w=None
):
    warnings.warn(
        "_upsample_bicubic2d_aa_backward is deprecated "
        "and will be removed in a future release; "
        "use upsample_bicubic2d_aa_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return upsample_bicubic2d_aa_backward(
        grad_output, output_size, input_size, align_corners, scales_h, scales_w
    )
