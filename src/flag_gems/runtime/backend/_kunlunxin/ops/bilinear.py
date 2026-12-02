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

"""Kunlunxin(XPU) specialization of ``aten::bilinear``.

``y[m, o] = sum_{i, j} x1[m, i] * W[o, i, j] * x2[m, j] + b[o]``.  The generic
kernel gives one program per output element and walks the whole
``in1_features x in2_features`` weight plane inside it, so the weight is read
``batch`` times and every program is a scalar loop (measured 0.0167x against the
vendor kernel).

The same value is a plain matmul once the outer product of the two inputs is
materialised: with ``p[m, i*K2 + j] = x1[m, i] * x2[m, j]`` and
``wflat[o, i*K2 + j] = W[o, i, j]``,

    y = p @ wflat^T + b

``p`` is built by a broadcast kernel whose tile touches global memory with two
unit-stride runs (``x2`` along ``j``) and one broadcast axis, so it stays on the
tiled path, and the contraction is the device GEMM ``addmm`` already binds.
All arithmetic is fp32 regardless of the input dtype; the result is cast back.

The kernel names here deliberately avoid the substring ``linear_kernel``: the
vendor launch table matches handler names by substring, and a kernel called
``bilinear_kernel`` is claimed by the ``linear_kernel`` handler, which then
decodes this argument list with the wrong ABI and faults.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..utils.tle_copy import tle_copy
from .addmm import addmm

logger = logging.getLogger(__name__)

# Tile: 32 batch rows x one in1 feature x BJ in2 features.
_BM = 32
_BJ = 64
_BJ_MAX = 512


def _npo2(v):
    v = int(v)
    if v <= 1:
        return 1
    return 1 << (v - 1).bit_length()


@triton.jit
def _bilinear_outer_kernel(
    x1_ptr,
    x2_ptr,
    p_ptr,
    M,
    K1,
    K2,
    KW,
    BM: tl.constexpr,
    BJ: tl.constexpr,
):
    # One in1 feature per program, so within the tile `j` is the only varying
    # in2 index: the x2 read and the `p` write stay unit-stride, and no 3-D
    # tile (which trips an MLIR type check on XPU) is formed.
    pid_m = tl.program_id(0).to(tl.int32)
    i = tl.program_id(1).to(tl.int32)
    m = pid_m * BM + tl.arange(0, BM)
    j = tl.arange(0, BJ)
    mi = m < M
    jj = j < K2
    # Clamped indices keep the masked lanes inside `x1`/`x2`.
    ms = tl.minimum(m, M - 1)
    js = tl.minimum(j, K2 - 1)

    v1 = tl.load(x1_ptr + ms * K1 + i, mask=mi, other=0.0)
    v2 = tl.load(
        x2_ptr + ms[:, None] * K2 + js[None, :],
        mask=mi[:, None] & jj[None, :],
        other=0.0,
    )
    off = m[:, None] * KW + i * K2 + j[None, :]
    tl.store(p_ptr + off, v1[:, None] * v2, mask=mi[:, None] & jj[None, :])


def bilinear(input1, input2, weight, bias=None):
    logger.debug("GEMS_KUNLUNXIN BILINEAR")

    batch_dims = input1.shape[:-1]
    M = 1
    for dim in batch_dims:
        M *= dim
    K1 = input1.shape[-1]
    K2 = input2.shape[-1]
    N = weight.shape[0]
    KW = K1 * K2
    device = input1.device
    out_dtype = input1.dtype

    x1 = input1.reshape(M, K1).to(torch.float32)
    x2 = input2.reshape(M, K2).to(torch.float32)
    wflat = weight.contiguous().reshape(N, KW)
    wt = torch.empty((KW, N), device=device, dtype=torch.float32)
    if not tle_copy(wflat.t(), wt):
        wt = wflat.t().to(torch.float32).contiguous()

    # The store writes a whole BM x BJ tile with a mask; the masked tail lanes
    # still form addresses, and a masked store whose address leaves the
    # allocation mis-lowers on this backend. Slack of two row blocks plus one
    # column tile keeps every address inside.
    prow = M + 2 * _BM
    pbuf = torch.empty(prow * KW + _BJ_MAX, device=device, dtype=torch.float32)
    p = pbuf[: prow * KW].view(prow, KW)
    bj = min(max(_BJ, _npo2(K2)), _BJ_MAX)
    grid = (triton.cdiv(M, _BM), K1)
    with torch_device_fn.device(device):
        _bilinear_outer_kernel[grid](x1, x2, p, M, K1, K2, KW, BM=_BM, BJ=bj)

    if bias is None:
        out = addmm(
            torch.zeros((N,), device=device, dtype=torch.float32),
            p[:M],
            wt,
            beta=0.0,
        )
    else:
        out = addmm(bias.to(torch.float32), p[:M], wt)

    return out.to(out_dtype).view(*batch_dims, N)
