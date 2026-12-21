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

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# Resident CTA count aligned with the SIP count; 24 CTAs perform no worse overall than 48 CTAs at 2x oversubscription,
# and avoid the repeated scheduling overhead on large shapes (2026-11-16 re-sweep: B4096/c24 ==
# B4096/c48 == B131072/c24 == B131072/c48, error <1%).
NUM_CTAS = 24

# Threshold for fp32 large shapes to use the deep-block streaming config: at 16M, measured B4096 211µs vs B131072 217µs;
# deep blocks take over from 32M on (416→399µs) and the gap grows monotonically with N (512M: 6541→6036µs, -7.7%).
# 16-bit triggers a compiler lowering cliff for any BLOCK > 4096 (+5~7x from B8192/c48 onward),
# so keep B4096/w4 at all times.
_FP32_DEEP_BLOCK_NUMEL = 1 << 25
_DEEP_BLOCK = 131072


@libentry()
@triton.jit(do_not_specialize=["N"])
def erfinv_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        y = libdevice.erfinv(x)
        tl.store(out_ptr + off, y, mask=mask)


def _choose_config(N, is_fp32):
    if N <= 1024:
        return 1024, 4
    if N <= 32768:
        return triton.next_power_of_2(N), 4
    if is_fp32 and N >= _FP32_DEEP_BLOCK_NUMEL:
        return _DEEP_BLOCK, 2
    return 4096, 4


def _launch(inp, out):
    N = inp.numel()
    block, warps = _choose_config(N, inp.dtype == torch.float32)
    grid_size = min(triton.cdiv(N, block), NUM_CTAS)
    with torch_device_fn.device(inp.device):
        erfinv_kernel[(grid_size,)](
            inp,
            out,
            N,
            BLOCK=block,
            num_warps=warps,
        )
    return out


def _erfinv_out(A):
    inp = A if A.is_contiguous() else A.contiguous()
    out_dtype = inp.dtype if inp.dtype.is_floating_point else torch.float32
    return _launch(inp, torch.empty_like(inp, dtype=out_dtype))


def erfinv(x):
    logger.debug("GEMS_ENFLAME_GCU400 ERFINV")
    return _erfinv_out(x)


def erfinv_(x):
    logger.debug("GEMS_ENFLAME_GCU400 ERFINV_")
    if not x.is_contiguous():
        x.copy_(_erfinv_out(x))
        return x
    return _launch(x, x)
