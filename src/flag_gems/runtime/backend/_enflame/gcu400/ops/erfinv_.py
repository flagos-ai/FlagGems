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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# Resident CTA count aligned with the SIP count; 24 CTAs perform no worse overall than 48 CTAs at 2x oversubscription,
# and avoid the repeated scheduling overhead on large shapes (2026-11-16 re-sweep: B4096/c24 ==
# B4096/c48 == B131072/c24 == B131072/c48, error <1%).
NUM_CTAS = 24

# Intermediate BLOCK sizes fall into a compiler lowering cliff for the long polynomial chain.
_FP32_DEEP_BLOCK_NUMEL = 1 << 22
_FP32_DEEPEST_BLOCK_NUMEL = 1 << 26
_DEEP_BLOCK = 131072
_MID_BLOCK = 65536


@libentry()
@triton.jit(do_not_specialize=["N"])
def erfinv_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        if MODE == 4:
            abx = tl.math.abs(x)
            u = 0.5 * (1.0 - abx)
            z = -tl.math.log(u)
            v = tl.math.sqrt(z)
            tt = v * 0.9748968154621348 - 1.8116548391159555
            t2 = tt * tt
            t4 = t2 * t2
            b0 = -0.1109035462141037 + 0.046646587550640106 * tt
            b1 = -0.02012546733021736 + 0.00948992557823658 * tt
            b2 = -0.005542753729969263 + 0.00019430946849752218 * tt
            b3 = -0.0002778346824925393 + 0.002206022385507822 * tt
            q0 = b0 + b1 * t2
            q1 = b2 + b3 * t2
            g = q0 + q1 * t4
            acc = 1.2802727222442627 + tt * g
            w = (v - 0.8325546111576977) * acc
            y = tl.where(x >= 0.0, w, -w)
        else:
            abx = tl.math.abs(x)
            u = 0.5 * (1.0 - abx)
            z = -tl.math.log(u)
            if MODE == 0:
                v = tl.where(z == float("inf"), z, z * tl.math.rsqrt(z))
                tt = v * 0.6004481645 - 1.499905888
                t2 = tt * tt
                t4 = t2 * t2
                p01 = 2.040848892e00 + 1.851455447e00 * tt
                p23 = -9.051134931e-02 + 4.725725786e-02 * tt
                p45 = -1.746840077e-02 + 7.378591337e-03 * tt
                p67 = -1.622508408e-02 + 1.047169328e-02 * tt
                w = (p01 + p23 * t2) + (p45 + p67 * t2) * t4
            elif MODE == 1:
                v = tl.math.sqrt(z)
                tt = v * 0.9673774267 - 1.805394537
                w = 1.359954743e-02
                w = w * tt - 2.777434064e-02
                w = w * tt + 4.513067609e-02
                w = w * tt - 1.090645532e-01
                w = w * tt + 1.279517525e00
                w = (v - 0.8325546112) * w
            elif MODE == 3:
                v = tl.math.sqrt(z)
                tt = v * 1.199439582 - 1.998598955
                w = 4.753916004e-02
                w = w * tt - 1.200104805e-01
                w = w * tt + 1.301797273e00
                w = (v - 0.8325546112) * w
            else:
                v = tl.math.sqrt(z)
                tt = v * 0.6004481645 - 1.499905888
                w = 3.014981385e-03
                w = w * tt - 4.361546235e-03
                w = w * tt - 1.166004082e-03
                w = w * tt + 3.970006164e-04
                w = w * tt + 7.963698093e-03
                w = w * tt - 1.238079948e-02
                w = w * tt + 1.784751846e-02
                w = w * tt - 3.245365333e-02
                w = w * tt + 6.018147675e-02
                w = w * tt - 1.136264969e-01
                w = w * tt + 1.225394294e00
                w = (v - 0.8325546112) * w
            y = tl.where(x < 0.0, -w, w)
        tl.store(out_ptr + off, y, mask=mask)


def _erfinv_mode(dtype, inplace=False):
    if dtype == torch.float16:
        return 4 if inplace else 1
    if dtype == torch.bfloat16:
        return 4 if inplace else 3
    if dtype.is_floating_point and dtype.itemsize == 1:
        return 2
    return 0


def _choose_config(N, mode):
    if N <= 1024:
        return 1024, 4
    if mode == 4:
        if N <= 32768:
            return triton.next_power_of_2(N), 4
        return 8192, 4
    if N <= 32768:
        return 1024, 2
    if mode == 0:
        if N >= _FP32_DEEPEST_BLOCK_NUMEL:
            return _DEEP_BLOCK, 4
        if N >= _FP32_DEEP_BLOCK_NUMEL:
            return _MID_BLOCK, 4
        return 8192, 4
    if mode == 1 or mode == 3:
        return 8192, 4
    return 4096, 4


def _launch(inp, out, inplace=False):
    N = inp.numel()
    mode = _erfinv_mode(inp.dtype, inplace)
    block, warps = _choose_config(N, mode)
    grid_size = min(triton.cdiv(N, block), NUM_CTAS)
    with torch_device_fn.device(inp.device):
        erfinv_kernel[(grid_size,)](
            inp,
            out,
            N,
            BLOCK=block,
            MODE=mode,
            num_warps=warps,
        )
    return out


def _erfinv_out(A, inplace=False):
    inp = A if A.is_contiguous() else A.contiguous()
    out_dtype = inp.dtype if inp.dtype.is_floating_point else torch.float32
    return _launch(inp, torch.empty_like(inp, dtype=out_dtype), inplace=inplace)


def erfinv(x):
    logger.debug("GEMS_ENFLAME_GCU400 ERFINV")
    return _erfinv_out(x)


def erfinv_(x):
    logger.debug("GEMS_ENFLAME_GCU400 ERFINV_")
    if not x.is_contiguous():
        x.copy_(_erfinv_out(x, inplace=True))
        return x
    return _launch(x, x, inplace=True)
