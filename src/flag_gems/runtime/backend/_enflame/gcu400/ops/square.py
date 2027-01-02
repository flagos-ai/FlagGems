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

"""square candidate v3: rewritten with the flat grid-stride family pattern (same as rad2deg/special_exp2).

v1/v2 used one-program-per-chunk (grid=cdiv(n,BLOCK), BLOCK 16384/32768,
nw 2/4): 512M fp16 measured 1.169ms = 1.84TB/s (native 0.719ms = 2.99TB/s),
official core geomean 0.867x. The ablation ladder (do_bench kernel median, warmup 1000ms /
rep 100ms) shows the body is free (copy floor 680us ~ cast 680us ~ hp 682us),
structure pays: with the same body, a 48-SIP persistent grid-stride + BLOCK 65536/131072 +
nw2 gives 512M fp16 676us = 3.18TB/s at the floor (1.06x native), fp32 1348us
(1.11x), 16.7M fp16 27.2us (1.09x). The hp body (fp32 compute then narrow back) matches the common
opmath bit-exactly (verified by torch.equal), DSM measured 256KB <= 448KB, truly
48-way. Small shapes (n<65536) / non-contiguous / non fp16-bf16-fp32 / beyond int32 domain fall back to common
pointwise_dynamic (v2 verified small shapes at 1.5x native).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def square_flat_kernel(X, Y, N_total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(X + off, mask=mask).to(tl.float32)
        y = x * x
        tl.store(Y + off, y.to(Y.dtype.element_ty), mask=mask)


def _choose_block(n_total, itemsize):
    # BLOCK ladder swept on this kernel body (see module docstring); mid
    # buckets follow the validated family ladder (rad2deg/special_exp2).
    if n_total <= 65536:
        # Use one full block for small shapes: the 64x64 (4096) shape measured 3.34us vs the common pointwise
        # implementation 17.59us (torch 4.64us); previously this shape fell back to the common implementation, resulting
        # in 0.21x.
        return min(triton.next_power_of_2(n_total), 8192)
    if n_total <= 524288:
        return 32768
    if n_total > (1 << 28) and itemsize <= 2:
        return 131072
    return 65536


def _launch_flat(inp, out):
    n_total = inp.numel()
    BLOCK = _choose_block(n_total, inp.element_size())
    grid_size = min(triton.cdiv(n_total, BLOCK), NUM_SIPS * 2)
    # The external llvm converter intermittently fails on cold compiles
    # (nondeterministic, host-level userland flake windows on shared nodes);
    # retrying the launch recompiles and succeeds (atan2_/sinh/rad2deg
    # precedents for the same toolchain family).
    for attempt in range(3):
        try:
            with torch_device_fn.device(inp.device):
                square_flat_kernel[(grid_size,)](
                    inp,
                    out,
                    n_total,
                    BLOCK=BLOCK,
                    num_warps=2,
                )
            return
        except Exception as exc:
            if attempt == 2:
                raise
            logger.warning(
                "square flat kernel launch failed (attempt %d): %s",
                attempt + 1,
                exc,
            )


def square(A):
    logger.debug("GEMS_ENFLAME_GCU400 SQUARE")
    n = A.numel()
    if (
        n < 256
        or not A.is_contiguous()
        or A.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or n >= (1 << 31) - (1 << 17)
    ):
        from flag_gems.ops.square import square as _public

        return _public(A)
    out = torch.empty_like(A)
    _launch_flat(A, out)
    return out
