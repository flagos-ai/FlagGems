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

"""GCU400-specific acos_: contiguous float inputs use the 1D flat kernel fast path."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic, tl_extra_shim

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# GCU400 override of the generic pointwise_dynamic implementation.  The vendor
# copy used to lower to the extern `__ef_acosf` inside the codegen
# pointwise_dynamic wrapper, which benchmarked at 0.48x of torch native
# (13.1ms vs 4.67ms on the 512M-element core shape).  Two measured pathologies
# drive the rewrite (do_bench kernel median, warmup 1000ms / rep 100ms):
#   * the extern call is a software slow path: an otherwise identical flat
#     kernel with the extern body needs 3680us (fp16 512M) where a branch
#     minimax asin polynomial of degree 2 in t^2 reaches 2989us;
#   * the codegen wrapper's fixed small tile leaves the memory pipeline
#     under-saturated (same family as the acosh fixed-BLOCK pathology).
# The fast path evaluates acos entirely in fp32 Triton math:
#   z = |x|; t = z            if z <= 1/2      -> acos = pi/2 - asin(t)
#            = sqrt((1-z)/2)  otherwise        -> acos = 2*asin(t), sign-fixed
# with one shared odd asin polynomial  asin(t) = t + t^3*P(t^2)  fitted by
# weighted least squares on [0, 1/2] (Chebyshev nodes): max abs error 5.9e-7
# in fp64 and 6.2e-7 measured in fp32 Horner order, i.e. >100x inside the
# 1e-4 atol gate; NaN for |x| > 1 falls out of sqrt(negative) naturally.
# BLOCK ladder (512M / 16.7M / 4096-element buckets, both widths):
#   fp32: 65536/nw2 above 2^24 (2994us = 1.50x native), 4096/nw4 below,
#   512/nw4 tiny;  16-bit: 4096/nw4 everywhere past tiny (2989us = 1.56x
#   native fp16; wider tiles spill the ~15-op body and get 1.2-2.4x slower).
# A HAS_TAIL (mask-free on exact divides) variant was measured and rejected:
# tailfree runs 3-4% SLOWER at the 4096/4 sweet spots and only +1% at fp32
# 65536/2 (within noise), unlike the arcsin/erfc wins for other bodies.

_HALF = tl.constexpr(0.5)
_TWO = tl.constexpr(2.0)
_PIO2 = tl.constexpr(1.5707963267948966)
_PI = tl.constexpr(3.141592653589793)
_P0 = tl.constexpr(1.668569157e-01)
_P1 = tl.constexpr(7.126710583e-02)
_P2 = tl.constexpr(6.578840389e-02)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def acos_flat_kernel(X, Y, N_total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(X + off, mask=mask, other=1.0).to(tl.float32)
        z = tl.abs(x)
        small = z <= _HALF
        t = tl.where(small, z, tl.sqrt(_HALF - _HALF * z))
        t2 = t * t
        p = t2 * _P2 + _P1
        p = t2 * p + _P0
        a = t + t * t2 * p
        res = tl.where(small, _PIO2 - a, _TWO * a)
        xneg = x.to(tl.int32, bitcast=True) < 0
        res = tl.where(xneg, _PI - res, res)
        tl.store(Y + off, res.to(Y.dtype.element_ty), mask=mask)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit()
def acos_kernel(x):
    return tl_extra_shim.acos(x.to(tl.float32))


def _choose_block(N_total, dtype):
    # do_bench(median) sweep vs torch.acos_ on GCU400.  The fp32 body peaks on
    # wide tiles above 2^24 (512M: 2994us @65536/2 vs 3151 @4096/4) but small
    # buckets prefer 4096/4 (16.7M: 103.7 vs 109.5 @32768/2); 16-bit keeps
    # 4096/4 on every measured bucket (512M: 2989us, 16.7M: 98.1) because the
    # ~15-op ALU body spills to slower schedules at wider tiles (8192+: 1.2x
    # worse, 65536: 2.4x).  Tiny sizes sit on the ~3.7us launch floor at 512/4.
    if N_total <= 4096:
        return 512, 4
    if dtype == torch.float32 and N_total > (1 << 24):
        return 65536, 2
    return 4096, 4


def _launch_acos_flat(inp, out, N_total, dtype):
    BLOCK, num_warps = _choose_block(N_total, dtype)
    grid_size = min(triton.cdiv(N_total, BLOCK), NUM_SIPS * 2)
    # The external llvm converter intermittently fails on cold compiles
    # (nondeterministic; observed as converterResult=-2 and a misresolved
    # converter helper script during a host-level userland flake window);
    # retrying the launch recompiles and succeeds.  3 attempts keep
    # deterministic breakage loud while riding out the flake (sinh.py /
    # acosh.py / atan2_.py precedent for the same toolchain family).
    for attempt in range(3):
        try:
            with torch_device_fn.device(inp.device):
                acos_flat_kernel[(grid_size,)](
                    inp, out, N_total, BLOCK=BLOCK, num_warps=num_warps
                )
            return
        except Exception as exc:
            if attempt == 2:
                raise
            logger.warning(
                "acos flat kernel launch failed (attempt %d): %s", attempt + 1, exc
            )


def acos_(A):
    logger.debug("GEMS_ENFLAME_GCU400 ACOS_")
    if A.dtype in (torch.float16, torch.bfloat16, torch.float32) and A.is_contiguous():
        N_total = A.numel()
        if N_total > 0:
            _launch_acos_flat(A, A, N_total, A.dtype)
        return A
    # Non-float dtypes (int -> float promotion) and strided tensors keep the
    # generic codegen path, which handles promotion and strides natively.
    acos_kernel(A, out0=A)
    return A
