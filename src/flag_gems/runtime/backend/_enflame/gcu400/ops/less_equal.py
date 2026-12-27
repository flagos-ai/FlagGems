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

"""Element-wise less-or-equal (tensor + scalar), GCU400-optimized.

Baseline (vendor seed, bench core, kernel mode do_bench median w1000/r100):
the tensor path was a grid-stride kernel with an fp32 up-cast and the scalar
path the ``max_grid_size=(1024, 1, 1)`` pointwise variant, losing
* tensor f16/bf16: 0.75-0.91x at n >= 2**24 (fp32 up-cast ALU tax + GSL cap 48)
* scalar (all dtypes): 0.29-0.53x at n >= 2**24 (oversized-grid pointwise codegen)

Rewrite following the probe-validated comparison-family recipe (lt/ge/ne
twins, same board and bench protocol) plus a fresh probe for this op
(probe_less_equal.json, do_bench median w100/r100):

* comparisons run in the native input dtype (exact for same-dtype floats);
  the fp32 up-cast only wastes ALU on 16-bit inputs;
* the scalar overload casts the Python scalar to ``A.dtype`` before
  comparing, matching torch TensorIterator semantics (the fp32-compare
  pointwise kernel deviates from torch on fp16 round-up scalars, e.g. 0.3);
* flat 1D kernels with per-dtype DSM-bounded tiles (max_dsm = 917504 B)
  and a coverage/chunk loop kernel for the largest 16-bit shapes.

Probe-validated tiers (latency vs torch native, do_bench median w1000/r100;
second-round resweep after the add/logical_xor 2R1W family findings
(probe_A..E.json, same-process interleaved A/B, anchor-first/last)):

* floor attribution (probe C): the 16-bit tensor op is READ-bound - the
  2-read floor alone is 1969.7us at 2**30 f16 vs 1992us for the full kernel,
  so the 1-byte bool store stream is fully hidden under the reads and
  packed/SWAR bool stores have no headroom (vetoed by measurement);
  the dual fp16 read stream walls at ~2.18 TB/s, matching the
  logical_xor int16 4:1 floor family (~2.75 TB/s aggregate).
* nw=4 is pathologic at BLOCK=65536 on 2R1W streams (2**24: 55.9us f16,
  2**30 full-grid: 3105us) and BLOCK 262144 exceeds the DSM budget
  (required 917632/1048576 > 917504) - both vetoed.

  tensor (f16/bf16):
    n < 2**16                -> pointwise fallback (launch-overhead floor)
    2**16..2**22             -> flat BLOCK=16384, nw=4        (lt-validated band)
    2**22..2**28             -> grid48 stride-loop BLOCK=65536, nw=2
                                (2**24: f16 39.6us, bf16 38.0us vs old flat131072-nw4 41.1-41.7)
    n >= 2**28               -> grid48 stride-loop BLOCK=65536, nw=2 (f16) / nw=1 (bf16)
                                (2**30: f16 1992us vs old cov-nw4 2037-2065,
                                 bf16 1932.7us vs old cov-nw4 1984.6)
  tensor (f32):
    n < 2**22 / n >= 2**28   -> legacy persistent GSL kernel (unchanged vendor arm;
                                probe: 2**30 candidates all WITHIN-NOISE of GSL)
    2**22..2**28             -> grid48 stride-loop BLOCK=32768, nw=2
                                (2**24: 66.8us vs GSL 68.7-68.9)

  scalar (f16/bf16):
    0 < n < 2**22            -> flat BLOCK=16384, nw=4
    n >= 2**22               -> flat BLOCK=262144, nw=4
                                (2**24: 24.6us = 1.05x, 2**30: 1080.7us = 1.00x)
  scalar (f32):
    0 < n < 2**19            -> flat BLOCK=min(8192, max(1024, np2(n))), nw=4
    2**19..2**22 / n >= 2**28 -> pointwise fallback (fastest arm in those bands)
    2**22..2**28             -> flat BLOCK=131072, nw=4 (2**24: 39.8us = 1.06x)

The pointwise fallback keeps the gcu400-local codegen (48-CTA, not the
12-CTA public default), so every non-fast-path corner (broadcast, mixed
dtype, non-contiguous, integer dtypes) keeps its previous behaviour.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.scalar_utils import wrap_scalar_to_dtype

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SMALL_N = 2**16
_FP32_MID_N = 2**19
_MID_N = 2**22
_BIG_N = 2**28
_INT32_SAFE_LIMIT = 0x7FFFFFFF
NUM_SIPS = 24


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def less_equal_func(x, y):
    # Like the hand-written fast path, compare in the native dtype: avoid precision loss of int64/uint64 through fp32
    # and remove redundant fp32 promotion ALU work on 16-bit inputs.
    return x <= y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def less_equal_func_scalar(x, y):
    if y.dtype.is_floating() or x.dtype.is_floating():
        return x.to(tl.float32) <= y.to(tl.float32)
    return x.to(tl.int64) <= y.to(tl.int64)


@triton.jit
def _le_cmp_kernel(A, B, OUT, N, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    x = tl.load(A + off, mask=m, other=0)
    y = tl.load(B + off, mask=m, other=0)
    r = x <= y
    tl.store(OUT + off, r.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _le_cmp_scalar_kernel(A, OUT, N, Y, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = off < N
    x = tl.load(A + off, mask=m, other=0)
    r = x <= Y.to(x.dtype)
    tl.store(OUT + off, r.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _le_cmp_gs_kernel(A, B, OUT, N, BLOCK: tl.constexpr, NST: tl.constexpr):
    # grid-stride persistent comparison kernel (grid capped at 48 CTAs);
    # add/logical_xor 2R1W family form, probe-validated for this op.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids, num_stages=NST):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        m = off < N
        x = tl.load(A + off, mask=m, other=0)
        y = tl.load(B + off, mask=m, other=0)
        r = x <= y
        tl.store(OUT + off, r.to(OUT.dtype.element_ty), mask=m)


@libentry()
@triton.jit(do_not_specialize=["N", "Y_SCALAR"])
def less_equal_kernel(X, Y, Out, N, Y_SCALAR, HAS_Y: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_Y:
            y = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
        else:
            y = Y_SCALAR
        res = x <= y
        tl.store(Out + off, res, mask=mask)


def _choose_gsl_block(N):
    if N <= 1024:
        return 1024
    if N <= 32768:
        return min(triton.next_power_of_2(N), 8192)
    return 65536


def _launch_flat(A, B, out, n, block, nw):
    if n > _INT32_SAFE_LIMIT - block:
        return False
    _le_cmp_kernel[(triton.cdiv(n, block),)](A, B, out, n, BLOCK=block, num_warps=nw)
    return True


def _launch_gs(A, B, out, n, block, nw, grid=NUM_SIPS * 2):
    if n > _INT32_SAFE_LIMIT - block:
        return False
    _le_cmp_gs_kernel[(grid,)](A, B, out, n, BLOCK=block, NST=1, num_warps=nw)
    return True


def _launch_gsl_tensor(A, B, out):
    n = A.numel()
    block = _choose_gsl_block(n)
    grid_size = min(triton.cdiv(n, block), NUM_SIPS * 2)
    with torch_device_fn.device(A.device):
        less_equal_kernel[(grid_size,)](
            A,
            B,
            out,
            n,
            0.0,
            HAS_Y=True,
            BLOCK=block,
            num_warps=4,
        )
    return True


def _le_cmp_run(A, B, out):
    """Launch the tuned comparison kernel; False falls back to pointwise."""
    n = A.numel()
    if A.dtype == torch.float32:
        if _MID_N <= n < _BIG_N:
            return _launch_gs(A, B, out, n, 32768, 2)
        return _launch_gsl_tensor(A, B, out)
    if n < _SMALL_N:
        return False
    if n >= _BIG_N:
        nw = 2 if A.dtype == torch.float16 else 1
        return _launch_gs(A, B, out, n, 65536, nw)
    if n >= _MID_N:
        return _launch_gs(A, B, out, n, 65536, 2)
    return _launch_flat(A, B, out, n, 16384, 4)


def less_equal(A, B):
    # Constant logging is disabled (equivalent rewrite in fix4)
    logger.debug("GEMS_ENFLAME_GCU400 LESS_EQUAL")
    if (
        isinstance(B, torch.Tensor)
        and A.device == B.device
        and A.dtype == B.dtype
        and A.dtype in _FLOAT_DTYPES
        and A.shape == B.shape
        and A.is_contiguous()
        and B.is_contiguous()
    ):
        out = torch.empty_like(A, dtype=torch.bool)
        if _le_cmp_run(A, B, out):
            return out
    return less_equal_func(A, B)


def less_equal_scalar(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 LESS_EQUAL_SCALAR")
    B = wrap_scalar_to_dtype(B, A.dtype)
    if isinstance(B, (int, float)) and A.dtype in _FLOAT_DTYPES and A.is_contiguous():
        n = A.numel()
        if n > 0:
            if A.dtype == torch.float32:
                if _FP32_MID_N <= n < _MID_N or n >= _BIG_N:
                    return less_equal_func_scalar(A, B)
                block = (
                    131072
                    if n >= _MID_N
                    else min(8192, max(1024, triton.next_power_of_2(n)))
                )
            else:
                block = 262144 if n >= _MID_N else 16384
            if n <= _INT32_SAFE_LIMIT - block:
                out = torch.empty_like(A, dtype=torch.bool)
                _le_cmp_scalar_kernel[(triton.cdiv(n, block),)](
                    A, out, n, float(B), BLOCK=block, num_warps=4
                )
                return out
    return less_equal_func_scalar(A, B)
