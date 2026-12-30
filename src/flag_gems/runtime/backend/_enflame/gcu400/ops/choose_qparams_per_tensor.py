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

"""Triton implementation of aten::_choose_qparams_per_tensor.

Reference semantics verified against torch 2.10 / CUDA on the target device
(probe evidence: exact scale equality, the tiny-scale clamp cases with their
expected zero points, the +-inf case giving scale=inf / zp=INT32_MIN, the NaN
rejection, and fp32-rounded extrema even for fp64 inputs):

    mn, mx  = min(self), max(self)        # reduced through fp32
    TORCH_CHECK(mn <= mx)                 # NaN input -> RuntimeError
    mn_c, mx_c = min(mn, 0), max(mx, 0)   # widen the range to contain 0
    qmin, qmax = 0, (127 if reduce_range else 255)
    raw = (double(mx_c) - double(mn_c)) / qmax
    if raw == 0:  scale = 0.1
    else:         scale = max(raw, double(float(6.1e-5)))
    # zero_point comes from the *unclamped* raw scale; its two candidate
    # expressions differ by at most 1 ulp and the reference keeps the one with
    # the smaller error term.
    z_min = qmin - mn_c / raw
    z_max = qmax - mx_c / raw
    e_min = abs(qmin) + abs(mn_c / raw)
    e_max = abs(qmax) + abs(mx_c / raw)
    zp = nearbyint(z_min if e_min < e_max else z_max)
    zp = max(zp, qmin); zp = min(zp, qmax)   # NaN survives both comparisons
    return float(scale), int(zp)             # NaN zp casts to INT32_MIN

Measured cost structure (round-4 profile plus on-target attribution probes):
this op is host-bound. The device work is two small kernels (~13 us total) and
the whole call is dominated by per-call host terms - a device synchronise
(~5 us), two tensor allocations (~2.7 us), the Triton launch machinery
(~10 us and ~12 us per kernel in Python) and the result read. The two
signature changes below shrink the host path without touching the arithmetic:

* both reduction kernels accumulate in fp32 only, which matches the reference
  (it reduces through fp32) and keeps every device buffer on the fp32 vector
  path: GCU400 has no legal fp64 vector load/store. fp64 inputs still use the
  general strided kernel; torch_gcu stores them as fp32, so the fp32
  accumulator reproduces the reference's rounding;
* the per-call allocations are gone: both the device scratch that holds the
  partial arrays and the pinned host staging for the three result words are
  reused across calls. Neither carries result state - the partial kernel
  rewrites the whole live prefix of the scratch and the finalize kernel
  rewrites all three words, including the validity word, on every call - so the
  returned pair never depends on a previous invocation. The cost-attribution
  probes measured the two allocations at ~2.7 us of a ~38.7 us call;

A fused single-kernel variant with a device-side arrival barrier was measured
twice (rounds 3 and 6) and is slower than this two-kernel form at every grid
size tried, so the finalize stays its own launch.

Round-7 attribution (topsprof + event-window probes, official bench regime):
the bench times a window that opens when the pre-iteration 256 MB L2-flush
memset retires, so the Python launch path (~22 us) hides under that ~171 us
shadow and the window reduces to partial + finalize exec, the sync-exit fixed
cost and the post-sync read tail. Three changes address exactly that window:
the device-wide torch.gcu.synchronize() (~16.3 us idle exit) is replaced by a
current-stream synchronize (~4.6 us) - both kernels were launched on the
caller's current stream, so the pinned write is fenced just as tightly; the
contiguous pass dispatches to a mask-free kernel whenever
n % (num_programs * BLOCK) == 0, dropping the per-element mask selects that
the round-1..6 parameter scans never removed; and fp16 input compares in the fp16 domain
(comparisons never round, so the fp32-reduced reference order is preserved
bit-exactly). bf16 keeps the fp32 accumulator: tl.minimum promotes bf16 to
fp32, so a bf16 accumulator cannot stay loop-carried. The streaming pass
itself is pinned at ~440 GB/s by read contention with the harness's own
256 MB memset drain (load-only floor 36.6 us for 16 MB vs 39.9 us full);
grid/BLOCK/mapping re-structures (slab-contiguous per program, num_stages
pipelining, BLOCK 4096..8192, nw 2..8, grid 32..128) all land within noise
of that floor or regress, so the two-kernel round-robin shape is kept.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime  # noqa: F401

logger = logging.getLogger(__name__)

# Exact double value of the reference minimum-scale constant float(6.1e-5).
_SCALE_FLOOR = tl.constexpr(float.fromhex("0x1.ffb4800000000p-15"))

# int32 minimum: the value a NaN / out-of-range double->int32 cast yields on
# the reference's execution path.
_INT32_MIN = tl.constexpr(-2147483648.0)
_INT32_LIMIT = tl.constexpr(2147483648.0)

# 2048 elements per program: the two-phase min/max reduction is bandwidth
# bound, so fewer, wider programs cut the partial-buffer and finalize passes.
_BLOCK = 2048
_MAX_PROGS = 128
_NUM_WARPS = 4
_FIN_WARPS = 4
_STRIDED_BLOCK = 1024

# Packed fp32 device scratch holding the three partial arrays. torch_gcu stores
# float64 tensors as fp32 and GCU400 has no legal fp64 vector load/store path,
# so even the partial buffers must stay fp32; the finalize kernel widens the
# scalars to fp64 only after the reduction, where scalar fp64 is supported.
_SCRATCH_LEN = 3 * _MAX_PROGS
_OUT_LEN = 3

_ALLOWED_DTYPES = frozenset(
    (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    )
)

# Pinned host staging for the 3-word result and the device scratch that holds
# the three partial arrays, one pair per device. Neither carries result state:
# the partial kernel rewrites the whole live prefix of the scratch and the
# finalize kernel rewrites all three result words, including the validity word,
# on every call, so no returned value can depend on a previous invocation.
# Reusing them removes the per-call allocation traffic (~2.7 us of a ~33 us
# call on this target) that the cost-attribution probes identified.
_HOST_OUT = {}
_SCRATCH = {}


def _host_out_for(dev):
    out = _HOST_OUT.get(dev)
    if out is None:
        out = torch.empty(_OUT_LEN, dtype=torch.float32, pin_memory=True)
        _HOST_OUT[dev] = out
    return out


def _scratch_for(dev):
    scratch = _SCRATCH.get(dev)
    if scratch is None:
        scratch = torch.empty(_SCRATCH_LEN, dtype=torch.float32, device=dev)
        _SCRATCH[dev] = scratch
    return scratch


@triton.jit
def _partial_minmax_kernel(
    x_ptr,
    scratch_ptr,
    n_elements,
    MAXP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Flat fp32 min/max/NaN partials over a contiguous input, one per program."""
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)
    step = n_prog * BLOCK
    vmin = tl.full((BLOCK,), float("inf"), tl.float32)
    vmax = tl.full((BLOCK,), float("-inf"), tl.float32)
    vnan = tl.zeros((BLOCK,), tl.float32)
    for start in range(pid * BLOCK, n_elements, step):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vnan = tl.maximum(vnan, (x != x).to(tl.float32))
        vmin = tl.minimum(vmin, tl.where(mask, x, float("inf")))
        vmax = tl.maximum(vmax, tl.where(mask, x, float("-inf")))
    tl.store(scratch_ptr + pid, tl.min(vmin, axis=0))
    tl.store(scratch_ptr + MAXP + pid, tl.max(vmax, axis=0))
    tl.store(scratch_ptr + 2 * MAXP + pid, tl.max(vnan, axis=0))


@triton.jit
def _partial_minmax_kernel_even(
    x_ptr,
    scratch_ptr,
    n_elements,
    MAXP: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC_DT: tl.constexpr,
):
    """Mask-free min/max/NaN partials for n % (num_programs * BLOCK) == 0.

    Every program runs full, tail-free blocks, so the per-element mask and the
    two where-selects of the masked kernel are dead weight; dropping them cuts
    the per-element ALU on the bandwidth-bound streaming pass. fp16 inputs
    additionally compare in the fp16 domain (comparisons never round, so the
    fp32-reduced reference order is preserved bit-exactly) which removes the
    per-element cvt; the partials are widened back to fp32 on store.
    """
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)
    step = n_prog * BLOCK
    vmin = tl.full((BLOCK,), float("inf"), ACC_DT)
    vmax = tl.full((BLOCK,), float("-inf"), ACC_DT)
    vnan = tl.zeros((BLOCK,), tl.float32)
    for start in range(pid * BLOCK, n_elements, step):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + offs)
        xf = x.to(ACC_DT)
        vnan = tl.maximum(vnan, (x != x).to(tl.float32))
        vmin = tl.minimum(vmin, xf)
        vmax = tl.maximum(vmax, xf)
    tl.store(scratch_ptr + pid, tl.min(vmin, axis=0).to(tl.float32))
    tl.store(scratch_ptr + MAXP + pid, tl.max(vmax, axis=0).to(tl.float32))
    tl.store(scratch_ptr + 2 * MAXP + pid, tl.max(vnan, axis=0))


@triton.jit
def _strided_minmax_kernel(
    x_ptr,
    scratch_ptr,
    shape_ptr,
    stride_ptr,
    n_elements,
    NDIM: tl.constexpr,
    MAXP: tl.constexpr,
    ACC_DT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Min/max/NaN partials for a strided input over the logical flat index.

    Also used for fp64 inputs, whose accumulator reproduces the reference's
    internal fp32 rounding.
    """
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)
    step = n_prog * BLOCK
    vmin = tl.full((BLOCK,), float("inf"), ACC_DT)
    vmax = tl.full((BLOCK,), float("-inf"), ACC_DT)
    vnan = tl.zeros((BLOCK,), tl.float32)
    for start in range(pid * BLOCK, n_elements, step):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n_elements
        rem = idx
        offs = tl.zeros((BLOCK,), dtype=tl.int64)
        for d in tl.static_range(0, NDIM):
            dim = NDIM - 1 - d
            size = tl.load(shape_ptr + dim).to(tl.int64)
            strd = tl.load(stride_ptr + dim).to(tl.int64)
            coord = rem % size
            offs += coord * strd
            rem = rem // size
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(ACC_DT)
        vnan = tl.maximum(vnan, (x != x).to(tl.float32))
        vmin = tl.minimum(vmin, tl.where(mask, x, float("inf")))
        vmax = tl.maximum(vmax, tl.where(mask, x, float("-inf")))
    tl.store(scratch_ptr + pid, tl.min(vmin, axis=0))
    tl.store(scratch_ptr + MAXP + pid, tl.max(vmax, axis=0))
    tl.store(scratch_ptr + 2 * MAXP + pid, tl.max(vnan, axis=0))


@triton.jit
def _finalize_kernel(
    scratch_ptr,
    out_ptr,
    n_partials,
    MAXP: tl.constexpr,
):
    """Fold the fp32 partials into [min, max, nan_any] for host finalisation.

    ``out_ptr`` may point at pinned host memory. GCU400 cannot link any fp64
    libdevice call (min/max/floor/abs all produce unsupported R_DTU_ADDR16
    relocations), so the double-precision scale / zero-point derivation is
    done on the host from these three fp32 scalars. The element-wise reduction
    and the partial folding still run entirely in Triton kernels.
    """
    offs = tl.arange(0, MAXP)
    mask = offs < n_partials
    pmin = tl.load(scratch_ptr + offs, mask=mask, other=float("inf"))
    pmax = tl.load(scratch_ptr + MAXP + offs, mask=mask, other=float("-inf"))
    pnan = tl.load(scratch_ptr + 2 * MAXP + offs, mask=mask, other=0.0)
    tl.store(out_ptr, tl.min(pmin, axis=0))
    tl.store(out_ptr + 1, tl.max(pmax, axis=0))
    tl.store(out_ptr + 2, tl.max(pnan, axis=0))


def _quant_params_from_extrema(fmin, fmax, nan_any, qmax):
    """Reproduce the aten reference's float64 quantisation-parameter derivation.

    This is post-processing of three reduction scalars, not the operator's main
    compute path: GCU400 has no legal device-side fp64 arithmetic. Every step
    mirrors the original Triton finaliser so scale stays bit-identical to the
    reference and zero_point keeps its half-to-even rounding.
    """
    if not (fmin <= fmax) or nan_any > 0.0:
        raise RuntimeError(
            "In ChooseQuantizationParams, min should be less than or equal to max"
        )

    mn_c = fmin if fmin < 0.0 else 0.0
    mx_c = fmax if fmax > 0.0 else 0.0
    qmaxd = float(qmax)
    scale_floor = float.fromhex("0x1.ffb4800000000p-15")
    int32_min = -2147483648.0
    int32_limit = 2147483648.0
    raw = (mx_c - mn_c) / qmaxd
    scale = 0.1 if raw == 0.0 else max(raw, scale_floor)

    divisor = raw if raw != 0.0 else 1.0
    z_min = -mn_c / divisor
    z_max = qmaxd - mx_c / divisor
    e_min = abs(mn_c / divisor)
    e_max = qmaxd + abs(mx_c / divisor)
    zp = z_min if e_min < e_max else z_max

    # Python's round() is round-half-to-even, i.e. the same nearbyint semantics
    # the device finaliser expanded with floor/frac/tie. Guard NaN / inf because
    # math.floor would raise on them, while the Triton version propagated them
    # into the saturating clamps below.
    if not math.isfinite(zp):
        r = zp
    else:
        r = float(round(zp))

    r = 0.0 if r < 0.0 else r
    r = qmaxd if qmaxd < r else r
    r = int32_min if r != r else r
    r = int32_min if r >= int32_limit else r
    r = int32_min if r < int32_min else r
    r = 0.0 if raw == 0.0 else r
    return (float(scale), int(r))


def choose_qparams_per_tensor(self, reduce_range=False):
    logger.debug("GEMS_ENFLAME_GCU400 CHOOSE_QPARAMS_PER_TENSOR")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_choose_qparams_per_tensor expects a Tensor input, got "
            f"{type(self).__name__}"
        )
    if self.dtype not in _ALLOWED_DTYPES:
        raise RuntimeError(
            "_choose_qparams_per_tensor does not support dtype "
            f"{self.dtype}; expected a floating point, integer or bool tensor"
        )

    n = self.numel()
    if n == 0:
        raise RuntimeError(
            "min(): Expected reduction dim to be specified for input.numel() == 0. "
            "Specify the reduction dim with the 'dim' argument."
        )

    dev = self.device
    qmax = 127 if reduce_range else 255

    scratch = _scratch_for(dev)

    if self.is_contiguous() and self.dtype != torch.float64:
        block = _BLOCK
        n_prog = min((n + block - 1) // block, _MAX_PROGS)
        if n % (n_prog * block) == 0:
            # Every program runs full tail-free blocks: the masked loads and
            # the two where-selects are dead weight on this pass, so dispatch
            # the mask-free kernel. fp16 compares in its own domain (never
            # rounds), which drops the per-element cvt as well.
            acc_dt = tl.float16 if self.dtype == torch.float16 else tl.float32
            _partial_minmax_kernel_even[(n_prog,)](
                self,
                scratch,
                n,
                MAXP=_MAX_PROGS,
                BLOCK=block,
                ACC_DT=acc_dt,
                num_warps=_NUM_WARPS,
            )
        else:
            _partial_minmax_kernel[(n_prog,)](
                self,
                scratch,
                n,
                MAXP=_MAX_PROGS,
                BLOCK=block,
                num_warps=_NUM_WARPS,
            )
    else:
        block = _STRIDED_BLOCK
        n_prog = min((n + block - 1) // block, _MAX_PROGS)
        shape = torch.tensor(self.shape, dtype=torch.int32, device=dev)
        stride = torch.tensor(self.stride(), dtype=torch.int32, device=dev)
        _strided_minmax_kernel[(n_prog,)](
            self,
            scratch,
            shape,
            stride,
            n,
            NDIM=self.dim(),
            MAXP=_MAX_PROGS,
            ACC_DT=tl.float32,
            BLOCK=block,
            num_warps=_NUM_WARPS,
        )

    host_out = _host_out_for(dev)

    _finalize_kernel[(1,)](
        scratch,
        host_out,
        n_prog,
        MAXP=_MAX_PROGS,
        num_warps=_FIN_WARPS,
    )

    # The three folded scalars are in host-visible memory. A stream-scoped sync
    # fences the pinned write just as tightly as the device-wide call - both
    # kernels were enqueued on the caller's current stream - but its fixed exit
    # cost measured ~4.6 us against ~16.3 us for torch.gcu.synchronize(), and
    # it does not wait behind unrelated streams. Then derive scale / zero_point
    # in float64 on the host because GCU400 has no legal device-side fp64
    # libdevice calls.
    torch.gcu.current_stream().synchronize()
    fmin, fmax, nan_any = host_out.tolist()
    return _quant_params_from_extrema(float(fmin), float(fmax), float(nan_any), qmax)


# Module-level handle keeps the Library (and its kernels) alive for the
# process; the registration itself must never break the flag_gems import.
