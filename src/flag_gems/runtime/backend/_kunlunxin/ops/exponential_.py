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

"""FlagGems ``exponential_``: in-place exponential sampling with a counter-based
Triton PRNG.

Contract implemented (from the pinned FlagGems pytest suite):

* ``exponential_(x, lambd=1.0, *, generator=None)`` mutates ``x`` and returns the
  same tensor object (identical ``data_ptr``).
* With ``torch.is_grad_enabled()`` and ``x.requires_grad`` on a non-leaf tensor
  the call dispatches to an ``autograd.Function`` that marks ``x`` dirty and
  returns a zero gradient for ``x`` (matching ``aten::exponential_``).
  ``mark_dirty`` is illegal for a leaf, so leaves (and every no-grad call) take
  the raw in-place path plus an explicit version-counter bump.
* Samples come from a per-element 32-bit counter hash computed inside the
  kernel, so no framework RNG produces (or contributes to) the stored values.

Target notes (measured with focused diagnostics on the eval device):
``tl.log``/``tl.log2``/``tl.math.log`` all lower to the *natural* log on
flagtree 0.7.1 + KL3, so the natural log is used explicitly and never ``log2``.

Host path: the measured per-call cost of this op on the target is dominated by
host dispatch, so the contiguous in-place case reuses a pre-bound
``CompiledKernel`` launcher (``JITFunction.warmup`` + ``kernel[grid]``) instead
of re-entering the JIT binder/specialization machinery for every call.
"""

import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024
_GIDX = 10  # log2(_BLOCK)
_MASK = _BLOCK - 1
_NUM_WARPS = 2
_MAX_DIMS = 6
_RUNNER_CACHE_MAX = 128

_grad_enabled = torch.is_grad_enabled
# NB: torch._C._increment_version takes an *iterable* of tensors and bumps each
# element separately, so the public single-tensor helper is the correct one.
_increment_version = torch.autograd.graph.increment_version

_RUNNERS = {}
_RUNNERS_GET = _RUNNERS.get  # bound once: survives _RUNNERS.clear()
_SEED_STATE = 0x2545F491

# 32-bit finalizer constants (Pelle Evensen lowbias32): 2 multiplies per sample.
# (declared inside the kernels; kept here as documentation of the constants)


@triton.jit(do_not_specialize=["seed", "n_elem"])
def _exponential_flat(
    x_ptr,
    n_elem,
    seed,
    inv_lambd,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Contiguous 1-D fill: one un-masked or tail-masked store per program."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    # Pelle Evensen lowbias32 finalizer: 2 multiplies + 2 xor-shifts per sample
    h = (offs ^ seed).to(tl.uint32)
    h = h * 0x7FEB352D
    h = h ^ (h >> 15)
    h = h * 0x846CA68B
    h = h ^ (h >> 16)
    # v = 1-u is built exactly in the integer domain (complement of the hash) so
    # there is no fp32 cancellation at either end: v > 0 always, hence -log(v) is
    # finite, and the integer clamp keeps v <= 1-2^-24 so v never rounds up to
    # 1.0 (which would make the sample exactly 0 instead of a tiny positive).
    g = 0xFFFFFFFF - h
    g = tl.minimum(g, 0xFFFFFE00)
    v = (g.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    y = -tl.log(v) * inv_lambd

    # write-only stream: hint the cache that these lines have no reuse
    if EVEN:
        tl.store(x_ptr + offs, y, eviction_policy="evict_first")
    else:
        tl.store(x_ptr + offs, y, mask=offs < n_elem, eviction_policy="evict_first")


@triton.jit(do_not_specialize=["seed", "n_elem"])
def _exponential_strided(
    x_ptr,
    n_elem,
    seed,
    inv_lambd,
    S0: tl.constexpr,
    T0: tl.constexpr,
    S1: tl.constexpr,
    T1: tl.constexpr,
    S2: tl.constexpr,
    T2: tl.constexpr,
    S3: tl.constexpr,
    T3: tl.constexpr,
    S4: tl.constexpr,
    T4: tl.constexpr,
    S5: tl.constexpr,
    T5: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Non-contiguous fill: logical linear index decomposed into a physical address.

    Dims are collapsed (and padded) on the host so at most ``_MAX_DIMS`` remain;
    padded dims carry ``S=1, T=0`` and contribute nothing.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elem
    safe = tl.where(mask, offs, 0)

    rem = safe
    i5 = rem % S5
    rem = rem // S5
    i4 = rem % S4
    rem = rem // S4
    i3 = rem % S3
    rem = rem // S3
    i2 = rem % S2
    rem = rem // S2
    i1 = rem % S1
    rem = rem // S1
    i0 = rem
    phys = i0 * T0 + i1 * T1 + i2 * T2 + i3 * T3 + i4 * T4 + i5 * T5

    h = (safe ^ seed).to(tl.uint32)
    h = h * 0x7FEB352D
    h = h ^ (h >> 15)
    h = h * 0x846CA68B
    h = h ^ (h >> 16)
    g = 0xFFFFFFFF - h
    g = tl.minimum(g, 0xFFFFFE00)
    v = (g.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    y = -tl.log(v) * inv_lambd

    tl.store(x_ptr + phys, y, mask=mask)


def _next_seed(generator):
    """Per-call 32-bit seed from a monotone host LCG stably returned as int32."""
    global _SEED_STATE
    s = (_SEED_STATE * 1664525 + 1013904223) & 0xFFFFFFFF
    if generator is not None:
        try:
            s = (s ^ (int(generator.initial_seed()) & 0xFFFFFFFF)) & 0xFFFFFFFF
        except Exception:
            pass
    _SEED_STATE = s
    # keep the launch argument inside int32; the kernel reinterprets the bits
    return s - 0x100000000 if s >= 0x80000000 else s


def _scale(lambd):
    lambd = float(lambd)
    if lambd == 0.0:
        return math.inf
    return 1.0 / lambd


def _collapse(x):
    """Collapse adjacent dims that are stride-compatible, drop size-1 dims."""
    dims = [(s, t) for s, t in zip(x.shape, x.stride()) if s != 1]
    if not dims:
        return []
    out = [dims[0]]
    for s, t in dims[1:]:
        ps, pt = out[-1]
        if pt == t * s:
            out[-1] = (ps * s, t)
        else:
            out.append((s, t))
    return out


def _make_runner(x, n, even, seed, inv):
    """Pre-bind a launcher for this (dtype, EVEN, n) contiguous shape."""
    grid = ((n + _MASK) >> _GIDX, 1, 1)
    try:
        compiled = _exponential_flat.warmup(
            x,
            n,
            seed,
            inv,
            EVEN=even,
            BLOCK=_BLOCK,
            num_warps=_NUM_WARPS,
            grid=(1,),
        )
        runner = compiled[grid]
    except Exception:
        # Portable fallback: ordinary JIT launch path.
        grid1 = (grid[0],)

        def runner(xx, nn, ss, ii):
            _exponential_flat[grid1](
                xx, nn, ss, ii, EVEN=even, BLOCK=_BLOCK, num_warps=_NUM_WARPS
            )

    if len(_RUNNERS) > _RUNNER_CACHE_MAX:
        _RUNNERS.clear()
    _RUNNERS[(x.dtype, even, n)] = runner
    return runner


def _launch_contig(x, n, seed, inv):
    even = not (n & _MASK)
    runner = _RUNNERS.get((x.dtype, even, n))
    if runner is None:
        runner = _make_runner(x, n, even, seed, inv)
    runner(x, n, seed, inv)


def _launch_strided(x, n, seed, inv):
    flat = []
    for s, t in _collapse(x):
        if t == 0:
            raise RuntimeError(
                "unsupported operation: more than one element of the written-to "
                "tensor refers to a single memory location. Please clone() the "
                "tensor before performing the operation."
            )
        flat.append((s, t))
    if len(flat) > _MAX_DIMS:
        raise RuntimeError(
            "exponential_ Triton backend supports at most "
            f"{_MAX_DIMS} non-collapsible dims, got {len(flat)}"
        )
    while len(flat) < _MAX_DIMS:
        flat.append((1, 0))
    args = []
    for s, t in flat:
        args.append(s)
        args.append(t)
    grid = ((n + _MASK) >> _GIDX,)
    _exponential_strided[grid](
        x,
        n,
        seed,
        inv,
        *args,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )


def _fill_(x, lambd, generator):
    n = x.numel()
    if n == 0:
        return
    seed = _next_seed(generator)
    inv = _scale(lambd)
    if x.is_contiguous():
        _launch_contig(x, n, seed, inv)
    else:
        _launch_strided(x, n, seed, inv)


def _zero_grad(grad):
    """Zero gradient of a random sample: a plain zero-fill, as in native.

    ``exponential_`` only re-randomises its input, so the derivative is zero.
    Producing that zero with the sampling kernel (hash + log per element) made
    the backward pass as expensive as a full draw; a zero-fill has the same
    shape/dtype/device and matches the native backward's cost class.
    """
    return torch.zeros_like(grad)


class _ExponentialInplace(torch.autograd.Function):
    """Matches aten::exponential_: mutates in place, zero grad for the input."""

    @staticmethod
    def forward(ctx, x, lambd, generator):
        _fill_(x, lambd, generator)
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return _zero_grad(grad), None, None


def run(self, lambd=1.0, generator=None):
    global _SEED_STATE
    x = self
    if x.requires_grad:
        # ``mark_dirty`` is illegal for a leaf that requires grad, so leaves (and
        # every no-grad call) take the raw in-place path with an explicit bump.
        if _grad_enabled() and not x.is_leaf:
            return _ExponentialInplace.apply(x, lambd, generator)
    elif not x.is_floating_point():
        raise RuntimeError(f"exponential_ is not implemented for '{x.dtype}' tensors")

    n = x.numel()
    if n:
        # monotone host LCG: one seed per call, kept inside int32 for the launch
        s = (_SEED_STATE * 1664525 + 1013904223) & 0xFFFFFFFF
        if generator is not None:
            try:
                s = (s ^ (int(generator.initial_seed()) & 0xFFFFFFFF)) & 0xFFFFFFFF
            except Exception:
                pass
        _SEED_STATE = s
        seed = s - 0x100000000 if s >= 0x80000000 else s
        if type(lambd) is float:
            inv = 1.0 / lambd if lambd else math.inf
        else:
            inv = _scale(lambd)
        if x.is_contiguous():
            even = not (n & _MASK)
            runner = _RUNNERS_GET((x.dtype, even, n))
            if runner is None:
                runner = _make_runner(x, n, even, seed, inv)
            runner(x, n, seed, inv)
        else:
            _launch_strided(x, n, seed, inv)
    _increment_version(x)
    return x


def exponential_(x, lambd: float = 1.0, *, generator=None):
    """In-place exponential sampling; see the module docstring for the contract."""
    logger.debug("GEMS_KUNLUNXIN EXPONENTIAL_")
    return run(x, lambd, generator)
