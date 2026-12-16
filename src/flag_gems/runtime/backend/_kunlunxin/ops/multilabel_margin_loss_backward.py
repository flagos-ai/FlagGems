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
"""Triton ``multilabel_margin_loss_backward`` for the Kunlunxin XPU backend.

The generic kernel builds a 2-D (own class, other class) margin tile inside a
loop and reduces it there with ``tl.sum(..., axis=1/0)``.  On this device the
compiler rejects every form of that shape -- a loop-carried reduce trips
``TritonXPULegalize`` ("tensorShape.size() is not more than iterCount.size()",
surfacing as ``out of resource: uni_sram``), and the 2-D accumulator variants
trip the ``TritonXPUCoreTiling`` verifier first.  Every tile width (128 down to
16) and lane count (16 up to 256) was measured: none builds.

The kernels below keep the same math but invert the loop nest.  One program owns
a *group of ``_CHAIN_K`` consecutive classes* and its lanes stream over the class
axis of the other operand, so each iteration is one contiguous vector load and
the ``_CHAIN_K`` classes are ``_CHAIN_K`` scalar broadcasts into the same loaded
vector.  No reduce lives inside a loop; each chain reduces once in the epilogue.
That is the only shape this backend compiles for this operator, and it is also
the fast one: a 64-lane loop iteration costs one load latency, so the unrolled
chains amortise it.  The chains are generated as text because the Triton
frontend has no list/tuple accumulator.

Three launches:

* ``_mlml_target_length`` -- one program per row: the length of the active target
  prefix (the run of ``target`` before its first ``-1``).  Computed once per row
  rather than per class group, because every group would otherwise rescan the row.
* ``_mlml_membership`` -- per (row, class group): the multiplicity ``mult[c]`` of
  every class id in the active target prefix (``target`` up to the first ``-1``,
  duplicates kept).  ``is_target`` only says *whether* a class is active, so the
  counts the gradient weights both terms by have to be recovered from
  ``target``.
* ``_mlml_grad`` -- per (row, class group): one pass over the whole class axis
  yields both gradient terms of every owned class.

With ``A`` the active target prefix, ``NT`` the classes whose ``is_target`` entry
is zero and ``mult[a] = #{j in A : target[j] == a}``::

    g[a] = mult[a] * ( -#{d in NT : 1 - x[a] + x[d] > 0} )          # a in A
    g[d] +=  sum_{a in A} mult[a] * [1 - x[a] + x[d] > 0]           # d in NT

scaled by ``1/(C * n_mean)`` and by ``grad_output``.  Both margins are rounded to
the input element type before the ``> 0`` test, exactly like the native kernel,
so the hinge decisions match the native reference bit for bit.  Accumulation is
fp32 (this device has no fp64 storage, so the generic fp64 path is unreachable).

Rounding the margin needs care here.  This backend promotes half-precision
arithmetic to fp32, and ``v.to(tl.bfloat16)`` is a no-op on it -- an fp32
``8.03125`` stays ``8.03125`` instead of collapsing to the bf16 ``8.0`` -- so a
bf16 margin of ``1 - x[a] + x[d]`` keeps low bits the native kernel does not have
and near-tie hinges flip.  Every Triton cast spelling fails (plain, an explicit
``tl.bfloat16`` type argument, and ``fp_downcast_rounding="rtne"``); only a
store/reload of the cast value through a scratch buffer rounds, and that costs a
scratch tensor plus a memory round trip per lane.  ``_mlml_round_elem`` instead
rounds bit-level in fp32 (round-to-nearest-even on the significand), which
reproduces the bf16 conversion exactly and stays in registers.  Only the *first*
operation of each margin is rounded: the two summands are then element-type
values held exactly in fp32, so their sum is exact and a nonzero sum -- a
nonzero multiple of the smallest subnormal -- cannot round back to zero.
"""

import linecache
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.multilabel_margin_loss_backward import (
    _check_inputs,
    _strides2d,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Classes per program.  16 unrolled chains keep a program's live vectors at
# 16 x 3 x 64 floats, which the core register file holds; a 32-chain variant
# tripped the sram verifier.
_CHAIN_K = 16
# Lanes per load.  The lanes run over the class axis of the other operand, so
# this is also the load granularity; 64 is the smallest width that keeps a
# contiguous load efficient here.
_CHAIN_BLOCK = 64
# Widest single-vector prefix scan.  The scan lives in its own per-row kernel:
# folded into the membership kernel the wide scan vector plus the 16 chain
# accumulators overflow the sram verifier at C >= 65, on its own it compiles at
# every width probed (up to 4096).  Above this width the scan is chunked.
_MAX_PREFIX_BLOCK = 4096


def _membership_kernel_source(k):
    """Source of the K-chain membership kernel; the chains are unrolled text."""
    zeros = "\n".join(
        f"    cnt_{c} = tl.zeros((BLOCK,), dtype=tl.int32)" for c in range(k)
    )
    count = "\n".join(
        f"        cnt_{c} += tl.where(act & (ids == cid_{c}), 1, 0)" for c in range(k)
    )
    store = "\n".join(
        f"    tl.store(\n"
        f"        mult_ptr + row * C + cid_{c},\n"
        f"        tl.sum(cnt_{c}, axis=0),\n"
        f"        mask=first + {c} < C,\n"
        f"    )"
        for c in range(k)
    )
    ids = "\n".join(f"    cid_{c} = tl.minimum(first + {c}, C - 1)" for c in range(k))
    return f'''
@triton.jit
def _mlml_membership(
    target_ptr,
    tlen_ptr,
    mult_ptr,
    C,
    trs,
    tcs,
    class_groups,
    BLOCK: tl.constexpr,
):
    """One program per (row, group of {k} classes): multiplicity in the prefix.

    The active prefix is the run of ``target`` entries before the first ``-1``;
    its length comes from ``_mlml_target_length``.  Each of the {k} chains counts
    how often its class id occurs in that prefix -- masked-off positions can
    never equal a class offset, so they contribute nothing.  The counting loop
    carries {k} lane vectors and no reduce; every chain reduces once after the
    loop.  A class beyond ``C`` shares the last id but is never stored.
    """
    pid = tl.program_id(0)
    row = pid // class_groups
    group = pid - row * class_groups
    base = row * trs
    first = group * {k}
    stop = tl.load(tlen_ptr + row)
{ids}
{zeros}
    for s0 in range(0, stop, BLOCK):
        offs = s0 + tl.arange(0, BLOCK)
        act = offs < stop
        ids = tl.load(target_ptr + base + offs * tcs, mask=act, other=-2)
{count}
{store}
'''


@triton.jit
def _mlml_round_elem(v, ET: tl.constexpr):
    """Round an fp32 value to the input element type, still held in fp32.

    ``v.to(tl.bfloat16)`` does not round on this backend -- the value stays
    fp32 -- so the bf16 rounding is done bit-level: round-to-nearest-even on the
    fp32 significand (add the half-ulp bias plus the retained lsb, truncate the
    low 16 mantissa bits), which is exactly the bf16 conversion.  A NaN passes
    through unchanged.  ``tl.float16`` converts correctly, so it just casts.
    """
    if ET == tl.float16:
        return v.to(tl.float16).to(tl.float32)
    if ET != tl.bfloat16:
        return v
    u = v.to(tl.int32, bitcast=True)
    r = (u + 0x7FFF + ((u >> 16) & 1)) & -65536
    return tl.where(v == v, r.to(tl.float32, bitcast=True), v)


def _grad_kernel_source(k):
    """Source of the K-chain gradient kernel; the chains are unrolled text."""
    prologue = "\n".join(
        f"    cid_{c} = tl.minimum(first + {c}, C - 1)\n"
        f"    xo_{c} = tl.load(x_ptr + base + cid_{c} * scs)\n"
        f"    rno_{c} = _mlml_round_elem(1.0 - xo_{c}, x_ptr.dtype.element_ty)\n"
        f"    mo_{c} = tl.load(mult_ptr + row * C + cid_{c})\n"
        f"    nt_{c} = tl.load(it_ptr + ibase + cid_{c} * ics) == 0.0\n"
        f"    accp_{c} = tl.zeros((BLOCK,), dtype=tl.float32)\n"
        f"    accn_{c} = tl.zeros((BLOCK,), dtype=tl.float32)"
        for c in range(k)
    )
    body = "\n".join(
        # ``mp_c`` is the pair where the *other* class is the active target and
        # the owned class is the non-target partner (weighted by its
        # multiplicity); ``mn_c`` is the mirrored pair with the owned class as
        # the target.  ``ro`` is ``1 - x[other]`` and ``rno_c`` is
        # ``1 - x[own]``, each rounded to the input element type.
        #
        # Only that first operation of the margin needs its own rounding.  Both
        # summands are then element-type values held exactly in fp32, so their
        # sum is exact in fp32 and its sign survives the final element-type
        # rounding: a nonzero sum of two element-type values is a nonzero
        # multiple of the smallest subnormal, so it cannot round to zero.  The
        # rounding matters because this backend promotes half-precision
        # arithmetic to fp32, so a bare ``1 - x[a] + x[d]`` keeps the low bits
        # of ``1 - x[a]`` and flips near-tie hinge decisions (a bf16 margin of
        # 8.03125 has to collapse to 8.0 first).
        f"        mp_{c} = (ro + xo_{c}) > 0.0\n"
        f"        mn_{c} = (rno_{c} + xother) > 0.0\n"
        f"        accp_{c} += tl.where(oact & mp_{c}, omlt, 0.0)\n"
        f"        accn_{c} += tl.where(ont & mn_{c}, 1.0, 0.0)"
        for c in range(k)
    )
    epilogue = "\n".join(
        f"    gp_{c} = tl.where(nt_{c}, tl.sum(accp_{c}, axis=0), 0.0) - mo_{c}.to(\n"
        f"        tl.float32\n"
        f"    ) * tl.sum(accn_{c}, axis=0)\n"
        f"    tl.store(\n"
        f"        g_ptr + row * C + cid_{c},\n"
        f"        gp_{c} * weight,\n"
        f"        mask=first + {c} < C,\n"
        f"    )"
        for c in range(k)
    )
    return f'''
@triton.jit
def _mlml_grad(
    x_ptr,
    it_ptr,
    mult_ptr,
    go_ptr,
    g_ptr,
    C,
    srs,
    scs,
    irs,
    ics,
    gos,
    n_mean,
    class_groups,
    BLOCK: tl.constexpr,
):
    """One program per (row, group of {k} classes): d(loss)/dx of those classes.

    Both terms are sums over the *whole* class axis, so the other operand is
    streamed once: each of the {k} chains accumulates its own pair counts into
    its own lane vectors and reduces them once at the end.  A program writes
    only its own classes, so no cross-program accumulation is needed.
    """
    pid = tl.program_id(0)
    row = pid // class_groups
    group = pid - row * class_groups
    base = row * srs
    ibase = row * irs
    first = group * {k}
    factor = tl.load(go_ptr + row * gos).to(tl.float32)
    scale = 1.0 / (tl.full((), 1.0, dtype=tl.float32) * C * n_mean)
    weight = scale * factor
{prologue}
    for o0 in range(0, C, BLOCK):
        oo = o0 + tl.arange(0, BLOCK)
        oact = oo < C
        xother = tl.load(x_ptr + base + oo * scs, mask=oact, other=0.0)
        om = tl.load(mult_ptr + row * C + oo, mask=oact, other=0)
        oit = tl.load(it_ptr + ibase + oo * ics, mask=oact, other=1.0)
        omlt = om.to(tl.float32)
        ont = oact & (oit == 0.0)
        ro = _mlml_round_elem(1.0 - xother, x_ptr.dtype.element_ty)
{body}
{epilogue}
'''


def _load_generated_kernel(source, name):
    """Define a kernel from generated source text in this module's namespace.

    ``triton.jit`` reads the function source back through ``inspect``, which
    fails for code built with ``exec``; registering the text in ``linecache``
    under the pseudo file name used for ``compile`` gives it something to read.
    """
    filename = f"<generated {name}>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    exec(compile(source, filename, "exec"), globals())
    return libentry()(globals()[name])


@libentry()
@triton.jit
def _mlml_target_length(
    target_ptr,
    tlen_ptr,
    C,
    trs,
    tcs,
    BLOCK: tl.constexpr,
):
    """One program per row: index of the first ``-1``, or ``C`` when there is
    none -- the length of the active target prefix.

    A single vector covers the whole class axis, so this is one ``tl.min`` with
    no loop.  It stays a separate kernel because a runtime-loop scan of this
    width costs ~5-8 us per program on this device, and folding the vector into
    the membership kernel pushes that kernel's sram footprint over the verifier
    limit.
    """
    row = tl.program_id(0)
    base = row * trs
    offs = tl.arange(0, BLOCK)
    in_range = offs < C
    ids = tl.load(target_ptr + base + offs * tcs, mask=in_range, other=-1)
    stop = tl.min(tl.where(in_range & (ids < 0), offs, C), axis=0)
    tl.store(tlen_ptr + row, stop)


@libentry()
@triton.jit
def _mlml_target_length_looped(
    target_ptr,
    tlen_ptr,
    C,
    trs,
    tcs,
    BLOCK: tl.constexpr,
):
    """Chunked variant of `_mlml_target_length` for class axes wider than one
    vector.  Only the reduced scalar crosses the loop, never a lane vector."""
    row = tl.program_id(0)
    base = row * trs
    stop = C
    for s0 in range(0, C, BLOCK):
        offs = s0 + tl.arange(0, BLOCK)
        in_range = offs < C
        ids = tl.load(target_ptr + base + offs * tcs, mask=in_range, other=-1)
        block_stop = tl.min(tl.where(in_range & (ids < 0), offs, C), axis=0)
        stop = tl.where(block_stop < stop, block_stop, stop)
    tl.store(tlen_ptr + row, stop)


_mlml_membership = _load_generated_kernel(
    _membership_kernel_source(_CHAIN_K), "_mlml_membership"
)
_mlml_grad = _load_generated_kernel(_grad_kernel_source(_CHAIN_K), "_mlml_grad")


def multilabel_margin_loss_backward(
    grad_output: torch.Tensor,
    self: torch.Tensor,
    target: torch.Tensor,
    reduction: int,
    is_target: torch.Tensor,
):
    logger.debug("GEMS_KUNLUNXIN MULTILABEL_MARGIN_LOSS_BACKWARD")
    if isinstance(reduction, bool) or not isinstance(reduction, int):
        raise RuntimeError(
            "multilabel_margin_loss_backward: reduction must be an integer "
            "(0, 1 or 2)"
        )
    if reduction not in (0, 1, 2):
        # The native kernel maps every other integer to "sum".
        reduction = 2

    rows, n_classes = _check_inputs(grad_output, self, target, is_target)
    if rows == 0:
        return torch.empty_like(self)

    # grad_output holds one value per row only for reduction 0; the scalar
    # reductions use a single value.  A 1-D grad_output of any other length is
    # rejected rather than broadcast, like the native kernel.
    if reduction == 0 and grad_output.dim() >= 1 and grad_output.numel() != rows:
        raise RuntimeError(
            "multilabel_margin_loss_backward: grad_output must hold one value per "
            "row for reduction 0"
        )
    gos = grad_output.stride(0) if reduction == 0 and grad_output.dim() == 1 else 0

    srs, scs = _strides2d(self)
    trs, tcs = _strides2d(target)
    irs, ics = _strides2d(is_target)
    n_mean = rows if reduction == 1 else 1

    block = min(triton.next_power_of_2(n_classes), _CHAIN_BLOCK)
    prefix_block = min(triton.next_power_of_2(n_classes), _MAX_PREFIX_BLOCK)
    prefix_looped = n_classes > _MAX_PREFIX_BLOCK
    class_groups = triton.cdiv(n_classes, _CHAIN_K)

    with torch_device_fn.device(self.device):
        target_lengths = torch.empty((rows,), dtype=torch.int32, device=self.device)
        mult = torch.empty((rows, n_classes), dtype=torch.int32, device=self.device)
        grad_input = torch.empty(
            (rows, n_classes), dtype=self.dtype, device=self.device
        )
        # A tuple grid: a callable grid recompiles on every launch here.
        length_kernel = (
            _mlml_target_length_looped if prefix_looped else _mlml_target_length
        )
        length_kernel[(rows,)](
            target,
            target_lengths,
            n_classes,
            trs,
            tcs,
            BLOCK=prefix_block,
            num_warps=1,
        )
        _mlml_membership[(rows * class_groups,)](
            target,
            target_lengths,
            mult,
            n_classes,
            trs,
            tcs,
            class_groups,
            BLOCK=block,
            num_warps=1,
        )
        _mlml_grad[(rows * class_groups,)](
            self,
            is_target,
            mult,
            grad_output,
            grad_input,
            n_classes,
            srs,
            scs,
            irs,
            ics,
            gos,
            n_mean,
            class_groups,
            BLOCK=block,
            num_warps=1,
        )
    return grad_input.reshape(self.shape)
