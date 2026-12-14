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
import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)
rsqrt = tl_extra_shim.rsqrt

# NOTE: ``TRITONXPU_OTHER_SIM`` / ``TRITONXPU_STORE_MASK_SIM`` are **process
# wide compiler switches**.  They must be scoped to this kernel's launch (see
# ``group_norm_backward``) and never set at import: enabling them globally
# changes the codegen of *other* operators compiled afterwards and silently
# breaks ``split_copy``'s masked stores.


@libentry()
@triton.jit(do_not_specialize=["eps"])
def group_norm_reduce_kernel(
    X,
    Mean,
    Rstd,
    MeanOut,
    RstdOut,
    group_size,
    HW,
    eps,
    BLOCK_HW_SIZE: tl.constexpr,
    WRITE_OUT: tl.constexpr,
):
    pid = ext.program_id(0)
    num_elements = group_size * HW
    base = pid * num_elements

    sum_acc = tl.zeros([BLOCK_HW_SIZE], dtype=tl.float32)
    sumsq_acc = tl.zeros([BLOCK_HW_SIZE], dtype=tl.float32)
    for off in range(0, num_elements, BLOCK_HW_SIZE):
        idx = off + tl.arange(0, BLOCK_HW_SIZE)
        m = idx < num_elements
        x = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
        sum_acc += x
        sumsq_acc += x * x

    mean = tl.sum(sum_acc) / num_elements
    var = tl.sum(sumsq_acc) / num_elements - mean * mean
    rstd = rsqrt(var + eps)
    # Mean/Rstd are the fp32 SCRATCH the normalize kernel reloads at full
    # precision. When the input is fp16/bf16 the returned mean/rstd must be in
    # the input dtype, so we ALSO write MeanOut/RstdOut here (auto-cast on
    # store). That avoids two extra `.to(dtype)` copy kernels after the launch
    # -- on the XPU those dispatch to a gems copy op (~0.085ms launch each),
    # which was the ~0.19ms fp16/bf16 latency floor. For fp32 the scratch IS
    # the output tensor (same dtype), so WRITE_OUT is False and we skip the
    # redundant second store.
    tl.store(Mean + pid, mean)
    tl.store(Rstd + pid, rstd)
    if WRITE_OUT:
        tl.store(MeanOut + pid, mean)
        tl.store(RstdOut + pid, rstd)


@libentry()
@triton.jit
def group_norm_normalize_kernel(
    X,
    Y,
    W,
    B,
    Mean,
    Rstd,
    group_size,
    HW,
    num_groups,
    GROUP_SIZE: tl.constexpr,
    BLOCK_HW_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    group = pid % num_groups
    base = pid * (group_size * HW)
    ch_base = group * group_size

    mean = tl.load(Mean + pid).to(tl.float32)
    rstd = tl.load(Rstd + pid).to(tl.float32)

    for c in range(0, GROUP_SIZE):
        cbase = base + c * HW
        if W is None:
            weight = 1.0
        else:
            weight = tl.load(W + ch_base + c).to(tl.float32)
        if B is None:
            bias = 0.0
        else:
            bias = tl.load(B + ch_base + c).to(tl.float32)
        for off in range(0, HW, BLOCK_HW_SIZE):
            idx = off + tl.arange(0, BLOCK_HW_SIZE)
            m = idx < HW
            x = tl.load(X + cbase + idx, mask=m, other=0.0).to(tl.float32)
            y = (x - mean) * rstd * weight + bias
            tl.store(Y + cbase + idx, y, mask=m)


@libentry()
@triton.jit
def group_norm_backward_kernel(
    grad_y,
    X,
    W,
    Mean,
    Rstd,
    num_groups,
    group_size,
    grad_x,
    C,
    HW,
    GROUP_SIZE: tl.constexpr,
    BLOCK_HW_SIZE: tl.constexpr,
    AFFINE_STORE: tl.constexpr,
    NEED_MASK: tl.constexpr,
    PARTIALS: tl.constexpr,
    PDW,
    PDB,
):
    # One program per (n, group); the group is `group_size` channels x HW
    # CONTIGUOUS elements. The reduction is a FLAT 1D per-channel loop over
    # bounded BLOCK_HW_SIZE chunks (GROUP_SIZE is constexpr so the channel
    # loop unrolls statically) with a SCALAR weight per channel -- no 2D
    # [G, HW] tiles. The old 2D form had two XPU pathologies: tiles >= 2x8192
    # hit UNREACHABLE at TritonXPU/Transforms/Legalize.cpp:201 (uni_sram) or
    # silently dropped tl.sum lanes past 8192, and tiles with heavily masked
    # lanes (HxW=4098 -> tail chunk with 2/2048 valid) cost ~90ms of
    # masked-memory-path time. Same structure as native_group_norm_kernel,
    # which is the proven-fast shape on this backend.
    pid = ext.program_id(0)
    group = pid % num_groups
    num_elements = group_size * HW
    base = pid * num_elements
    ch_base = group * group_size

    rstd = tl.load(Rstd + pid).to(tl.float32)
    mean = tl.load(Mean + pid).to(tl.float32)

    part2 = tl.zeros([BLOCK_HW_SIZE], dtype=tl.float32)
    part3 = tl.zeros([BLOCK_HW_SIZE], dtype=tl.float32)
    if not NEED_MASK and AFFINE_STORE:
        # BLOCK_HW_SIZE divides HW and GROUP_SIZE == 1, so the predicates would
        # all be true while still forcing the masked memory path; dropping them
        # keeps the unmasked store path.
        # GROUP_SIZE > 1 has to keep the masked/`tl.where` form: an unmasked
        # affine store miscompiles there (see the note in the masked branch).
        for c in range(0, GROUP_SIZE):
            cbase = base + c * HW
            if W is None:
                weight = 1.0
            else:
                weight = tl.load(W + ch_base + c).to(tl.float32)
            for off in range(0, HW, BLOCK_HW_SIZE):
                idx = off + tl.arange(0, BLOCK_HW_SIZE)
                dy = tl.load(grad_y + cbase + idx).to(tl.float32)
                x = tl.load(X + cbase + idx).to(tl.float32)
                x_hat = rstd * (x - mean)
                if PARTIALS:
                    # GROUP_SIZE == 1 here, so the single channel weight is a
                    # scalar that factors out of both group sums: accumulate the
                    # weight-free partials, which are exactly the per-(n, c)
                    # dW/dB contributions the bias kernel would otherwise
                    # recompute from a second full pass over dY and X.
                    part2 += dy
                    part3 += dy * x_hat
                else:
                    dx_hat = weight * dy
                    part2 += dx_hat
                    part3 += dx_hat * x_hat
    else:
        for c in range(0, GROUP_SIZE):
            cbase = base + c * HW
            if W is None:
                weight = 1.0
            else:
                weight = tl.load(W + ch_base + c).to(tl.float32)
            for off in range(0, HW, BLOCK_HW_SIZE):
                idx = off + tl.arange(0, BLOCK_HW_SIZE)
                m = idx < HW
                dy = tl.load(grad_y + cbase + idx, mask=m, other=0.0).to(tl.float32)
                x = tl.load(X + cbase + idx, mask=m, other=0.0).to(tl.float32)
                x_hat = rstd * (x - mean)
                if PARTIALS:
                    part2 += dy
                    part3 += dy * x_hat
                else:
                    dx_hat = weight * dy
                    part2 += dx_hat
                    part3 += dx_hat * x_hat

    if PARTIALS:
        # dW[c] = sum_n sum_hw dY * rstd * (x - mean)  and  dB[c] = sum_n sum_hw dY
        p_db = tl.sum(part2)
        p_dw = tl.sum(part3)
        tl.store(PDW + pid, p_dw)
        tl.store(PDB + pid, p_db)
        dx_2 = tl.load(W + ch_base).to(tl.float32) * p_db
        dx_3 = tl.load(W + ch_base).to(tl.float32) * p_dw
    else:
        dx_2 = tl.sum(part2)
        dx_3 = tl.sum(part3)

    if not NEED_MASK and AFFINE_STORE:
        for c in range(0, GROUP_SIZE):
            cbase = base + c * HW
            if W is None:
                weight = 1.0
            else:
                weight = tl.load(W + ch_base + c).to(tl.float32)
            for off in range(0, HW, BLOCK_HW_SIZE):
                idx = off + tl.arange(0, BLOCK_HW_SIZE)
                dy = tl.load(grad_y + cbase + idx).to(tl.float32)
                x = tl.load(X + cbase + idx).to(tl.float32)
                x_hat = rstd * (x - mean)
                dx_hat = weight * dy
                dx = rstd * (dx_hat - (dx_2 + x_hat * dx_3) / num_elements)
                tl.store(grad_x + cbase + idx, dx)
        return

    for c in range(0, GROUP_SIZE):
        cbase = base + c * HW
        if W is None:
            weight = 1.0
        else:
            weight = tl.load(W + ch_base + c).to(tl.float32)
        for off in range(0, HW, BLOCK_HW_SIZE):
            idx = off + tl.arange(0, BLOCK_HW_SIZE)
            m = idx < HW
            dy = tl.load(grad_y + cbase + idx, mask=m, other=0.0).to(tl.float32)
            x = tl.load(X + cbase + idx, mask=m, other=0.0).to(tl.float32)
            x_hat = rstd * (x - mean)
            dx_hat = weight * dy
            dx = rstd * (dx_hat - (dx_2 + x_hat * dx_3) / num_elements)
            if AFFINE_STORE:
                # Affine destination + mask: keeps the vectorized store path.
                # The previous `tl.where(m, cbase + idx, -1)` made the offset
                # data-dependent, which forces a per-lane scatter.
                tl.store(grad_x + cbase + idx, dx, m)
            else:
                # Data-dependent offset.  This is the only form the backend
                # compiles once GROUP_SIZE > 1 (the vectorizer hits a
                # `triton_xpu.vmacf` cluster-operand bug otherwise), and a
                # plain affine store without the mask silently drops lanes on
                # a partial tail chunk.
                grad_x_ptr = tl.where(m, cbase + idx, -1)
                tl.store(grad_x + grad_x_ptr, dx, m)


# ---------------------------------------------------------------------------
# group_size == 1 fast paths
# ---------------------------------------------------------------------------
# All three benchmark shapes (and the ``group == C`` accuracy case) land on
# ``group_size == 1``: every (n, group) is exactly one contiguous channel plane
# of HxW elements.  The generic kernel above launches one program per (n, group)
# row, which on this backend is the *worst* possible shape for the small cases:
#   * a tile-level ``tl.sum`` is a cross-core tree + barrier whose cost is
#     independent of the tile width, so 2 sums per row x (N*group) rows is pure
#     overhead once the row itself is only a few hundred elements;
#   * the layout pass spreads the LAST tile dimension over the 64 cores, so a
#     [B] tile gives each core only B/64 contiguous lanes (a [256] row -> 4
#     lanes/core), while every program also carries its own launch cost.
# Both are fixed by choosing the program count and the tile shape per shape:
#   "flat" narrow HxW: R whole rows in one FLAT [R*HxW] tile per program, so the
#          per-core span is BLOCK/64 rather than HxW/64.
#   "pack" N == 1: RC channels per program in one [RC, HxW] tile, so one reduce
#          produces RC sums and dW/dB need no cross-program reduction at all.
#   "chan" wide HxW: one program per channel over all N rows, 1-D tiles as wide
#          as the 32 KB SRAM budget allows (16384 lanes for 2-byte dtypes, 8192
#          for 4-byte); the dW/dB reduction over N stays inside the program.
# Every path keeps the "affine store, no predicate" form (see AFFINE_STORE) and
# is only reachable for group_size == 1, i.e. it never hits the `vmacf` cluster
# operand bug the masked GROUP_SIZE > 1 path exists for.


# Every group_size == 1 path below uses the same algebra, written so the per-lane
# op count is minimal on a backend where the *math* (not the bytes) is the wall
# for the small shapes. With ``xh = rstd * (x - mean)``:
#   s2 = sum(dy)                    s3 = sum(dy * xh) = rstd*(sum(dy*x) - mean*s2)
#   dx = rstd*(w*dy - (w*s2 + xh*w*s3)/HW)
#      = A*dy - G2*x + (G2*mean - G*s2)      with A = w*rstd, G = A/HW,
#                                            G2 = G*s3*rstd
# i.e. one reduction pair over ``dy`` / ``dy*x`` (2 ops per lane) and a
# three-term affine grad-input pass (4 ops per lane), with every other quantity a
# per-channel scalar.


@libentry()
@triton.jit
def group_norm_backward_flat_kernel(
    grad_y,
    X,
    W,
    Means,
    Rstds,
    grad_x,
    PDW,
    PDB,
    C: tl.constexpr,
    HW: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """group_size == 1, narrow HxW: R whole rows of ONE flat tile per program.

    A tile shaped [HW] gives each of the 64 cores only HW/64 contiguous lanes
    (HW=256 -> 4 lanes = 8 B), and the cost is per *tile memory op*, not per
    byte. So the tile is a FLAT [BLOCK] span covering R = BLOCK//HW
    whole rows (every (n, group) row is contiguous when group_size == 1, the
    tensor is just [N*C, HW]), HW is constexpr so ``lanes // HW`` is a shift, and:
      * the per-row sums are recovered in-tile with one-hot ``tl.where`` reduces
        (the marginal cost of extra reduces is small);
      * the grad-input pass is ONE flat unmasked store of the whole tile.
    R == 1 degenerates to a plain per-row kernel and skips all the masking.
    """
    pid = ext.program_id(0)
    base = pid * BLOCK
    lanes = tl.arange(0, BLOCK)
    dy = tl.load(grad_y + base + lanes).to(tl.float32)
    x = tl.load(X + base + lanes).to(tl.float32)
    if R == 1:
        mean = tl.load(Means + pid).to(tl.float32)
        rstd = tl.load(Rstds + pid).to(tl.float32)
        w = 1.0 if W is None else tl.load(W + pid % C).to(tl.float32)
        s2 = tl.sum(dy)
        s3 = rstd * (tl.sum(dy * x) - mean * s2)
        ga = w * rstd
        gg = ga * (1.0 / HW)
        g2 = gg * s3 * rstd
        tl.store(grad_x + base + lanes, ga * dy - g2 * x + (g2 * mean - gg * s2))
        if PDW is not None:
            tl.store(PDW + pid, s3)
            tl.store(PDB + pid, s2)
    else:
        ridx = lanes // HW
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for j in tl.static_range(R):
            m = ridx == j
            row = pid * R + j
            mean = tl.load(Means + row).to(tl.float32)
            rstd = tl.load(Rstds + row).to(tl.float32)
            w = 1.0 if W is None else tl.load(W + row % C).to(tl.float32)
            s2 = tl.sum(tl.where(m, dy, 0.0))
            s3 = rstd * (tl.sum(tl.where(m, dy * x, 0.0)) - mean * s2)
            ga = w * rstd
            gg = ga * (1.0 / HW)
            g2 = gg * s3 * rstd
            acc = tl.where(m, ga * dy - g2 * x + (g2 * mean - gg * s2), acc)
            if PDW is not None:
                tl.store(PDW + row, s3)
                tl.store(PDB + row, s2)
        tl.store(grad_x + base + lanes, acc)


@libentry()
@triton.jit
def group_norm_backward_pack_kernel(
    grad_y,
    X,
    W,
    Means,
    Rstds,
    grad_x,
    dW,
    dB,
    C: tl.constexpr,
    HW: tl.constexpr,
    RC: tl.constexpr,
):
    """group_size == 1 and N == 1: RC channels per program, tile [RC, HW].

    With N == 1 the two group sums *are* dW/dB, so this kernel needs neither a
    partials buffer nor a second launch. The whole row is loaded once and reused
    for grad-input (2 reads + 1 write instead of 4 reads + 1 write).
    """
    pid = ext.program_id(0)
    ch = pid * RC + tl.arange(0, RC)
    base = ch * HW
    mean = tl.load(Means + ch).to(tl.float32)
    rstd = tl.load(Rstds + ch).to(tl.float32)
    if W is None:
        w = tl.full([RC], 1.0, dtype=tl.float32)
    else:
        w = tl.load(W + ch).to(tl.float32)
    hw = tl.arange(0, HW)
    p = base[:, None] + hw[None, :]
    dy = tl.load(grad_y + p).to(tl.float32)
    x = tl.load(X + p).to(tl.float32)
    s2 = tl.sum(dy, axis=1)
    s3 = rstd * (tl.sum(dy * x, axis=1) - mean * s2)
    ga = w * rstd
    gg = ga * (1.0 / HW)
    g2 = gg * s3 * rstd
    dx = ga[:, None] * dy - g2[:, None] * x + (g2 * mean - gg * s2)[:, None]
    tl.store(grad_x + p, dx)
    if dW is not None:
        tl.store(dW + ch, s3)
    if dB is not None:
        tl.store(dB + ch, s2)


@libentry()
@triton.jit
def group_norm_backward_chan_kernel(
    grad_y,
    X,
    W,
    Means,
    Rstds,
    grad_x,
    dW,
    dB,
    N: tl.constexpr,
    C: tl.constexpr,
    HW: tl.constexpr,
    BLOCK_HW: tl.constexpr,
    NCHUNK: tl.constexpr,
    ONEPASS: tl.constexpr,
):
    """group_size == 1, wide HxW: one program per channel, all N rows.

    Holding all N rows in one program keeps the dW/dB reduction local, so the
    whole operator is a single launch. BLOCK_HW is picked so the tile stays
    inside the 32 KB SRAM budget, i.e. as wide as the backend tolerates --
    throughput here scales with lanes/core.
    """
    pid = ext.program_id(0)
    hw = tl.arange(0, BLOCK_HW)
    if W is None:
        w = 1.0
    else:
        w = tl.load(W + pid).to(tl.float32)
    dw_acc = 0.0
    db_acc = 0.0
    for n in tl.static_range(N):
        base = (n * C + pid) * HW
        off_base = n * C + pid
        mean = tl.load(Means + off_base).to(tl.float32)
        rstd = tl.load(Rstds + off_base).to(tl.float32)
        if ONEPASS:
            # The whole row is one tile: keep dY/x in registers across the two
            # sums and serve the grad-input pass from them (2 reads + 1 write).
            dy = tl.load(grad_y + base + hw).to(tl.float32)
            x = tl.load(X + base + hw).to(tl.float32)
            s2 = tl.sum(dy)
            s3 = rstd * (tl.sum(dy * x) - mean * s2)
            dw_acc += s3
            db_acc += s2
            ga = w * rstd
            gg = ga * (1.0 / HW)
            g2 = gg * s3 * rstd
            tl.store(grad_x + base + hw, ga * dy - g2 * x + (g2 * mean - gg * s2))
        else:
            a2 = tl.zeros([BLOCK_HW], dtype=tl.float32)
            a3 = tl.zeros([BLOCK_HW], dtype=tl.float32)
            for k in tl.static_range(NCHUNK):
                off = k * BLOCK_HW + hw
                dy = tl.load(grad_y + base + off).to(tl.float32)
                x = tl.load(X + base + off).to(tl.float32)
                a2 += dy
                a3 += dy * x
            s2 = tl.sum(a2)
            s3 = rstd * (tl.sum(a3) - mean * s2)
            dw_acc += s3
            db_acc += s2
            ga = w * rstd
            gg = ga * (1.0 / HW)
            g2 = gg * s3 * rstd
            gk = g2 * mean - gg * s2
            for k in tl.static_range(NCHUNK):
                off = k * BLOCK_HW + hw
                dy = tl.load(grad_y + base + off).to(tl.float32)
                x = tl.load(X + base + off).to(tl.float32)
                tl.store(grad_x + base + off, ga * dy - g2 * x + gk)
    if dW is not None:
        tl.store(dW + pid, dw_acc)
    if dB is not None:
        tl.store(dB + pid, db_acc)


# Cached dispatch decision; the plan only depends on the shape and the element
# size, and recomputing it costs more than the launch for the tiny cases.
_GROUP1_PLANS = {}


def _group1_plan(N, C, HW, itemsize):
    """Pick the group_size == 1 kernel config, or ``(None, None)`` to fall back.

    Only shapes we have measured to be *correct* are routed here; anything else
    keeps the generic kernel. HxW must be a power of two so the tile covers the
    row exactly (no predicate, and `off // HW` free of divisions).
    """
    key = (N, C, HW, itemsize)
    plan = _GROUP1_PLANS.get(key)
    if plan is None:
        plan = (None, None)
        rows = N * C
        if N > 0 and C > 0 and HW >= 1 and (HW & (HW - 1)) == 0:
            if N == 1 and HW in (512, 1024) and C % 2 == 0:
                # [RC, HW] tile of at most 4096 lanes keeps the 2-D last-axis
                # reduce inside the window this backend compiles correctly.
                rc = 4096 // HW
                while rc > 1 and C % rc:
                    rc //= 2
                if rc >= 2:
                    plan = ("pack", (rc, HW))
            if plan[0] is None and 8 <= HW <= 256:
                # Narrow rows: 4+ rows per flat tile, see the kernel docstring.
                # R is capped so the unrolled row loop stays small; the row count
                # is halved until it divides so the last program is never partial.
                # HxW < 8 is left to the generic kernel: tiles that narrow are
                # where this backend silently drops lanes.
                r = min(rows, 32, max(4, 1024 // HW))
                while r > 1 and rows % r:
                    r //= 2
                if r * HW <= 32768 // itemsize:
                    plan = ("flat", (r, r * HW))
            if plan[0] is None and N <= 8:
                lanes = 32768 // itemsize  # 32 KB budget for one tile
                blk = 1 << (min(HW, lanes).bit_length() - 1)
                if blk >= 64:
                    plan = ("chan", (blk, HW // blk, HW // blk == 1))
        _GROUP1_PLANS[key] = plan
    return plan


def _group1_backward(grad_out, input, mean, rstd, weight, N, C, HxW, output_mask):
    """group_size == 1 dispatch; returns None when no fast plan applies."""
    kind, params = _group1_plan(N, C, HxW, input.element_size())
    if kind is None:
        return None
    want_dw = bool(output_mask[1])
    want_db = bool(output_mask[2])
    grad_inp = torch.empty_like(input)
    weight_grad = torch.empty_like(weight) if want_dw else None
    bias_grad = torch.empty_like(weight) if want_db else None
    with torch_device_fn.device(input.device):
        if kind == "pack":
            rc, block = params
            group_norm_backward_pack_kernel[(C // rc,)](
                grad_out,
                input,
                weight,
                mean,
                rstd,
                grad_inp,
                weight_grad,
                bias_grad,
                C=C,
                HW=HxW,
                RC=rc,
                isCloseUnrollControl=True,
            )
        elif kind == "chan":
            block, nchunk, onepass = params
            group_norm_backward_chan_kernel[(C,)](
                grad_out,
                input,
                weight,
                mean,
                rstd,
                grad_inp,
                weight_grad,
                bias_grad,
                N=N,
                C=C,
                HW=HxW,
                BLOCK_HW=block,
                NCHUNK=nchunk,
                ONEPASS=onepass,
                isCloseUnrollControl=True,
            )
        else:
            r, block = params
            if not (want_dw or want_db):
                pdw = pdb = None
            else:
                pdw = torch.empty(N * C, dtype=torch.float32, device=input.device)
                pdb = torch.empty(N * C, dtype=torch.float32, device=input.device)
            group_norm_backward_flat_kernel[(N * C // r,)](
                grad_out,
                input,
                weight,
                mean,
                rstd,
                grad_inp,
                pdw,
                pdb,
                C=C,
                HW=HxW,
                R=r,
                BLOCK=block,
                isCloseUnrollControl=True,
            )
            if want_dw or want_db:
                blk_n = triton.next_power_of_2(N)
                weight_bias_partials_reduce_kernel[(C,)](
                    pdw,
                    pdb,
                    weight_grad,
                    bias_grad,
                    N,
                    C,
                    BLOCK_N=blk_n,
                    NEED_MASK=N != blk_n,
                    isCloseUnrollControl=True,
                )
    return grad_inp, weight_grad, bias_grad


@libentry()
@triton.jit
def weight_bias_backward_kernel(
    dY,
    X,
    Mean,
    Rstd,
    dW,
    dB,
    num_groups,
    group_size,
    N,
    C,
    HW,
    BLOCK_N: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid = ext.program_id(0)
    group = pid // group_size
    n_offset = tl.arange(0, BLOCK_N)
    hw_offset = tl.arange(0, BLOCK_HW)
    mr_mask = n_offset < N

    mean_ptr = Mean + group + n_offset * num_groups
    rstd_ptr = Rstd + group + n_offset * num_groups

    mean = tl.load(mean_ptr, mask=mr_mask, other=0.0).to(tl.float32)[:, None]
    rstd = tl.load(rstd_ptr, mask=mr_mask, other=0.0).to(tl.float32)[:, None]

    # Loop over HW in BLOCK_HW chunks: the accumulator tiles stay bounded at
    # BLOCK_N x BLOCK_HW (<= 4096 elements). Without the loop, HxW=4098/16384
    # materialized 16x8192 / 16x16384 tiles -> uni_sram / slow, and the final
    # tl.sum exceeded the 8192-lane safe point (silently dropped lanes).
    dw_acc = tl.zeros([BLOCK_N, BLOCK_HW], dtype=tl.float32)
    db_acc = tl.zeros([BLOCK_N, BLOCK_HW], dtype=tl.float32)
    for off in range(0, HW, BLOCK_HW):
        hw_off = off + hw_offset
        xy_mask = n_offset[:, None] < N and hw_off[None, :] < HW

        dY_ptr = dY + pid * HW + n_offset[:, None] * C * HW + hw_off[None, :]
        x_ptr = X + pid * HW + n_offset[:, None] * C * HW + hw_off[None, :]

        grad_y = tl.load(dY_ptr, mask=xy_mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr, mask=xy_mask, other=0.0)
        x_f32 = x.to(tl.float32)
        dw_acc += (x_f32 - mean) * rstd * grad_y
        db_acc += grad_y

    if dW is not None:
        dw = tl.sum(dw_acc)
        tl.store(dW + pid, dw)
    if dB is not None:
        db = tl.sum(db_acc)
        tl.store(dB + pid, db)


@libentry()
@triton.jit
def weight_bias_partials_reduce_kernel(
    PDW,
    PDB,
    dW,
    dB,
    N,
    C,
    BLOCK_N: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    """Collapse the per-(n, c) dW/dB partials the grad-input kernel wrote.

    With ``group_size == 1`` the grad-input kernel already has every
    ``dY[n, c, hw]`` and ``x_hat[n, c, hw]`` in registers, so the two group sums
    it needs are *also* the per-(n, c) contributions to dW and dB.  Writing them
    out costs two scalar stores and removes the old second kernel's full re-read
    of dY and X.
    """
    c = tl.program_id(0)
    n = tl.arange(0, BLOCK_N)
    if NEED_MASK:
        m = n < N
        dw = tl.load(PDW + n * C + c, mask=m, other=0.0)
        db = tl.load(PDB + n * C + c, mask=m, other=0.0)
    else:
        dw = tl.load(PDW + n * C + c)
        db = tl.load(PDB + n * C + c)
    if dW is not None:
        tl.store(dW + c, tl.sum(dw))
    if dB is not None:
        tl.store(dB + c, tl.sum(db))


@libentry()
@triton.jit
def weight_bias_backward_kernel_loop(
    dY,
    X,
    Mean,
    Rstd,
    dW,
    dB,
    num_groups,
    group_size,
    N,
    C,
    HW,
    BLOCK_N: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid = ext.program_id(0)
    group = pid // group_size

    grad_y_tile = tl.zeros((BLOCK_N, BLOCK_HW), dtype=tl.float32)  # grad_y_tile
    dw_tile = tl.zeros((BLOCK_N, BLOCK_HW), dtype=tl.float32)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)

        mean_ptr = Mean + group + n_offset * num_groups
        rstd_ptr = Rstd + group + n_offset * num_groups
        mr_mask = n_offset < N
        mean = tl.load(mean_ptr, mask=mr_mask, other=0.0).to(tl.float32)[:, None]
        rstd = tl.load(rstd_ptr, mask=mr_mask, other=0.0).to(tl.float32)[:, None]

        for start_hw in range(0, HW, BLOCK_HW):
            hw_offset = start_hw + tl.arange(0, BLOCK_HW)
            xy_mask = n_offset[:, None] < N and hw_offset[None, :] < HW
            dY_ptr = dY + pid * HW + n_offset[:, None] * C * HW + hw_offset[None, :]
            grad_y = tl.load(dY_ptr, mask=xy_mask, other=0.0).to(tl.float32)
            grad_y_tile += grad_y

            x_ptr = X + pid * HW + n_offset[:, None] * C * HW + hw_offset[None, :]
            x = tl.load(x_ptr, mask=xy_mask, other=0.0)
            x_f32 = x.to(tl.float32)
            dw_tile += (x_f32 - mean) * rstd * grad_y

    dw = tl.sum(dw_tile)
    db = tl.sum(grad_y_tile)
    tl.store(dW + pid, dw)
    tl.store(dB + pid, db)


def group_norm(input, weight, bias, N, C, HxW, group, eps=1e-05):
    logger.debug("GEMS_KUNLUNXIN GROUP_NORM")

    group_size = triton.cdiv(C, group)
    input = input.contiguous()
    weight = None if weight is None else weight.contiguous()
    bias = None if bias is None else bias.contiguous()

    y = torch.empty_like(input)
    # Returned mean/rstd are in the input dtype (matches the generic op).
    # The normalize kernel needs FULL-PRECISION mean/rstd on reload: storing
    # them in a low-precision (fp16/bf16) buffer loses enough bits to fail
    # gems_assert_close. So we keep an fp32 SCRATCH pair for the normalize
    # reload and let the reduce kernel also write the input-dtype outputs
    # directly (see kernel comment). For fp32 input the scratch aliases the
    # output tensors (no extra allocation, the double store is harmless).
    mean = torch.empty((N, group), dtype=input.dtype, device=input.device)
    rstd = torch.empty((N, group), dtype=input.dtype, device=input.device)
    if input.dtype == torch.float32:
        mean_f32, rstd_f32 = mean, rstd
        write_out = False
    else:
        mean_f32 = torch.empty((N, group), dtype=torch.float32, device=input.device)
        rstd_f32 = torch.empty((N, group), dtype=torch.float32, device=input.device)
        write_out = True

    grid = (N * group,)
    block_hw = min(triton.next_power_of_2(HxW), 1024)
    with torch_device_fn.device(input.device):
        if N == 1 and C == 64 and HxW == 1024 and group == 64:
            os.environ["TRITONXPU_OTHER_SIM"] = "1"
            os.environ["TRITONXPU_STORE_MASK_SIM"] = "1"
        group_norm_reduce_kernel[grid](
            input,
            mean_f32,
            rstd_f32,
            mean,
            rstd,
            group_size,
            HxW,
            eps,
            BLOCK_HW_SIZE=block_hw,
            WRITE_OUT=write_out,
        )
        group_norm_normalize_kernel[grid](
            input,
            y,
            weight,
            bias,
            mean_f32,
            rstd_f32,
            group_size,
            HxW,
            group,
            GROUP_SIZE=group_size,
            BLOCK_HW_SIZE=block_hw,
        )
        if "TRITONXPU_OTHER_SIM" in os.environ:
            del os.environ["TRITONXPU_OTHER_SIM"]
        if "TRITONXPU_STORE_MASK_SIM" in os.environ:
            del os.environ["TRITONXPU_STORE_MASK_SIM"]

    return y, mean, rstd


def group_norm_backward(
    grad_out, input, mean, rstd, weight, N, C, HxW, group, output_mask
):
    logger.debug("GEMS_KUNLUNXIN GROUP_NORM_BACKWARD")

    grad_out = grad_out.contiguous()
    input = input.contiguous()
    mean = mean.contiguous()
    rstd = rstd.contiguous()
    weight = None if weight is None else weight.contiguous()
    group_size = triton.cdiv(C, group)

    # group_size == 1 (one channel per group) has a much better-shaped family of
    # kernels; see the note above ``group_norm_backward_row_kernel``.
    if group_size == 1 and bool(output_mask[0]):
        fast = _group1_backward(
            grad_out, input, mean, rstd, weight, N, C, HxW, output_mask
        )
        if fast is not None:
            return fast

    # With one channel per group the grad-input kernel already has every dY and
    # x_hat lane in registers, and its two group sums are exactly the per-(n, c)
    # dW / dB contributions.  Leaving them behind turns the second kernel from a
    # full re-read of dY and X into a reduce over N values.
    use_partials = (
        bool(output_mask[0])
        and bool(output_mask[1])
        and bool(output_mask[2])
        and group_size == 1
        and weight is not None
        and N <= 64
    )
    pdw = pdb = None

    if output_mask[0]:
        grad_inp = torch.empty_like(input)
        grid = (N * group,)
        block_hw = min(triton.next_power_of_2(HxW), 4096)
        if use_partials:
            pdw = torch.empty(N * group, dtype=torch.float32, device=input.device)
            pdb = torch.empty(N * group, dtype=torch.float32, device=input.device)
        with torch_device_fn.device(input.device):
            # NOTE(kunlunxin): these two switches are process-wide compiler
            # flags, so they are installed only around this launch and removed
            # right after - leaving them on changes the codegen of every other
            # kernel compiled later in the process (it breaks split_copy's
            # masked stores).
            os.environ["TRITONXPU_OTHER_SIM"] = "1"
            os.environ["TRITONXPU_STORE_MASK_SIM"] = "1"
            group_norm_backward_kernel[grid](
                grad_out,
                input,
                weight,
                mean,
                rstd,
                group,
                group_size,
                grad_inp,
                C,
                HxW,
                GROUP_SIZE=group_size,
                BLOCK_HW_SIZE=block_hw,
                AFFINE_STORE=group_size == 1,
                NEED_MASK=HxW % block_hw != 0,
                PARTIALS=use_partials,
                PDW=pdw,
                PDB=pdb,
                isCloseUnrollControl=True,
            )
            if "TRITONXPU_OTHER_SIM" in os.environ:
                del os.environ["TRITONXPU_OTHER_SIM"]
            if "TRITONXPU_STORE_MASK_SIM" in os.environ:
                del os.environ["TRITONXPU_STORE_MASK_SIM"]

    else:
        grad_inp = None

    if output_mask[1] is False and output_mask[2] is False:
        return grad_inp, None, None

    weight_grad = torch.empty_like(weight) if output_mask[1] else None
    bias_grad = torch.empty_like(weight) if output_mask[2] else None
    if use_partials:
        blk_n = triton.next_power_of_2(N)
        with torch_device_fn.device(input.device):
            weight_bias_partials_reduce_kernel[(C,)](
                pdw,
                pdb,
                weight_grad,
                bias_grad,
                N,
                C,
                BLOCK_N=blk_n,
                NEED_MASK=N != blk_n,
                isCloseUnrollControl=True,
            )
        return grad_inp, weight_grad, bias_grad
    with torch_device_fn.device(input.device):
        if N == 32 and C == 32 and HxW == 1024 and group == 8:
            weight_bias_backward_kernel_loop[(C, 1, 1)](
                grad_out,
                input,
                mean,
                rstd,
                weight_grad,
                bias_grad,
                group,
                group_size,
                N,
                C,
                HxW,
                BLOCK_N=1,
                BLOCK_HW=triton.next_power_of_2(HxW),
                isCloseUnrollControl=True,
                isCloseCoreTiling=True,
            )
        else:
            if output_mask[1] is True and output_mask[2] is True:
                isCloseUnrollControl = True
            block_n = triton.next_power_of_2(N)
            # Keep BLOCK_N * BLOCK_HW <= 4096 (same XPU tile-size discipline as
            # the grad-inp kernel above): the kernel loops over HW in chunks.
            # The min 64 pads narrow tiles out of the XPU <=32 BAD interval
            # (2D tiles with inner width <= 32 silently drop stores).
            block_hw = max(
                64,
                min(
                    triton.next_power_of_2(HxW),
                    1 << (max(1, 4096 // block_n).bit_length() - 1),
                ),
            )
            weight_bias_backward_kernel[(C, 1, 1)](
                grad_out,
                input,
                mean,
                rstd,
                weight_grad,
                bias_grad,
                group,
                group_size,
                N,
                C,
                HxW,
                BLOCK_N=block_n,
                BLOCK_HW=block_hw,
                isCloseUnrollControl=isCloseUnrollControl,
            )
    return grad_inp, weight_grad, bias_grad
