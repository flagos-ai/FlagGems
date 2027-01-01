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

"""Hygon Triton/TLE implementation of ``aten.mv``.

The reduction is kept as a vectorized Triton reduction because the current
gfx936 lowering of ``tl.dot`` adds shared-memory movement for GEMV instead of
using a matrix instruction.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext

from . import mm_tiles
from .bmm.gemm import use_tuned_path

logger = logging.getLogger(__name__)


_SMALL_MV_CONFIGS = {
    (256, 1, 1, 1, 2),
    (256, 1, 2, 2, 2),
    (256, 2, 8, 1, 2),
    (1024, 2, 2, 1, 2),
    (2048, 1, 4, 1, 2),
    (2048, 2, 4, 1, 3),
    (4096, 1, 4, 1, 2),
    (4096, 2, 8, 2, 2),
    (4096, 4, 4, 2, 2),
}

_MID_MV_CONFIGS = {
    (256, 1, 1, 1, 2),
    (256, 1, 1, 2, 2),
    (256, 1, 1, 3, 2),
    (256, 1, 2, 1, 2),
    (256, 1, 2, 2, 2),
    (512, 1, 1, 1, 2),
    (512, 1, 1, 2, 2),
    (512, 1, 1, 3, 2),
    (1024, 1, 1, 1, 2),
    (1024, 1, 2, 1, 2),
    (2048, 1, 1, 1, 2),
    (2048, 1, 2, 1, 2),
    (2048, 2, 4, 2, 2),
    (2048, 2, 8, 1, 2),
    (2048, 4, 2, 1, 2),
    (2048, 4, 8, 1, 2),
    (4096, 1, 4, 1, 2),
    (4096, 2, 8, 2, 2),
    (4096, 4, 4, 2, 2),
}

_WIDE_MV_CONFIGS = {
    (512, 1, 1, 1, 2),
    (1024, 1, 2, 1, 2),
    (2048, 1, 4, 1, 2),
    (2048, 1, 4, 2, 2),
    (2048, 2, 2, 1, 2),
    (2048, 2, 4, 1, 2),
    (2048, 4, 4, 1, 2),
    (4096, 1, 4, 1, 2),
}


def _transposed_mv_configs(m, n):
    # For column-major A, spread short outputs over more workgroups.
    # Long outputs benefit from wide, contiguous loads and fewer waves.
    if n <= 256:
        tiles = (
            (256, 1, 4),
            (128, 2, 4),
            (256, 2, 4),
            (256, 2, 8),
            (512, 2, 8),
            (128, 4, 8),
        )
        pipelines = (
            (2048, 4, 4, 2, 3),
            (256, 4, 4, 3, 4),
            (512, 2, 8, 3, 4),
            (128, 4, 8, 3, 3),
        )
    elif n <= 2048:
        tiles = (
            (64, 8, 8),
            (128, 8, 8),
            (256, 8, 8),
            (32, 16, 1),
            (64, 16, 4),
            (128, 16, 8),
        )
        pipelines = ((128, 8, 8, 1, 4),)
    else:
        tiles = (
            (32, 16, 1),
            (64, 16, 1),
            (128, 16, 1),
            (256, 16, 1),
        )
        pipelines = ((128, 16, 1, 1, 4),)

    tile = min(4096, max(32, triton.next_power_of_2(m)))
    candidates = {
        (min(bm, tile), bn, waves, loop, 2)
        for bm, bn, waves in tiles
        if bn <= n and bm * bn <= 64 * 64 * waves
        for loop in (1, 2, 3)
        if loop <= triton.cdiv(m, min(bm, tile))
    }
    # Preserve deeper pipelines that won the full cold-cache search.
    candidates.update(
        (bm, bn, waves, loop, stages)
        for bm, bn, waves, loop, stages in pipelines
        if bn <= n and loop <= triton.cdiv(m, bm) and bm <= tile
    )
    # Keep the deeper reduction tiles that also performed well with warm caches.
    for bm, bn, waves in ((1024, 2, 1), (2048, 8, 4), (512, 16, 4), (1024, 16, 4)):
        if bm <= tile and bn <= n and bm * bn <= 64 * 64 * waves:
            candidates.add((bm, bn, waves, 1, 2))
            if bm < m:
                candidates.add((bm, bn, waves, 2, 2))
    if m > tile:
        candidates.add((tile, 1, 8, 2, 2))
    return candidates


def _prune_mv_configs(configs, named_args, **kwargs):
    """Bound Default tuning for dense row-major and column-major GEMVs."""
    try:
        matrix = named_args["A"]
        dtype = matrix.dtype
        n = int(named_args["N"])
        m = int(named_args["M"])
        strides = tuple(
            int(named_args[name])
            for name in ("stride_an", "stride_am", "stride_bm", "stride_cn")
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return configs

    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return configs
    if m <= 0 or n <= 0:
        return configs

    if strides == (1, n, 1, 1) and n > 1:
        candidates = _transposed_mv_configs(m, n)
    elif strides != (m, 1, 1, 1):
        return configs
    elif m in (2048, 4096):
        # Preserve the families measured on the representative model shapes.
        if n < 64:
            candidates = _SMALL_MV_CONFIGS
        elif n <= 2048:
            candidates = _MID_MV_CONFIGS
        else:
            candidates = _WIDE_MV_CONFIGS
    else:
        tile_m = min(4096, max(32, triton.next_power_of_2(m)))
        reduction_tiles = {tile_m, max(32, tile_m // 2)}
        candidates = {
            (block_m, block_n, warps, loop_stages, 2)
            for block_m in reduction_tiles
            for block_n in (1, 2, 4)
            if block_n <= n
            for warps in (1, 2, 4)
            if warps <= max(1, block_m * block_n // 64)
            for loop_stages in (1, 2)
            if loop_stages == 1 or m > block_m
        }

    pruned = []
    for config in configs:
        meta = config.kwargs
        key = (
            meta.get("BLOCK_M"),
            meta.get("BLOCK_N"),
            config.num_warps,
            meta.get("LOOP_STAGES"),
            config.num_stages,
        )
        if key not in candidates or meta.get("BLOCK_N", n + 1) > n:
            continue
        pruned.append(config)

    # Keep tuning functional if a future config schema changes underneath the
    # heuristic.  A conservative fallback is preferable to rejecting a valid
    # kernel launch.
    return pruned or configs


def _prune_expanded_mv(configs, named_args, **kwargs):
    if len(configs) == 1:  # Keep the fallback even outside the expanded tile range.
        return configs
    m, n = named_args["M"], named_args["N"]
    # The row-major reduction bound excludes the smaller tiles needed
    # for coalesced loads on transposed inputs. Keep the full Expand search.
    if (
        n > 1
        and named_args.get("stride_an") == 1
        and named_args.get("stride_am") == n
        and named_args.get("stride_bm") == 1
        and named_args.get("stride_cn") == 1
        and runtime.resolve_tuning_mode("mv", supports_cost_model=True)
        is runtime.TuningMode.COST_MODEL
    ):
        return _prune_mv_configs(configs, named_args)
    # Limit the FP32 accumulator footprint and avoid redundant loop pipelines.
    tile = min(4096, max(32, triton.next_power_of_2(m)))
    kept = []
    for cfg in configs:
        bm, bn = cfg.kwargs["BLOCK_M"], cfg.kwargs["BLOCK_N"]
        if not tile // 4 <= bm <= tile or bn > max(n, 1):
            continue
        if bm * bn > 64 * 64 * cfg.num_warps:
            continue
        if cfg.kwargs["LOOP_STAGES"] > max(1, triton.cdiv(m, bm)):
            continue
        kept.append(cfg)
    return kept


@libentry(cache_binding=True)
@libtuner(
    configs=[
        triton.Config(
            {"BLOCK_M": 256, "BLOCK_N": 1, "LOOP_STAGES": 1}, num_warps=2, num_stages=2
        )
    ],
    key=runtime.common.OP_KEY_ORDERS["mv_hygon"],
    policy="flagtune",
    use_cuda_graph=True,
    warmup=5,
    rep=50,
    prune_configs_by={"early_config_prune": _prune_expanded_mv},
    flagtune_op_name="mv",
    flagtune_expand_op_name="mv_hygon",
    flagtune_op_id="flaggems/mv",
    flagtune_variant="hygon_gemv",
)
@triton.jit
def mv_kernel(
    A,
    B,
    C,
    N,
    M: tl.constexpr,
    stride_an,
    stride_am,
    stride_bm,
    stride_cn,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    LOOP_STAGES: tl.constexpr,
):
    """Accumulate K tiles before reducing each output row.

    ``A`` has shape ``[N, M]`` and ``B`` has shape ``[M]``.  Each program
    computes ``BLOCK_N`` output rows and walks the reduction dimension in
    ``BLOCK_M`` element tiles.
    """

    pid = ext.program_id(0)
    offset_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offset_m = tl.arange(0, BLOCK_M)
    n_mask = offset_n < N

    # Accumulate corresponding elements across K tiles before reducing.  This
    # avoids a cross-warp reduction on every iteration of a multi-tile row.
    a_ptrs = A + offset_n[:, None] * stride_an + offset_m[None, :] * stride_am
    b_ptrs = B + offset_m * stride_bm
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    # Use Triton's loop iterator so LOOP_STAGES is emitted as a loop
    # pipeline attribute.  The JIT parser accepts keyword arguments on a
    # builtin ``range`` call but ignores them when lowering that iterator.
    for m in tl.range(0, M, BLOCK_M, num_stages=LOOP_STAGES):
        m_mask = m + offset_m < M
        a = tl.load(
            a_ptrs,
            mask=n_mask[:, None] & m_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        b = tl.load(b_ptrs, mask=m_mask, other=0.0).to(tl.float32)
        acc += a * b[None, :]
        a_ptrs += BLOCK_M * stride_am
        b_ptrs += BLOCK_M * stride_bm

    acc = tl.sum(acc, axis=1)
    c_ptrs = C + offset_n * stride_cn
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=n_mask)


# Keep the original event-based Default tuner separate from Graph search.
_default_mv = libentry()(
    libtuner(
        configs=runtime.get_tuned_config("mv"),
        key=runtime.common.OP_KEY_ORDERS["mv_hygon"],
        strategy=runtime.common.DEFAULT_STRATEGIES["mv_hygon"],
        benchmark_mode="event",
        warmup=5,
        rep=50,
        prune_configs_by={"early_config_prune": _prune_mv_configs},
    )(mv_kernel.fn.fn)
)


# Pointer specialization is disabled so the kernel accepts contiguous views
# with different alignment or backing-storage sizes.
@triton.jit(
    do_not_specialize=["A", "B", "C"],
    do_not_specialize_on_alignment=["A", "B", "C"],
)
def _mv_small_kernel(A, B, C, N: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0)
    k = tl.arange(0, M)
    a = tl.load(A + row * M + k).to(tl.float32)
    b = tl.load(B + k).to(tl.float32)
    value = tl.sum(a * b, axis=0)
    tl.store(C + row, value)


def _launch_small_mv(inp, vec, out, n, m):
    if inp.device.index != torch_device_fn.current_device():
        with torch_device_fn.device(inp.device):
            _launch_small_mv(inp, vec, out, n, m)
        return
    _mv_small_kernel[(n,)](
        inp,
        vec,
        out,
        n,
        m,
        num_warps=2 if m == 2048 else 4,
        num_stages=2,
    )


def launch_default_mv(inp, vec, out):
    """Launch a dense vector reduction, including single-row/column MM."""
    n, k = inp.shape
    if not (n and 1 <= k <= 16384 and vec.stride(0) == out.stride(0) == 1):
        return False
    if mm_tiles.launch_mv(inp, vec, out):
        return True
    if inp.is_contiguous():
        if k <= 256:
            width, rows, warps = 64, 16, 4
        elif n > 2048:
            width, rows, warps = (1024, 2, 2) if k <= 2048 else (2048, 1, 4)
        else:
            width, rows, warps = (
                min(4096, triton.next_power_of_2(k)),
                1,
                2 if k <= 2048 else 4,
            )
    elif inp.stride() == (1, n):
        if n <= 32:
            width, rows, warps = min(4096, triton.next_power_of_2(k)), 1, 4
        elif n <= 128:
            width, rows, warps = 4096, 2, 8
        elif n <= 2048:
            width, rows, warps = 64, 16, 4
        elif k <= 256:
            width, rows, warps = 16, 32, 4
        else:
            width, rows, warps = 64, 128, 4
    else:
        return False
    mv_kernel.fn.fn[(triton.cdiv(n, rows),)](
        inp,
        vec,
        out,
        n,
        k,
        *inp.stride(),
        1,
        1,
        rows,
        width,
        1,
        num_warps=warps,
        num_stages=2,
    )
    return True


def mv(inp, vec):
    """Hygon ``mv`` entry point matching the ATen signature."""

    logger.debug("GEMS_HYGON MV")
    assert inp.dim() == 2 and vec.dim() == 1, "mv expects a matrix and a vector"
    assert inp.shape[1] == vec.shape[0], "incompatible dimensions"

    N, M = inp.shape
    out = torch.empty((N,), device=inp.device, dtype=inp.dtype)
    tuned = use_tuned_path(mv_kernel.fn, A=inp, B=vec, C=out)
    if not tuned:
        with torch_device_fn.device(inp.device):
            if mm_tiles.supports_tiles(inp, vec, out) and launch_default_mv(
                inp, vec, out
            ):
                return out
    if (
        not tuned
        and 0 < N <= 2048
        and M in (2048, 4096)
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and inp.dtype == vec.dtype
        and inp.is_contiguous()
        and vec.is_contiguous()
    ):
        _launch_small_mv(inp, vec, out, N, M)
        return out

    grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]),)
    with torch_device_fn.device(inp.device):
        kernel = mv_kernel if tuned else _default_mv
        kernel[grid](
            inp,
            vec,
            out,
            N,
            M,
            inp.stride(0),
            inp.stride(1),
            vec.stride(0),
            out.stride(0),
        )

    return out


__all__ = ["mv", "mv_kernel"]
