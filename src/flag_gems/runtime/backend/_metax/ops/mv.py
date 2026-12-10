# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""MetaX MV: select a load orientation, then launch a tuned FP32 reduction.

Dispatch selects a load orientation and optional split reduction from strides
and parallelism. Standard libtuner selects tiles within each kernel.
Tensor strides and storage offsets are consumed directly. Only compiled code
and layout choices are cached; partial results are always call-local.
"""

import copy
import logging
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.device_info import get_sm_count

logger = logging.getLogger(__name__)
EXPAND_CONFIG_FILENAME = os.path.normpath(
    os.path.join(os.path.dirname(__file__), "..", "mv_metax_expand.yaml")
)

# A BLOCK_N x BLOCK_M tile is accumulated in float32 private memory, of which MetaX allows
# 4 KB per thread. A tile above _MAX_TILE_ELEMS overruns that even at the
# maximum warp count, and one above _MAX_TILE_ELEMS_PER_WARP per warp overruns
# it at the warp count it is paired with; either way the launch fails with
# mcErrorMemoryValueTooLarge instead of falling back. Every config in
# tune_configs.yaml stays under both limits, so these bounds only matter for
# candidates added later.
_MAX_TILE_ELEMS = 32768
_MAX_TILE_ELEMS_PER_WARP = 16384


def _prune_tiles(configs, named_args, **kwargs):
    # AABS may shrink a candidate in-place; keep the search space for later shapes.
    args = {**named_args, **kwargs}
    m, k = args["M"], args["K"]
    return [
        copy.deepcopy(config)
        for config in configs
        if config.kwargs["BLOCK_N"] <= max(16, triton.next_power_of_2(m))
        and config.kwargs["BLOCK_M"] <= max(128, triton.next_power_of_2(k))
        and config.kwargs["BLOCK_N"] * config.kwargs["BLOCK_M"] <= _MAX_TILE_ELEMS
        and config.kwargs["BLOCK_N"] * config.kwargs["BLOCK_M"]
        <= _MAX_TILE_ELEMS_PER_WARP * config.num_warps
    ]


_KEY = ["M", "K", "BATCH", "SAB", "SAM", "SAK", "SXB", "SXK", "SYB", "SYM", "SPLIT_K"]


@libentry(cache_binding=True)
@libtuner(
    configs=runtime.get_tuned_config("mv_row"),
    key=["M", "K", "SAM", "SAK", "SXK", "SYM"],
    prune_configs_by={"early_config_prune": _prune_tiles},
    rep=20,
    policy="flagtune",
    flagtune_op_id="flaggems/mv",
    flagtune_variant="row",
    flagtune_op_name="mv_row",
    flagtune_expand_op_name="mv_row",
    use_cuda_graph=True,
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.jit
def _mv_row_kernel(
    A,
    X,
    Y,
    M: tl.constexpr,
    K: tl.constexpr,
    SAM: tl.constexpr,
    SAK: tl.constexpr,
    SXK: tl.constexpr,
    SYM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    # BLOCK_N=1 is one output per CTA; larger BLOCK_N shares x across several rows.
    rows = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offsets = tl.arange(0, BLOCK_M).to(tl.int64)
    acc = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    for block in range(tl.cdiv(K, BLOCK_M)):
        ks = block * BLOCK_M + offsets
        x = tl.load(X + ks * SXK, ks < K, other=0).to(tl.float32)
        a = tl.load(
            A + rows[:, None] * SAM + ks[None, :] * SAK,
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0,
        ).to(tl.float32)
        acc = tl.fma(x[None, :], a, acc)
    tl.store(Y + rows * SYM, tl.sum(acc, axis=1), rows < M)


@triton.jit
def _mv_column_kernel(
    A,
    X,
    Y,
    M: tl.constexpr,
    K: tl.constexpr,
    BATCH: tl.constexpr,
    SAB: tl.constexpr,
    SAM: tl.constexpr,
    SAK: tl.constexpr,
    SXB: tl.constexpr,
    SXK: tl.constexpr,
    SYB: tl.constexpr,
    SYM: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    part = tl.program_id(1)
    batch = tl.program_id(2)
    offsets = tl.arange(0, BLOCK_M)
    # Rows are the inner dimension: contiguous column-major loads need no
    # materialized transpose, and each x element is reused across these rows.
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for start in range(part * BLOCK_M, K, SPLIT_K * BLOCK_M):
        ks = start + offsets
        a = tl.load(
            A + batch * SAB + ks[:, None] * SAK + rows[None, :] * SAM,
            (ks[:, None] < K) & (rows[None, :] < M),
            other=0,
        ).to(tl.float32)
        x = tl.load(X + batch * SXB + ks * SXK, ks < K, other=0).to(tl.float32)
        acc = tl.fma(a, x[:, None], acc)
    values = tl.sum(acc, axis=0)
    tl.store(Y + batch * SYB + part * M + rows * SYM, values, rows < M)


def _column_tuner(variant):
    return libentry(cache_binding=True)(
        libtuner(
            configs=runtime.get_tuned_config("mv_column"),
            key=_KEY,
            prune_configs_by={"early_config_prune": _prune_tiles},
            rep=20,
            policy="flagtune",
            flagtune_op_name="mv_column",
            flagtune_expand_op_name="mv_column",
            flagtune_op_id="flaggems/mv",
            flagtune_variant=variant,
            use_cuda_graph=True,
            flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
        )(_mv_column_kernel)
    )


_mv_column_entry = _column_tuner("column")
_mv_column_partial_entry = _column_tuner("column_partial")


@libentry(cache_binding=True)
@libtuner(
    configs=runtime.get_tuned_config("mv_reduce"),
    key=["M", "BATCH", "SPLIT_K", "SYB", "SYM"],
    prune_configs_by={
        "early_config_prune": lambda configs, named_args, **kw: copy.deepcopy(configs)
    },
    rep=20,
    flagtune_op_name="mv_reduce",
    flagtune_expand_op_name="mv_reduce",
    use_cuda_graph=True,
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.jit
def _mv_reduce_kernel(
    P,
    Y,
    M: tl.constexpr,
    BATCH: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SYB: tl.constexpr,
    SYM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    batch = tl.program_id(1)
    parts = tl.arange(0, SPLIT_K)
    values = tl.load(
        P + batch * SPLIT_K * M + parts[:, None] * M + rows[None, :],
        rows[None, :] < M,
        other=0,
    )
    tl.store(Y + batch * SYB + rows * SYM, tl.sum(values, axis=0), rows < M)


def _split_count(m, k):
    """Estimate parallelism using a 128-row tile and about four CTAs per SM."""
    if k < 1024:
        return 1
    # Plain host arithmetic avoids constexpr_function wrappers on every call.
    output_tiles = (m + 127) // 128
    occupancy_target = (4 * get_sm_count() + output_tiles - 1) // output_tiles
    work_limit = (k + 63) // 64
    occupancy = 1 << (occupancy_target - 1).bit_length()
    reduction_work = 1 << (work_limit - 1).bit_length()
    return min(128, occupancy, reduction_work)


def _ceil_div(value, divisor):
    # Avoid a Triton constexpr wrapper when the launch grid is evaluated in Python.
    return (value + divisor - 1) // divisor


# Reuse the stateless context on the same-device hot path.
_NO_DEVICE_GUARD = nullcontext()


def mv(input, vec, *, out=None):
    logger.debug("GEMS_METAX MV")
    device_guard = _NO_DEVICE_GUARD
    if input.get_device() != torch_device_fn.current_device():
        device_guard = torch_device_fn.device(input.device)
    with device_guard:
        m, k = input.shape
        if out is None:
            out = torch.empty((m,), device=input.device, dtype=input.dtype)
        stride_m, stride_k = input.stride()
        vec_stride, out_stride = vec.stride(0), out.stride(0)

        if stride_m >= stride_k:
            _mv_row_kernel[lambda cfg: (_ceil_div(m, cfg["BLOCK_N"]),)](
                input, vec, out, m, k, stride_m, stride_k, vec_stride, out_stride
            )
            return out

        # Split long column reductions to expose more parallelism.
        split_k = _split_count(m, k)
        if split_k == 1:
            kernel = _mv_column_entry
            target = out
            batch_stride, row_stride = 0, out_stride
        else:
            kernel = _mv_column_partial_entry
            target = torch.empty((split_k, m), device=input.device, dtype=torch.float32)
            batch_stride, row_stride = split_k * m, 1

        kernel[lambda cfg: (_ceil_div(m, cfg["BLOCK_N"]), split_k, 1)](
            input,
            vec,
            target,
            m,
            k,
            1,
            0,
            stride_m,
            stride_k,
            0,
            vec_stride,
            batch_stride,
            row_stride,
            SPLIT_K=split_k,
        )
        if split_k > 1:
            _mv_reduce_kernel[lambda cfg: (_ceil_div(m, cfg["BLOCK"]), 1)](
                target, out, m, 1, split_k, 0, out_stride
            )
        return out
