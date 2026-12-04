# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Fused gate/up projection for MetaX inference."""

import copy
import os

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._metax.tuner_strategies import (
    align32_geometric as _align32_geometric,
)
from flag_gems.utils import get_device_properties, libentry, libtuner

from .mm import mm as _mm

_MM_SILU_MUL_MAX_M = int(os.environ.get("FLAG_GEMS_METAX_MM_SILU_MUL_MAX_M", "256"))
_FORCE = os.environ.get("FLAG_GEMS_METAX_MM_SILU_MUL", "").strip()


def _prune_silu_mul_configs(configs, named_args, **kwargs):
    a = named_args["A"]
    shared_limit = get_device_properties(a.device.index).shared_memory_per_block
    kept = []
    for config in configs:
        bm = config.kwargs["BLOCK_M"]
        bn = config.kwargs["BLOCK_N"]
        bk = config.kwargs["BLOCK_K"]
        # One A tile and separate gate/up weight tiles per stage.
        if (bm + 2 * bn) * bk * a.element_size() * config.num_stages <= shared_limit:
            kept.append(config)
    return copy.deepcopy(kept or configs)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm_silu_mul"),
    key=["M", "N", "K"],
    strategy=[_align32_geometric, "default", "default"],
    prune_configs_by={"early_config_prune": _prune_silu_mul_configs},
    flagtune_op_name="mm_silu_mul",
    flagtune_expand_op_name="mm_silu_mul",
    disable_aabs=True,
)
@triton.jit
def mm_silu_mul_kernel_nt(
    A,
    W,
    C,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    first_m = pid // width * GROUP_M
    group_size = tl.minimum(grid_m - first_m, GROUP_M)
    local = pid % width
    rm = (first_m + local % group_size) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = (local // group_size) * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + rm[:, None].to(tl.int64) * K + rk[None, :]
    gate_ptrs = W + rk[:, None] + rn[None, :].to(tl.int64) * K
    up_ptrs = gate_ptrs + N.to(tl.int64) * K
    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(tl.cdiv(K, BLOCK_K)):
        valid_k = k * BLOCK_K + rk < K
        a = tl.load(a_ptrs, (rm < M)[:, None] & valid_k[None, :], other=0)
        mask_w = valid_k[:, None] & (rn < N)[None, :]
        gate = tl.load(gate_ptrs, mask_w, other=0)
        up = tl.load(up_ptrs, mask_w, other=0)
        acc_gate = tl.dot(a, gate, acc_gate, out_dtype=tl.float32, allow_tf32=False)
        acc_up = tl.dot(a, up, acc_up, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        gate_ptrs += BLOCK_K
        up_ptrs += BLOCK_K

    # Match the projection's output rounding at the activation boundary.
    gate = acc_gate.to(C.dtype.element_ty).to(tl.float32)
    up = acc_up.to(C.dtype.element_ty).to(tl.float32)
    result = tl.fdiv(gate, 1.0 + tl.exp(-gate)) * up
    c_ptrs = C + rm[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(c_ptrs, result, (rm < M)[:, None] & (rn < N)[None, :])


def _shape(x, w):
    assert x.dim() == 2 and w.dim() == 2, "expected 2-D input and weight"
    m, k = x.shape
    two_n, wk = w.shape
    assert wk == k, "incompatible dimensions"
    assert two_n % 2 == 0, "gate/up weight must have an even row count"
    return m, two_n // 2, k


def _can_fuse(x, w, m, n, k):
    # Keep dimensions below the MACA MMA minimum on the two-pass path.
    return (
        min(m, n, k) >= 16
        and x.device.type == "cuda"
        and x.device == w.device
        and x.dtype == w.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
        and not (torch.is_grad_enabled() and (x.requires_grad or w.requires_grad))
    )


def _two_pass(x, w, n):
    if (
        x.device.type != "cuda"
        or x.device != w.device
        or x.dtype != w.dtype
        or x.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or (torch.is_grad_enabled() and (x.requires_grad or w.requires_grad))
    ):
        raise ValueError(
            "expected matching CUDA inference tensors in fp16, bf16 or fp32"
        )
    if n == 0 or x.shape[0] == 0:
        return x.new_empty((x.shape[0], n))

    from flag_gems import silu_and_mul

    gate_up = _mm(x, w.t())
    return silu_and_mul(gate_up[:, :n], gate_up[:, n:])


def _fused(x, w, m, n, k):
    x, w = x.contiguous(), w.contiguous()
    out = torch.empty((m, n), device=x.device, dtype=x.dtype)
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),
    )
    with torch_device_fn.device(x.device):
        mm_silu_mul_kernel_nt[grid](x, w, out, m, n, k, GROUP_M=8)
    return out


def mm_silu_mul(x, w):
    """Project with packed gate/up weights and return ``silu(gate) * up``."""
    m, n, k = _shape(x, w)
    if _can_fuse(x, w, m, n, k):
        return _fused(x, w, m, n, k)
    return _two_pass(x, w, n)


def silu_and_mul_gate_up(x, w):
    """Use the fused kernel in the small-batch region where it saves traffic."""
    m, n, k = _shape(x, w)
    if (
        _FORCE != "two_pass"
        and (_FORCE == "fused" or m <= _MM_SILU_MUL_MAX_M)
        and _can_fuse(x, w, m, n, k)
    ):
        return _fused(x, w, m, n, k)
    return _two_pass(x, w, n)
