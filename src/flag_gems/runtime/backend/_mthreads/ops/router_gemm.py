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
from pathlib import Path

import torch
import triton
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.mm import router_gemm as generic_router_gemm
from flag_gems.ops.neg import neg_func
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from .mm import (
    EXPAND_CONFIG_FILENAME,
    TLE_MM_ON,
    _narrow_tile,
    _use_narrow_stream,
    gemv_nt_mm,
    is_supported_sqmma_layout,
    mm_fma,
    mm_large_half,
    mm_small,
    mm_splitk_kernel,
    mm_sqmma_ws_kernel,
    mm_stream_tme_kernel,
)

logger = logging.getLogger(__name__)

_EXPAND = str(Path(__file__).resolve().parents[1] / "router_gemm_mthreads_expand.yaml")


def _router_tuner(
    kernel,
    variant,
    configs,
    key,
    *,
    yaml_path=_EXPAND,
    expand_name=None,
    prune=None,
):
    return libentry()(
        libtuner(
            configs=configs,
            key=key,
            warmup=5,
            rep=20,
            use_cuda_graph=True,
            policy="flagtune",
            flagtune_op_name="router_gemm",
            flagtune_op_id="flaggems/router_gemm",
            flagtune_variant=variant,
            flagtune_expand_op_name=expand_name or f"router_gemm_mthreads_{variant}",
            flagtune_yaml_path=yaml_path,
            prune_configs_by={"early_config_prune": prune} if prune else None,
        )(kernel)
    )


_SPLITK_DEFAULT = triton.Config(
    {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 128}, num_warps=4, num_stages=1
)
_splitk = _router_tuner(
    mm_splitk_kernel.jit_function,
    "splitk",
    [_SPLITK_DEFAULT],
    ["M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn"],
    yaml_path=EXPAND_CONFIG_FILENAME,
    expand_name="mm_mthreads_splitk",
)
# N=8 uses the upstream fixed tile without invoking the MM cost model.
_narrow_splitk = libentry()(
    libtuner(configs=[_SPLITK_DEFAULT], key=[])(mm_splitk_kernel.jit_function)
)


def _pipe_configs(configs, args, **kwargs):
    # Keep the upstream warp allocation for the chosen tile geometry.
    tile_m = {**args, **kwargs}["block_m"]
    warps = 8 if tile_m == 128 else 4
    return [
        config
        for config in configs
        if config.num_warps == warps
        and (config.kwargs["COMBINED_PIPE"] or config.kwargs["pipeline_stages"] <= 3)
    ]


if TLE_MM_ON:
    _stream = _router_tuner(
        mm_stream_tme_kernel.fn,
        "stream",
        [
            triton.Config(
                {"STAGES": 4, "INNER_CACHE": 1, "OUTER_CACHE": 0, "LEADER_ONLY": True},
                num_warps=4,
                num_stages=1,
            )
        ],
        ["M", "N", "K", "TRANS_B", "DTYPE"],
    )
    _pipe = _router_tuner(
        mm_sqmma_ws_kernel,
        "pipe",
        [
            triton.Config(
                {
                    "pipeline_stages": 4,
                    "UNROLL_K": False,
                    "PRODUCER_REGS": 64,
                    "COMBINED_PIPE": True,
                },
                num_warps=warps,
                num_stages=1,
            )
            for warps in (4, 8)
        ],
        ["M", "N", "K", "TRANS_B", "block_m"],
        prune=_pipe_configs,
    )


def _select_route(x, weight, b):
    m, k = x.shape
    n = weight.shape[0]
    narrow_nt = n == 8 and weight.is_contiguous()
    if not (
        0 < m <= 16384
        and (narrow_nt or (32 <= n <= 512 and n % 32 == 0))
        and 512 <= k <= 8192
        and k % 128 == 0
        and b.shape[0] == k
        and x.dtype == weight.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.device.type == "musa"
        and x.device == weight.device
        and x.is_contiguous()
        and is_supported_sqmma_layout(b)
    ):
        return "generic"
    trans_b = b.stride(0) == 1
    if m == 1 or (m == 2 and trans_b):
        return "gemv"
    if narrow_nt:
        return "narrow_splitk"
    if m <= 128 and n <= 128:
        return "splitk"
    if TLE_MM_ON and x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0:
        if m >= 1024 and n >= 256:
            return "large"
        if _use_narrow_stream(m, n, k, trans_b):
            return "stream"
        # The 32x64x64 combined pipe can fault on repeated Graph replay.
        # Its compact output grid also bounds the FP32 split-K workspace.
        if _narrow_tile(m, n, k, False) == (32, 64, 64):
            return "splitk"
        return "pipe"
    return "splitk" if m <= 128 else "fma"


def router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute x @ weight.T with FP32 output and a router-specific tuner."""
    logger.debug("GEMS_MTHREADS ROUTER_GEMM")
    if x.is_neg():
        x = neg_func(x._neg_view())
    if weight.is_neg():
        weight = neg_func(weight._neg_view())
    b = weight.t()
    route = _select_route(x, weight, b)
    if route == "generic":
        return generic_router_gemm(x, weight)
    m, k = x.shape
    n = weight.shape[0]
    trans_b = b.stride(0) == 1
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if route == "gemv":
        return gemv_nt_mm(x, b, n, k, out)
    if route in ("splitk", "narrow_splitk"):
        kernel = _narrow_splitk if route == "narrow_splitk" else _splitk
        return mm_small(x, b, out, kernel=kernel, skip_empty_splits=True)
    if route == "large":
        return mm_large_half(x, b, m, n, k, trans_b, out)
    if route == "fma":
        return mm_fma(x, b, out)
    bm, bn, bk = _narrow_tile(m, n, k, route == "stream")
    a_desc = TensorDescriptor.from_tensor(x, [bm, bk])
    b_desc = TensorDescriptor.from_tensor(
        weight if trans_b else b, [bn, bk] if trans_b else [bk, bn]
    )
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    with torch_device_fn.device(x.device):
        if route == "stream":
            _stream[grid](
                a_desc,
                b_desc,
                out,
                m,
                n,
                k,
                bm,
                bn,
                bk,
                SPLIT_K=1,
                TRANS_B=trans_b,
                CONSUMER_WARPS=4,
                DTYPE=x.dtype,
                CACHE_A=m > 8,
                enable_backend_opt=True,
            )
        else:
            _pipe[grid](
                a_desc,
                b_desc,
                out,
                m,
                n,
                k,
                bm,
                bn,
                bk,
                panel_width=0,
                full_panel=False,
                TRANS_B=trans_b,
                enable_backend_opt=True,
            )
    return out
