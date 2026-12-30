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

from pathlib import Path

import torch
import triton

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from ..gemm_common import baddbmm_gemv_nn, baddbmm_gemv_nt, strided_gemm_kernel

_SINGLE_ROW = (16, 64, 64, 4)
_NARROW_N = (64, 16, 128, 4)
_SMALL_M = (32, 128, 64, 8)
_SHORT_K = (32, 32, 32, 4)
_MEDIUM = (64, 128, 64, 8)
_TALL = (128, 16, 64, 4)


def _direct_config(batch, m, n, k, transposed_b):
    """Return the direct algorithm and tile for a bounded shape family."""

    if not 2 <= batch <= 8 or m <= 0 or n <= 0 or k <= 0:
        return None

    # A column group per row exposes more parallelism for narrow, long-K products.
    if 16 <= m <= 128 and n <= 4 and 8192 <= k <= 16384:
        return ("row_gemv", 1, 2, 2048 if transposed_b else 1024, 8)

    # With one or two rows, a reduction avoids doing work for padded MMA rows.
    if m <= 2 and n <= 64 and 1024 <= k <= 16384:
        if m == 2 and transposed_b and n <= 16 and k <= 4096:
            return ("row_gemv", 1, 1, 1024, 8)
        if transposed_b:
            block_k, num_warps = (2048, 4) if m == 1 else (1024, 2)
            return ("nt_gemv", 1, 1, block_k, num_warps)
        if n >= 8 and k <= 4096:
            block_n, max_block_k = (4, 4096) if m == 1 else (1, 2048)
            return (
                "row_gemv",
                1,
                block_n,
                min(triton.next_power_of_2(k), max_block_k),
                8,
            )
        if m == 1:
            return ("direct_tiled", *_SINGLE_ROW)
        return None

    # These regimes correspond to distinct tiling strategies, rather than to
    # individual benchmark tuples.  Bounds prevent this specialized path from
    # intercepting unmeasured large problems.
    if 3 <= m <= 16384 and n <= 4 and 1024 <= k <= 16384:
        return ("direct_tiled", *_NARROW_N)
    if 3 <= m <= 32 and 128 <= n <= 512 and 1024 <= k <= 4096:
        return ("direct_tiled", *_SMALL_M)
    if 64 <= m <= 256 and 64 <= n <= 256 and k <= 64:
        return ("direct_tiled", *_SHORT_K)
    if 64 <= m <= 512 and 128 <= n <= 512 and 1024 <= k <= 4096:
        return ("direct_tiled", *_MEDIUM)
    if 1024 <= m <= 16384 and n <= 16 and 1024 <= k <= 4096:
        return ("direct_tiled", *_TALL)
    return None


def select_config(bias, a, b, alpha, beta, out=None):
    if (
        float(alpha) != 1.0
        or float(beta) != 1.0
        or a.ndim != 3
        or b.ndim != 3
        or bias.ndim != 3
        or a.shape[0] != b.shape[0]
        or a.shape[2] != b.shape[1]
        or tuple(bias.shape) != (a.shape[0], a.shape[1], b.shape[2])
        or a.dtype not in (torch.float16, torch.bfloat16)
        or bias.dtype != a.dtype
        or b.dtype != a.dtype
        or not bias.is_contiguous()
        or not a.is_contiguous()
        or bias.device != a.device
        or b.device != a.device
        or a.device.type != "musa"
    ):
        return None
    batch, m, k = a.shape
    n = b.shape[2]
    transposed = not b.is_contiguous()
    if transposed and b.stride() != (n * k, 1, k):
        return None
    config = _direct_config(batch, m, n, k, transposed)
    if config is None or (
        out is not None
        and (
            tuple(out.shape) != tuple(bias.shape)
            or out.dtype != a.dtype
            or out.device != a.device
            or not out.is_contiguous()
            or any(torch._C._overlaps(out, tensor) for tensor in (bias, a, b))
        )
    ):
        return None
    return config


_DEFAULT_TILES = {
    tile: triton.Config(
        {"BLOCK_M": tile[0], "BLOCK_N": tile[1], "BLOCK_K": tile[2]},
        num_warps=tile[3],
        num_stages=1,
    )
    for tile in (_SINGLE_ROW, _NARROW_N, _SMALL_M, _SHORT_K, _MEDIUM, _TALL)
}
_DEFAULT_CONFIGS = list(_DEFAULT_TILES.values())


def _prune_direct_defaults(configs, named_args, **kwargs):
    # LibTuner passes the declared defaults (also on model fallback) or the
    # expanded YAML configs. Only the former use the original shape schedule.
    if configs == _DEFAULT_CONFIGS:
        args = {**named_args, **kwargs}
        _, *tile = _direct_config(
            args["BATCH"],
            args["M"],
            args["N"],
            args["K"],
            not args["b"].is_contiguous(),
        )
        return [_DEFAULT_TILES[tuple(tile)]]
    return configs


_baddbmm_strided_b_kernel = libentry()(
    libtuner(
        configs=_DEFAULT_CONFIGS,
        key=["BATCH", "M", "N", "K", "stride_bk", "stride_bn"],
        policy="flagtune",
        use_cuda_graph=True,
        disable_aabs=True,
        flagtune_op_name="baddbmm",
        flagtune_expand_op_name="baddbmm_mthreads_strided_b",
        flagtune_op_id="flaggems/baddbmm",
        flagtune_variant="strided_b",
        flagtune_yaml_path=str(
            Path(__file__).resolve().parents[2] / "baddbmm_mthreads_expand.yaml"
        ),
        prune_configs_by={"early_config_prune": _prune_direct_defaults},
    )(strided_gemm_kernel)
)


def launch(config, bias, a, b, out=None, *, alpha=1.0, beta=1.0):
    batch, m, k = a.shape
    n = b.shape[2]
    if out is None:
        out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    algorithm, _, block_n, block_k, num_warps = config
    if algorithm in ("row_gemv", "nt_gemv"):
        if algorithm == "row_gemv":
            gemv_kernel = baddbmm_gemv_nn
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), m, batch)
        else:
            gemv_kernel = baddbmm_gemv_nt
            grid = lambda meta: (triton.cdiv(n, meta["BLOCK_N"]), batch)
        with torch_device_fn.device(a.device):
            gemv_kernel[grid](
                a,
                b,
                bias,
                out,
                alpha,
                beta,
                a.stride(0),
                a.stride(1),
                a.stride(2),
                b.stride(0),
                b.stride(1),
                b.stride(2),
                bias.stride(0),
                bias.stride(1),
                bias.stride(2),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                M=m,
                N=n,
                K=k,
                BATCH=batch,
                LOGICAL_M=m,
                DEFAULT_BLOCK_N=block_n,
                DEFAULT_BLOCK_K=block_k,
                DEFAULT_WARPS=num_warps,
                FUSE_BIAS=True,
                BETA_ZERO=float(beta) == 0.0,
            )
        return out
    grid = lambda meta: (
        batch * triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        _baddbmm_strided_b_kernel[grid](
            a,
            b,
            bias,
            out,
            alpha,
            beta,
            *a.stride(),
            *b.stride(),
            *bias.stride(),
            *out.stride(),
            M=m,
            N=n,
            K=k,
            BATCH=batch,
            FUSE_BIAS=True,
            BETA_ZERO=float(beta) == 0.0,
            LINEAR_GRID=True,
        )
    return out
