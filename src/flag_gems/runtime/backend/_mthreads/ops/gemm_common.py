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

"""Direct kernels shared by the MThreads GEMM-family operators."""

from pathlib import Path

import triton
import triton.language as tl

from flag_gems.utils import libentry, libtuner


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def small_m_nt_gemv_kernel(
    a,
    b,
    bias,
    out,
    alpha,
    beta,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_bias_b,
    stride_bias_m,
    stride_bias_n,
    stride_out_b,
    stride_out_m,
    stride_out_n,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FUSE_BIAS: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    BATCH: tl.constexpr = 1,
    LOGICAL_M: tl.constexpr = 1,
    DEFAULT_BLOCK_N: tl.constexpr = 1,
    DEFAULT_BLOCK_K: tl.constexpr = 1,
    DEFAULT_WARPS: tl.constexpr = 4,
):
    """Compute one or two rows against a physical ``[B, N, K]`` tensor."""

    pid_b = tl.program_id(1)
    if BLOCK_N == 1:
        offset_n = tl.program_id(0)
        accumulator0 = tl.zeros((), dtype=tl.float32)
        accumulator1 = tl.zeros((), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            offsets_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offsets_k < K
            weight = tl.load(
                b + pid_b * stride_bb + offsets_k * stride_bk + offset_n * stride_bn,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            vector0 = tl.load(
                a + pid_b * stride_ab + offsets_k * stride_ak,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            accumulator0 += tl.sum(weight * vector0, axis=0)
            if M == 2:
                vector1 = tl.load(
                    a + pid_b * stride_ab + stride_am + offsets_k * stride_ak,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float32)
                accumulator1 += tl.sum(weight * vector1, axis=0)

        if FUSE_BIAS:
            if BETA_ZERO:
                output0 = accumulator0 * alpha
            else:
                bias0 = tl.load(
                    bias + pid_b * stride_bias_b + offset_n * stride_bias_n
                ).to(tl.float32)
                output0 = accumulator0 * alpha + bias0 * beta
        else:
            output0 = accumulator0
        tl.store(
            out + pid_b * stride_out_b + offset_n * stride_out_n,
            output0,
        )
        if M == 2:
            if FUSE_BIAS:
                if BETA_ZERO:
                    output1 = accumulator1 * alpha
                else:
                    bias1 = tl.load(
                        bias
                        + pid_b * stride_bias_b
                        + stride_bias_m
                        + offset_n * stride_bias_n
                    ).to(tl.float32)
                    output1 = accumulator1 * alpha + bias1 * beta
            else:
                output1 = accumulator1
            tl.store(
                out + pid_b * stride_out_b + stride_out_m + offset_n * stride_out_n,
                output1,
            )
    else:
        offsets_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offsets_n < N
        accumulator0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        accumulator1 = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for k_start in range(0, K, BLOCK_K):
            offsets_k = k_start + tl.arange(0, BLOCK_K)
            mask_k = offsets_k < K
            weight = tl.load(
                b
                + pid_b * stride_bb
                + offsets_k[None, :] * stride_bk
                + offsets_n[:, None] * stride_bn,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            vector0 = tl.load(
                a + pid_b * stride_ab + offsets_k * stride_ak,
                mask=mask_k,
                other=0.0,
            ).to(tl.float32)
            accumulator0 += tl.sum(weight * vector0[None, :], axis=1)
            if M == 2:
                vector1 = tl.load(
                    a + pid_b * stride_ab + stride_am + offsets_k * stride_ak,
                    mask=mask_k,
                    other=0.0,
                ).to(tl.float32)
                accumulator1 += tl.sum(weight * vector1[None, :], axis=1)

        if FUSE_BIAS:
            if BETA_ZERO:
                output0 = accumulator0 * alpha
            else:
                bias0 = tl.load(
                    bias + pid_b * stride_bias_b + offsets_n * stride_bias_n,
                    mask=mask_n,
                    other=0.0,
                ).to(tl.float32)
                output0 = accumulator0 * alpha + bias0 * beta
        else:
            output0 = accumulator0

        tl.store(
            out + pid_b * stride_out_b + offsets_n * stride_out_n,
            output0,
            mask=mask_n,
        )
        if M == 2:
            if FUSE_BIAS:
                if BETA_ZERO:
                    output1 = accumulator1 * alpha
                else:
                    bias1 = tl.load(
                        bias
                        + pid_b * stride_bias_b
                        + stride_bias_m
                        + offsets_n * stride_bias_n,
                        mask=mask_n,
                        other=0.0,
                    ).to(tl.float32)
                    output1 = accumulator1 * alpha + bias1 * beta
            else:
                output1 = accumulator1
            tl.store(
                out + pid_b * stride_out_b + stride_out_m + offsets_n * stride_out_n,
                output1,
                mask=mask_n,
            )


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def small_m_nn_gemv_kernel(
    a,
    b,
    bias,
    out,
    alpha,
    beta,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_bias_b,
    stride_bias_m,
    stride_bias_n,
    stride_out_b,
    stride_out_m,
    stride_out_n,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FUSE_BIAS: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    BATCH: tl.constexpr = 1,
    LOGICAL_M: tl.constexpr = 1,
    DEFAULT_BLOCK_N: tl.constexpr = 1,
    DEFAULT_BLOCK_K: tl.constexpr = 1,
    DEFAULT_WARPS: tl.constexpr = 4,
):
    """Reduce one row against adjacent columns of NN or NT weights."""

    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_b = tl.program_id(2)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    mask_n = offsets_n < N
    a_base = a + pid_b * stride_ab + pid_m * stride_am
    b_base = b + pid_b * stride_bb + offsets_n[None, :] * stride_bn
    accumulator = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)

    for start in range(0, K, BLOCK_K):
        k = start + offsets_k
        vector = tl.load(a_base + k * stride_ak, mask=k < K, other=0).to(tl.float32)
        weight = tl.load(
            b_base + k[:, None] * stride_bk,
            mask=(k[:, None] < K) & mask_n[None, :],
            other=0,
        ).to(tl.float32)
        accumulator += vector[:, None] * weight

    result = tl.sum(accumulator, axis=0)
    if FUSE_BIAS:
        result *= alpha
        if not BETA_ZERO:
            bias_value = tl.load(
                bias
                + pid_b * stride_bias_b
                + pid_m * stride_bias_m
                + offsets_n * stride_bias_n,
                mask=mask_n,
                other=0,
            ).to(tl.float32)
            result += bias_value * beta
    tl.store(
        out + pid_b * stride_out_b + pid_m * stride_out_m + offsets_n * stride_out_n,
        result,
        mask=mask_n,
    )


@triton.jit(do_not_specialize=["alpha", "beta"])
def strided_gemm_kernel(
    a,
    b,
    bias,
    out,
    alpha,
    beta,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_ib: tl.constexpr,
    stride_im: tl.constexpr,
    stride_in: tl.constexpr,
    stride_out_b: tl.constexpr,
    stride_out_m: tl.constexpr,
    stride_out_n: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    FUSE_BIAS: tl.constexpr,
    BETA_ZERO: tl.constexpr,
    LINEAR_GRID: tl.constexpr,
    BATCH: tl.constexpr = 1,
):
    """Compute an NN or NT tile and optionally apply a bias epilogue."""

    if LINEAR_GRID:
        num_n = tl.cdiv(N, BLOCK_N)
        tiles_per_batch = tl.cdiv(M, BLOCK_M) * num_n
        pid = tl.program_id(0)
        pid_b = pid // tiles_per_batch
        tile = pid % tiles_per_batch
        pid_m = tile // num_n
        pid_n = tile % num_n
    else:
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        pid_b = tl.program_id(2)

    batch = pid_b.to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    mask_m = rows < M
    mask_n = cols < N
    a_tile = a + batch * stride_ab + rows[:, None] * stride_am
    b_tile = b + batch * stride_bb + cols[None, :] * stride_bn
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for k_start in range(0, K, BLOCK_K):
        k = k_start + offsets_k
        mask_k = k < K
        lhs = tl.load(
            a_tile + k[None, :] * stride_ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        rhs = tl.load(
            b_tile + k[:, None] * stride_bk,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        accumulator = tl.dot(lhs, rhs, acc=accumulator, input_precision="ieee")

    output_mask = mask_m[:, None] & mask_n[None, :]
    if FUSE_BIAS:
        accumulator *= alpha
        if not BETA_ZERO:
            bias_tile = tl.load(
                bias
                + batch * stride_ib
                + rows[:, None] * stride_im
                + cols[None, :] * stride_in,
                mask=output_mask,
                other=0.0,
            ).to(tl.float32)
            accumulator += beta * bias_tile
    tl.store(
        out
        + batch * stride_out_b
        + rows[:, None] * stride_out_m
        + cols[None, :] * stride_out_n,
        accumulator,
        mask=output_mask,
    )


def _gemv_candidates(configs, named_args, **kwargs):
    if configs and not configs[0].kwargs:
        # Default schedules inherit each upstream call's tile sizes and launch
        # width. Expand and model candidates already specify their own tiles.
        args = {**named_args, **kwargs}
        return [
            triton.Config(
                {
                    "BLOCK_N": args["DEFAULT_BLOCK_N"],
                    "BLOCK_K": args["DEFAULT_BLOCK_K"],
                },
                num_warps=args["DEFAULT_WARPS"],
                num_stages=1,
            )
        ]
    return configs


def _make_gemv_tuner(op, variant, entry):
    return libentry()(
        libtuner(
            configs=[
                triton.Config({}, num_warps=w, num_stages=1) for w in (2, 4, 8, 16)
            ],
            key=[
                "BATCH",
                "LOGICAL_M",
                "M",
                "N",
                "K",
                "stride_bk",
                "stride_bn",
                "stride_bias_m",
                "stride_bias_n",
                "FUSE_BIAS",
                "BETA_ZERO",
            ],
            flagtune_op_name=op,
            flagtune_expand_op_name="mthreads_small_m_gemv",
            flagtune_yaml_path=str(
                Path(__file__).resolve().parents[1] / f"{op}_mthreads_expand.yaml"
            ),
            flagtune_op_id=f"flaggems/{op}",
            flagtune_variant=variant,
            # BMM passes out as a dummy bias; keep its public three-dtype identity.
            flagtune_dtype_resolver=(
                (lambda args: (args["a"].dtype, args["b"].dtype, args["out"].dtype))
                if op == "bmm"
                else None
            ),
            prune_configs_by={"early_config_prune": _gemv_candidates},
            use_cuda_graph=True,
            disable_aabs=True,
            policy="flagtune",
        )(entry.jit_function)
    )


def _gemv_pair(op):
    return (
        _make_gemv_tuner(op, "gemv_nn", small_m_nn_gemv_kernel),
        _make_gemv_tuner(op, "gemv_nt", small_m_nt_gemv_kernel),
    )


addmm_gemv_nn, addmm_gemv_nt = _gemv_pair("addmm")
bmm_gemv_nn, bmm_gemv_nt = _gemv_pair("bmm")
baddbmm_gemv_nn, baddbmm_gemv_nt = _gemv_pair("baddbmm")

__all__ = [
    "strided_gemm_kernel",
    "small_m_nn_gemv_kernel",
    "small_m_nt_gemv_kernel",
    "addmm_gemv_nn",
    "addmm_gemv_nt",
    "bmm_gemv_nn",
    "bmm_gemv_nt",
    "baddbmm_gemv_nn",
    "baddbmm_gemv_nt",
]
