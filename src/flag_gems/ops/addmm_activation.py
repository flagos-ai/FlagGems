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
import warnings

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import broadcastable_to, libentry, libtuner, tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.device_info import get_max_shared_memory

tanh = tl_extra_shim.tanh
pow = tl_extra_shim.pow

logger = logging.getLogger(__name__)


def _config_smem_bytes(config, elem_size):
    bm = config.kwargs["BLOCK_SIZE_M"]
    bn = config.kwargs["BLOCK_SIZE_N"]
    bk = config.kwargs["BLOCK_SIZE_K"]
    return (bm * bk + bk * bn) * elem_size * config.num_stages


def _prune_oversized_configs(configs, named_args, **kwargs):
    """Drop autotune configs whose pipelined tiles cannot fit in shared memory.

    The tuning space is shared across backends, and a 256x128x128 fp32 config
    at two stages needs 384 KB -- fine on Hopper, but a hard launch failure on
    the 64 KB devices (Hygon). Removing them before the first launch keeps the
    tuner from aborting the whole operator on the first oversized candidate.
    """
    limit = get_max_shared_memory()
    if not limit:
        return configs
    args = {**named_args, **kwargs}
    if args.get("MANUAL_FP64", False):
        # One small tile keeps the MetaX manual fp64 loop cheap to autotune.
        return [
            triton.Config(
                {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 16},
                num_warps=4,
                num_stages=1,
            )
        ]
    elem_size = 8 if args.get("IS_FP64", False) else 4
    kept = [c for c in configs if _config_smem_bytes(c, elem_size) <= limit]
    if kept:
        return kept
    # Nothing in the backend's tuning space fits (the shipped space is tuned
    # for parts with 160-227 KB; an fp64 launch on a 64 KB device needs a
    # smaller tile than any of them). Synthesize the smallest legal tile rather
    # than handing the launcher an oversized one and failing on every call.
    return [
        triton.Config(
            {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 16},
            num_warps=4,
            num_stages=1,
        )
    ]


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("addmm"),
    key=["M", "N", "K"],
    strategy=["align32", "align32", "align32"],
    prune_configs_by={"early_config_prune": _prune_oversized_configs},
    warmup=5,
    rep=10,
    flagtune_op_name="addmm",
)
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_activation_kernel(
    a_ptr,
    b_ptr,
    i_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_im,
    stride_in,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    USE_GELU: tl.constexpr = False,
    IS_FP64: tl.constexpr = False,
    MANUAL_FP64: tl.constexpr = False,
):
    pid_m = ext.program_id(0)
    pid_n = ext.program_id(1)

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    if IS_FP64:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    if IS_FP64 and MANUAL_FP64:
        # MACA's tl.dot lowering returns wrong fp64 results; accumulate the
        # outer product one contraction step at a time instead.
        for k in range(0, K):
            a_col = tl.load(
                a_ptr + offs_am * stride_am + k * stride_ak,
                mask=offs_am < M,
                other=0.0,
            )
            b_row = tl.load(
                b_ptr + k * stride_bk + offs_bn * stride_bn,
                mask=offs_bn < N,
                other=0.0,
            )
            accumulator += a_col[:, None] * b_row[None, :]
    else:
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            a = tl.load(
                a_ptrs,
                mask=(offs_am[:, None] < M) & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=(offs_k[:, None] < K - k * BLOCK_SIZE_K) & (offs_bn[None, :] < N),
                other=0.0,
            )
            if IS_FP64:
                accumulator += tl.dot(a, b, allow_tf32=False)
            else:
                accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    i_ptrs = i_ptr + stride_im * offs_cm[:, None] + stride_in * offs_cn[None, :]
    bias = tl.load(i_ptrs, mask=c_mask, other=0.0)

    accumulator = accumulator * alpha + bias * beta

    if USE_GELU:
        # GELU with tanh approximation (matches aten::_addmm_activation use_gelu=True)
        # Route by accumulator dtype: float32 truncation cannot meet float64's
        # tolerance, so fp64 evaluates the activation in double precision too.
        # fp16/bf16 and fp32 keep their existing fp32 evaluation.
        if IS_FP64:
            acc_gelu = accumulator
        else:
            acc_gelu = accumulator.to(tl.float32)
        accumulator = (
            0.5
            * acc_gelu
            * (1 + tanh(acc_gelu * 0.79788456 * (1 + 0.044715 * pow(acc_gelu, 2))))
        )
    else:
        # ReLU (default activation)
        accumulator = tl.where(accumulator > 0, accumulator, 0.0)

    c = accumulator.to(bias.dtype)
    tl.store(c_ptrs, c, mask=c_mask)


def addmm_activation(bias, mat1, mat2, *, beta=1, alpha=1, use_gelu=False, out=None):
    assert mat1.shape[1] == mat2.shape[0], "Incompatible dimensions"
    assert broadcastable_to(
        bias.shape, (mat1.shape[0], mat2.shape[1])
    ), "Incompatible input shape"
    M, K = mat1.shape
    _, N = mat2.shape

    logger.debug(
        "GEMS ADDMM_ACTIVATION, [shape info]: [-, %s, %s, %s](batch, M, N, K), "
        "use_gelu: %s",
        M,
        N,
        K,
        use_gelu,
    )
    mat1 = mat1.contiguous()
    if out is None:
        out = torch.empty((M, N), device=mat1.device, dtype=mat1.dtype)
    else:
        assert out.shape == (M, N), "Incompatible output shape"
    bias = bias.broadcast_to((M, N))

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_SIZE_M"]),
        triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    with torch_device_fn.device(mat1.device):
        addmm_activation_kernel[grid](
            mat1,
            mat2,
            bias,
            out,
            alpha,
            beta,
            M,
            N,
            K,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            bias.stride(0),
            bias.stride(1),
            out.stride(0),
            out.stride(1),
            USE_GELU=use_gelu,
            IS_FP64=mat1.dtype == torch.float64,
            MANUAL_FP64=mat1.dtype == torch.float64
            and runtime.device.vendor_name == "metax",
        )
    return out


def addmm_activation_out(bias, mat1, mat2, *, beta=1, alpha=1, use_gelu=False, out):
    logger.debug("GEMS ADDMM_ACTIVATION_OUT")
    return addmm_activation(
        bias, mat1, mat2, beta=beta, alpha=alpha, use_gelu=use_gelu, out=out
    )


def _addmm_activation(bias, mat1, mat2, *, beta=1, alpha=1, use_gelu=False, out=None):
    warnings.warn(
        "_addmm_activation is deprecated and will be removed in a future release; "
        "use addmm_activation instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return addmm_activation(
        bias, mat1, mat2, beta=beta, alpha=alpha, use_gelu=use_gelu, out=out
    )


def _addmm_activation_out(bias, mat1, mat2, *, beta=1, alpha=1, use_gelu=False, out):
    warnings.warn(
        "_addmm_activation_out is deprecated and will be removed in a future release; "
        "use addmm_activation_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return addmm_activation_out(
        bias, mat1, mat2, beta=beta, alpha=alpha, use_gelu=use_gelu, out=out
    )
