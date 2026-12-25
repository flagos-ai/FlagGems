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

import torch
import triton
import triton.language as tl

from flag_gems.fused.matmul_bias_activation import (
    matmul_bias_activation as default_matmul_bias_activation,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    import triton.experimental.tle as tle_api
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:
    tle_api = None
    tle = None
    TensorDescriptor = None

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.deprecated.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

# Device-side TMA/TME tensor descriptors need a scratch allocator. This callback
# only provides the kernel-required global scratch with an ordinary allocation.
_DESC_OK = hasattr(triton, "set_allocator") and hasattr(tl, "make_tensor_descriptor")


def _tle_supported():
    if tle_api is None:
        return False
    primitives = (
        "gpu.alloc",
        "gpu.copy",
        "gpu.warp_specialize",
        "gpu.wgmma",
        "gpu.wgmma_wait",
        "pipe",
        "pipe.reader",
        "pipe.reader.wait",
        "pipe.reader.release",
        "pipe.writer",
        "pipe.writer.acquire",
        "pipe.writer.commit",
    )
    # FlagTree releases expose either the per-backend primitive whitelist or
    # the older aggregate capability query.
    if hasattr(tle_api, "is_primitive_supported"):
        return all(
            tle_api.is_primitive_supported("mthreads", name) for name in primitives
        )
    if hasattr(tle_api, "is_tle_supported"):
        return tle_api.is_tle_supported(primitives)
    return False


_TLE_OK = _tle_supported()


def _tme_pre_hook(args):
    args["a_desc"].block_shape = [args["BLOCK_M"], args["BLOCK_K"]]
    args["b_desc"].block_shape = [args["BLOCK_K"], args["BLOCK_N"]]


@triton.jit
def _tme_producer(
    a_desc,
    b_desc,
    writer,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    for k in range(tl.cdiv(K, BLOCK_K)):
        slot = writer.acquire(k)
        tle.gpu.copy(
            a_desc,
            slot.a,
            (BLOCK_M, BLOCK_K),
            offsets=(tl.program_id(0) * BLOCK_M, k * BLOCK_K),
        )
        tle.gpu.copy(
            b_desc,
            slot.b,
            (BLOCK_K, BLOCK_N),
            offsets=(k * BLOCK_K, tl.program_id(1) * BLOCK_N),
        )
        writer.commit(k)


@triton.jit
def _tme_consumer(
    out,
    bias_ptr,
    reader,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIDE_BIAS: tl.constexpr,
):
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k in range(tl.cdiv(K, BLOCK_K)):
        result = reader.wait(k)
        acc = tle.gpu.wgmma(result.slot.a, result.slot.b, acc, trans_b=False)
        acc = tle.gpu.wgmma_wait(0, acc)
        reader.release(k)
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    bias = tl.load(bias_ptr + cols * STRIDE_BIAS, cols < N, other=0.0)
    acc += bias[None, :].to(tl.float32)
    acc = tl.where(acc != acc, acc, tl.maximum(acc, 0.0))
    tl.store(
        out + rows[:, None] * N + cols[None, :],
        acc.to(out.dtype.element_ty),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@libentry()
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "STAGES": stages},
            num_warps=warps,
            num_stages=1,
            pre_hook=_tme_pre_hook,
        )
        for bm, bn, bk, stages, warps in (
            (128, 128, 64, 3, 4),
            (128, 256, 64, 3, 8),
            (256, 128, 64, 3, 8),
            (256, 256, 32, 3, 16),
        )
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _matmul_bias_relu_tme_kernel(
    a_desc,
    b_desc,
    bias_ptr,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    STRIDE_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr,
):
    # A dedicated producer overlaps TME copies with SQMMA, while the consumer
    # keeps the FP32 accumulator through bias and ReLU until the final store.
    a = tle.gpu.alloc((STAGES, BLOCK_M, BLOCK_K), a_desc.dtype)
    b = tle.gpu.alloc((STAGES, BLOCK_K, BLOCK_N), b_desc.dtype)
    pipe = tle.pipe(capacity=STAGES, a=a, b=b)
    tle.gpu.warp_specialize(
        (
            (
                _tme_consumer,
                (
                    out,
                    bias_ptr,
                    pipe.reader(),
                    M,
                    N,
                    K,
                    BLOCK_M,
                    BLOCK_N,
                    BLOCK_K,
                    STRIDE_BIAS,
                ),
            ),
            (
                _tme_producer,
                (a_desc, b_desc, pipe.writer(), M, N, K, BLOCK_M, BLOCK_N, BLOCK_K),
            ),
        ),
        (4,),
        (64,),
    )


def _alloc_fn(size, alignment, stream):
    return torch.empty(
        size,
        dtype=torch.int8,
        device=torch.device("musa", torch_device_fn.current_device()),
    )


def _broadcastable_to(s1, s2):
    r1 = len(s1)
    if r1 == 0:
        return True
    r2 = len(s2)
    if r1 > r2:
        return False
    d = r2 - r1
    for i in range(r1):
        if s1[i] == 1 or s1[i] == s2[d + i]:
            continue
        return False
    return True


# ---------------------------------------------------------------------------
# Tensor-descriptor path for half/bfloat16 (hardware TME bulk tile copies).
# ---------------------------------------------------------------------------
@libentry()
@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=2
        ),
        triton.Config(
            {"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=16, num_stages=2
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=4
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8, num_stages=2
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3
        ),
    ],
    key=["M", "N", "K", "DTYPE_ID"],
)
@triton.jit
def _matmul_bias_relu_desc_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_bias,
    stride_cm,
    stride_cn,
    DTYPE_ID,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SCALAR_BIAS: tl.constexpr,
    PRECISION: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(
        a_ptr, [M, K], [stride_am, stride_ak], [BLOCK_M, BLOCK_K]
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr, [K, N], [stride_bk, stride_bn], [BLOCK_K, BLOCK_N]
    )

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = a_desc.load([pid_m * BLOCK_M, k * BLOCK_K])
        b = b_desc.load([k * BLOCK_K, pid_n * BLOCK_N])
        acc = tl.dot(a, b, acc, input_precision=PRECISION)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if SCALAR_BIAS:
        acc = acc + tl.load(bias_ptr).to(tl.float32)
    else:
        bias = tl.load(bias_ptr + offs_n * stride_bias, mask=offs_n < N, other=0.0)
        acc = acc + bias[None, :].to(tl.float32)

    # ReLU that preserves NaN (torch.relu propagates NaN) and maps -inf to 0.
    acc = tl.where(acc != acc, acc, tl.maximum(acc, 0.0))

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(
        c_ptrs,
        acc.to(c_ptr.dtype.element_ty),
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _prune_pointer_configs(configs, named_args, **kwargs):
    if named_args["DTYPE_ID"] == 1:
        # tf32x3 expands shared-memory use; 32-wide K tiles stay within the
        # MUSA limit and avoid unsafe short-K lowering of 64-wide tiles.
        return [config for config in configs if config.kwargs["BLOCK_K"] == 32]
    return [
        config
        for config in configs
        if not config.kwargs.get("enable_backend_opt", False)
    ]


# ---------------------------------------------------------------------------
# Pointer path: fp32 with tf32x3 tensor-core emulation (exact-ish, used where
# the single-pass tf32 emulation would leave the tolerance) and any layout that
# cannot be expressed as a tensor descriptor.
# ---------------------------------------------------------------------------
@libentry()
@triton.autotune(
    configs=[
        # TF32x3 needs smaller tiles and a shallow pipeline to avoid register
        # pressure. Keep the backend optimizer confined to this FP32 path;
        # some half-precision descriptor tiles miscompile with it enabled.
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 64,
                "BLOCK_K": 32,
                "enable_backend_opt": True,
            },
            num_warps=4,
            num_stages=1,
        ),
        triton.Config(
            {
                "BLOCK_M": 64,
                "BLOCK_N": 128,
                "BLOCK_K": 32,
                "enable_backend_opt": True,
            },
            num_warps=4,
            num_stages=1,
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 64}, num_warps=8, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3
        ),
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=3
        ),
    ],
    key=["M", "N", "K", "DTYPE_ID"],
    prune_configs_by={"early_config_prune": _prune_pointer_configs},
)
@triton.jit
def _matmul_bias_relu_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_bias,
    stride_cm,
    stride_cn,
    DTYPE_ID,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SCALAR_BIAS: tl.constexpr,
    PRECISION: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_mask = offs_k[None, :] < (K - k * BLOCK_K)
        a = tl.load(a_ptrs, mask=m_mask & k_mask, other=0.0)
        b = tl.load(
            b_ptrs, mask=(offs_k[:, None] < (K - k * BLOCK_K)) & n_mask, other=0.0
        )
        acc = tl.dot(a, b, acc, input_precision=PRECISION)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if SCALAR_BIAS:
        acc = acc + tl.load(bias_ptr).to(tl.float32)
    else:
        bias = tl.load(bias_ptr + offs_n * stride_bias, mask=offs_n < N, other=0.0)
        acc = acc + bias[None, :].to(tl.float32)

    acc = tl.where(acc != acc, acc, tl.maximum(acc, 0.0))

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask & n_mask)


# ---------------------------------------------------------------------------
# Split-K path for shapes that cannot fill the machine with output tiles: each
# program reduces one K slice of an output tile into an fp32 partial workspace,
# then a cheap reduction adds the bias and applies ReLU.
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _matmul_bias_relu_splitk_kernel(
    a_ptr,
    b_ptr,
    p_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    k_chunk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT: tl.constexpr,
):
    a_desc = tl.make_tensor_descriptor(
        a_ptr, [M, K], [stride_am, stride_ak], [BLOCK_M, BLOCK_K]
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr, [K, N], [stride_bk, stride_bn], [BLOCK_K, BLOCK_N]
    )

    split = tl.program_id(1)
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    k_start = split * k_chunk
    k_end = min(k_start + k_chunk, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    n_steps = tl.cdiv(k_end - k_start, BLOCK_K)
    for i in range(0, n_steps):
        k0 = k_start + i * BLOCK_K
        a = a_desc.load([pid_m * BLOCK_M, k0])
        b = b_desc.load([k0, pid_n * BLOCK_N])
        acc = tl.dot(a, b, acc)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    p_ptrs = p_ptr + split * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(p_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


@libentry()
@triton.jit
def _splitk_reduce_kernel(
    p_ptr,
    bias_ptr,
    c_ptr,
    MN,
    N,
    stride_bias,
    SPLIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(p_ptr + s * MN + idx, mask=mask, other=0.0)
    n = idx % N
    bias = tl.load(bias_ptr + n * stride_bias, mask=mask, other=0.0)
    acc = acc + bias.to(tl.float32)
    acc = tl.where(acc != acc, acc, tl.maximum(acc, 0.0))
    tl.store(c_ptr + idx, acc.to(c_ptr.dtype.element_ty), mask=mask)


def _descriptor_ok(t):
    if t.stride(-1) != 1:
        return False
    if t.data_ptr() % 16 != 0:
        return False
    return (t.stride(0) * t.element_size()) % 16 == 0


def _specialized_matmul_bias_activation(input, weight, bias):
    M, K = input.shape
    N = weight.shape[1]
    assert input.shape[1] == weight.shape[0], "Incompatible dimensions"
    assert _broadcastable_to(bias.shape, (M, N)), "Incompatible input shape"
    out_dtype = (
        input.dtype
        if input.dtype is weight.dtype
        else torch.promote_types(input.dtype, weight.dtype)
    )
    out = torch.empty((M, N), device=input.device, dtype=out_dtype)
    if M == 0 or N == 0:
        return out

    scalar_bias = bias.numel() == 1
    stride_bias = 0 if scalar_bias else bias.stride(-1)
    dtype = input.dtype
    is_f32 = dtype is torch.float32
    if is_f32:
        dtype_id = 1
    elif dtype is torch.float16:
        dtype_id = 0
    else:
        dtype_id = 2

    desc_ok = (
        _DESC_OK
        and M >= 16
        and N >= 16
        and K >= 64
        and _descriptor_ok(input)
        and _descriptor_ok(weight)
    )

    if desc_ok and not is_f32:
        triton.set_allocator(_alloc_fn)
        # Shapes with too few 128x128 output tiles leave most of the machine
        # idle; reduce each K slice in a separate program instead.
        if K >= 2048 and triton.cdiv(M, 128) * triton.cdiv(N, 128) < 32:
            split = 4
            k_chunk = triton.cdiv(triton.cdiv(K, 64), split) * 64
            partials = torch.empty(
                (split, M, N), device=input.device, dtype=torch.float32
            )
            _matmul_bias_relu_splitk_kernel[
                (triton.cdiv(M, 128) * triton.cdiv(N, 128), split)
            ](
                input,
                weight,
                partials,
                M,
                N,
                K,
                input.stride(0),
                input.stride(1),
                weight.stride(0),
                weight.stride(1),
                k_chunk,
                BLOCK_M=128,
                BLOCK_N=128,
                BLOCK_K=64,
                GROUP_M=8,
                SPLIT=split,
                num_warps=8,
                num_stages=3,
            )
            mn = M * N
            _splitk_reduce_kernel[(triton.cdiv(mn, 1024),)](
                partials,
                bias,
                out,
                mn,
                N,
                stride_bias,
                SPLIT=split,
                BLOCK=1024,
                num_warps=4,
            )
            return out
    # Small outputs cannot amortize the producer setup; retain the descriptor
    # path below for them (including the 384-square benchmark).
    if (
        desc_ok
        and not is_f32
        and _TLE_OK
        and M >= 128
        and N >= 128
        and triton.cdiv(M, 128) * triton.cdiv(N, 128) >= 16
    ):
        a_desc = TensorDescriptor.from_tensor(input, [1, 1])
        b_desc = TensorDescriptor.from_tensor(weight, [1, 1])
        _matmul_bias_relu_tme_kernel[
            lambda meta: (
                triton.cdiv(M, meta["BLOCK_M"]),
                triton.cdiv(N, meta["BLOCK_N"]),
            )
        ](a_desc, b_desc, bias, out, M, N, K, stride_bias, enable_backend_opt=True)
        return out

    if desc_ok and not is_f32:
        grid = lambda META: (
            triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        )
        _matmul_bias_relu_desc_kernel[grid](
            input,
            weight,
            bias,
            out,
            M,
            N,
            K,
            input.stride(0),
            input.stride(1),
            weight.stride(0),
            weight.stride(1),
            stride_bias,
            out.stride(0),
            out.stride(1),
            dtype_id,
            GROUP_M=8,
            SCALAR_BIAS=scalar_bias,
            PRECISION="ieee",
        )
        return out

    precision = "tf32x3" if is_f32 else "ieee"
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    _matmul_bias_relu_kernel[grid](
        input,
        weight,
        bias,
        out,
        M,
        N,
        K,
        input.stride(0),
        input.stride(1),
        weight.stride(0),
        weight.stride(1),
        stride_bias,
        out.stride(0),
        out.stride(1),
        dtype_id,
        GROUP_M=8,
        SCALAR_BIAS=scalar_bias,
        PRECISION=precision,
    )
    return out


def matmul_bias_activation(input, weight, bias):
    logger.debug("GEMS_MTHREADS MATMUL_BIAS_ACTIVATION")
    if (
        input.device.type != "musa"
        or input.dtype not in _SUPPORTED_DTYPES
        or input.ndim != 2
        or weight.ndim != 2
        or weight.device != input.device
        or weight.dtype != input.dtype
        or bias.device != input.device
        or bias.dtype != input.dtype
        or input.numel() == 0
        or weight.numel() == 0
        or not (
            bias.numel() == 1
            or (bias.ndim == 1 and bias.shape[0] == weight.shape[1])
            or (bias.ndim == 2 and bias.shape == (1, weight.shape[1]))
        )
    ):
        return default_matmul_bias_activation(input, weight, bias)
    with torch_device_fn.device(input.device):
        return _specialized_matmul_bias_activation(input, weight, bias)
