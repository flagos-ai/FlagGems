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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.gemm_contract import matrix_contract

from . import mm_tiles
from .bmm.gemm import use_tuned_path
from .mv import launch_default_mv

logger = logging.getLogger(__name__)


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K"])
def mm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    pid = ext.program_id(0)

    # --------------------------
    # match naming: num_pid_m, num_pid_n
    # --------------------------
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)

    # reorder for L2
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    group_size_m = min(num_pid_m - group_id * GROUP_M, GROUP_M)

    pid_m = group_id * GROUP_M + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # --------------------------
    # match naming: offs_am, offs_bn, offs_k
    # --------------------------
    offs_am = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_bn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # contiguous aligned offsets (ram/rbn -> offs_am/offs_bn)
    offs_am_cont = tl.max_contiguous(tl.multiple_of(offs_am % M, BLOCK_M), BLOCK_M)
    offs_bn_cont = tl.max_contiguous(tl.multiple_of(offs_bn % N, BLOCK_N), BLOCK_N)
    offs_am_64 = offs_am_cont.to(tl.int64)
    offs_bn_64 = offs_bn_cont.to(tl.int64)

    # previous K multiple
    # prev_k_mult = prev_multiple_of(K, BLOCK_K)
    prev_k_mult = tl.cdiv(K, BLOCK_K) * BLOCK_K - BLOCK_K

    # accumulator
    if IS_FP64:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # --------------------------
    # main K loop
    # --------------------------
    for start_k in range(0, prev_k_mult, BLOCK_K):
        rk = (start_k + offs_k).to(tl.int64)

        a = tl.load(a_ptr + (offs_am_64[:, None] * stride_am + rk[None, :] * stride_ak))
        b = tl.load(b_ptr + (rk[:, None] * stride_bk + offs_bn_64[None, :] * stride_bn))

        if a.dtype != b.dtype:
            a = a.to(c_ptr.dtype.element_ty)
            b = b.to(c_ptr.dtype.element_ty)

        if IS_FP64:
            accumulator += tl.dot(a, b, out_dtype=tl.float64, allow_tf32=False)
        else:
            accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # --------------------------
    # loop peel
    # --------------------------
    rk = prev_k_mult + offs_k
    mask_k = rk < K
    rk_64 = rk.to(tl.int64)

    a = tl.load(
        a_ptr + (offs_am_64[:, None] * stride_am + rk_64[None, :] * stride_ak),
        mask=mask_k[None, :],
        other=0.0,
    )
    b = tl.load(
        b_ptr + (rk_64[:, None] * stride_bk + offs_bn_64[None, :] * stride_bn),
        mask=mask_k[:, None],
        other=0.0,
    )

    if a.dtype != b.dtype:
        a = a.to(c_ptr.dtype.element_ty)
        b = b.to(c_ptr.dtype.element_ty)

    if IS_FP64:
        accumulator += tl.dot(a, b, out_dtype=tl.float64, allow_tf32=False)
    else:
        accumulator += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    # cast to output dtype
    accumulator = accumulator.to(c_ptr.dtype.element_ty)

    # --------------------------
    # rematerialize offsets for store
    # (match naming: offs_cm, offs_cn)
    # --------------------------
    offs_cm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    c_ptr = c_ptr + (
        offs_cm.to(tl.int64)[:, None] * stride_cm
        + offs_cn.to(tl.int64)[None, :] * stride_cn
    )
    mask_store = (offs_cm < M)[:, None] & (offs_cn < N)[None, :]

    tl.store(c_ptr, accumulator, mask=mask_store)


_MM_DEFAULT = triton.Config(
    {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8},
    num_stages=1,
    num_warps=4,
)


def _prune_mm_configs(configs, named_args, **kwargs):
    driver = triton.runtime.driver.active
    lds = driver.utils.get_device_properties(driver.get_current_device())[
        "max_shared_mem"
    ]
    size = max(named_args["a_ptr"].element_size(), named_args["b_ptr"].element_size())
    return [
        cfg
        for cfg in configs
        if (cfg.kwargs["BLOCK_M"] + cfg.kwargs["BLOCK_N"])
        * cfg.kwargs["BLOCK_K"]
        * size
        * max(1, cfg.num_stages - 1)
        <= lds
    ]


_tuned_mm = libentry(cache_binding=True)(
    libtuner(
        configs=[_MM_DEFAULT],
        key=runtime.common.OP_KEY_ORDERS["mm_hygon"],
        prune_configs_by={"early_config_prune": _prune_mm_configs},
        policy="flagtune",
        flagtune_op_name="mm",
        flagtune_expand_op_name="mm_hygon",
        flagtune_op_id="flaggems/mm",
        flagtune_variant="hygon_gemm",
        use_cuda_graph=True,
    )(mm_kernel.fn)
)


_ordered_datatypes = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def get_higher_dtype(a, b):
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


@matrix_contract(2)
def mm(a, b):
    logger.debug("GEMS_HYGON MM")
    device = a.device
    # handle non-contiguous inputs if necessary
    s_a0, s_a1 = a.stride()
    if s_a0 > 1 and s_a1 > 1:
        a = a.contiguous()
        s_a0, s_a1 = a.stride()
    s_b0, s_b1 = b.stride()
    if s_b0 > 1 and s_b1 > 1:
        b = b.contiguous()
        s_b0, s_b1 = b.stride()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    # allocates output
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=device, dtype=c_dtype)
    return _launch_mm(a, b, c, s_a0, s_a1, s_b0, s_b1, N, 1)


def _launch_mm(
    a,
    b,
    c,
    s_a0=None,
    s_a1=None,
    s_b0=None,
    s_b1=None,
    s_c0=None,
    s_c1=None,
):
    M, K = a.shape
    N = b.shape[1]
    if M == 0 or N == 0:
        return c
    if K == 0:
        return c.zero_()
    if s_a0 is None:
        s_a0, s_a1 = a.stride()
    if s_b0 is None:
        s_b0, s_b1 = b.stride()
    if s_c0 is None:
        s_c0, s_c1 = c.stride()
    with torch_device_fn.device(a.device):
        tuned = use_tuned_path(_tuned_mm.fn, a_ptr=a, b_ptr=b, c_ptr=c)
        if not tuned and mm_tiles.supports_tiles(a, b, c):
            if N == 1:
                if launch_default_mv(a, b[:, 0], c[:, 0]):
                    return c
            elif M == 1:
                if launch_default_mv(b.t(), a[0], c[0]):
                    return c
            elif mm_tiles.launch_mm(a, b, c):
                return c
        if tuned:
            grid = lambda META: (
                triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
            )
            _tuned_mm[grid](
                a,
                b,
                c,
                M,
                N,
                K,
                s_a0,
                s_a1,
                s_b0,
                s_b1,
                s_c0,
                s_c1,
                IS_FP64=a.dtype == torch.float64,
            )
        else:
            grid = (((M + 63) // 64) * ((N + 63) // 64),)
            mm_kernel[grid](
                a,
                b,
                c,
                M,
                N,
                K,
                s_a0,
                s_a1,
                s_b0,
                s_b1,
                s_c0,
                s_c1,
                BLOCK_M=64,
                BLOCK_N=64,
                BLOCK_K=32,
                GROUP_M=8,
                num_stages=1,
                num_warps=4,
                num_ldmatrixes=0,
                IS_FP64=a.dtype == torch.float64,
            )
    return c


@matrix_contract(2, out=True)
def mm_out(a, b, *, out):
    logger.debug("GEMS_HYGON MM_OUT")
    # handle non-contiguous inputs if necessary
    s_a0, s_a1 = a.stride()
    if s_a0 > 1 and s_a1 > 1:
        a = a.contiguous()
        s_a0, s_a1 = a.stride()
    s_b0, s_b1 = b.stride()
    if s_b0 > 1 and s_b1 > 1:
        b = b.contiguous()
        s_b0, s_b1 = b.stride()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    s_c0, s_c1 = out.stride()
    return _launch_mm(a, b, out, s_a0, s_a1, s_b0, s_b1, s_c0, s_c1)
