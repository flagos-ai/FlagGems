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
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.all import reduce_all
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.libentry import libentry

from .any import reduce_any
from .unique import _unique2

logger = logging.getLogger(__name__)


def launch_arg(BLOCK_M, BLOCK_N, N, num_warps):
    return BLOCK_M, min(BLOCK_N, triton.next_power_of_2(N)), num_warps


@triton.jit
def isin_by_comparation_impl(
    global_pid,
    in0_ravel_ptr: tl.tensor,
    in1_ravel_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: int,
    N: int,
    BLOCK_M: tl.constexpr,  # tile_size
    BLOCK_N: tl.constexpr,  # tile_size_1
    invert: tl.constexpr,
):
    row_off = global_pid * BLOCK_M
    rows = row_off + tl.arange(0, BLOCK_M)
    row_mask = rows < M

    # 为 in0 创建 [BLOCK_M, 1] 形状的索引
    in0_offsets = rows[:, None]  # [BLOCK_M, 1]

    # 初始化结果块
    block = tl.full([BLOCK_M, BLOCK_N], value=(1 if invert else 0), dtype=tl.int1)

    # 加载 in0，每行一个元素
    in0 = tl.load(
        in0_ravel_ptr + in0_offsets, row_mask[:, None], other=0
    )  # [BLOCK_M, 1]

    # 遍历 in1 的列
    for col_off in range(0, N, BLOCK_N):
        cols = col_off + tl.arange(0, BLOCK_N)
        col_mask = cols < N

        # 创建 2D mask
        mask = row_mask[:, None] & col_mask[None, :]

        # 加载 in1 的一块
        in1 = tl.load(
            in1_ravel_ptr + cols[None, :], col_mask[None, :], other=0
        )  # [1, BLOCK_N]

        if invert:
            block = tl.where(mask, block & (in0 != in1), block)
        else:
            block = tl.where(mask, block | (in0 == in1), block)

    # 沿列方向规约
    if invert:
        out = tl.reduce(block, axis=1, combine_fn=reduce_all)
    else:
        out = tl.reduce(block, axis=1, combine_fn=reduce_any)

    # 存储结果
    tl.store(out_ptr + rows, out, row_mask)


@libentry()
@triton.jit
def isin_by_comparation_kernel(
    in0_ravel_ptr: tl.tensor,
    in1_ravel_ptr: tl.tensor,  # in
    out_ptr: tl.tensor,  # out
    M: int,  # num_tasks
    N: int,  # num_tasks_1
    BLOCK_M: tl.constexpr,  # tile_size
    BLOCK_N: tl.constexpr,  # tile_size_1
    tiles_per_cta: int,
    invert: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    # grid-stride-loop style kernel
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        isin_by_comparation_impl(
            global_pid,
            in0_ravel_ptr,
            in1_ravel_ptr,  # in
            out_ptr,  # out
            M,
            N,
            BLOCK_M,
            BLOCK_N,
            invert,
        )


def isin_by_comparation(
    in0: torch.tensor,
    in1: torch.tensor,
    invert: bool,
):
    in0_ravel = in0.contiguous().ravel()
    in1_ravel = in1.contiguous().ravel()
    M = in0.numel()
    N = in1.numel()
    if M <= 1024:
        BLOCK_M, BLOCK_N, num_warps = launch_arg(1, 256, N, 4)
    elif M <= 3072:
        BLOCK_M, BLOCK_N, num_warps = launch_arg(2, 256, N, 4)
    elif M <= 6144:
        BLOCK_M, BLOCK_N, num_warps = launch_arg(4, 128, N, 4)
    elif M <= 9216:
        BLOCK_M, BLOCK_N, num_warps = launch_arg(4, 256, N, 8)
    else:
        BLOCK_M, BLOCK_N, num_warps = launch_arg(4, 128, N, 4)
    ctas_num = min(CORE_NUM, triton.cdiv(M, BLOCK_M))
    tiles_per_cta = triton.cdiv(M, BLOCK_M * ctas_num)
    grid = (ctas_num,)
    out = torch.empty_like(in0_ravel, dtype=torch.bool)
    with torch_device_fn.device(in0_ravel.device.index):
        isin_by_comparation_kernel[grid](
            in0_ravel,
            in1_ravel,  # in
            out,  # out
            M,
            N,
            BLOCK_M,
            BLOCK_N,
            tiles_per_cta=tiles_per_cta,
            invert=invert,
            num_warps=num_warps,
        )
    return out.view_as(in0)


@triton.jit
def isin_by_search_impl(
    global_pid,
    in0_ravel_ptr: tl.tensor,
    in1_sorted_ptr: tl.tensor,  # in
    out_ptr: tl.tensor,  # out
    M: int,  # num_tasks
    N: int,  # num_tasks_1
    log_n: tl.constexpr,
    BLOCK_M: tl.constexpr,  # tile_size
    invert: tl.constexpr,
):
    r = tl.arange(0, BLOCK_M)
    i0 = global_pid * BLOCK_M + r
    mask = i0 < M

    # load in0_ravel
    in0_ravel = tl.load(in0_ravel_ptr + i0, mask=mask)

    # Branchless lower_bound: update one of the two bounds on every step and
    # guard the out-of-range midpoint.  (A per-lane while_mask around tl.where
    # miscompiles on Ascend with Triton 3.5 and drops most matches.)
    out = tl.zeros_like(r).to(tl.int1)
    start = tl.zeros_like(r)
    end = start + N
    for i in range(log_n):
        mid = (start + end) >> 1
        valid = mid < N
        mid_val = tl.load(in1_sorted_ptr + mid, mask=valid, other=0)
        out = out | (valid & (mid_val == in0_ravel))
        less = valid & (mid_val < in0_ravel)
        start = tl.where(less, mid + 1, start)
        end = tl.where(valid & (mid_val >= in0_ravel), mid, end)

    # store out
    tl.store(out_ptr + i0, not out if invert else out, mask=mask)


@libentry()
@triton.jit
def isin_by_search_kernel(
    in0_ravel_ptr: tl.tensor,
    in1_sorted_ptr: tl.tensor,  # in
    out_ptr: tl.tensor,  # out
    M: int,  # num_tasks
    N: int,  # num_tasks_1
    log_n: tl.constexpr,
    BLOCK_M: tl.constexpr,  # tile_size
    tiles_per_cta: int,
    invert: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    # grid-stride-loop style kernel
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        isin_by_search_impl(
            global_pid,
            in0_ravel_ptr,
            in1_sorted_ptr,  # in
            out_ptr,  # out
            M,
            N,
            log_n,
            BLOCK_M,
            invert,
        )


def isin_by_search(
    in0: torch.tensor,
    in1: torch.tensor,
    invert: bool,
    unique_in0: bool,
    unique_in1: bool,
):
    # unique or sort or ravel
    if unique_in0:
        in0_ravel, unique_order, _ = _unique2(
            in0, sorted=True, return_inverse=True, return_counts=False
        )
    else:
        in0_ravel = in0.contiguous().ravel()
    if unique_in1:
        in1_ravel, _, _ = _unique2(
            in1, sorted=True, return_inverse=False, return_counts=False
        )
    else:
        in1_ravel, _ = torch.sort(in1.ravel())
    # launch kernel func
    M = in0_ravel.numel()
    N = in1_ravel.numel()
    if M <= 1048576:  # 2 ** 20 = 1024 * 1024
        _, BLOCK_M, num_warps = launch_arg(None, 512, M, 8)
    elif M <= 4194304:  # 2 ** 22 = 1024 * 4096
        _, BLOCK_M, num_warps = launch_arg(None, 1024, M, 8)
    elif M <= 8388608:  # 2 ** 23 = 1024 * 8192
        _, BLOCK_M, num_warps = launch_arg(None, 2048, M, 16)
    elif M <= 268435456:  # 2 ** 28 = 1024 * 262144
        _, BLOCK_M, num_warps = launch_arg(None, 4096, M, 32)
    else:
        _, BLOCK_M, num_warps = launch_arg(None, 2048, M, 16)
    log_n = int(math.log2(N)) + 1
    ctas_num = min(CORE_NUM, triton.cdiv(M, BLOCK_M))
    tiles_per_cta = triton.cdiv(M, BLOCK_M * ctas_num)
    grid = (ctas_num,)
    out = torch.empty_like(in0_ravel, dtype=torch.bool)
    with torch_device_fn.device(in0_ravel.device.index):
        isin_by_search_kernel[grid](
            in0_ravel,
            in1_ravel,  # in
            out,  # out
            M,
            N,
            log_n,
            BLOCK_M,
            tiles_per_cta=tiles_per_cta,
            invert=invert,
            num_warps=num_warps,
        )
    if unique_in0:
        out = torch.gather(out, 0, unique_order.ravel().to(torch.int64))
    return out.view_as(in0)


def _isin_scalar_comparison(scalar, tensor, invert, scalar_is_first):
    """Scalar-vs-tensor isin without sorting the tensor.

    ``isin_by_search`` sorts the whole ``in1`` tensor, which dominates runtime
    for scalar queries (tens of ms for a 512K tensor vs 0.1 ms for the native
    op).  A scalar membership query is one elementwise compare plus a
    reduction, so reuse the pointwise ``eq``/``ne`` kernels and gems
    ``any``/``all``.  ``isin(scalar, tensor)`` returns a 0-dim bool, while
    ``isin(tensor, scalar)`` returns a tensor of the input's shape.
    """
    from flag_gems.ops.all import all as gems_all
    from flag_gems.ops.any import any as gems_any
    from flag_gems.ops.eq import eq as gems_eq
    from flag_gems.ops.ne import ne as gems_ne

    scalar_tensor = torch.tensor(scalar, device=tensor.device)
    compared = (gems_ne if invert else gems_eq)(tensor, scalar_tensor)
    if not scalar_is_first:
        return compared
    reduced = (gems_all if invert else gems_any)(compared)
    return reduced.reshape(())


def isin(
    in0,
    in1,
    *,
    assume_unique: bool = False,
    invert: bool = False,
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND ISIN")
    scalar_side = None
    if not torch.is_tensor(in0):
        assert torch.is_tensor(in1)
        scalar_side = ("in0", in0, in1)
        in0 = torch.tensor(in0, device=in1.device)
    elif not torch.is_tensor(in1):
        assert torch.is_tensor(in0)
        scalar_side = ("in1", in1, in0)
        in1 = torch.tensor(in1, device=in0.device)
    if in0.numel() == 0 or in1.numel() == 0:
        return torch.zeros_like(in0, dtype=torch.bool)
    if (
        scalar_side is not None
        and max(in0.numel(), in1.numel()) > 12288
        and max(in0.numel(), in1.numel()) <= 100000000
    ):
        side, scalar, tensor = scalar_side
        return _isin_scalar_comparison(scalar, tensor, invert, side == "in0")
    elif in0.numel() <= 12288 and in1.numel() <= 12288:
        return isin_by_comparation(in0, in1, invert)
    elif in0.numel() > 100000000 or in1.numel() > 100000000:
        in0_ravel = in0.contiguous().ravel()
        in1_ravel = torch.unique(in1.contiguous().ravel())
        in1_sorted, _ = torch.sort(in1_ravel)
        M = in0_ravel.numel()
        N = in1_sorted.numel()
        BLOCK_M = 512
        log_n = int(math.log2(N)) + 1
        ctas_num = min(CORE_NUM, triton.cdiv(M, BLOCK_M))
        tiles_per_cta = triton.cdiv(M, BLOCK_M * ctas_num)
        grid = (ctas_num,)
        out = torch.empty_like(in0_ravel, dtype=torch.bool)
        with torch_device_fn.device(in0_ravel.device.index):
            isin_by_search_kernel[grid](
                in0_ravel,
                in1_sorted,
                out,
                M,
                N,
                log_n,
                BLOCK_M,
                tiles_per_cta=tiles_per_cta,
                invert=invert,
                num_warps=8,
            )
        return out.view_as(in0)
    elif assume_unique or in1.numel() <= 4194304:
        return isin_by_search(in0, in1, invert, unique_in0=False, unique_in1=False)
    else:
        return isin_by_search(in0, in1, invert, unique_in0=False, unique_in1=True)
