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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

rsqrt = tl_extra_shim.rsqrt
logger = logging.getLogger(__name__)

MAX_BLOCK_HW = 2048
MAX_BLOCK_HW_BACKWARD = 512
GRID_DIM_X = 24
MAX_FLAT_BLOCK = 16384
MAX_FLAT_TWO_PASS_BLOCK = 4096
MAX_FLAT_N = 4
# Forward tiling policy (gcu400 measurements, 2026-11-17):
# - num_warps=1 hits a codegen pathology once a tile reaches 2048 elements
#   ([2,1024]: 81.6us vs 23.4us at [2,512] on (16,16,8,88)), so rows covered
#   by a single tile keep BG*BH <= 1024 elements at num_warps=1.
# - Long rows (HW > 1024) prefer the largest BLOCK_HW inside the DSM budget:
#   [2,8192] nw2 = 70.7us vs [2,2048] nw1 = 167.7us on (20,6,65536).
DSM_BUDGET = 448 * 1024
DSM_HARD_BUDGET = 768 * 1024
DSM_LIVE_TILES = 6
SMALL_ROW_HW = 1024
SMALL_TILE = 1024


def _forward_block_config(C, group, HxW):
    group_size = triton.cdiv(C, group)
    block_g = triton.next_power_of_2(group_size)
    block_h = triton.next_power_of_2(HxW)
    if block_h <= SMALL_ROW_HW:
        while block_g * block_h > SMALL_TILE and block_h > 32:
            block_h //= 2
        num_warps = 1 if block_g * block_h <= SMALL_TILE else 2
    else:
        # DSM budget: ~6 live fp32 [BG, BH] tiles must stay under the
        # 448KB dual-program line (hard-capped below the 896KB limit that
        # raises triton OutOfResources at compile time).
        while block_g * block_h * 4 * DSM_LIVE_TILES > DSM_BUDGET and block_h > 256:
            block_h //= 2
        while block_g * block_h * 4 * DSM_LIVE_TILES > DSM_HARD_BUDGET and block_h > 32:
            block_h //= 2
        num_warps = 2
    return block_g, block_h, num_warps


@libentry()
@triton.jit(do_not_specialize=["eps", "group_size", "C", "HW", "num_groups"])
def group_norm_kernel(
    X,
    Y,
    W,
    B,
    Mean,
    Rstd,
    group_size,
    C,
    HW,
    num_groups,
    eps,
    BLOCK_GROUP_SIZE: tl.constexpr,
    BLOCK_HW_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid % num_groups
    num_elements = group_size * HW

    group_offset = tl.arange(0, BLOCK_GROUP_SIZE)
    wb_offset = group * group_size + group_offset
    wb_mask = wb_offset < C

    Mean_ptr = Mean + pid
    Rstd_ptr = Rstd + pid

    # Welford pass: compute mean and variance in a single pass
    _sum = tl.zeros([BLOCK_GROUP_SIZE, BLOCK_HW_SIZE], dtype=tl.float32)
    _sq = tl.zeros([BLOCK_GROUP_SIZE, BLOCK_HW_SIZE], dtype=tl.float32)
    for off in tl.range(0, HW, BLOCK_HW_SIZE):
        x_block = tl.make_block_ptr(
            base=X + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        X_val = tl.load(x_block, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )
        _sum += X_val
        _sq += X_val * X_val

    total_sum = tl.sum(_sum)
    total_sq = tl.sum(_sq)
    mean = total_sum / num_elements
    var = total_sq / num_elements - mean * mean
    rstd = rsqrt(var + eps)

    if W is None:
        weight = 1
    else:
        weight = tl.load(W + wb_offset, mask=wb_mask, other=0.0)[:, None]
    if B is None:
        bias = 0
    else:
        bias = tl.load(B + wb_offset, mask=wb_mask, other=0.0)[:, None]

    # Normalize pass
    for off in tl.range(0, HW, BLOCK_HW_SIZE):
        x_block = tl.make_block_ptr(
            base=X + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        y_block = tl.make_block_ptr(
            base=Y + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        X_val = tl.load(x_block, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )
        x_hat = (X_val - mean) * rstd
        Y_val = x_hat * weight + bias
        tl.store(y_block, Y_val.to(Y.dtype.element_ty), boundary_check=(0, 1))

    tl.store(Mean_ptr, mean)
    tl.store(Rstd_ptr, rstd)


@libentry()
@triton.jit(do_not_specialize=["group_size", "C", "HW"])
def group_norm_backward_kernel(
    grad_y,
    X,
    W,
    Mean,
    Rstd,
    num_groups,
    group_size,
    grad_x,
    C,
    HW,
    BLOCK_GROUP_SIZE: tl.constexpr,
    BLOCK_HW_SIZE: tl.constexpr,
    HW_ONE: tl.constexpr,
    FUSED_DX: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid % num_groups
    num_elements = group_size * HW

    group_offset = tl.arange(0, BLOCK_GROUP_SIZE)
    wb_offset = group * group_size + group_offset
    wb_mask = wb_offset < C

    rstd = tl.load(Rstd + pid).to(tl.float32)
    mean = tl.load(Mean + pid).to(tl.float32)
    if W is None:
        weight_vec = tl.full([BLOCK_GROUP_SIZE], 1.0, tl.float32)
    else:
        weight_vec = tl.load(W + wb_offset, mask=wb_mask, other=0.0).to(tl.float32)
    weight = weight_vec[:, None]

    dx_part2 = tl.zeros([BLOCK_GROUP_SIZE, BLOCK_HW_SIZE], dtype=tl.float32)
    dx_part3 = tl.zeros([BLOCK_GROUP_SIZE, BLOCK_HW_SIZE], dtype=tl.float32)
    ds_acc = tl.zeros([BLOCK_GROUP_SIZE, BLOCK_HW_SIZE], dtype=tl.float32)
    db_acc = tl.zeros([BLOCK_GROUP_SIZE, BLOCK_HW_SIZE], dtype=tl.float32)
    for off in tl.range(0, HW, BLOCK_HW_SIZE):
        dy_block = tl.make_block_ptr(
            base=grad_y + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        x_block = tl.make_block_ptr(
            base=X + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        dY_val = tl.load(dy_block, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )
        X_val = tl.load(x_block, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )

        x_hat = rstd * (X_val - mean)
        dx_hat = weight * dY_val
        if HW_ONE and not FUSED_DX:
            ds_acc += X_val * dY_val
            db_acc += dY_val
        else:
            dx_part2 += dx_hat
            dx_part3 += dx_hat * x_hat

    if HW_ONE and not FUSED_DX:
        # HW == 1 stores the per-channel product sum in the input dtype; the
        # grouped c2/c3 form matches aten's rounding and bounds cancellation.
        ds_chan = tl.sum(ds_acc, axis=1).to(grad_x.dtype.element_ty).to(tl.float32)
        db_chan = tl.sum(db_acc, axis=1)
        sum1 = tl.sum(ds_chan * weight_vec)
        sum2 = tl.sum(db_chan * weight_vec)
        c2 = (sum2 * mean - sum1) * rstd * rstd * rstd / num_elements
        c3 = -c2 * mean - sum2 * rstd / num_elements
    else:
        dx_2 = tl.sum(dx_part2)
        dx_3 = tl.sum(dx_part3)

    for off in tl.range(0, HW, BLOCK_HW_SIZE):
        dy_block = tl.make_block_ptr(
            base=grad_y + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        x_block = tl.make_block_ptr(
            base=X + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        dx_block = tl.make_block_ptr(
            base=grad_x + pid * num_elements,
            shape=(group_size, HW),
            strides=(HW, 1),
            offsets=(0, off),
            block_shape=(BLOCK_GROUP_SIZE, BLOCK_HW_SIZE),
            order=(1, 0),
        )
        dY_val = tl.load(dy_block, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )
        X_val = tl.load(x_block, boundary_check=(0, 1), padding_option="zero").to(
            tl.float32
        )

        x_hat = rstd * (X_val - mean)
        dx_hat = weight * dY_val
        if HW_ONE and not FUSED_DX:
            dx = dY_val * (rstd * weight) + c2 * X_val + c3
        else:
            dx = rstd * (dx_hat - (dx_2 + x_hat * dx_3) / num_elements)

        tl.store(dx_block, dx.to(grad_x.dtype.element_ty), boundary_check=(0, 1))


@libentry()
@triton.jit(do_not_specialize=["HW"])
def group_norm_backward_flat_kernel(
    grad_y,
    X,
    W,
    Mean,
    Rstd,
    num_groups,
    inv_ne,
    grad_x,
    HW,
    BLOCK: tl.constexpr,
    SINGLE: tl.constexpr,
    EXACT: tl.constexpr,
):
    # group_size == 1 fast path: each program owns one contiguous row of HW
    # elements, so the (group_size, HW) tile degenerates to a flat [BLOCK]
    # vector. Single-pass keeps dY/X live in registers across the two
    # reduction trees; large HW falls back to a chunked two-pass form.
    pid = tl.program_id(0)
    rstd = tl.load(Rstd + pid).to(tl.float32)
    mean = tl.load(Mean + pid).to(tl.float32)
    if W is None:
        w = 1.0
    else:
        w = tl.load(W + pid % num_groups).to(tl.float32)
    base = pid * HW
    if SINGLE:
        idx = tl.arange(0, BLOCK)
        if EXACT:
            dY = tl.load(grad_y + base + idx).to(tl.float32)
            Xv = tl.load(X + base + idx).to(tl.float32)
            dxh = w * dY
            xh = rstd * (Xv - mean)
            dx_2 = tl.sum(dxh)
            dx_3 = tl.sum(dxh * xh)
            dx = rstd * (dxh - (dx_2 + xh * dx_3) * inv_ne)
            tl.store(grad_x + base + idx, dx.to(grad_x.dtype.element_ty))
        else:
            m = idx < HW
            dY = tl.load(grad_y + base + idx, mask=m, other=0.0).to(tl.float32)
            Xv = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
            dxh = w * dY
            xh = rstd * (Xv - mean)
            dx_2 = tl.sum(dxh)
            dx_3 = tl.sum(dxh * xh)
            dx = rstd * (dxh - (dx_2 + xh * dx_3) * inv_ne)
            tl.store(grad_x + base + idx, dx.to(grad_x.dtype.element_ty), mask=m)
    else:
        acc2 = tl.zeros([BLOCK], tl.float32)
        acc3 = tl.zeros([BLOCK], tl.float32)
        for off in range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            if EXACT:
                dY = tl.load(grad_y + base + idx).to(tl.float32)
                Xv = tl.load(X + base + idx).to(tl.float32)
            else:
                m = idx < HW
                dY = tl.load(grad_y + base + idx, mask=m, other=0.0).to(tl.float32)
                Xv = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
            dxh = w * dY
            xh = rstd * (Xv - mean)
            acc2 += dxh
            acc3 += dxh * xh
        dx_2 = tl.sum(acc2)
        dx_3 = tl.sum(acc3)
        for off in range(0, HW, BLOCK):
            idx = off + tl.arange(0, BLOCK)
            if EXACT:
                dY = tl.load(grad_y + base + idx).to(tl.float32)
                Xv = tl.load(X + base + idx).to(tl.float32)
                dxh = w * dY
                xh = rstd * (Xv - mean)
                dx = rstd * (dxh - (dx_2 + xh * dx_3) * inv_ne)
                tl.store(grad_x + base + idx, dx.to(grad_x.dtype.element_ty))
            else:
                m = idx < HW
                dY = tl.load(grad_y + base + idx, mask=m, other=0.0).to(tl.float32)
                Xv = tl.load(X + base + idx, mask=m, other=0.0).to(tl.float32)
                dxh = w * dY
                xh = rstd * (Xv - mean)
                dx = rstd * (dxh - (dx_2 + xh * dx_3) * inv_ne)
                tl.store(grad_x + base + idx, dx.to(grad_x.dtype.element_ty), mask=m)


@libentry()
@triton.jit(do_not_specialize=["N", "C", "HW", "group_size"])
def weight_bias_backward_kernel(
    dY,
    X,
    Mean,
    Rstd,
    dW,
    dB,
    num_groups,
    group_size,
    N,
    C,
    HW,
    BLOCK_N: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    pid = tl.program_id(0)
    group = pid // group_size
    n_offset = tl.arange(0, BLOCK_N)
    mr_mask = n_offset < N

    mean = tl.load(Mean + group + n_offset * num_groups, mask=mr_mask, other=0.0).to(
        tl.float32
    )[:, None]
    rstd = tl.load(Rstd + group + n_offset * num_groups, mask=mr_mask, other=0.0).to(
        tl.float32
    )[:, None]

    dw_acc = tl.zeros([BLOCK_N, BLOCK_HW], dtype=tl.float32)
    db_acc = tl.zeros([BLOCK_N, BLOCK_HW], dtype=tl.float32)

    for off in tl.range(0, HW, BLOCK_HW):
        hw_offset = off + tl.arange(0, BLOCK_HW)
        xy_mask = (n_offset[:, None] < N) & (hw_offset[None, :] < HW)

        dY_ptr = dY + pid * HW + n_offset[:, None] * C * HW + hw_offset[None, :]
        x_ptr = X + pid * HW + n_offset[:, None] * C * HW + hw_offset[None, :]

        grad_y = tl.load(dY_ptr, mask=xy_mask, other=0.0).to(tl.float32)
        x_f32 = tl.load(x_ptr, mask=xy_mask, other=0.0).to(tl.float32)

        dw_acc += (x_f32 - mean) * rstd * grad_y
        db_acc += grad_y

    if dW is not None:
        dw = tl.sum(dw_acc)
        tl.store(dW + pid, dw)
    if dB is not None:
        db = tl.sum(db_acc)
        tl.store(dB + pid, db)


@libentry()
@triton.jit(do_not_specialize=["N", "C", "HW"])
def weight_bias_backward_flat_kernel(
    dY,
    X,
    Mean,
    Rstd,
    dW,
    dB,
    num_groups,
    N,
    C,
    HW,
    BLOCK_N: tl.constexpr,
    BLOCK_HW: tl.constexpr,
):
    # group_size == 1 fast path: one program per channel, rows unrolled with
    # flat [BLOCK_HW] loads (avoids the degenerate narrow 2D tile).
    pid = tl.program_id(0)
    accw = tl.zeros([BLOCK_HW], tl.float32)
    accb = tl.zeros([BLOCK_HW], tl.float32)
    for n in tl.static_range(BLOCK_N):
        row = tl.minimum(n, N - 1)
        mean_n = tl.load(Mean + pid + row * num_groups).to(tl.float32)
        rstd_n = tl.load(Rstd + pid + row * num_groups).to(tl.float32)
        row_base = n * (C * HW) + pid * HW
        for off in range(0, HW, BLOCK_HW):
            hw = off + tl.arange(0, BLOCK_HW)
            m = (hw < HW) & (n < N)
            dYv = tl.load(dY + row_base + hw, mask=m, other=0.0).to(tl.float32)
            Xv = tl.load(X + row_base + hw, mask=m, other=0.0).to(tl.float32)
            accw += (Xv - mean_n) * rstd_n * dYv
            accb += dYv
    if dW is not None:
        tl.store(dW + pid, tl.sum(accw))
    if dB is not None:
        tl.store(dB + pid, tl.sum(accb))


@triton.jit
def _strided_copy_kernel(
    src,
    dst,
    n_elements,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    remaining = idx.to(tl.int64)
    offset = tl.zeros([BLOCK], dtype=tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = remaining % SHAPE[axis]
        offset += coord * STRIDES[axis]
        remaining = remaining // SHAPE[axis]
    value = tl.load(src + offset, mask=mask)
    tl.store(dst + idx, value, mask=mask)


_COPY_BLOCK = 4096


def _contiguous_copy(tensor):
    # Materialize strided inputs through a Triton copy instead of aten::clone,
    # which the native_group_norm_backward dispatch check records as forbidden.
    if tensor is None or tensor.is_contiguous():
        return tensor
    shape = tuple(tensor.shape)
    strides = tuple(tensor.stride())
    out = torch.empty(shape, dtype=tensor.dtype, device=tensor.device)
    n = tensor.numel()
    if n == 0:
        return out
    grid = (triton.cdiv(n, _COPY_BLOCK),)
    with torch_device_fn.device(tensor.device):
        _strided_copy_kernel[grid](
            tensor,
            out,
            n,
            SHAPE=shape,
            STRIDES=strides,
            BLOCK=_COPY_BLOCK,
            num_warps=4,
        )
    return out


def group_norm(input, weight, bias, N, C, HxW, group, eps=1e-05):
    logger.debug("GEMS_ENFLAME_GCU400 GROUP_NORM")

    group_size = triton.cdiv(C, group)
    # Touching .contiguous() unconditionally costs one host dispatch per tensor,
    # which dominates the tiny shapes (N*group <= 4, a few hundred elements)
    # where the kernel itself is only a few microseconds; the guard keeps the
    # exact same device tensors while removing 12%-22% of the end-to-end time
    # there and staying neutral on the bandwidth-bound large rows.
    if not input.is_contiguous():
        input = input.contiguous()
    if weight is not None and not weight.is_contiguous():
        weight = weight.contiguous()
    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()

    y = torch.empty_like(input)
    mean = torch.empty((N, group), dtype=input.dtype, device=input.device)
    rstd = torch.empty((N, group), dtype=input.dtype, device=input.device)

    block_group_size, block_hw_size, num_warps = _forward_block_config(C, group, HxW)

    grid = (N * group,)
    with torch_device_fn.device(input.device):
        group_norm_kernel[grid](
            input,
            y,
            weight,
            bias,
            mean,
            rstd,
            group_size,
            C,
            HxW,
            group,
            eps,
            BLOCK_GROUP_SIZE=block_group_size,
            BLOCK_HW_SIZE=block_hw_size,
            num_warps=num_warps,
        )
    return y, mean, rstd


def group_norm_backward(
    grad_out, input, mean, rstd, weight, N, C, HxW, group, output_mask
):
    logger.debug("GEMS_ENFLAME_GCU400 GROUP_NORM_BACKWARD")

    if not any(output_mask):
        return None, None, None

    grad_out = _contiguous_copy(grad_out)
    input = _contiguous_copy(input)
    mean = _contiguous_copy(mean)
    rstd = _contiguous_copy(rstd)
    weight = _contiguous_copy(weight)
    group_size = triton.cdiv(C, group)

    # group_size == 1 (num_groups == C): every (n, g) slice is one contiguous
    # row of HW elements -> flat single-pass kernels.
    flat_ok = group_size == 1 and HxW > 0 and input.numel() < 2**31

    if output_mask[0]:
        grad_inp = torch.empty_like(input)
        grid = (N * group,)
        with torch_device_fn.device(input.device):
            if flat_ok:
                inv_ne = 1.0 / HxW
                block = max(triton.next_power_of_2(HxW), 2)
                if block <= MAX_FLAT_BLOCK:
                    group_norm_backward_flat_kernel[grid](
                        grad_out,
                        input,
                        weight,
                        mean,
                        rstd,
                        group,
                        inv_ne,
                        grad_inp,
                        HxW,
                        BLOCK=block,
                        SINGLE=True,
                        EXACT=(HxW % block == 0),
                        num_warps=1,
                    )
                else:
                    group_norm_backward_flat_kernel[grid](
                        grad_out,
                        input,
                        weight,
                        mean,
                        rstd,
                        group,
                        inv_ne,
                        grad_inp,
                        HxW,
                        BLOCK=MAX_FLAT_TWO_PASS_BLOCK,
                        SINGLE=False,
                        EXACT=(HxW % MAX_FLAT_TWO_PASS_BLOCK == 0),
                        num_warps=4,
                    )
            else:
                BLOCK_GROUP_SIZE = triton.next_power_of_2(group_size)
                BLOCK_HW = min(triton.next_power_of_2(HxW), MAX_BLOCK_HW_BACKWARD)
                # DSM constraint: reduce BLOCK_HW if tile is too large for make_block_ptr overhead
                while BLOCK_GROUP_SIZE * BLOCK_HW > 2048 and BLOCK_HW > 128:
                    BLOCK_HW //= 2
                group_norm_backward_kernel[grid](
                    grad_out,
                    input,
                    weight,
                    mean,
                    rstd,
                    group,
                    group_size,
                    grad_inp,
                    C,
                    HxW,
                    BLOCK_GROUP_SIZE=BLOCK_GROUP_SIZE,
                    BLOCK_HW_SIZE=BLOCK_HW,
                    HW_ONE=(HxW == 1),
                    FUSED_DX=(input.dtype == torch.float32),
                    num_warps=1,
                )
    else:
        grad_inp = None

    if output_mask[1] is False and output_mask[2] is False:
        return grad_inp, None, None

    weight_grad = torch.empty_like(weight) if output_mask[1] else None
    bias_grad = torch.empty_like(weight) if output_mask[2] else None
    with torch_device_fn.device(input.device):
        if flat_ok and triton.next_power_of_2(N) <= MAX_FLAT_N:
            weight_bias_backward_flat_kernel[(C, 1, 1)](
                grad_out,
                input,
                mean,
                rstd,
                weight_grad,
                bias_grad,
                group,
                N,
                C,
                HxW,
                BLOCK_N=triton.next_power_of_2(N),
                BLOCK_HW=min(triton.next_power_of_2(HxW), MAX_FLAT_BLOCK),
                num_warps=1,
            )
        else:
            BLOCK_HW_WB = min(triton.next_power_of_2(HxW), MAX_BLOCK_HW_BACKWARD)
            BLOCK_N_WB = triton.next_power_of_2(N)
            while BLOCK_N_WB * BLOCK_HW_WB > 2048 and BLOCK_HW_WB > 128:
                BLOCK_HW_WB //= 2
            weight_bias_backward_kernel[(C, 1, 1)](
                grad_out,
                input,
                mean,
                rstd,
                weight_grad,
                bias_grad,
                group,
                group_size,
                N,
                C,
                HxW,
                BLOCK_N=BLOCK_N_WB,
                BLOCK_HW=BLOCK_HW_WB,
                num_warps=1,
            )
    return grad_inp, weight_grad, bias_grad
