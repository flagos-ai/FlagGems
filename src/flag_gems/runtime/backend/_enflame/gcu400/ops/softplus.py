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

from flag_gems.ops.softplus import pointwise_autograd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24

_MAX_GRID_X = 65535  # triton grid.x hardware limit on GCU


@libentry()
@triton.jit(do_not_specialize=["N"])
def softplus_beta1_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
        out = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N", "beta_val", "threshold_val"])
def softplus_kernel(
    x_ptr,
    out_ptr,
    N,
    beta_val,
    threshold_val,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
        z = x * beta_val
        soft_z = tl.where(z > threshold_val, z, tl.log(1.0 + tl.exp(z)))
        out = soft_z / beta_val
        tl.store(out_ptr + off, out, mask=mask)


def _choose_block(N, is_fp32):
    if N <= 1024:
        return 1024
    if N <= 32768:
        return triton.next_power_of_2(N)
    return 65536 if is_fp32 else 131072


def _softplus_forward_impl(self, beta=1.0, threshold=20.0):
    logger.debug("GEMS_ENFLAME_GCU400 SOFTPLUS")
    inp = self if self.is_contiguous() else self.contiguous()
    N = inp.numel()
    out = torch.empty_like(inp)

    is_fp32 = inp.dtype == torch.float32
    BLOCK = _choose_block(N, is_fp32)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)

    with torch_device_fn.device(inp.device):
        if beta == 1.0 and threshold == 20.0:
            softplus_beta1_kernel[(grid_size,)](
                inp,
                out,
                N,
                BLOCK=BLOCK,
                num_warps=4,
            )
        else:
            softplus_kernel[(grid_size,)](
                inp,
                out,
                N,
                float(beta),
                float(threshold),
                BLOCK=BLOCK,
                num_warps=4,
            )
    return out


def softplus(self, beta=1.0, threshold=20.0):
    logger.debug("GEMS_ENFLAME_GCU400 SOFTPLUS")
    return pointwise_autograd(self, _softplus_forward_impl, beta, threshold)


softplus.attaches_autograd = True


@triton.jit
def _softplus_backward_value(grad_output, self, beta, threshold):
    x = self if self.dtype == tl.float64 else self.to(tl.float32)
    g = grad_output if grad_output.dtype == tl.float64 else grad_output.to(tl.float32)
    beta = tl.full((), beta, x.dtype)
    threshold = tl.full((), threshold, x.dtype)
    z = x * beta
    return tl.where(z > threshold, g, g * (1.0 / (1.0 + tl.exp(-z))))


def _dense(tensor):
    expected = 1
    for stride, size in sorted(
        ((s, n) for (n, s) in zip(tensor.shape, tensor.stride()) if n > 1)
    ):
        if stride != expected:
            return False
        expected *= size
    return True


def _check_overlap(target, source):
    if not torch._C._overlaps(target, source):
        return
    if (
        not target.numel()
        or not source.numel()
        or (not (_dense(target) and _dense(source)))
    ):
        return
    a, b = (target.data_ptr(), source.data_ptr())
    identical = (
        a == b
        and target.dtype == source.dtype
        and (target.shape == source.shape)
        and (target.stride() == source.stride())
    )
    if not identical and max(a, b) < min(
        a + target.numel() * target.element_size(),
        b + source.numel() * source.element_size(),
    ):
        raise RuntimeError("input and output tensors partially overlap")


def _common_dtype_code(grad, saved):
    # ATen computes in the promoted operand dtype and casts to the destination after.
    common = torch.promote_types(grad.dtype, saved.dtype)
    if common == torch.float16:
        return 1
    if common == torch.bfloat16:
        return 2
    return 0


def _run_into(grad, saved, beta, threshold, target):
    if grad.is_complex() or saved.is_complex():
        raise RuntimeError("backward requires real-valued inputs")
    if grad.device != saved.device:
        raise RuntimeError("gradient and saved tensor must be on the same device")
    if torch_device_fn.current_device() != saved.device.index:
        with torch_device_fn.device(saved.device):
            return _run_into(grad, saved, beta, threshold, target)
    common_code = _common_dtype_code(grad, saved)
    if (
        grad.shape == saved.shape
        and grad.is_contiguous()
        and saved.is_contiguous()
        and target.is_contiguous()
    ):
        n = target.numel()
        if n:
            _pointwise_flat[(min(triton.cdiv(n, 1024), _MAX_GRID_X),)](
                grad,
                saved,
                target,
                n,
                beta,
                threshold,
                1024,
                common_code,
                enable_fp_fusion=False,
            )
        return target
    shape = torch.broadcast_shapes(grad.shape, saved.shape)

    def broadcast_strides(tensor):
        sizes = (1,) * (len(shape) - tensor.ndim) + tuple(tensor.shape)
        strides = (0,) * (len(shape) - tensor.ndim) + tensor.stride()
        return tuple(
            (0 if size == 1 else stride for (size, stride) in zip(sizes, strides))
        )

    n = target.numel()
    if n:
        _pointwise_strided[(min(triton.cdiv(n, 256), _MAX_GRID_X),)](
            grad,
            saved,
            target,
            n,
            tuple(shape),
            broadcast_strides(grad),
            broadcast_strides(saved),
            target.stride(),
            beta,
            threshold,
            256,
            common_code,
            enable_fp_fusion=False,
        )
    return target


def _out(grad, saved, params, target):
    from flag_gems.utils.shape_utils import broadcast_shapes

    if not isinstance(target, torch.Tensor):
        raise TypeError("grad_input must be a tensor")
    if target.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError("invalid destination dtype")
    if target.device != grad.device:
        raise RuntimeError("destination on different device")
    _check_overlap(target, grad)
    _check_overlap(target, saved)
    shape = (
        tuple(grad.shape)
        if grad.shape == saved.shape
        else tuple(broadcast_shapes([grad.shape, saved.shape]))
    )
    if tuple(target.shape) != shape:
        target.resize_(shape)
    return _run_into(grad, saved, *params, target=target)


def softplus_backward_out(grad_output, self, beta=1.0, threshold=20.0, *, grad_input):
    return _out(grad_output, self, (beta, threshold), grad_input)


@triton.jit
def _pointwise_flat(
    G,
    X,
    O,
    N: tl.constexpr,
    BETA: tl.constexpr,
    THRESHOLD: tl.constexpr,
    B: tl.constexpr,
    COMMON_CODE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_blocks = (N + B - 1) // B
    for block_id in tl.range(pid, num_blocks, num_programs):
        i = block_id * B + tl.arange(0, B)
        live = i < N
        g = tl.load(G + i, live, other=0).to(tl.float32)
        x = tl.load(X + i, live, other=0).to(tl.float32)
        value = _softplus_backward_value(g, x, BETA, THRESHOLD)
        if COMMON_CODE == 1:
            value = value.to(tl.float16)
        if COMMON_CODE == 2:
            value = value.to(tl.bfloat16)
        tl.store(O + i, value.to(O.dtype.element_ty), live)


@triton.jit
def _pointwise_strided(
    G,
    X,
    O,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    GS: tl.constexpr,
    XS: tl.constexpr,
    OS: tl.constexpr,
    BETA: tl.constexpr,
    THRESHOLD: tl.constexpr,
    B: tl.constexpr,
    COMMON_CODE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    num_blocks = (N + B - 1) // B
    for block_id in tl.range(pid, num_blocks, num_programs):
        i = block_id * B + tl.arange(0, B)
        remaining = i
        go = tl.full((B,), 0, tl.int64)
        xo = tl.full((B,), 0, tl.int64)
        oo = tl.full((B,), 0, tl.int64)
        for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
            coordinate = remaining % SHAPE[axis]
            remaining = remaining // SHAPE[axis]
            go += coordinate * GS[axis]
            xo += coordinate * XS[axis]
            oo += coordinate * OS[axis]
        live = i < N
        g = tl.load(G + go, live, other=0).to(tl.float32)
        x = tl.load(X + xo, live, other=0).to(tl.float32)
        value = _softplus_backward_value(g, x, BETA, THRESHOLD)
        if COMMON_CODE == 1:
            value = value.to(tl.float16)
        if COMMON_CODE == 2:
            value = value.to(tl.bfloat16)
        tl.store(O + oo, value.to(O.dtype.element_ty), live)
