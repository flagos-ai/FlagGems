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
import triton.experimental.tle as tle
import triton.language as tl
from torch.nn.modules.utils import _triple

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _read(ptr, start, count, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    if count >= BLOCK:
        buf = tle.dsa.alloc([BLOCK], ptr.dtype.element_ty, tle.dsa.ascend.UB)
        tle.dsa.copy(ptr + start + lane, buf, [BLOCK])
        value = tle.dsa.to_tensor(buf)
    else:
        value = tl.load(ptr + start + lane, lane < count, other=0)
    return value


@triton.jit(do_not_specialize=["p", "q", "planes", "rows"])
def _unpool_packed_kernel(src, indices, dst, p, q, planes, rows, BLOCK: tl.constexpr):
    # Run several complete short planes per program. Each output lane
    # inspects only the inputs of its own plane, using UB gathers.
    lane = tl.arange(0, BLOCK)
    plane = lane // q
    target = lane - plane * q
    for tile in range(tl.program_id(0), tl.cdiv(planes, rows), tl.num_programs(0)):
        first = tile.to(tl.int64) * rows
        count = tl.minimum(planes - first, rows).to(tl.int32)
        x = _read(src, first * p, count * p, BLOCK)
        # Legal indices in a short plane are exactly representable as FP32.
        idx = _read(indices, first * p, count * p, BLOCK).to(tl.float32)
        out = tl.full([BLOCK], 0, tl.float32)
        for j in range(0, p):
            pos = tl.minimum(plane * p + j, BLOCK - 1)
            dest = tl.gather(idx, pos, axis=0)
            value = tl.gather(x.to(tl.float32), pos, axis=0)
            out = tl.where(dest == target, value, out)
        tl.store(dst + first * q + lane, out, lane < count * q)


@triton.jit(do_not_specialize=["p", "q", "planes"])
def _unpool_plane_kernel(
    src, indices, dst, p, q, planes, BLOCK: tl.constexpr, CAPACITY: tl.constexpr
):
    # Give a whole plane to one program. Initialize and update the same UB
    # tile so that unsampled positions never need a separate GM fill.
    lane = tl.arange(0, CAPACITY)
    for plane in range(tl.program_id(0), planes, tl.num_programs(0)):
        start = plane.to(tl.int64) * p
        x = _read(src, start, p, BLOCK)
        idx = _read(indices, start, p, BLOCK)
        out = tl.full([CAPACITY], 0, src.dtype.element_ty)
        for j in range(0, p):
            pos = tle.dsa.extract_element(idx, [j])
            if pos >= 0 and pos < q:
                v = tle.dsa.extract_slice(x, [j], [1], [1])
                out = tle.dsa.insert_slice(out, v, [pos.to(tl.int32)], [1], [1])
        tl.store(dst + plane.to(tl.int64) * q + lane, out, lane < q)


@triton.jit(do_not_specialize=["p", "q", "tiles", "total"])
def _unpool_kernel(
    src, indices, dst, p, q, tiles, total, BACKWARD: tl.constexpr, BLOCK: tl.constexpr
):
    lane = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), total, tl.num_programs(0)):
        plane = tile // tiles
        col = (tile - plane * tiles) * BLOCK
        start = plane.to(tl.int64) * p + col
        count = p - col
        idx = _read(indices, start, count, BLOCK)
        valid = (lane < count) & (idx >= 0) & (idx < q)
        address = plane.to(tl.int64) * q + idx
        if BACKWARD:
            value = tl.load(src + address, mask=valid, other=0)
            tl.store(dst + start + lane, value, mask=lane < count)
        else:
            value = _read(src, start, count, BLOCK)
            tl.store(dst + address, value, mask=valid)


def _launch(src, indices, dst, backward):
    if not indices.numel():
        return
    p = math.prod(indices.shape[-3:])
    q = math.prod((src if backward else dst).shape[-3:])
    block = 16
    tiles = triton.cdiv(p, block)
    total = (indices.numel() // p) * tiles
    with torch_device_fn.device(src.device):
        cores = triton.runtime.driver.active.utils.get_device_properties(
            src.device.index
        )["num_vectorcore"]
        _unpool_kernel[(min(cores, total),)](
            src.contiguous(),
            indices.contiguous(),
            dst,
            p,
            q,
            tiles,
            total,
            backward,
            block,
        )


class _Unpool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, indices, size):
        ctx.save_for_backward(indices)
        return _forward(x, indices, size)

    @staticmethod
    def backward(ctx, grad):
        return max_unpool3d_backward(grad, ctx.saved_tensors[0]), None, None


def _check(x, indices):
    if x.ndim not in (4, 5) or indices.ndim != x.ndim:
        raise ValueError("Expected CDHW or NCDHW input and indices")
    if x.device != indices.device or indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected int32 or int64 indices on the input device")
    if x.shape[:-3] != indices.shape[:-3]:
        raise ValueError("Batch and channel dimensions must match")


def _forward(x, indices, size):
    _check(x, indices)
    if x.shape != indices.shape or len(size) != 3 or min(size) <= 0:
        raise ValueError("Expected matching indices and positive 3D output size")
    if torch.is_grad_enabled() and x.requires_grad:
        return _Unpool.apply(x, indices, size)
    p = math.prod(x.shape[-3:])
    q = math.prod(size)
    shape = (*x.shape[:-3], *size)
    if not x.numel():
        return torch.zeros(shape, dtype=x.dtype, device=x.device)
    # An entire plane must fit in UB. On 910B a local update costs about
    # one fifth of a scattered GM store. Split long planes if too few
    # independent planes are available to amortize serial UB updates.
    if p <= 512 and q <= 8192:
        planes = x.numel() // p
        with torch_device_fn.device(x.device):
            cores = triton.runtime.driver.active.utils.get_device_properties(
                x.device.index
            )["num_vectorcore"]
            # The plane kernel pays for p serial UB updates per plane.
            # The packed kernel pays for p vector gathers per tile. Compare
            # per-core waves in units of one scalar update on 910B.
            if (
                planes > cores
                and q <= 512
                and x.dtype
                in (torch.float16, torch.bfloat16, torch.float32, torch.int16)
            ):
                block = 1024
                rows = block // max(p, q)
                tiles = triton.cdiv(planes, rows)
                plane_cost = triton.cdiv(planes, cores) * (p + 7)
                packed_cost = triton.cdiv(tiles, cores) * (14 * p + 12)
                if packed_cost < plane_cost:
                    out = torch.empty(shape, dtype=x.dtype, device=x.device)
                    _unpool_packed_kernel[(min(cores, tiles),)](
                        x.contiguous(),
                        indices.contiguous(),
                        out,
                        p,
                        q,
                        planes,
                        rows,
                        block,
                    )
                    return out
            if p <= 128 or planes * 5 >= cores:
                out = torch.empty(shape, dtype=x.dtype, device=x.device)
                _unpool_plane_kernel[(min(cores, planes),)](
                    x.contiguous(), indices.contiguous(), out, p, q, planes, 512, 8192
                )
                return out
    # 910B initializes int16 via AI CPU. A positive half zero has the
    # same all-zero bits. Reinterpret only the empty output, never the values.
    if x.dtype == torch.int16:
        out = torch.zeros(shape, dtype=torch.float16, device=x.device).view(torch.int16)
    else:
        out = torch.zeros(shape, dtype=x.dtype, device=x.device)
    _launch(x, indices, out, False)
    return out


def _max_unpool3d_aten(input, indices, output_size, stride, padding):
    """ATen passes the resolved output size in the third slot."""
    logger.debug("GEMS_ASCEND MAX_UNPOOL3D")
    return _forward(input, indices, output_size)


def max_unpool3d(input, indices, kernel_size, stride=None, padding=0, output_size=None):
    """Scatter pooled values at spatial indices within each channel."""
    logger.debug("GEMS_ASCEND MAX_UNPOOL3D")
    kernel = _triple(kernel_size)
    stride = kernel if stride is None else _triple(stride)
    padding = _triple(padding)
    if any(len(t) != 3 for t in (kernel, stride, padding)) or min(stride) <= 0:
        raise ValueError("Expected three spatial parameters and positive strides")
    size = tuple(
        (n - 1) * s + k - 2 * pad
        for n, s, k, pad in zip(input.shape[-3:], stride, kernel, padding)
    )
    if output_size is not None:
        if len(output_size) not in (3, 5):
            raise ValueError("Expected 3 or 5 output dimensions")
        requested = tuple(output_size[-3:])
        if any(abs(a - b) >= s for a, b, s in zip(requested, size, stride)):
            raise ValueError("Invalid output_size for max_unpool3d")
        size = requested
    return _forward(input, indices, size)


max_unpool3d.aten = _max_unpool3d_aten


def max_unpool3d_backward(grad_output, indices):
    """Gather one gradient per input, including repeated indices."""
    logger.debug("GEMS_ASCEND MAX_UNPOOL3D_BACKWARD")
    _check(grad_output, indices)
    grad = torch.empty(
        indices.shape, dtype=grad_output.dtype, device=grad_output.device
    )
    _launch(grad_output, indices, grad, True)
    return grad
