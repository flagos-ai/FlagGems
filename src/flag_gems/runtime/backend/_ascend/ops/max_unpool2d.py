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
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_P_BUCKETS = (64, 256, 1024)
_Q_BUCKETS = (64, 256, 1024, 4096, 8192)
_BWD_VG_BUCKETS = (256, 1024)
_LARGE_BLOCK = 64
_MAX_I32_Q = (1 << 31) - 1


def _next_bucket(value: int, buckets: tuple[int, ...]) -> int:
    for bucket in buckets:
        if value <= bucket:
            return bucket
    return buckets[-1]


@triton.jit(
    do_not_specialize=[
        "p",
        "q",
        "planes",
        "chunks_per_plane",
        "chunk_size",
        "total_chunks",
    ]
)
def _unpool2d_ub_kernel(
    src,
    indices,
    dst,
    p,
    q,
    planes,
    chunks_per_plane,
    chunk_size,
    total_chunks,
    P_BLK: tl.constexpr,
    Q_CAP: tl.constexpr,
    SINGLE_CHUNK: tl.constexpr,
    P_FULL: tl.constexpr,
):
    """Fuse zero-init and scatter in UB for a whole plane or output chunk."""
    p_lane = tl.arange(0, P_BLK)
    lane = tl.arange(0, Q_CAP)
    if P_FULL:
        x_buf = tle.dsa.alloc([P_BLK], src.dtype.element_ty, tle.dsa.ascend.UB)
        i_buf = tle.dsa.alloc([P_BLK], indices.dtype.element_ty, tle.dsa.ascend.UB)
    for task in range(tl.program_id(0), total_chunks, tl.num_programs(0)):
        if SINGLE_CHUNK:
            plane = task
            q_start = 0
            q_cnt = q
            q_end = q
        else:
            plane = task // chunks_per_plane
            cid = task - plane * chunks_per_plane
            q_start = cid * chunk_size
            q_cnt = tl.minimum(q - q_start, chunk_size)
            q_end = q_start + q_cnt
        in_start = plane.to(tl.int64) * p

        if P_FULL:
            tle.dsa.copy(src + in_start + p_lane, x_buf, [P_BLK])
            tle.dsa.copy(indices + in_start + p_lane, i_buf, [P_BLK])
            x = tle.dsa.to_tensor(x_buf)
            idx = tle.dsa.to_tensor(i_buf)
        else:
            x = tl.load(src + in_start + p_lane, mask=p_lane < p, other=0)
            idx = tl.load(indices + in_start + p_lane, mask=p_lane < p, other=0)
        out = tl.full([Q_CAP], 0, src.dtype.element_ty)

        p4 = (p // 4) * 4
        for j in range(0, p4, 4):
            pos0 = tle.dsa.extract_element(idx, [j])
            pos1 = tle.dsa.extract_element(idx, [j + 1])
            pos2 = tle.dsa.extract_element(idx, [j + 2])
            pos3 = tle.dsa.extract_element(idx, [j + 3])
            if pos0 >= q_start and pos0 < q_end:
                v0 = tle.dsa.extract_slice(x, [j], [1], [1])
                dst0 = (
                    pos0.to(tl.int32) if SINGLE_CHUNK else (pos0 - q_start).to(tl.int32)
                )
                out = tle.dsa.insert_slice(out, v0, [dst0], [1], [1])
            if pos1 >= q_start and pos1 < q_end:
                v1 = tle.dsa.extract_slice(x, [j + 1], [1], [1])
                dst1 = (
                    pos1.to(tl.int32) if SINGLE_CHUNK else (pos1 - q_start).to(tl.int32)
                )
                out = tle.dsa.insert_slice(out, v1, [dst1], [1], [1])
            if pos2 >= q_start and pos2 < q_end:
                v2 = tle.dsa.extract_slice(x, [j + 2], [1], [1])
                dst2 = (
                    pos2.to(tl.int32) if SINGLE_CHUNK else (pos2 - q_start).to(tl.int32)
                )
                out = tle.dsa.insert_slice(out, v2, [dst2], [1], [1])
            if pos3 >= q_start and pos3 < q_end:
                v3 = tle.dsa.extract_slice(x, [j + 3], [1], [1])
                dst3 = (
                    pos3.to(tl.int32) if SINGLE_CHUNK else (pos3 - q_start).to(tl.int32)
                )
                out = tle.dsa.insert_slice(out, v3, [dst3], [1], [1])
        for j in range(p4, p):
            pos = tle.dsa.extract_element(idx, [j])
            if pos >= q_start and pos < q_end:
                v = tle.dsa.extract_slice(x, [j], [1], [1])
                dst_j = (
                    pos.to(tl.int32) if SINGLE_CHUNK else (pos - q_start).to(tl.int32)
                )
                out = tle.dsa.insert_slice(out, v, [dst_j], [1], [1])

        out_base = plane.to(tl.int64) * q + q_start
        tl.store(dst + out_base + lane, out, mask=lane < q_cnt)


@triton.jit(do_not_specialize=["p", "q", "planes", "p_tiles", "total_tiles"])
def _unpool2d_bwd_vgather_kernel(
    grad_out,
    idx_i32,
    grad_in,
    p,
    q,
    planes,
    p_tiles,
    total_tiles,
    B: tl.constexpr,
    IS_I64: tl.constexpr,
):
    """Gather backward gradients in UB with int32-split indices and hardware vgather."""
    lane = tl.arange(0, B)
    g_buf = tle.dsa.alloc([B], grad_out.dtype.element_ty, tle.dsa.ascend.UB)
    q_full = q // B
    q_rem = q - q_full * B
    for tile in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
        plane = tile // p_tiles
        p_col = (tile - plane * p_tiles) * B
        p_cnt = tl.minimum(p - p_col, B)
        in_base = plane.to(tl.int64) * p + p_col
        out_base = plane.to(tl.int64) * q

        if IS_I64:
            raw_lane = tl.arange(0, 2 * B)
            raw = tl.load(
                idx_i32 + in_base * 2 + raw_lane,
                mask=raw_lane < p_cnt * 2,
                other=0,
            )
            lo, hi = tl.split(tl.reshape(raw, [B, 2]))
            ok_hi = (lane < p_cnt) & (hi == 0)
        else:
            lo = tl.load(idx_i32 + in_base + lane, mask=lane < p_cnt, other=0)
            ok_hi = lane < p_cnt

        acc = tl.full([B], 0, grad_out.dtype.element_ty)
        for q_idx in range(0, q_full):
            q_col = q_idx * B
            in_chunk = ok_hi & (lo >= q_col) & (lo < q_col + B)
            loc = tl.where(in_chunk, lo - q_col, 0)
            tle.dsa.copy(grad_out + out_base + q_col + lane, g_buf, [B])
            g_chunk = tle.dsa.to_tensor(g_buf)
            gathered = tl.gather(g_chunk, loc, axis=0)
            acc = tl.where(in_chunk, gathered, acc)
        if q_rem > 0:
            q_col = q_full * B
            in_chunk = ok_hi & (lo >= q_col) & (lo < q)
            loc = tl.where(in_chunk, lo - q_col, 0)
            g_chunk = tl.load(
                grad_out + out_base + q_col + lane, mask=lane < q_rem, other=0
            )
            gathered = tl.gather(g_chunk, loc, axis=0)
            acc = tl.where(in_chunk, gathered, acc)

        tl.store(grad_in + in_base + lane, acc, mask=lane < p_cnt)


@triton.jit(do_not_specialize=["p", "q", "tiles", "total"])
def _unpool2d_large_kernel(
    src,
    indices,
    dst,
    p,
    q,
    tiles,
    total,
    BACKWARD: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT_I64: tl.constexpr,
):
    """Grid-stride 1D scatter/gather for planes larger than UB capacity."""
    lane = tl.arange(0, BLOCK)
    if SPLIT_I64:
        idx_lane = tl.arange(0, 2 * BLOCK)
    if not BACKWARD:
        src_buf = tle.dsa.alloc([BLOCK], src.dtype.element_ty, tle.dsa.ascend.UB)
    for tile in range(tl.program_id(0), total, tl.num_programs(0)):
        plane = tile // tiles
        col = (tile - plane * tiles) * BLOCK
        start = plane.to(tl.int64) * p + col
        cnt = tl.minimum(p - col, BLOCK)
        if SPLIT_I64:
            raw = tl.load(
                indices + start * 2 + idx_lane, mask=idx_lane < cnt * 2, other=0
            )
            lo, hi = tl.split(tl.reshape(raw, [BLOCK, 2]))
            valid = (lane < cnt) & (hi == 0) & (lo >= 0) & (lo < q)
            offset = tl.where(valid, lo, 0).to(tl.int64)
        else:
            idx = tl.load(indices + start + lane, mask=lane < cnt, other=0)
            valid = (lane < cnt) & (idx >= 0) & (idx < q)
            offset = tl.where(valid, idx, 0).to(tl.int64)
        addr = plane.to(tl.int64) * q + offset
        if BACKWARD:
            val = tl.load(src + addr, mask=valid, other=0)
            tl.store(dst + start + lane, val, mask=lane < cnt)
        else:
            if cnt == BLOCK:
                tle.dsa.copy(src + start + lane, src_buf, [BLOCK])
                val = tle.dsa.to_tensor(src_buf)
                tl.store(dst + addr, val, mask=valid)
            else:
                val = tl.load(src + start + lane, mask=lane < cnt, other=0)
                tl.store(dst + addr, val, mask=valid)


def _select_q_chunks(planes: int, p: int, q: int, cores: int) -> int:
    """Choose output chunks per plane from core occupancy and measured UB update cost."""
    if planes >= cores or q < 64:
        return 1
    best_k = 1
    best_cost = float("inf")
    max_k = min(4, max(1, cores // planes))
    for k in (1, 2, 4):
        if k > max_k:
            break
        chunk_size = triton.cdiv(q, k)
        if chunk_size < 32:
            continue
        waves = triton.cdiv(planes * k, cores)
        # Cost per wave in units of one scalar extract (~16 ns):
        # extract runs p times, insert_slice (~1.4x) and store scale with 1/k,
        # while splitting across extra cores adds a small per-chunk read overhead.
        per_wave = 1.0 * p + (1.4 * p + 0.05 * q) / k + (0.0 if k == 1 else 8.0)
        cost = waves * per_wave
        if cost < best_cost:
            best_cost = cost
            best_k = k
    return best_k


def _max_unpool2d_forward(
    pooled: torch.Tensor, indices: torch.Tensor, output_size: list
) -> torch.Tensor:
    if indices.shape != pooled.shape:
        raise RuntimeError(
            "max_unpool2d expects indices and pooled input to have the same shape"
        )
    if pooled.ndim not in (3, 4):
        raise ValueError(
            f"max_unpool2d expects 3D (C, H, W) or 4D (N, C, H, W) input, got {pooled.ndim}D"
        )
    if len(output_size) != 2:
        raise ValueError(
            f"max_unpool2d expects output_size of length 2, got {len(output_size)}"
        )

    unbatched = pooled.ndim == 3
    pooled4d = pooled.unsqueeze(0) if unbatched else pooled
    indices4d = indices.unsqueeze(0) if unbatched else indices

    n, c, pooled_h, pooled_w = pooled4d.shape
    out_h, out_w = int(output_size[0]), int(output_size[1])
    out_shape = (n, c, out_h, out_w)

    planes = n * c
    p = pooled_h * pooled_w
    q = out_h * out_w

    if planes == 0 or p == 0 or q == 0:
        if pooled.dtype == torch.int16:
            out = torch.zeros(
                out_shape, dtype=torch.float16, device=pooled.device
            ).view(torch.int16)
        else:
            out = torch.zeros(out_shape, dtype=pooled.dtype, device=pooled.device)
        return out.squeeze(0) if unbatched else out

    pooled_c = pooled4d.contiguous()
    indices_c = indices4d.contiguous()

    # FlagTree Triton-Ascend lacks native float64 lowering; unpooling is pure
    # bit-preserving data movement and IEEE-754 +0.0 shares int64 zero bits.
    if pooled_c.dtype == torch.float64:
        out = _max_unpool2d_forward(
            pooled_c.view(torch.int64), indices_c, [out_h, out_w]
        ).view(torch.float64)
        return out.squeeze(0) if unbatched else out

    with torch_device_fn.device(pooled.device):
        cores = triton.runtime.driver.active.utils.get_device_properties(
            pooled.device.index
        )["num_vectorcore"]

        if p <= _P_BUCKETS[-1] and q <= _Q_BUCKETS[-1]:
            k = _select_q_chunks(planes, p, q, cores)
            chunk_size = triton.cdiv(q, k)
            p_blk = _next_bucket(p, _P_BUCKETS)
            q_cap = _next_bucket(chunk_size, _Q_BUCKETS)
            total_chunks = planes * k
            out = torch.empty(out_shape, dtype=pooled.dtype, device=pooled.device)
            _unpool2d_ub_kernel[(min(cores, total_chunks),)](
                pooled_c,
                indices_c,
                out,
                p,
                q,
                planes,
                k,
                chunk_size,
                total_chunks,
                p_blk,
                q_cap,
                k == 1,
                p == p_blk,
            )
            return out.squeeze(0) if unbatched else out

        # On 910B, torch.zeros(..., int16) dispatches to AI_CPU. All-zero bits
        # are identical to positive FP16 zero; reinterpret only the empty buffer.
        if pooled.dtype == torch.int16:
            out = torch.zeros(
                out_shape, dtype=torch.float16, device=pooled.device
            ).view(torch.int16)
        else:
            out = torch.zeros(out_shape, dtype=pooled.dtype, device=pooled.device)

        tiles = triton.cdiv(p, _LARGE_BLOCK)
        total = planes * tiles
        split_i64 = indices_c.dtype == torch.int64 and q <= _MAX_I32_Q
        idx_arg = indices_c.view(torch.int32) if split_i64 else indices_c
        _unpool2d_large_kernel[(min(cores, total),)](
            pooled_c,
            idx_arg,
            out,
            p,
            q,
            tiles,
            total,
            False,
            _LARGE_BLOCK,
            split_i64,
        )
        return out.squeeze(0) if unbatched else out


class MaxUnpool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pooled, indices, output_size):
        logger.debug("GEMS_ASCEND MAX_UNPOOL2D FORWARD")
        output = _max_unpool2d_forward(pooled, indices, output_size)
        ctx.save_for_backward(indices)
        ctx.input_shape = pooled.shape
        return output

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_ASCEND MAX_UNPOOL2D BACKWARD")
        (indices,) = ctx.saved_tensors
        grad_pooled = None
        if ctx.needs_input_grad[0]:
            grad_pooled = _max_unpool2d_backward_impl(
                grad_output, indices, ctx.input_shape
            )
        return grad_pooled, None, None


def max_unpool2d(pooled: torch.Tensor, indices: torch.Tensor, output_size: list):
    """Scatter pooled values into the unpooled 2D plane using saved indices."""
    logger.debug("GEMS_ASCEND MAX_UNPOOL2D")
    if torch.is_grad_enabled() and pooled.requires_grad:
        return MaxUnpool2dFunction.apply(pooled, indices, output_size)
    return _max_unpool2d_forward(pooled, indices, output_size)


def _max_unpool2d_backward_impl(grad_output, indices, pooled_shape):
    unbatched = len(pooled_shape) == 3
    grad4d = (grad_output.unsqueeze(0) if unbatched else grad_output).contiguous()
    indices4d = (indices.unsqueeze(0) if unbatched else indices).contiguous()

    grad_input4d = torch.empty(
        indices4d.shape, dtype=grad4d.dtype, device=grad4d.device
    )
    n, c, pooled_h, pooled_w = grad_input4d.shape
    planes = n * c
    p = pooled_h * pooled_w
    q = grad4d.shape[-2] * grad4d.shape[-1]

    if planes == 0 or p == 0:
        return grad_input4d.squeeze(0) if unbatched else grad_input4d
    if q == 0:
        grad_input4d.zero_()
        return grad_input4d.squeeze(0) if unbatched else grad_input4d

    if grad4d.dtype == torch.float64:
        grad_i64 = _max_unpool2d_backward_impl(
            grad4d.view(torch.int64), indices4d, grad_input4d.shape
        ).view(torch.float64)
        return grad_i64.squeeze(0) if unbatched else grad_i64

    with torch_device_fn.device(grad4d.device):
        cores = triton.runtime.driver.active.utils.get_device_properties(
            grad4d.device.index
        )["num_vectorcore"]

        if (
            q <= 4096
            and indices4d.dtype in (torch.int32, torch.int64)
            and grad4d.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            b = _next_bucket(q, _BWD_VG_BUCKETS)
            p_tiles = triton.cdiv(p, b)
            total_tiles = planes * p_tiles
            is_i64 = indices4d.dtype == torch.int64
            idx_arg = indices4d.view(torch.int32) if is_i64 else indices4d
            _unpool2d_bwd_vgather_kernel[(min(cores, total_tiles),)](
                grad4d,
                idx_arg,
                grad_input4d,
                p,
                q,
                planes,
                p_tiles,
                total_tiles,
                b,
                is_i64,
            )
            return grad_input4d.squeeze(0) if unbatched else grad_input4d

        tiles = triton.cdiv(p, _LARGE_BLOCK)
        total = planes * tiles
        split_i64 = indices4d.dtype == torch.int64 and q <= _MAX_I32_Q
        idx_arg = indices4d.view(torch.int32) if split_i64 else indices4d
        _unpool2d_large_kernel[(min(cores, total),)](
            grad4d,
            idx_arg,
            grad_input4d,
            p,
            q,
            tiles,
            total,
            True,
            _LARGE_BLOCK,
            split_i64,
        )
        return grad_input4d.squeeze(0) if unbatched else grad_input4d


def max_unpool2d_backward(grad_output, self, indices, output_size=None):
    """Gather incoming gradients at saved max-pool indices into pooled shape."""
    logger.debug("GEMS_ASCEND MAX_UNPOOL2D_BACKWARD")

    if grad_output.dim() not in (3, 4):
        raise ValueError(
            "max_unpool2d_backward expects a 3D (C, H, W) or 4D (N, C, H, W) "
            f"grad_output, got {grad_output.dim()}D"
        )

    unbatched = grad_output.dim() == 3
    grad4d = grad_output.unsqueeze(0) if unbatched else grad_output
    self4d = self.unsqueeze(0) if self.dim() == 3 else self
    indices4d = indices.unsqueeze(0) if indices.dim() == 3 else indices

    if indices4d.shape != self4d.shape:
        raise ValueError(
            "max_unpool2d_backward expects indices to have the same shape as the "
            f"pooled input, got indices {tuple(indices4d.shape)} and self "
            f"{tuple(self4d.shape)}"
        )
    n, c = self4d.shape[0], self4d.shape[1]
    if grad4d.shape[0] != n or grad4d.shape[1] != c:
        raise ValueError(
            "max_unpool2d_backward expects grad_output and self to agree on the "
            f"(N, C) dimensions, got grad_output {tuple(grad4d.shape)} and self "
            f"{tuple(self4d.shape)}"
        )

    if output_size is not None:
        out_h, out_w = output_size
        if (out_h, out_w) != tuple(grad4d.shape[-2:]):
            raise ValueError(
                "max_unpool2d_backward expects output_size to match the unpooled "
                f"spatial size, got output_size {(out_h, out_w)} and grad_output "
                f"{tuple(grad4d.shape[-2:])}"
            )

    return _max_unpool2d_backward_impl(grad_output, indices, tuple(self.shape))
