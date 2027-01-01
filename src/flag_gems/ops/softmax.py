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

import functools
import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.zeros import zero_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_non_inner"))
@triton.jit
def softmax_kernel_non_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_k = ext.program_id(1)
    pid_m = ext.program_id(0)

    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)

    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offset = pid_m * N * K + n_offsets[:, None] * K + k_offsets
        mask = (n_offsets[:, None] < N) & (k_offsets < K)
        input_ptrs = input_ptr + offset
        # Reduce in fp32: some triton backends (e.g. Cambricon MLU) reject
        # fp16/bf16 in tl.exp, and fp32 accumulation is more accurate anyway.
        inp = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(inp, 0)
        e = tl.exp(inp - m[None, :])
        z = tl.sum(e, 0)
        out = (e / z).to(output_ptr.dtype.element_ty)
        output_ptrs = output_ptr + offset
        tl.store(output_ptrs, out, mask=mask)
    else:
        m = tl.full([TILE_N, TILE_K], value=float("-inf"), dtype=tl.float32)
        z = tl.full([TILE_N, TILE_K], value=0.0, dtype=tl.float32)

        # specialization does not improve performance inn this example, as tested
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            offsets = pid_m * N * K + n_offsets[:, None] * K + k_offsets
            mask = (n_offsets[:, None] < N) & (k_offsets < K)
            inp = tl.load(input_ptr + offsets, mask=mask, other=-float("inf"))
            m_new = tl.maximum(m, inp)
            all_neg_inf = m_new == float("-inf")
            z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
            m = m_new

        m_reduced = tl.max(m, 0)  # (TILE_K,)
        z = tl.sum(z * tl.exp(m - m_reduced[None, :]), 0)  # (TILE_K, )
        m = m_reduced

        # specialization does not improve performance inn this example, as tested
        previous_multiple = prev_multiple_of(N, TILE_N)
        for start_n in range(0, N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            offsets = pid_m * N * K + n_offsets[:, None] * K + k_offsets
            mask = (n_offsets[:, None] < N) & (k_offsets[None, :] < K)
            inp = tl.load(input_ptr + offsets, mask=mask, other=-float("inf"))
            o = tl.exp(inp - m[None, :]) / z[None, :]
            tl.store(output_ptr + offsets, o, mask=mask)


@triton.jit
def next_multiple_of(a, b):
    # the smallest x>=a that x%b ==0
    return tl.cidv(a, b) * b


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_inner"))
@triton.jit
def softmax_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offset = pid_m * N + n_offsets
        input_ptrs = input_ptr + offset
        mask = n_offsets < N
        # Reduce in fp32: some triton backends (e.g. Cambricon MLU) reject
        # fp16/bf16 in tl.exp, and fp32 accumulation is more accurate anyway.
        inp = tl.load(input_ptrs, mask=mask, other=-float("inf")).to(tl.float32)
        m = tl.max(inp, 0)
        e = tl.exp(inp - m)
        z = tl.sum(e, 0)
        out = (e / z).to(output_ptr.dtype.element_ty)
        output_ptrs = output_ptr + offset
        tl.store(output_ptrs, out, mask=mask)
    else:
        m = tl.full([TILE_N], value=float("-inf"), dtype=tl.float32)
        z = tl.full([TILE_N], value=0.0, dtype=tl.float32)
        input_ptr += pid_m * N
        output_ptr += pid_m * N

        previous_multiple = prev_multiple_of(N, TILE_N)
        for start_n in range(0, previous_multiple, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            inp = tl.load(input_ptr + n_offsets)
            m_new = tl.maximum(m, inp)
            # it is possible that there are -inf's in the input
            all_neg_inf = m_new == float("-inf")
            z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
            m = m_new
        # specialize the last iteration
        for start_n in range(previous_multiple, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            mask = n_offsets < N
            inp = tl.load(input_ptr + n_offsets, mask=mask, other=-float("inf"))
            m_new = tl.maximum(m, inp)
            all_neg_inf = m_new == float("-inf")
            z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
            m = m_new

        m_reduced = tl.max(m, 0)
        z = tl.sum(z * tl.exp(m - m_reduced), 0)
        m = m_reduced

        previous_multiple = prev_multiple_of(N, TILE_N)
        # specialize the first iteration
        for start_n in range(0, TILE_N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            mask = n_offsets < N
            inp = tl.load(
                input_ptr + n_offsets,
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            )
            o = tl.exp(inp - m) / z
            tl.store(output_ptr + n_offsets, o, mask=mask)
        for start_n in range(TILE_N, N, TILE_N):
            n_offsets = (previous_multiple - start_n) + tl.arange(0, TILE_N)
            inp = tl.load(input_ptr + n_offsets, eviction_policy="evict_first")
            o = tl.exp(inp - m) / z
            tl.store(output_ptr + n_offsets, o)


_SOFTMAX_SHORT_MAX_N = 512
_SOFTMAX_SHORT_MIN_M = 1024
_SOFTMAX_SPLIT_MIN_N = 32768
_SOFTMAX_SPLIT_BLOCK = 4096
_SOFTMAX_SPLIT_APPLY_BLOCK = 2048


def _softmax_short_tile_m(tile_n):
    return max(1, 2048 // tile_n)


@libentry()
@triton.jit
def _softmax_inner_short_rows_kernel(
    output_ptr,
    input_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid_m = ext.program_id(0).to(tl.int64)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = tl.arange(0, TILE_N)
    offsets = m_offsets[:, None] * N + n_offsets[None, :]
    mask = (m_offsets[:, None] < M) & (n_offsets[None, :] < N)
    inp = tl.load(input_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
    m = tl.max(inp, axis=1)
    e = tl.exp(inp - m[:, None])
    z = tl.sum(e, axis=1)
    out = (e / z[:, None]).to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + offsets, out, mask=mask)


@libentry()
@triton.jit
def _softmax_split_reduce_kernel(
    input_ptr,
    partial_m_ptr,
    partial_z_ptr,
    N,
    chunk_size,
    num_splits,
    BLOCK_N: tl.constexpr,
):
    pid_m = ext.program_id(1).to(tl.int64)
    pid_s = ext.program_id(0).to(tl.int64)
    start = pid_s * chunk_size
    end = tl.minimum(start + chunk_size, N)
    base = pid_m * N

    m_acc = tl.full((), float("-inf"), dtype=tl.float32)
    z_acc = tl.full((), 0.0, dtype=tl.float32)
    offs = tl.arange(0, BLOCK_N)
    n_elems = (end - start).to(tl.int32)
    for off in range(0, n_elems, BLOCK_N):
        cols = start + off + offs.to(tl.int64)
        mask = cols < end
        inp = tl.load(input_ptr + base + cols, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        m_tile = tl.max(inp, axis=0)
        tile_all_neg_inf = m_tile == float("-inf")
        e_tile = tl.where(tile_all_neg_inf, 0.0, tl.exp(inp - m_tile))
        z_tile = tl.sum(e_tile, axis=0)

        m_new = tl.maximum(m_acc, m_tile)
        scale_acc = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
        scale_tile = tl.where(tile_all_neg_inf, 0.0, tl.exp(m_tile - m_new))
        z_acc = z_acc * scale_acc + z_tile * scale_tile
        m_acc = m_new

    out_off = pid_m * num_splits + pid_s
    tl.store(partial_m_ptr + out_off, m_acc)
    tl.store(partial_z_ptr + out_off, z_acc)


@libentry()
@triton.jit
def _softmax_split_apply_kernel(
    input_ptr,
    partial_m_ptr,
    partial_z_ptr,
    output_ptr,
    N,
    num_splits,
    PADDED_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_m = ext.program_id(1).to(tl.int64)
    pid_b = ext.program_id(0).to(tl.int64)
    splits = tl.arange(0, PADDED_SPLITS)
    smask = splits < num_splits
    pm = tl.load(
        partial_m_ptr + pid_m * num_splits + splits,
        mask=smask,
        other=-float("inf"),
    )
    pz = tl.load(
        partial_z_ptr + pid_m * num_splits + splits,
        mask=smask,
        other=0.0,
    )
    m_global = tl.max(pm, axis=0)
    scale_s = tl.where(pm == float("-inf"), 0.0, tl.exp(pm - m_global))
    z_global = tl.sum(pz * scale_s, axis=0)

    base = pid_m * N
    cols = pid_b * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    inp = tl.load(input_ptr + base + cols, mask=mask, other=-float("inf")).to(
        tl.float32
    )
    out = (tl.exp(inp - m_global) / z_global).to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + base + cols, out, mask=mask)


def _softmax_forward_split(inp, out, M, N, num_sms):
    target_splits = max(2, triton.cdiv(2 * num_sms, M))
    max_splits = max(1, triton.cdiv(N, 2048))
    num_splits = min(256, target_splits, max_splits)
    chunk_size = triton.cdiv(N, num_splits)
    num_splits = triton.cdiv(N, chunk_size)
    block_n = min(_SOFTMAX_SPLIT_BLOCK, triton.next_power_of_2(chunk_size))
    block_n = max(1024, block_n)

    partial_m = torch.empty((M, num_splits), dtype=torch.float32, device=inp.device)
    partial_z = torch.empty((M, num_splits), dtype=torch.float32, device=inp.device)
    _softmax_split_reduce_kernel[(num_splits, M)](
        inp,
        partial_m,
        partial_z,
        N,
        chunk_size,
        num_splits,
        BLOCK_N=block_n,
        num_warps=_softmax_backward_num_warps(block_n),
    )
    _softmax_split_apply_kernel[(triton.cdiv(N, _SOFTMAX_SPLIT_APPLY_BLOCK), M)](
        inp,
        partial_m,
        partial_z,
        out,
        N,
        num_splits,
        PADDED_SPLITS=triton.next_power_of_2(num_splits),
        BLOCK=_SOFTMAX_SPLIT_APPLY_BLOCK,
        num_warps=_softmax_backward_num_warps(_SOFTMAX_SPLIT_APPLY_BLOCK),
    )
    return out


# ------------------------  backward -------------------------------
@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("softmax_non_inner"),
    key=[
        "M",
        "N",
        "K",
    ],
)
@triton.heuristics(runtime.get_heuristic_config("softmax_backward_non_inner"))
@triton.jit
def softmax_backward_kernel_non_inner(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    offsets_k = pid_k * TILE_K + tl.arange(0, TILE_K)

    if ONE_TILE_PER_CTA:
        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        mask = (offsets_n < N)[:, None] & (offsets_k < K)
        out_tile = tl.load(out_ptr + offsets, mask=mask).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32)
        scale = tl.sum(out_tile * out_grad_tile, axis=0)
        in_grad_tile = out_tile * (out_grad_tile - scale[None, :])
        tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
    else:
        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        scale = tl.zeros([TILE_N, TILE_K], dtype=tl.float32)
        for _ in range(0, N, TILE_N):
            mask = (offsets_n < N)[:, None] & (offsets_k < K)
            out_tile = tl.load(out_ptr + offsets, mask=mask).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32)
            scale += out_tile * out_grad_tile
            offsets_n += TILE_N
            offsets += TILE_N * K
        scale = tl.sum(scale, axis=0)  # (TILE_K)

        offsets_n = tl.arange(0, TILE_N)
        offsets = pid_m * N * K + offsets_n[:, None] * K + offsets_k
        for _ in range(0, N, TILE_N):
            mask = (offsets_n < N)[:, None] & (offsets_k < K)
            out_tile = tl.load(out_ptr + offsets, mask=mask).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32)
            in_grad_tile = out_tile * (out_grad_tile - scale[None, :])
            tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
            offsets_n += TILE_N
            offsets += TILE_N * K


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("softmax_inner"),
    key=["M", "N"],
)
@triton.heuristics(
    values=runtime.get_heuristic_config("softmax_backward_inner"),
)
@triton.jit
def softmax_backward_kernel_inner(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    m_offsets = pid_m * TILE_M + tl.arange(0, TILE_M)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        mask = (m_offsets[:, None] < M) & (n_offsets < N)
        out_tile = tl.load(out_ptr + offsets, mask=mask).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32)
        scale = tl.sum(out_tile * out_grad_tile, 1)
        in_grad_tile = out_tile * (out_grad_tile - scale[:, None])
        tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
    else:
        scale = tl.zeros([TILE_M, TILE_N], dtype=tl.float32)

        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            out_tile = tl.load(
                out_ptr + offsets, mask=mask, eviction_policy="evict_last"
            ).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32)
            scale += out_tile * out_grad_tile
            n_offsets += TILE_N
            offsets += TILE_N
        scale = tl.sum(scale, 1)  # (TILE_M,)

        n_offsets = tl.arange(0, TILE_N)
        offsets = m_offsets[:, None] * N + n_offsets
        for _ in range(0, N, TILE_N):
            mask = (m_offsets[:, None] < M) & (n_offsets < N)
            out_tile = tl.load(
                out_ptr + offsets, mask=mask, eviction_policy="evict_first"
            ).to(tl.float32)
            out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask).to(tl.float32)
            in_grad_tile = out_tile * (out_grad_tile - scale[:, None])
            tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)
            n_offsets += TILE_N
            offsets += TILE_N


def softmax_out(self, dim, half_to_float=False, *, out):
    logger.debug("GEMS SOFTMAX_OUT")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"

    if self.numel() == 0:
        if tuple(out.shape) != tuple(self.shape):
            out.resize_(self.shape)
        zero_(out)
        return out

    dim = dim % self.ndim
    M = 1
    N = self.shape[dim]
    for i in range(dim):
        M *= self.shape[i]
    self = self.contiguous()
    dtype = torch.float32 if half_to_float else self.dtype
    if tuple(out.shape) != tuple(self.shape):
        out.resize_(self.shape)
    if out.dtype != dtype:
        raise RuntimeError(f"_softmax.out: expected out dtype {dtype}, got {out.dtype}")
    K = self.numel() // M // N

    with torch_device_fn.device(self.device):
        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            softmax_kernel_non_inner[grid](
                out,
                self,
                M,
                N,
                K,
            )
        elif (
            self.is_cuda
            and out.is_contiguous()
            and N <= _SOFTMAX_SHORT_MAX_N
            and M >= _SOFTMAX_SHORT_MIN_M
        ):
            tile_n = max(16, triton.next_power_of_2(N))
            block_m = _softmax_short_tile_m(tile_n)
            grid = (triton.cdiv(M, block_m), 1, 1)
            _softmax_inner_short_rows_kernel[grid](
                out,
                self,
                M,
                N,
                BLOCK_M=block_m,
                TILE_N=tile_n,
                num_warps=4,
            )
        elif (
            self.is_cuda
            and out.is_contiguous()
            and N >= _SOFTMAX_SPLIT_MIN_N
            and M <= _softmax_backward_num_sms(self.get_device()) // 2
        ):
            _softmax_forward_split(
                self, out, M, N, _softmax_backward_num_sms(self.get_device())
            )
        else:
            grid = (M, 1, 1)
            softmax_kernel_inner[grid](
                out,
                self,
                M,
                N,
            )
    return out


def softmax(self, dim, half_to_float=False):
    logger.debug("GEMS SOFTMAX")

    assert dim >= -self.ndim and dim < self.ndim, "Invalid dim"

    if self.numel() == 0:
        out_shape = list(self.shape)
        out = torch.empty(out_shape, dtype=self.dtype, device=self.device)
        zero_(out)
        return out

    dtype = torch.float32 if half_to_float else self.dtype
    out = torch.empty_like(self, dtype=dtype)
    return softmax_out(self, dim, half_to_float, out=out)


# ``grad_input = output * (grad_output - sum(output * grad_output, dim))``.
# Only the per-row dot ``s = sum(out * grad)`` is a reduction; the apply step is
# elementwise. ``softmax_backward_kernel_inner`` above gives a whole row to one
# program and reads both operands twice, so on a row-dominant layout such as the
# 1-D ``2**20`` core shape the reduction runs inside a single CTA and leaves the
# rest of the GPU idle. The kernels below keep a row in registers (one pass,
# minimum traffic) and, when one row is wider than a register tile, split that
# row across CTAs and fold the per-slice partial sums in a small second kernel.
_SOFTMAX_BACKWARD_ROW_BLOCK = 8192
# Below this a split reduction costs more than it saves: the fold kernel is a
# second launch, and a row of a few thousand elements already saturates a CTA.
_SOFTMAX_BACKWARD_SPLIT_MIN_N = 32768
_SOFTMAX_BACKWARD_SPLIT_BLOCK = 4096
_SOFTMAX_BACKWARD_APPLY_BLOCK = 2048
# Whole ``N x TILE_K`` slab kept in registers for a non-innermost reduction.
_SOFTMAX_BACKWARD_SLAB_TILE_K = 32
_SOFTMAX_BACKWARD_SLAB_ELEMS_PER_THREAD = 16
_SOFTMAX_BACKWARD_SLAB_MAX_WARPS = 32
# A reusable empty scope keeps the common launch path allocation-free.
_SOFTMAX_BACKWARD_NO_CTX = nullcontext()


@functools.lru_cache(maxsize=8)
def _softmax_backward_device_ctx(device_index):
    """Device scope for a launch, an empty one when already on that device.

    ``torch_device_fn.device`` performs two real driver calls, which is
    measurable next to a launch of a few microseconds, so it is only entered
    when the tensors are not already on the current device.
    """
    if device_index < 0 or device_index == torch_device_fn.current_device():
        return _SOFTMAX_BACKWARD_NO_CTX
    return torch_device_fn.device(device_index)


@functools.lru_cache(maxsize=None)
def _softmax_backward_num_sms(device_index):
    """SM count is launch-geometry input, not data: query it once per device."""
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _softmax_backward_num_warps(block):
    if block <= 128:
        return 1
    if block <= 512:
        return 2
    if block <= 2048:
        return 4
    return 8


@libentry()
@triton.jit
def _softmax_backward_short_rows_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
):
    pid_m = ext.program_id(0).to(tl.int64)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = tl.arange(0, TILE_N)
    offsets = m_offsets[:, None] * N + n_offsets[None, :]
    mask = (m_offsets[:, None] < M) & (n_offsets[None, :] < N)
    out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.sum(out_tile * out_grad_tile, axis=1)
    result = out_tile * (out_grad_tile - scale[:, None])
    tl.store(
        in_grad_ptr + offsets,
        result.to(in_grad_ptr.dtype.element_ty),
        mask=mask,
    )


@libentry()
@triton.jit
def softmax_backward_row_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    N,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid_m = ext.program_id(0)
    base = pid_m.to(tl.int64) * N
    cols = tl.arange(0, BLOCK)
    if EVEN:
        out_tile = tl.load(out_ptr + base + cols).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + base + cols).to(tl.float32)
    else:
        mask = cols < N
        out_tile = tl.load(out_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + base + cols, mask=mask, other=0.0).to(
            tl.float32
        )
    scale = tl.sum(out_tile * out_grad_tile, 0)
    result = out_tile * (out_grad_tile - scale)
    if EVEN:
        tl.store(in_grad_ptr + base + cols, result.to(in_grad_ptr.dtype.element_ty))
    else:
        tl.store(
            in_grad_ptr + base + cols,
            result.to(in_grad_ptr.dtype.element_ty),
            mask=mask,
        )


@libentry()
@triton.jit
def softmax_backward_split_reduce_kernel(
    out_ptr,
    out_grad_ptr,
    partial_ptr,
    N,
    SPLITS,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Partial ``sum_n out*grad`` for one contiguous slice of one row."""
    pid_m = ext.program_id(1)
    pid_s = ext.program_id(0)
    cols = pid_s * BLOCK + tl.arange(0, BLOCK)
    base = pid_m.to(tl.int64) * N
    if EVEN:
        out_tile = tl.load(out_ptr + base + cols).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + base + cols).to(tl.float32)
    else:
        mask = cols < N
        out_tile = tl.load(out_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + base + cols, mask=mask, other=0.0).to(
            tl.float32
        )
    tl.store(
        partial_ptr + pid_m * SPLITS + pid_s,
        tl.sum(out_tile * out_grad_tile, 0),
    )


@libentry()
@triton.jit
def softmax_backward_split_apply_kernel(
    out_ptr,
    out_grad_ptr,
    partial_ptr,
    in_grad_ptr,
    N,
    SPLITS,
    PADDED_SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Fold the per-slice partials in one vector load, then apply the gradient."""
    pid_m = ext.program_id(1)
    pid_b = ext.program_id(0)
    splits = tl.arange(0, PADDED_SPLITS)
    partial = tl.load(
        partial_ptr + pid_m * SPLITS + splits, mask=splits < SPLITS, other=0.0
    )
    scale = tl.sum(partial, 0)
    base = pid_m.to(tl.int64) * N
    cols = pid_b * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    out_tile = tl.load(out_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
    out_grad_tile = tl.load(out_grad_ptr + base + cols, mask=mask, other=0.0).to(
        tl.float32
    )
    result = out_tile * (out_grad_tile - scale)
    tl.store(
        in_grad_ptr + base + cols,
        result.to(in_grad_ptr.dtype.element_ty),
        mask=mask,
    )


@libentry()
@triton.jit
def softmax_backward_strided_slab_kernel(
    out_ptr,
    out_grad_ptr,
    in_grad_ptr,
    N,
    K,
    NCEIL: tl.constexpr,
    TILE_K: tl.constexpr,
    EXACT: tl.constexpr,
):
    """Single-pass reduction along a non-innermost axis.

    ``softmax_backward_kernel_non_inner`` walks the reduced axis twice, so it
    reads both operands twice (five global accesses per element). When the
    reduced extent is small enough the whole ``NCEIL x TILE_K`` slab fits in
    registers, and one load feeds both the reduction and the apply: two reads
    plus one write.
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    base = pid_m.to(tl.int64) * N * K
    rows = tl.arange(0, NCEIL)
    cols = pid_k * TILE_K + tl.arange(0, TILE_K)
    offsets = base + rows[:, None] * K + cols[None, :]
    if EXACT:
        out_tile = tl.load(out_ptr + offsets).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets).to(tl.float32)
        scale = tl.sum(out_tile * out_grad_tile, 0)
        tl.store(
            in_grad_ptr + offsets,
            (out_tile * (out_grad_tile - scale[None, :])).to(
                in_grad_ptr.dtype.element_ty
            ),
        )
    else:
        mask = (rows < N)[:, None] & (cols < K)[None, :]
        out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(
            tl.float32
        )
        scale = tl.sum(out_tile * out_grad_tile, 0)
        tl.store(
            in_grad_ptr + offsets,
            (out_tile * (out_grad_tile - scale[None, :])).to(
                in_grad_ptr.dtype.element_ty
            ),
            mask=mask,
        )


@functools.lru_cache(maxsize=None)
def _softmax_backward_slab_warps(num_sms, M, N):
    """Warp count for the strided slab, or 0 when the slab does not fit."""
    nceil = triton.next_power_of_2(N)
    live = nceil * _SOFTMAX_BACKWARD_SLAB_TILE_K
    warps = max(
        1,
        min(
            _SOFTMAX_BACKWARD_SLAB_MAX_WARPS,
            -(-live // (_SOFTMAX_BACKWARD_SLAB_ELEMS_PER_THREAD * 32)),
        ),
    )
    if warps * 32 * _SOFTMAX_BACKWARD_SLAB_ELEMS_PER_THREAD < live:
        return 0
    return warps


def softmax_backward_strided_slab(out, out_grad, in_grad, M, N, K, num_sms):
    """Return True when the register-resident strided slab handled the call."""
    warps = _softmax_backward_slab_warps(num_sms, M, N)
    if warps == 0:
        return False
    nceil = triton.next_power_of_2(N)
    tile_k = _SOFTMAX_BACKWARD_SLAB_TILE_K
    softmax_backward_strided_slab_kernel[(M, triton.cdiv(K, tile_k))](
        out,
        out_grad,
        in_grad,
        N,
        K,
        NCEIL=nceil,
        TILE_K=tile_k,
        EXACT=(nceil == N and K % tile_k == 0),
        num_warps=warps,
    )
    return True


def softmax_backward_split(out, out_grad, in_grad, M, N, num_sms):
    """Split each reduction row across CTAs when only a few rows exist."""
    per_row = max(1, num_sms // M)
    block = max(
        _SOFTMAX_BACKWARD_SPLIT_BLOCK,
        triton.next_power_of_2(triton.cdiv(N, per_row)),
    )
    # Bound register pressure and keep large slice counts on grid X.
    block = min(block, 32768)
    splits = triton.cdiv(N, block)
    partial = torch.empty((M, splits), dtype=torch.float32, device=out.device)
    softmax_backward_split_reduce_kernel[(splits, M)](
        out,
        out_grad,
        partial,
        N,
        splits,
        EVEN=(splits * block == N),
        BLOCK=block,
        num_warps=_softmax_backward_num_warps(block),
    )
    softmax_backward_split_apply_kernel[
        (triton.cdiv(N, _SOFTMAX_BACKWARD_APPLY_BLOCK), M)
    ](
        out,
        out_grad,
        partial,
        in_grad,
        N,
        splits,
        PADDED_SPLITS=triton.next_power_of_2(splits),
        BLOCK=_SOFTMAX_BACKWARD_APPLY_BLOCK,
        num_warps=_softmax_backward_num_warps(_SOFTMAX_BACKWARD_APPLY_BLOCK),
    )
    return in_grad


def softmax_backward_out(grad_output, output, dim, input_dtype, *, grad_input):
    logger.debug("GEMS SOFTMAX_BACKWARD_OUT")

    assert dim >= -output.ndim and dim < output.ndim, "Invalid dim"
    dim = dim % output.ndim
    M = 1
    N = output.shape[dim]
    for i in range(dim):
        M *= output.shape[i]

    grad_output = grad_output.contiguous()
    if tuple(grad_input.shape) != tuple(output.shape):
        grad_input.resize_(output.shape)
    if grad_input.dtype != input_dtype:
        raise RuntimeError(
            f"_softmax_backward_data.out: expected grad_input dtype {input_dtype}, got {grad_input.dtype}"
        )
    if output.numel() == 0:
        return grad_input
    K = output.numel() // M // N

    if (
        K == 1
        and grad_input.is_cuda
        and output.is_contiguous()
        and grad_input.is_contiguous()
    ):
        num_sms = _softmax_backward_num_sms(grad_input.get_device())
        with _softmax_backward_device_ctx(grad_input.get_device()):
            if N <= _SOFTMAX_SHORT_MAX_N and M >= _SOFTMAX_SHORT_MIN_M:
                tile_n = max(16, triton.next_power_of_2(N))
                block_m = _softmax_short_tile_m(tile_n)
                _softmax_backward_short_rows_kernel[(triton.cdiv(M, block_m),)](
                    output,
                    grad_output,
                    grad_input,
                    M,
                    N,
                    BLOCK_M=block_m,
                    TILE_N=tile_n,
                    num_warps=4,
                )
                return grad_input
            if N <= _SOFTMAX_BACKWARD_ROW_BLOCK:
                block = max(16, triton.next_power_of_2(N))
                softmax_backward_row_kernel[(M,)](
                    output,
                    grad_output,
                    grad_input,
                    N,
                    EVEN=(block == N),
                    BLOCK=block,
                    num_warps=_softmax_backward_num_warps(block),
                )
                return grad_input
            if N >= _SOFTMAX_BACKWARD_SPLIT_MIN_N and M <= num_sms // 2:
                return softmax_backward_split(
                    output, grad_output, grad_input, M, N, num_sms
                )

    with torch_device_fn.device(grad_input.device):
        if (
            K > 1
            and grad_input.is_cuda
            and output.is_contiguous()
            and grad_input.is_contiguous()
            and softmax_backward_strided_slab(
                output,
                grad_output,
                grad_input,
                M,
                N,
                K,
                _softmax_backward_num_sms(grad_input.get_device()),
            )
        ):
            return grad_input
        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]), 1)
            softmax_backward_kernel_non_inner[grid](
                output,
                grad_output,
                grad_input,
                M,
                N,
                K,
            )
        else:
            grid = lambda meta: (triton.cdiv(M, meta["TILE_M"]), 1, 1)
            softmax_backward_kernel_inner[grid](
                output,
                grad_output,
                grad_input,
                M,
                N,
            )
    return grad_input


def softmax_backward(grad_output, output, dim, input_dtype):
    logger.debug("GEMS SOFTMAX_BACKWARD")
    in_grad = torch.empty_like(output, dtype=input_dtype)
    return softmax_backward_out(
        grad_output, output, dim, input_dtype, grad_input=in_grad
    )
