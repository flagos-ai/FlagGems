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

from flag_gems.ops.feature_dropout import feature_dropout as default_feature_dropout
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

_PHASE_A_BLOCK = 1024
_B2_MAX_TILE_AREA = 1024
_MAX_GRID_DIM = 2**31 - 1
_MAX_PHILOX_CHANNELS = 2**32 - 1
_MAX_INT64_OFFSET = 2**63 - 1


@triton.jit(do_not_specialize=["p", "philox_seed", "philox_offset"])
def generate_feature_mask_kernel(
    MASK,
    N,  # batch size
    C,  # number of channels
    p,
    scale,
    philox_seed,
    philox_offset,
    BLOCK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """
    Generate a feature dropout mask of shape (N, C).
    Each element is either 0 (dropped) or scale (kept).
    Each (n, c) pair gets its own random value.
    """
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)

    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)

    n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_offset = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)

    n_mask = n_offset < N
    c_mask = c_offset < C

    # Compute flat indices for random number generation
    # flat_idx = n * C + c
    flat_idx = n_offset[:, None] * C + c_offset[None, :]

    # Generate random numbers using philox
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    i4 = flat_idx.to(tl.uint32)
    c0 = c0 + i4
    _O = c0 * 0
    r0, _, _, _ = tl.philox(philox_seed, c0, c1, _O, _O)
    rand_vals = uint_to_uniform_float(r0)

    # Create mask: scale if rand > p (keep), 0 if rand <= p (drop)
    mask_vals = tl.where(rand_vals > p, scale, 0.0)

    # Store mask
    mask_offsets = n_offset[:, None] * C + c_offset[None, :]
    mask_mask = n_mask[:, None] & c_mask[None, :]
    tl.store(MASK + mask_offsets, mask_vals, mask=mask_mask)


@triton.jit
def apply_feature_mask_inplace_kernel(
    X,
    MASK,
    numel,
    C,
    spatial_size,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < numel

    channel_spatial_size = C * spatial_size
    n_idx = offset // channel_spatial_size
    c_idx = (offset % channel_spatial_size) // spatial_size
    mask_idx = n_idx * C + c_idx

    x = tl.load(X + offset, mask=mask, other=0.0)
    m = tl.load(MASK + mask_idx, mask=mask, other=0.0)
    tl.store(X + offset, x * m, mask=mask)


@triton.jit(do_not_specialize=["p", "philox_seed", "philox_offset"])
def packed_feature_dropout_inplace_kernel(
    X,
    total_channels,
    spatial_size,
    p,
    scale,
    philox_seed,
    philox_offset,
    BLOCK_CH: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_ch = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)

    channel_offsets = pid_ch * BLOCK_CH + tl.arange(0, BLOCK_CH).to(tl.int64)
    spatial_offsets = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    channel_mask = channel_offsets < total_channels
    spatial_mask = spatial_offsets < spatial_size

    channel_ids = channel_offsets
    flat_offsets = channel_ids[:, None] * spatial_size + spatial_offsets[None, :]
    valid = channel_mask[:, None] & spatial_mask[None, :]

    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c0 = c0 + channel_ids.to(tl.uint32)
    zero = c0 * 0
    c1 = c1 + zero
    r0, _, _, _ = tl.philox(philox_seed, c0, c1, zero, zero)
    keep = uint_to_uniform_float(r0) > p
    multiplier = tl.where(keep, scale, 0.0)

    x = tl.load(X + flat_offsets, mask=valid, other=0.0)
    tl.store(X + flat_offsets, x * multiplier[:, None], mask=valid)


def _rounded_scale(input, scale, spatial_size):
    # Match MThreads FP16/BF16 feature-dropout scale rounding for spatial inputs.
    if spatial_size >= 2 and input.dtype in (torch.float16, torch.bfloat16):
        return torch.tensor(scale, dtype=input.dtype).item()
    return scale


def _feature_dropout_phase_a_contiguous(input, p, N, C, spatial_size, numel):
    device = input.device

    scale = _rounded_scale(input, 1.0 / (1.0 - p), spatial_size)
    mask = torch.empty(N, C, device=device, dtype=torch.float32)
    BLOCK_N = min(triton.next_power_of_2(N), 64)
    BLOCK_C = min(triton.next_power_of_2(C), 64)
    grid_mask = (triton.cdiv(N, BLOCK_N), triton.cdiv(C, BLOCK_C))

    increment = triton.cdiv(N * C, 4) * 4
    with torch_device_fn.device(device):
        philox_seed, philox_offset = philox_backend_seed_offset(increment)
        generate_feature_mask_kernel[grid_mask](
            mask, N, C, p, scale, philox_seed, philox_offset, BLOCK_N, BLOCK_C
        )

        grid_apply = (triton.cdiv(numel, _PHASE_A_BLOCK),)
        apply_feature_mask_inplace_kernel[grid_apply](
            input, mask, numel, C, spatial_size, _PHASE_A_BLOCK
        )

    return input


def _feature_dropout_phase_a(input, p, train=True):
    if not train or p == 0:
        return input
    if p == 1:
        input.zero_()
        return input
    if input.ndim < 2:
        raise RuntimeError(
            "Feature dropout requires at least 2 dimensions in the input"
        )
    assert 0.0 < p < 1.0, "p must be in (0, 1)"
    numel = input.numel()
    if numel == 0:
        return input

    if not input.is_contiguous():
        from flag_gems.ops.feature_dropout import feature_dropout_

        return feature_dropout_(input, p, train)

    N = input.shape[0]
    C = input.shape[1]
    spatial_size = numel // (N * C)
    return _feature_dropout_phase_a_contiguous(input, p, N, C, spatial_size, numel)


def _phase_b2_config(total_channels, spatial_size):
    # These bins come from the tile search. They keep BLOCK_CH*BLOCK_S within
    # the register-pressure budget while increasing work per program with S.
    if spatial_size == 1:
        return min(128, max(1, triton.next_power_of_2(total_channels))), 1
    if spatial_size <= 4:
        block_s = triton.next_power_of_2(spatial_size)
        return min(64, max(1, 1024 // block_s)), block_s
    if spatial_size <= 32:
        block_s = min(triton.next_power_of_2(spatial_size), 32)
        return min(32, max(1, _B2_MAX_TILE_AREA // block_s)), block_s
    if spatial_size <= 128:
        return 8, 128
    if spatial_size <= 512:
        return 2, 512
    return 1, 1024


def _phase_b2_index_safe(total_channels, spatial_size, numel, block_ch, block_s):
    if total_channels > _MAX_PHILOX_CHANNELS:
        return False
    if numel > _MAX_INT64_OFFSET:
        return False

    grid_ch = (total_channels + block_ch - 1) // block_ch
    grid_s = (spatial_size + block_s - 1) // block_s
    return 0 < grid_ch <= _MAX_GRID_DIM and 0 < grid_s <= _MAX_GRID_DIM


def _phase_b2_coarse_fallback(total_channels, spatial_size, numel, block_ch, block_s):
    if spatial_size <= 1:
        return False
    if total_channels > _MAX_PHILOX_CHANNELS or numel > _MAX_INT64_OFFSET:
        return True

    if total_channels < _PHASE_A_BLOCK * block_ch:
        return False

    # With NC >= 1024 * BLOCK_CH, B2 has more programs than the Phase A
    # apply pass unless it covers full 1024-element tiles exactly. This is
    # algebraically equivalent to the program-count comparison below without
    # constructing either grid on the fallback path.
    return block_ch * block_s != _PHASE_A_BLOCK or spatial_size % block_s != 0


def _phase_b2_is_profitable(total_channels, spatial_size, numel, block_ch, block_s):
    if block_ch <= 0 or block_s <= 0 or block_ch * block_s > _B2_MAX_TILE_AREA:
        return False
    if not _phase_b2_index_safe(total_channels, spatial_size, numel, block_ch, block_s):
        return False

    phase_a_programs = (numel + _PHASE_A_BLOCK - 1) // _PHASE_A_BLOCK
    phase_b2_programs = ((total_channels + block_ch - 1) // block_ch) * (
        (spatial_size + block_s - 1) // block_s
    )
    # When B2 launches more programs than the Phase A apply pass and the
    # channel population can amortize a full Phase A block, keep the proven
    # two-kernel path. This is a structural work-per-program gate.
    return not (
        spatial_size > 1
        and phase_b2_programs > phase_a_programs
        and total_channels >= _PHASE_A_BLOCK * block_ch
    )


def _feature_dropout_phase_b2(input, p, train=True):
    if not train or p == 0:
        return input
    if p == 1:
        input.zero_()
        return input
    if input.ndim < 2:
        raise RuntimeError(
            "Feature dropout requires at least 2 dimensions in the input"
        )
    assert 0.0 < p < 1.0, "p must be in (0, 1)"
    numel = input.numel()
    if numel == 0:
        return input

    if not input.is_contiguous():
        return _feature_dropout_phase_a(input, p, train)

    N = input.shape[0]
    C = input.shape[1]
    total_channels = N * C
    spatial_size = numel // total_channels

    block_ch, block_s = _phase_b2_config(total_channels, spatial_size)
    if _phase_b2_coarse_fallback(
        total_channels, spatial_size, numel, block_ch, block_s
    ):
        return _feature_dropout_phase_a_contiguous(input, p, N, C, spatial_size, numel)

    if not _phase_b2_is_profitable(
        total_channels, spatial_size, numel, block_ch, block_s
    ):
        return _feature_dropout_phase_a_contiguous(input, p, N, C, spatial_size, numel)

    scale = _rounded_scale(input, 1.0 / (1.0 - p), spatial_size)
    increment = triton.cdiv(total_channels, 4) * 4
    grid = (triton.cdiv(total_channels, block_ch), triton.cdiv(spatial_size, block_s))

    with torch_device_fn.device(input.device):
        philox_seed, philox_offset = philox_backend_seed_offset(increment)
        packed_feature_dropout_inplace_kernel[grid](
            input,
            total_channels,
            spatial_size,
            p,
            scale,
            philox_seed,
            philox_offset,
            BLOCK_CH=block_ch,
            BLOCK_S=block_s,
        )

    return input


feature_dropout_ = _feature_dropout_phase_b2
feature_dropout_.__name__ = "feature_dropout_"

# Fixed streaming tiles keep copy and RNG paths within the register budget.
_BLOCK_COPY = 4096
_BLOCK_FLAT = 2048
_TILE_AREA = 2048


@libentry()
@triton.jit
def _fd_copy_kernel(X, Y, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    x = tl.load(X + offs, mask=m, other=0.0)
    tl.store(Y + offs, x, mask=m)


@libentry()
@triton.jit
def _fd_zero_kernel(Y, numel, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    tl.store(Y + offs, tl.zeros([BLOCK], dtype=tl.float32), mask=m)


@libentry()
@triton.jit(do_not_specialize=["p", "scale", "seed"])
def _fd_flat_kernel(
    X, Y, numel, p, scale, seed, BLOCK: tl.constexpr, SUB: tl.constexpr
):
    """S == 1: every channel holds a single element -> element-wise mask.

    One philox invocation yields four uniforms (tl.rand4x); each is applied to
    a contiguous quarter of the tile, so the RNG work per element is 4x lower
    than calling tl.rand per element (which keeps only one of four words).
    """
    pid = tl.program_id(0)
    base = pid * BLOCK
    lane = tl.arange(0, SUB)
    cnt = pid * SUB + lane
    u0, u1, u2, u3 = tl.rand4x(seed, cnt)
    offs = base + lane

    m = offs < numel
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + offs, tl.where(u0 > p, x * scale, 0.0), mask=m)

    offs = offs + SUB
    m = offs < numel
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + offs, tl.where(u1 > p, x * scale, 0.0), mask=m)

    offs = offs + SUB
    m = offs < numel
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + offs, tl.where(u2 > p, x * scale, 0.0), mask=m)

    offs = offs + SUB
    m = offs < numel
    x = tl.load(X + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + offs, tl.where(u3 > p, x * scale, 0.0), mask=m)


@libentry()
@triton.jit(do_not_specialize=["p", "scale", "seed", "zz"])
def _fd_channel_kernel(
    X,
    Y,
    R,
    S,
    num_s,
    p,
    scale,
    zz,
    seed,
    ROUND: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """One random draw per (n, c) row; the draw is shared by all S columns."""
    pid = tl.program_id(0)
    pid_r = pid // num_s
    pid_s = pid % num_s

    rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    rmask = rows < R
    m = rmask[:, None] & (cols < S)[None, :]

    u = tl.rand(seed, rows)
    keep = (u > p) & rmask

    row_base = rows.to(tl.int64) * S
    offs = row_base[:, None] + cols[None, :]

    # Dropped rows are not read at all (whole cache lines skipped).
    x = tl.load(X + offs, mask=m & keep[:, None], other=0.0).to(tl.float32)
    v = x * scale
    if ROUND:
        # Keep the fp32 product materialized so the fp32 -> fp16/bf16 store
        # conversion rounds a rounded fp32 value (torch's vectorized scalar
        # multiply semantics) instead of being fused into one rounding.
        v = v + zz
    y = tl.where(keep[:, None], v, 0.0)
    tl.store(Y + offs, y, mask=m)


def _specialized_feature_dropout(input, p, train=True):
    if isinstance(p, torch.Tensor):
        p = float(p.item())
    else:
        p = float(p)

    if (not bool(train)) or p <= 0.0:
        out = torch.empty_like(input)
        n = input.numel()
        if n:
            _fd_copy_kernel[(triton.cdiv(n, _BLOCK_COPY),)](
                input, out, n, BLOCK=_BLOCK_COPY
            )
        return out

    if p >= 1.0:
        out = torch.empty_like(input)
        n = input.numel()
        if n:
            _fd_zero_kernel[(triton.cdiv(n, _BLOCK_COPY),)](out, n, BLOCK=_BLOCK_COPY)
        return out

    if input.ndim < 2:
        raise RuntimeError(
            "Feature dropout requires at least 2 dimensions in the input"
        )

    numel = input.numel()
    if numel == 0:
        return torch.empty_like(input)

    out = torch.empty_like(input)
    rows = input.shape[0] * input.shape[1]
    spatial = numel // rows
    scale = 1.0 / (1.0 - p)
    philox_seed, philox_offset = philox_backend_seed_offset(triton.cdiv(rows, 4) * 4)
    seed = (philox_seed ^ philox_offset) & 0x7FFFFFFF

    if spatial == 1:
        grid = (triton.cdiv(numel, _BLOCK_FLAT),)
        _fd_flat_kernel[grid](
            input,
            out,
            numel,
            p,
            scale,
            seed,
            BLOCK=_BLOCK_FLAT,
            SUB=_BLOCK_FLAT // 4,
            num_warps=8,
        )
        return out

    block_s = min(triton.next_power_of_2(spatial), 1024)
    block_r = max(1, _TILE_AREA // block_s)
    num_s = triton.cdiv(spatial, block_s)
    grid = (triton.cdiv(rows, block_r) * num_s,)
    _fd_channel_kernel[grid](
        input,
        out,
        rows,
        spatial,
        num_s,
        p,
        scale,
        0.0,
        seed,
        ROUND=spatial >= 8,
        BLOCK_R=block_r,
        BLOCK_S=block_s,
        num_warps=8 if block_r * block_s >= 2048 else 4,
    )
    return out


def feature_dropout(input, p, train=True):
    logger.debug("GEMS_MTHREADS FEATURE_DROPOUT")
    probability = float(p)
    if (
        input.device.type != "musa"
        or input.dtype not in _SUPPORTED_DTYPES
        or not input.is_contiguous()
        or input.numel() == 0
        or not 0.0 <= probability <= 1.0
    ):
        return default_feature_dropout(input, p, train)
    with torch_device_fn.device(input.device):
        return _specialized_feature_dropout(input, probability, train)
