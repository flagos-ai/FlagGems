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
from flag_gems.utils.random_utils import philox_backend_seed_offset

logger = logging.getLogger(__name__)

# kernel MODE values (compile-time)
_MODE_MASK = 0
_MODE_COPY = 1
_MODE_ZEROS = 2

# Launch shape (see _launch_shape): every lane moves a fixed number of bytes so
# the per-lane element count stays small (no register spill) whatever the dtype,
# while the grid is sized to cover the whole tensor and fill every CU.
_LANE_BYTES = 8
_WARP = 64
_MAX_WARPS = 32

_RAND_BITS = 24
_RAND_SCALE = 1 << _RAND_BITS


def _to_scalar(v):
    if isinstance(v, torch.Tensor):
        return v.item()
    return v


def _launch_shape(n, elem_size):
    """Tile width and warp count for an element count and element size.

    The warp count is the free parameter: once a lane owns ``_LANE_BYTES``, the
    tile follows from it, which keeps the per-lane access width constant across
    dtypes instead of letting a hard-coded tile drive the per-thread element
    count into register spill. The tile shrinks for launch-bound counts but
    never below one warp's worth of work, which would leave lanes idle.
    """
    lane_group = _WARP * max(1, _LANE_BYTES // elem_size)
    block = lane_group * _MAX_WARPS
    while block > n and block > lane_group:
        block //= 2
    return block, max(1, block // lane_group)


@triton.jit(do_not_specialize=["seed", "thr"])
def feature_dropout_kernel(
    X,
    Y,
    numel,
    seed,
    thr,
    scale,
    SPATIAL: tl.constexpr,
    ROW_SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
    MODE: tl.constexpr,
    I64: tl.constexpr,
):
    # One BLOCK-wide tile per program; BLOCK and num_warps are sized on the host
    # (see _launch_shape) so each lane owns only a few elements and the grid
    # covers the whole tensor, keeping many warps resident per CU.
    if I64:
        off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if MODE == 0:
        if ROW_SHIFT == 0:
            idx = off
        elif ROW_SHIFT > 0:
            idx = off >> ROW_SHIFT
        else:
            idx = off // SPATIAL
        if I64:
            idx_u32 = (idx ^ (idx >> 32)).to(tl.uint32)
        else:
            idx_u32 = idx.to(tl.uint32)
        h = (idx_u32 ^ seed.to(tl.uint32)) * 0x21F0AAAD
        h = h ^ (h >> 16)
        h = h * 0x735A2D97
        keep = (h >> 8).to(tl.int32) >= thr
        if ROW_SHIFT == 0:
            # spatial == 1: keep varies per element, so masking the load saves
            # no bytes (every cache line still holds kept elements). Load in
            # full and select, keeping the access maximally vectorised.
            if EXACT:
                x = tl.load(X + off)
            else:
                x = tl.load(X + off, mask=off < numel, other=0.0)
            y = tl.where(keep, x * scale, 0.0)
            if EXACT:
                tl.store(Y + off, y)
            else:
                tl.store(Y + off, y, mask=off < numel)
        else:
            # spatial > 1: keep is uniform across each contiguous row span, so
            # fold it into the load mask -- a dropped row's elements are never
            # fetched from HBM (at p=0.5 this moves ~1.5x instead of 2x bytes).
            # other=0.0 makes dropped lanes store exact zeros after scaling.
            if EXACT:
                x = tl.load(X + off, mask=keep, other=0.0)
                tl.store(Y + off, x * scale)
            else:
                m = off < numel
                x = tl.load(X + off, mask=keep & m, other=0.0)
                tl.store(Y + off, x * scale, mask=m)
    elif MODE == 1:
        if EXACT:
            tl.store(Y + off, tl.load(X + off))
        else:
            m = off < numel
            tl.store(Y + off, tl.load(X + off, mask=m, other=0.0), mask=m)
    else:
        if EXACT:
            tl.store(Y + off, tl.zeros([BLOCK], dtype=Y.dtype.element_ty))
        else:
            tl.store(
                Y + off,
                tl.zeros([BLOCK], dtype=Y.dtype.element_ty),
                mask=off < numel,
            )


def _launch_dropout(x, out, p_val, train_val):
    """Run the dropout kernel from contiguous ``x`` into ``out``.

    ``out`` may be ``x`` itself: mask mode loads each tile into registers before
    storing it back, and programs touch disjoint offsets, so writing into the
    same buffer is safe and lets the in-place variant skip a second full pass.
    """
    numel = x.numel()
    if numel == 0:
        return

    if (not train_val) or p_val == 0.0:
        mode = _MODE_COPY
        thr = 0
        scale = 0.0
    elif p_val == 1.0:
        mode = _MODE_ZEROS
        thr = _RAND_SCALE
        scale = 0.0
    else:
        if x.dim() < 2:
            raise RuntimeError(
                "Feature dropout requires at least 2 dimensions in the input"
            )
        assert 0.0 < p_val < 1.0, "p must be in (0, 1)"
        mode = _MODE_MASK
        thr = int(p_val * _RAND_SCALE) + 1
        scale = 1.0 / (1.0 - p_val)

    if mode == _MODE_MASK:
        rows = x.shape[0] * x.shape[1]
        spatial = numel // rows
        # Draw the seed from the default Philox generator so that
        # torch.manual_seed controls this op's output, as in master.  The
        # returned offset advances per call, so successive calls still differ.
        increment = triton.cdiv(rows, 4) * 4
        with torch_device_fn.device(x.device):
            philox_seed, philox_offset = philox_backend_seed_offset(increment)
        seed = (philox_seed ^ philox_offset) & 0x7FFFFFFF
    else:
        spatial = 1
        seed = 0

    # log2(spatial) when it is an exact power of two (all evaluated shapes),
    # otherwise -1 to fall back to a constexpr division.
    if spatial & (spatial - 1) == 0:
        row_shift = spatial.bit_length() - 1
    else:
        row_shift = -1

    # Size the tile so each lane owns a fixed, small number of elements (no
    # register spill) and launch one tile per program over a full grid, so the
    # whole tensor is covered by many resident warps per CU.
    block, num_warps = _launch_shape(numel, x.element_size())
    grid = (triton.cdiv(numel, block),)
    i64 = grid[0] * block >= 2**31
    feature_dropout_kernel[grid](
        x,
        out,
        numel,
        seed,
        thr,
        scale,
        SPATIAL=spatial,
        ROW_SHIFT=row_shift,
        BLOCK=block,
        EXACT=(numel % block == 0),
        MODE=mode,
        I64=i64,
        num_warps=num_warps,
    )


def feature_dropout(input, p, train=True):
    """
    Applies feature dropout to the input tensor.

    Randomly zeroes out entire channels of the input tensor with probability p.
    Each batch element has its own independent channel mask.

    Args:
        input: Input tensor of shape (N, C, ...) where N is batch size, C is channels
        p: Probability of a channel to be zeroed. Default: 0.5
        train: If True, applies dropout. If False, returns input unchanged.

    Returns:
        Output tensor of same shape as input
    """
    logger.debug("GEMS FEATURE_DROPOUT")

    p_val = float(_to_scalar(p))
    train_val = bool(_to_scalar(train))

    x = input if input.is_contiguous() else input.contiguous()
    out = torch.empty_like(x)
    _launch_dropout(x, out, p_val, train_val)
    return out


def feature_dropout_(input, p, train=True):
    """
    In-place version of feature_dropout.
    """
    logger.debug("GEMS FEATURE_DROPOUT_")

    p_val = float(_to_scalar(p))
    train_val = bool(_to_scalar(train))

    if (not train_val) or p_val == 0.0:
        return input
    if p_val == 1.0:
        input.zero_()
        return input

    if input.is_contiguous():
        # Write the result straight back into the input, avoiding the extra
        # full-tensor copy that a separate out-of-place pass would need.
        _launch_dropout(input, input, p_val, train_val)
        return input

    # Non-contiguous input cannot be written in place at its own strides; fall
    # back to a single owned contiguous buffer, drop out in place on it, and copy
    # it back -- one temporary instead of a contiguous copy plus a separate out.
    x = input.contiguous()
    _launch_dropout(x, x, p_val, train_val)
    input.copy_(x)
    return input
