# Copyright 2026, The FlagOS Contributors.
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

"""Kunlunxin (XPU) override of ``replication_pad1d_backward``.

The generic kernel keeps one program per row but does the centre gather and
both reflected-edge sums with runtime-bounded ``scf.for`` loops.  On XPU3 every
program then pays ~25 us of dynamic-loop / scalar-loop overhead, so the tiny
benchmark shapes land at ~0.17x of the native launch.

Here a single program per row covers the whole padded row with one fixed
1024-lane tile (the cluster vector width) and no loops at all:

* ``_replication_pad1d_backward_tile_kernel`` -- the 1024-lane fast path.  It
  loads the padded row once (clamped addresses, value mask via ``tl.where``)
  for the two edge sums and gathers the centre columns with a second clamped
  load.  First and last input columns are overwritten by scalar stores after
  the masked bulk store; one program per row means a single writer and no
  atomics (atomics are unusable on this backend).
* ``_replication_pad1d_backward_loop_kernel`` -- same math with loops for rows
  wider than the tile (only reached when ``max(W_in, W_out) > 1024``).

Masked stores use a strict ``<`` with a runtime bound (and clamped load
addresses instead of a masked load's ``other``), which lower correctly here.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# ATen's error messages use the C++ scalar-type spelling, e.g. "Float"/"Double".
_SCALAR_NAMES = {
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.float32: "Float",
    torch.float64: "Double",
    torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
}

# FlagTree/XPU3 is unstable with a 1024-lane tile mixed with per-row loops or
# complex reductions (observed as wrong lanes or a kernel exception), so the
# per-row kernels cap their tile at 512 and loop kernels use 256-lane tiles.
# The flat micro-shape fast path still uses the full 1024-lane tile.
_TILE = 1024
_ROW_TILE = 512
_ROW_BLOCK = 256


def _scalar_name(dtype):
    return _SCALAR_NAMES.get(dtype, str(dtype).replace("torch.", ""))


@triton.jit
def _replication_pad1d_backward_tile_kernel(
    grad_out_ptr,
    grad_in_ptr,
    C,
    pad_left,
    grad_out_stride_n,
    grad_out_stride_c,
    grad_out_stride_w,
    grad_in_stride_n,
    grad_in_stride_c,
    grad_in_stride_w,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    W_in: tl.constexpr,
    W_out: tl.constexpr,
):
    """One program per row, one fixed tile wide enough for the padded row.

    Fast path (``max(W_in, W_out) <= BLOCK``): no loops, so the whole operator
    is a single tiny launch.  Every address is clamped and every tail lane is
    dropped with ``tl.where`` before a strict ``<`` masked store.
    """
    row = tl.program_id(0)
    n = row // C
    c = row % C
    go_base = n.to(tl.int64) * grad_out_stride_n + c.to(tl.int64) * grad_out_stride_c
    gi_base = n.to(tl.int64) * grad_in_stride_n + c.to(tl.int64) * grad_in_stride_c

    lane = tl.arange(0, BLOCK)
    lane64 = lane.to(tl.int64)

    # Whole padded row (clamped) for the two reflected-edge sums.
    row_idx = tl.minimum(lane, W_out - 1)
    row_val = tl.load(grad_out_ptr + go_base + row_idx.to(tl.int64) * grad_out_stride_w)

    # Host routes W_in == 1 to the dedicated single-column kernel, so the two
    # edge columns are distinct here.
    left_hi = tl.minimum(tl.maximum(pad_left + 1, 0), W_out)
    right_lo = tl.maximum(pad_left + W_in - 1, 0)

    in_row = lane < W_out
    row_acc = tl.where(in_row, row_val, 0.0).to(ACC_DTYPE)
    acc_left = tl.sum(tl.where(lane < left_hi, row_acc, 0.0))
    acc_right = tl.sum(tl.where(lane >= right_lo, row_acc, 0.0))

    # Centre gather: grad_in[w] = grad_out[w + pad_left] when that output
    # column exists; columns cropped away by negative padding receive 0.
    src = lane + pad_left
    valid = (lane < W_in) & (src >= 0) & (src < W_out)
    src_c = tl.minimum(tl.maximum(src, 0), W_out - 1)
    val = tl.load(grad_out_ptr + go_base + src_c.to(tl.int64) * grad_out_stride_w)

    # W_in/W_out are constexpr so the tail store mask materializes as a
    # compile-time bound (a runtime bound in a compound/tail mask is
    # miscompiled on some XPU toolchains).
    out = tl.where(
        lane == 0,
        acc_left,
        tl.where(
            lane == W_in - 1,
            acc_right,
            tl.where(valid, val, 0.0),
        ),
    )
    tl.store(
        grad_in_ptr + gi_base + lane64 * grad_in_stride_w,
        out.to(grad_in_ptr.dtype.element_ty),
        mask=lane < W_in,
    )


@triton.jit
def _replication_pad1d_backward_loop_kernel(
    grad_out_ptr,
    grad_in_ptr,
    C,
    pad_left,
    grad_out_stride_n,
    grad_out_stride_c,
    grad_out_stride_w,
    grad_in_stride_n,
    grad_in_stride_c,
    grad_in_stride_w,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    W_in: tl.constexpr,
    W_out: tl.constexpr,
):
    """Same math with tiles for rows wider than ``BLOCK``."""
    row = tl.program_id(0)
    n = row // C
    c = row % C
    go_base = n.to(tl.int64) * grad_out_stride_n + c.to(tl.int64) * grad_out_stride_c
    gi_base = n.to(tl.int64) * grad_in_stride_n + c.to(tl.int64) * grad_in_stride_c

    lane = tl.arange(0, BLOCK)

    # Host routes W_in == 1 to the dedicated single-column kernel.
    left_hi = tl.minimum(tl.maximum(pad_left + 1, 0), W_out)
    right_lo = tl.maximum(pad_left + W_in - 1, 0)

    acc_left = tl.zeros((), dtype=ACC_DTYPE)
    n_left = tl.cdiv(tl.maximum(left_hi, 0), BLOCK)
    for i in range(0, n_left):
        idx = i * BLOCK + lane
        inb = idx < left_hi
        ic = tl.minimum(idx, tl.maximum(left_hi - 1, 0))
        value = tl.load(grad_out_ptr + go_base + ic.to(tl.int64) * grad_out_stride_w)
        acc_left += tl.sum(tl.where(inb, value, 0.0).to(ACC_DTYPE))

    acc_right = tl.zeros((), dtype=ACC_DTYPE)
    n_right = tl.cdiv(tl.maximum(W_out - right_lo, 0), BLOCK)
    for i in range(0, n_right):
        idx = right_lo + i * BLOCK + lane
        inb = idx < W_out
        ic = tl.minimum(idx, W_out - 1)
        value = tl.load(grad_out_ptr + go_base + ic.to(tl.int64) * grad_out_stride_w)
        acc_right += tl.sum(tl.where(inb, value, 0.0).to(ACC_DTYPE))

    n_fill = tl.cdiv(W_in, BLOCK)
    for i in range(0, n_fill):
        w = i * BLOCK + lane
        w_valid = w < W_in
        src = w + pad_left
        in_range = w_valid & (src >= 0) & (src < W_out)
        src_c = tl.minimum(tl.maximum(src, 0), W_out - 1)
        value = tl.load(grad_out_ptr + go_base + src_c.to(tl.int64) * grad_out_stride_w)
        out = tl.where(
            w == 0,
            acc_left,
            tl.where(
                w == W_in - 1,
                acc_right,
                tl.where(in_range, value, 0.0),
            ),
        )
        tl.store(
            grad_in_ptr + gi_base + w.to(tl.int64) * grad_in_stride_w,
            out.to(grad_in_ptr.dtype.element_ty),
            mask=w_valid,
        )


@triton.jit
def _replication_pad1d_backward_fast_kernel(
    grad_out_ptr,
    grad_in_ptr,
    rows,
    W_in,
    W_out,
    pad_left,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    EL: tl.constexpr,
    ER: tl.constexpr,
):
    """Micro-shape fast path: one flat program for the whole tensor.

    ``tl.sum`` over a multi-lane tile costs several microseconds per program on
    XPU3 (programs serialize on the cluster reduction), and per-row programs
    multiply that cost by the row count.  For tiny contiguous tensors the whole
    tensor fits in one tile: flat lane ``idx`` maps to ``(row, w)`` and both
    the bulk gather and the unit-stride store cover every element at once.  The
    edge sums are only a few columns wide, so they are accumulated with
    unrolled constexpr ``EL``/``ER`` loads instead of a lane reduction.
    Requires ``grad_output`` contiguous (``go[row, w] = row * W_out + w``) and
    the freshly allocated contiguous ``grad_input`` (``gi[row, w] = idx``).
    """
    idx = tl.arange(0, BLOCK)
    total = rows * W_in
    valid_idx = idx < total
    row = idx // W_in
    w = idx - row * W_in
    row_c = tl.minimum(row, rows - 1)
    w_c = tl.minimum(w, W_in - 1)
    go_base = row_c.to(tl.int64) * W_out

    src = w_c + pad_left
    ok = valid_idx & (src >= 0) & (src < W_out)
    src_c = tl.minimum(tl.maximum(src, 0), W_out - 1)
    val = tl.load(grad_out_ptr + go_base + src_c.to(tl.int64))

    # Host routes W_in == 1 to the dedicated single-column kernel.
    left_hi = tl.minimum(tl.maximum(pad_left + 1, 0), W_out)
    right_lo = tl.maximum(pad_left + W_in - 1, 0)

    acc_left = tl.zeros((BLOCK,), dtype=ACC_DTYPE)
    for k in tl.static_range(0, EL):
        li = tl.minimum(k, tl.maximum(left_hi - 1, 0))
        lv = tl.load(grad_out_ptr + go_base + li.to(tl.int64))
        acc_left += tl.where(k < left_hi, lv, 0.0).to(ACC_DTYPE)

    acc_right = tl.zeros((BLOCK,), dtype=ACC_DTYPE)
    for k in tl.static_range(0, ER):
        ri = right_lo + k
        ric = tl.minimum(tl.maximum(ri, 0), W_out - 1)
        rv = tl.load(grad_out_ptr + go_base + ric.to(tl.int64))
        acc_right += tl.where((ri < W_out) & (ri >= 0), rv, 0.0).to(ACC_DTYPE)

    out = tl.where(
        w == 0,
        acc_left,
        tl.where(w == W_in - 1, acc_right, tl.where(ok, val, 0.0)),
    )
    tl.store(grad_in_ptr + idx, out, mask=valid_idx)


@triton.jit
def _replication_pad1d_backward_single_kernel(
    grad_out_ptr,
    grad_in_ptr,
    C,
    grad_out_stride_n,
    grad_out_stride_c,
    grad_out_stride_w,
    grad_in_stride_n,
    grad_in_stride_c,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    W_out: tl.constexpr,
):
    """``W_in == 1``: every padded column replicates the only input column.

    The whole padded row therefore reduces into ``grad_input[row, ..., 0]``.
    Kept as its own kernel with no ``tl.where(single, ...)`` scalar plumbing:
    in the shared tiled kernel the scalar select feeding both the loop bound
    and the lane mask is miscompiled on XPU3 (only the first 16 lanes of each
    tile contribute to the sum).
    """
    row = tl.program_id(0)
    n = row // C
    c = row % C
    go_base = n.to(tl.int64) * grad_out_stride_n + c.to(tl.int64) * grad_out_stride_c
    gi_base = n.to(tl.int64) * grad_in_stride_n + c.to(tl.int64) * grad_in_stride_c
    lane = tl.arange(0, BLOCK)
    acc = tl.zeros((), dtype=ACC_DTYPE)
    n_tiles = tl.cdiv(W_out, BLOCK)
    for i in range(0, n_tiles):
        idx = i * BLOCK + lane
        inb = idx < W_out
        ic = tl.minimum(idx, W_out - 1)
        value = tl.load(grad_out_ptr + go_base + ic.to(tl.int64) * grad_out_stride_w)
        acc += tl.sum(tl.where(inb, value, 0.0).to(ACC_DTYPE))
    tl.store(grad_in_ptr + gi_base, acc)


@triton.jit
def _replication_pad1d_backward_complex_single_kernel(
    grad_out_ptr,
    grad_in_ptr,
    C,
    grad_out_stride_n,
    grad_out_stride_c,
    grad_out_stride_w,
    grad_in_stride_n,
    grad_in_stride_c,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    W_out: tl.constexpr,
):
    """``W_in == 1`` for complex tensors: sum the whole padded row per component."""
    row = tl.program_id(0)
    n = row // C
    c = row % C
    go_base = (
        n.to(tl.int64) * grad_out_stride_n + c.to(tl.int64) * grad_out_stride_c
    ) * 2
    gi_base = (
        n.to(tl.int64) * grad_in_stride_n + c.to(tl.int64) * grad_in_stride_c
    ) * 2
    lane = tl.arange(0, BLOCK)
    acc0 = tl.zeros((), dtype=ACC_DTYPE)
    acc1 = tl.zeros((), dtype=ACC_DTYPE)
    n_tiles = tl.cdiv(2 * W_out, BLOCK)
    for i in range(0, n_tiles):
        j = i * BLOCK + lane
        w = j >> 1
        comp = j & 1
        is_real = comp == 0
        t_c = tl.minimum(w, W_out - 1)
        v = tl.load(
            grad_out_ptr
            + go_base
            + t_c.to(tl.int64) * (grad_out_stride_w * 2)
            + comp.to(tl.int64)
        )
        inb = j < 2 * W_out
        acc = tl.where(inb, v, 0.0).to(ACC_DTYPE)
        acc0 += tl.sum(tl.where(is_real, acc, 0.0))
        acc1 += tl.sum(tl.where(comp == 1, acc, 0.0))
    tl.store(grad_in_ptr + gi_base, acc0)
    tl.store(grad_in_ptr + gi_base + 1, acc1)


@triton.jit
def _replication_pad1d_backward_complex_loop_kernel(
    grad_out_ptr,
    grad_in_ptr,
    C,
    pad_left,
    grad_out_stride_n,
    grad_out_stride_c,
    grad_out_stride_w,
    grad_in_stride_n,
    grad_in_stride_c,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    W_in: tl.constexpr,
    W_out: tl.constexpr,
):
    """Tiled version of the complex kernel for widths above ``BLOCK / 2``."""
    row = tl.program_id(0)
    n = row // C
    c = row % C
    go_base = (
        n.to(tl.int64) * grad_out_stride_n + c.to(tl.int64) * grad_out_stride_c
    ) * 2
    gi_base = (
        n.to(tl.int64) * grad_in_stride_n + c.to(tl.int64) * grad_in_stride_c
    ) * 2

    lane = tl.arange(0, BLOCK)

    # Host routes W_in == 1 to the dedicated single-column kernel.
    left_hi = tl.minimum(tl.maximum(pad_left + 1, 0), W_out)
    right_lo = tl.maximum(pad_left + W_in - 1, 0)

    acc_left0 = tl.zeros((), dtype=ACC_DTYPE)
    acc_left1 = tl.zeros((), dtype=ACC_DTYPE)
    acc_right0 = tl.zeros((), dtype=ACC_DTYPE)
    acc_right1 = tl.zeros((), dtype=ACC_DTYPE)
    n_sum = tl.cdiv(2 * W_out, BLOCK)
    for i in range(0, n_sum):
        j = i * BLOCK + lane
        w = j >> 1
        comp = j & 1
        is_real = comp == 0
        t_c = tl.minimum(w, W_out - 1)
        v = tl.load(
            grad_out_ptr
            + go_base
            + t_c.to(tl.int64) * (grad_out_stride_w * 2)
            + comp.to(tl.int64)
        )
        inb = w < W_out
        acc = tl.where(inb, v, 0.0).to(ACC_DTYPE)
        acc_left0 += tl.sum(tl.where((w < left_hi) & is_real, acc, 0.0))
        acc_left1 += tl.sum(tl.where((w < left_hi) & (comp == 1), acc, 0.0))
        acc_right0 += tl.sum(tl.where((w >= right_lo) & is_real, acc, 0.0))
        acc_right1 += tl.sum(tl.where((w >= right_lo) & (comp == 1), acc, 0.0))

    n_out = tl.cdiv(2 * W_in, BLOCK)
    for i in range(0, n_out):
        j = i * BLOCK + lane
        w = j >> 1
        comp = j & 1
        is_real = comp == 0
        src = w + pad_left
        valid = (w < W_in) & (src >= 0) & (src < W_out)
        src_c = tl.minimum(tl.maximum(src, 0), W_out - 1)
        val = tl.load(
            grad_out_ptr
            + go_base
            + src_c.to(tl.int64) * (grad_out_stride_w * 2)
            + comp.to(tl.int64)
        )
        acc_left = tl.where(is_real, acc_left0, acc_left1)
        acc_right = tl.where(is_real, acc_right0, acc_right1)
        out = tl.where(
            w == 0,
            acc_left,
            tl.where(w == W_in - 1, acc_right, tl.where(valid, val, 0.0)),
        )
        tl.store(
            grad_in_ptr + gi_base + j.to(tl.int64),
            out.to(grad_in_ptr.dtype.element_ty),
            mask=j < 2 * W_in,
        )


def _acc_dtype(dtype):
    if dtype in (torch.float64, torch.complex128):
        return tl.float64
    return tl.float32


def _launch_replication_pad1d_backward_kernel(
    grad_output: torch.Tensor,
    self_tensor: torch.Tensor,
    left: int,
    right: int,
    grad_input: torch.Tensor,
):
    dim = self_tensor.dim()
    if dim not in (2, 3):
        raise ValueError(
            "replication_pad1d_backward expects 2D (C, W) or 3D (N, C, W) input"
        )

    if dim == 3:
        N, C, W_in = self_tensor.shape
        B = N
        grad_in_s_n, grad_in_s_c, grad_in_s_w = grad_input.stride()
        grad_out_s_n, grad_out_s_c, grad_out_s_w = grad_output.stride()
    else:
        C, W_in = self_tensor.shape
        B = 1
        grad_in_s_c, grad_in_s_w = grad_input.stride()
        grad_in_s_n = 0
        if grad_output.dim() == 2:
            grad_out_s_c, grad_out_s_w = grad_output.stride()
            grad_out_s_n = 0
        elif grad_output.dim() == 3:
            grad_out_s_n, grad_out_s_c, grad_out_s_w = grad_output.stride()
        else:
            raise ValueError("grad_output has invalid dimensions")

    W_out = W_in + left + right

    expected_grad_output_shape = (N, C, W_out) if dim == 3 else (C, W_out)
    if tuple(grad_output.shape) != expected_grad_output_shape:
        raise ValueError(
            f"grad_output has incorrect shape. Expected {expected_grad_output_shape}, "
            f"got {tuple(grad_output.shape)}"
        )
    if tuple(grad_input.shape) != tuple(self_tensor.shape):
        raise ValueError(
            f"grad_input has incorrect shape. Expected {tuple(self_tensor.shape)}, "
            f"got {tuple(grad_input.shape)}"
        )

    rows = B * C
    if rows == 0 or W_in <= 0 or W_out <= 0:
        return grad_input

    acc_dtype = _acc_dtype(self_tensor.dtype)
    if W_in == 1:
        left_n = W_out
        right_n = 0
    else:
        left_n = min(max(left + 1, 0), W_out)
        right_lo = max(left + W_in - 1, 0)
        right_n = max(W_out - right_lo, 0)
    total = rows * W_in
    fast_layout = (
        grad_output.is_contiguous()
        and grad_input.is_contiguous()
        and grad_in_s_w == 1
        and grad_out_s_w == 1
    )
    use_fast = (
        fast_layout and total <= _TILE and left_n <= 4 and right_n <= 4 and W_in > 1
    )
    with torch_device_fn.device(grad_output.device):
        if use_fast:
            block = 128 if total <= 64 else _TILE
            _replication_pad1d_backward_fast_kernel[(1,)](
                grad_output,
                grad_input,
                rows,
                W_in,
                W_out,
                left,
                ACC_DTYPE=acc_dtype,
                BLOCK=block,
                EL=max(left_n, 1),
                ER=max(right_n, 1),
            )
        elif W_in == 1:
            _replication_pad1d_backward_single_kernel[(rows,)](
                grad_output,
                grad_input,
                C,
                grad_out_s_n,
                grad_out_s_c,
                grad_out_s_w,
                grad_in_s_n,
                grad_in_s_c,
                ACC_DTYPE=acc_dtype,
                BLOCK=_ROW_BLOCK,
                W_out=W_out,
            )
        elif W_in <= _ROW_TILE and W_out <= _ROW_TILE:
            _replication_pad1d_backward_tile_kernel[(rows,)](
                grad_output,
                grad_input,
                C,
                left,
                grad_out_s_n,
                grad_out_s_c,
                grad_out_s_w,
                grad_in_s_n,
                grad_in_s_c,
                grad_in_s_w,
                ACC_DTYPE=acc_dtype,
                BLOCK=triton.next_power_of_2(max(W_in, W_out)),
                W_in=W_in,
                W_out=W_out,
            )
        else:
            _replication_pad1d_backward_loop_kernel[(rows,)](
                grad_output,
                grad_input,
                C,
                left,
                grad_out_s_n,
                grad_out_s_c,
                grad_out_s_w,
                grad_in_s_n,
                grad_in_s_c,
                grad_in_s_w,
                ACC_DTYPE=acc_dtype,
                BLOCK=_ROW_BLOCK,
                W_in=W_in,
                W_out=W_out,
            )
    return grad_input


def _launch_replication_pad1d_backward_complex_kernel(
    grad_output: torch.Tensor,
    self_tensor: torch.Tensor,
    left: int,
    right: int,
    grad_input: torch.Tensor,
):
    dim = self_tensor.dim()
    if dim not in (2, 3):
        raise ValueError(
            "replication_pad1d_backward expects 2D (C, W) or 3D (N, C, W) input"
        )

    if dim == 3:
        N, C, W_in = self_tensor.shape
        B = N
        grad_in_s_n, grad_in_s_c, _ = grad_input.stride()
        grad_out_s_n, grad_out_s_c, grad_out_s_w = grad_output.stride()
    else:
        C, W_in = self_tensor.shape
        B = 1
        grad_in_s_c, _ = grad_input.stride()
        grad_in_s_n = 0
        if grad_output.dim() == 2:
            grad_out_s_c, grad_out_s_w = grad_output.stride()
            grad_out_s_n = 0
        elif grad_output.dim() == 3:
            grad_out_s_n, grad_out_s_c, grad_out_s_w = grad_output.stride()
        else:
            raise ValueError("grad_output has invalid dimensions")

    W_out = W_in + left + right

    expected_grad_output_shape = (N, C, W_out) if dim == 3 else (C, W_out)
    if tuple(grad_output.shape) != expected_grad_output_shape:
        raise ValueError(
            f"grad_output has incorrect shape. Expected {expected_grad_output_shape}, "
            f"got {tuple(grad_output.shape)}"
        )
    if tuple(grad_input.shape) != tuple(self_tensor.shape):
        raise ValueError(
            f"grad_input has incorrect shape. Expected {tuple(self_tensor.shape)}, "
            f"got {tuple(grad_input.shape)}"
        )

    rows = B * C
    if rows == 0 or W_in <= 0 or W_out <= 0:
        return grad_input

    acc_dtype = _acc_dtype(self_tensor.dtype)
    # Float views of the complex tensors (no copy): strides below stay in
    # complex-element units and are doubled inside the kernel.
    go_real = torch.view_as_real(grad_output)  # torch-ok: pure view metadata
    gi_real = torch.view_as_real(grad_input)  # torch-ok: pure view metadata
    with torch_device_fn.device(grad_output.device):
        if W_in == 1:
            _replication_pad1d_backward_complex_single_kernel[(rows,)](
                go_real,
                gi_real,
                C,
                grad_out_s_n,
                grad_out_s_c,
                grad_out_s_w,
                grad_in_s_n,
                grad_in_s_c,
                ACC_DTYPE=acc_dtype,
                BLOCK=_ROW_BLOCK,
                W_out=W_out,
            )
        else:
            _replication_pad1d_backward_complex_loop_kernel[(rows,)](
                go_real,
                gi_real,
                C,
                left,
                grad_out_s_n,
                grad_out_s_c,
                grad_out_s_w,
                grad_in_s_n,
                grad_in_s_c,
                ACC_DTYPE=acc_dtype,
                BLOCK=_ROW_BLOCK,
                W_in=W_in,
                W_out=W_out,
            )
    return grad_input


def replication_pad1d_backward(
    grad_output: torch.Tensor, self_tensor: torch.Tensor, padding
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN REPLICATION_PAD1D_BACKWARD")
    if isinstance(padding, torch.Tensor):
        padding = tuple(padding.tolist())
    left, right = int(padding[0]), int(padding[1])

    dim = self_tensor.dim()
    if dim not in (2, 3):
        raise ValueError(
            "replication_pad1d_backward expects 2D (C, W) or 3D (N, C, W) input"
        )

    # ATen rejects a gradient whose dtype differs from the input rather than
    # promoting it, with this wording.
    if grad_output.dtype != self_tensor.dtype:
        raise RuntimeError(
            f"expected scalar type {_scalar_name(self_tensor.dtype)} but found "
            f"{_scalar_name(grad_output.dtype)}"
        )
    if grad_output.device != self_tensor.device:
        raise RuntimeError(
            f"expected grad_output to be on device {self_tensor.device} but found "
            f"{grad_output.device}"
        )

    # The output takes the *input's* options, matching ``at::empty_like(self)``.
    W_out = self_tensor.shape[-1] + left + right
    if W_out > 0 and self_tensor.numel() > 0:
        grad_input = torch.empty(
            self_tensor.shape,
            device=self_tensor.device,
            dtype=self_tensor.dtype,
        )
    else:
        grad_input = torch.zeros(
            self_tensor.shape,
            device=self_tensor.device,
            dtype=self_tensor.dtype,
        )
        return grad_input

    if self_tensor.is_complex():
        # Triton has no complex scalar type and this operator never mixes the
        # real and imaginary parts.  The dedicated complex kernels read the
        # padded row and write the output as flat unit-stride float lanes
        # (component = lane parity), which avoids the miscompiled stride-2
        # masked store on this backend.
        return _launch_replication_pad1d_backward_complex_kernel(
            grad_output, self_tensor, left, right, grad_input
        )

    return _launch_replication_pad1d_backward_kernel(
        grad_output, self_tensor, left, right, grad_input
    )
