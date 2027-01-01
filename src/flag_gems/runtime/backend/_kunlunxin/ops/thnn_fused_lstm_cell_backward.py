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
#
# Kunlunxin (XPU) override of ``aten::_thnn_fused_lstm_cell_backward``.
#
# The generic implementation indexes the workspace with a runtime ``//`` and
# ``%`` on every lane (``workspace_linear // workspace_size_1``).  On this
# backend those integer divisions sit inside the load address, so the accesses
# stop being affine and degrade into per-lane gathers -- the large shapes run
# roughly two orders of magnitude off the memory roofline.
#
# This override keeps the same math but recovers an affine address pattern.
#
# * Gates: one flat 1-D tile over ``batch * hidden`` lanes.  When the last
#   workspace dimension is divisible by four the gate columns follow ATen's
#   ``(rows, 4, cols/4)`` view, so a regular workspace
#   (``gate_width == 4 * hidden``) resolves to the plain row-major gate layout
#   and reshaped workspaces resolve identically to the native ATen reference
#   (see the comment in the kernel).  Other 2-D workspace shapes fall back to
#   the generic flat layout, which keeps every offset in bounds.
# * Bias: the generic kernel folds a masked tail straight into ``tl.sum``, and
#   on this backend the masked tail lanes still take part in that reduction (they read
#   past the end of the buffer), which inflates ``grad_biases``.  Here each
#   program owns an independent column block (no cross-column sum, no masked
#   tail in a reduction):
#     - large shapes stream whole ``[NBLOCK, KBLOCK]`` row tiles through local
#       memory with ``tle.gpu.copy`` (the same fold the kunlunxin ``sum``
#       override uses for its middle-axis reduce) into fp32 residue partials,
#       then a small reduce kernel folds the residue planes;
#     - small shapes and fp64 use a single wide column-block kernel.
# * Launches go through the driver's flat launcher cache (as in the kunlunxin
#   ``sum`` override): these kernels take a few microseconds, so the Python
#   dispatch cost dominates small shapes and the flat path cuts it several-fold.

import logging
import os
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

from .clone import clone

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE = True
except ImportError:  # triton without the tile-language extension
    _HAS_TLE = False

try:
    from triton.runtime import driver as _triton_driver
except ImportError:  # pragma: no cover - triton always ships its runtime driver
    _triton_driver = None

# The tile-language pipeline pass turns a loop's global->local tile copy into a
# prefetch, and only runs when this is set before the first compile (see
# kunlunxin ops/sum.py). It is a no-op for loops without ``tt.num_stages >= 2``.
os.environ.setdefault("TRITONXPU_TLE_PIPELINE", "1")

logger = logging.getLogger(__name__)

_tanh = tl_extra_shim.tanh

_TLE_PIPELINE = os.environ.get("TRITONXPU_TLE_PIPELINE") == "1"
_TLE_FOLD_TILE = 16384 if _TLE_PIPELINE else 32768
_TLE_FOLD_STAGES = 3 if _TLE_PIPELINE else 1
_TLE_FOLD_MIN_STAGE_BYTES = 64 * 64
_TLE_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
}
# Shapes at or above this many grad_gates elements take the tle fold: below
# it the fold's descriptors cost more than the wide column kernel.
_TLE_FOLD_MIN_ELEMENTS = 65536


def _npo2(x):
    return 1 << (x - 1).bit_length() if x > 1 else 1


def _tle_available():
    """`tle.gpu` exists only on the cluster tile-language pipeline."""
    if not _HAS_TLE:
        return False
    if os.environ.get("TRITON_ENABLE_XCN_BACKEND"):
        return False
    return os.environ.get("TRITON_XPU_ARCH", "3") == "3"


_TLE_AVAILABLE = _tle_available()


def _as_contiguous(x):
    return x if x.is_contiguous() else clone(x, memory_format=torch.contiguous_format)


_PTR_ARGS = [
    "grad_hy_ptr",
    "grad_cy_ptr",
    "cx_ptr",
    "cy_ptr",
    "workspace_ptr",
    "grad_gates_ptr",
    "grad_cx_ptr",
]
_BIAS_PTR_ARGS = ["grad_gates_ptr", "grad_bias_ptr"]
_REDUCE_PTR_ARGS = ["partial_ptr", "bias_ptr"]
_CAST_PTR_ARGS = ["src_ptr", "dst_ptr"]
_FOLD_PTR_ARGS = ["a_desc", "c_desc"]


@libentry()
@triton.jit(
    do_not_specialize=["n_elements"],
    do_not_specialize_on_alignment=_PTR_ARGS,
)
def _lstm_cell_backward_gates_kernel(
    grad_hy_ptr,
    grad_cy_ptr,
    cx_ptr,
    cy_ptr,
    workspace_ptr,
    grad_gates_ptr,
    grad_cx_ptr,
    n_elements,
    H: tl.constexpr,
    CWS: tl.constexpr,
    HWS: tl.constexpr,
    GATE_STEP: tl.constexpr,
    HAS_GRAD_HY: tl.constexpr,
    HAS_GRAD_CY: tl.constexpr,
    IS_FP64: tl.constexpr,
    GENERAL: tl.constexpr,
    FLAT_LAYOUT: tl.constexpr,
    MASKED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid * BLOCK + tl.arange(0, BLOCK)
    mask = n < n_elements

    # The workspace gate columns follow ATen's (rows, 4, cols/4) view when the
    # last dimension is divisible by four: for the flat state index
    # q = b * H + h (lane n), gate g lives at row q // HWS, column q % HWS,
    # i.e. workspace offset row * CWS + g * HWS + col.  A flat
    # (b * 4H + g * H + h) layout does NOT match the native ATen reference for
    # reshaped workspaces (measured on this stack: maxdiff 1.9..3.7 against
    # ~1e-7 for this view mapping) and breaks the reshaped_workspace tests.
    # For a regular workspace (HWS == H, CWS == 4 * H) this is the plain
    # row-major gate layout: n // H * 4H + n % H.
    #
    # When gate_width % 4 != 0 the (rows, 4, cols/4) view does not exist
    # (cols/4 can be zero or leave lanes past the buffer); use the generic
    # flat layout instead, where lane n = b * H + h stores gate g at
    # b * 4H + g * H + h.
    if FLAT_LAYOUT:
        ws_off = (n // H) * (4 * H) + (n % H)
    elif GENERAL:
        ws_off = (n // HWS) * CWS + (n % HWS)
    else:
        ws_off = (n // H) * CWS + (n % H)

    if MASKED:
        i_gate = tl.load(workspace_ptr + ws_off, mask=mask, other=0.0)
        f_gate = tl.load(workspace_ptr + ws_off + GATE_STEP, mask=mask, other=0.0)
        g_gate = tl.load(workspace_ptr + ws_off + 2 * GATE_STEP, mask=mask, other=0.0)
        o_gate = tl.load(workspace_ptr + ws_off + 3 * GATE_STEP, mask=mask, other=0.0)
        cxv = tl.load(cx_ptr + n, mask=mask, other=0.0)
        cyv = tl.load(cy_ptr + n, mask=mask, other=0.0)
    else:
        i_gate = tl.load(workspace_ptr + ws_off)
        f_gate = tl.load(workspace_ptr + ws_off + GATE_STEP)
        g_gate = tl.load(workspace_ptr + ws_off + 2 * GATE_STEP)
        o_gate = tl.load(workspace_ptr + ws_off + 3 * GATE_STEP)
        cxv = tl.load(cx_ptr + n)
        cyv = tl.load(cy_ptr + n)

    if IS_FP64:
        i_gate = i_gate.to(tl.float64)
        f_gate = f_gate.to(tl.float64)
        g_gate = g_gate.to(tl.float64)
        o_gate = o_gate.to(tl.float64)
        cxv = cxv.to(tl.float64)
        cyv = cyv.to(tl.float64)
    else:
        i_gate = i_gate.to(tl.float32)
        f_gate = f_gate.to(tl.float32)
        g_gate = g_gate.to(tl.float32)
        o_gate = o_gate.to(tl.float32)
        cxv = cxv.to(tl.float32)
        cyv = cyv.to(tl.float32)

    tanh_cy = _tanh(cyv)

    if HAS_GRAD_HY:
        if MASKED:
            ghy = tl.load(grad_hy_ptr + n, mask=mask, other=0.0)
        else:
            ghy = tl.load(grad_hy_ptr + n)
        ghy = ghy.to(tl.float64) if IS_FP64 else ghy.to(tl.float32)
        grad_cell = ghy * o_gate * (1.0 - tanh_cy * tanh_cy)
        grad_o = ghy * tanh_cy * o_gate * (1.0 - o_gate)
    else:
        zero = tl.zeros((BLOCK,), dtype=tl.float64 if IS_FP64 else tl.float32)
        grad_cell = zero
        grad_o = zero

    if HAS_GRAD_CY:
        if MASKED:
            gcy = tl.load(grad_cy_ptr + n, mask=mask, other=0.0)
        else:
            gcy = tl.load(grad_cy_ptr + n)
        gcy = gcy.to(tl.float64) if IS_FP64 else gcy.to(tl.float32)
        grad_cell = grad_cell + gcy

    grad_i = grad_cell * g_gate * i_gate * (1.0 - i_gate)
    grad_f = grad_cell * cxv * f_gate * (1.0 - f_gate)
    grad_g = grad_cell * i_gate * (1.0 - g_gate * g_gate)
    grad_cx = grad_cell * f_gate

    tgt = grad_gates_ptr.dtype.element_ty
    if MASKED:
        tl.store(grad_gates_ptr + ws_off, grad_i.to(tgt), mask=mask)
        tl.store(grad_gates_ptr + ws_off + GATE_STEP, grad_f.to(tgt), mask=mask)
        tl.store(grad_gates_ptr + ws_off + 2 * GATE_STEP, grad_g.to(tgt), mask=mask)
        tl.store(grad_gates_ptr + ws_off + 3 * GATE_STEP, grad_o.to(tgt), mask=mask)
        tl.store(
            grad_cx_ptr + n,
            grad_cx.to(grad_cx_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        tl.store(grad_gates_ptr + ws_off, grad_i.to(tgt))
        tl.store(grad_gates_ptr + ws_off + GATE_STEP, grad_f.to(tgt))
        tl.store(grad_gates_ptr + ws_off + 2 * GATE_STEP, grad_g.to(tgt))
        tl.store(grad_gates_ptr + ws_off + 3 * GATE_STEP, grad_o.to(tgt))
        tl.store(grad_cx_ptr + n, grad_cx.to(grad_cx_ptr.dtype.element_ty))


@libentry()
@triton.jit(
    do_not_specialize=["n_rows"],
    do_not_specialize_on_alignment=_BIAS_PTR_ARGS,
)
def _lstm_cell_backward_bias_kernel(
    grad_gates_ptr,
    grad_bias_ptr,
    n_rows,
    C: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Masked column-block bias reduction (small shapes, odd widths, fp64)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float64 if IS_FP64 else tl.float32)
    for r in range(n_rows):
        vals = tl.load(grad_gates_ptr + r * C + offs, mask=mask, other=0.0)
        if IS_FP64:
            acc += vals.to(tl.float64)
        else:
            acc += vals.to(tl.float32)
    tl.store(
        grad_bias_ptr + offs,
        acc.to(grad_bias_ptr.dtype.element_ty),
        mask=mask,
    )


@libentry()
@triton.jit(
    do_not_specialize=["n_rows", "K", "kblocks"],
    do_not_specialize_on_alignment=_FOLD_PTR_ARGS,
)
def _lstm_cell_backward_bias_fold_kernel(
    a_desc,
    c_desc,
    n_rows,
    K,
    kblocks,
    NBLOCK: tl.constexpr,
    KBLOCK: tl.constexpr,
    IN_DTYPE: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    """Fold rows of a contiguous ``[n_rows, K]`` grad_gates into partials.

    One program owns one K block (shifted back to end at K when K is not a
    multiple of KBLOCK; overlapping columns write the same value twice, which is
    harmless since every program sums all rows for its own columns).  Each
    ``[NBLOCK, KBLOCK]`` tile is copied into local memory and added elementwise
    into an accumulator, so after the loop ``acc[i, j]`` holds the sum of rows
    ``r`` with ``r % NBLOCK == i`` at column ``k_off + j``.  The partial is
    stored to row 0 of ``c`` and the reduce kernel folds the NBLOCK residue
    rows.  ``n_rows % NBLOCK == 0`` is the caller's contract (no mask inside the
    copy loop).
    """
    pid = tl.program_id(0)
    kb = pid % kblocks
    k_off = tl.minimum(kb * KBLOCK, K - KBLOCK)

    a_lmem = tle.gpu.alloc(
        [NBLOCK, KBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    c_lmem = tle.gpu.alloc(
        [NBLOCK, KBLOCK], dtype=OUT_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    n_ids = tl.broadcast_to(tl.arange(0, NBLOCK)[:, None], (NBLOCK, KBLOCK))
    k_ids = tl.broadcast_to(tl.arange(0, KBLOCK)[None, :], (NBLOCK, KBLOCK))
    a_ptrs = tle.gpu.local_ptr(a_lmem, (n_ids, k_ids))
    c_ptrs = tle.gpu.local_ptr(c_lmem, (n_ids, k_ids))

    acc = tl.zeros([NBLOCK, KBLOCK], ACC_DTYPE)
    for noff in tl.range(0, n_rows, NBLOCK, num_stages=NUM_STAGES):
        tle.gpu.copy(a_desc, a_lmem, [NBLOCK, KBLOCK], [noff, k_off])
        acc = acc + tl.load(a_ptrs).to(ACC_DTYPE)
    tl.store(c_ptrs, acc.to(OUT_DTYPE))
    tle.gpu.copy(c_lmem, c_desc, [NBLOCK, KBLOCK], [0, k_off])


@libentry()
@triton.jit(
    do_not_specialize=["n_tiles"],
    do_not_specialize_on_alignment=_REDUCE_PTR_ARGS,
)
def _lstm_cell_backward_bias_reduce_kernel(
    partial_ptr,
    bias_ptr,
    n_tiles,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for t in range(n_tiles):
        acc += tl.load(partial_ptr + t * C + offs, mask=mask, other=0.0)
    tl.store(bias_ptr + offs, acc.to(bias_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit(
    do_not_specialize=["N"],
    do_not_specialize_on_alignment=_CAST_PTR_ARGS,
)
def _lstm_cell_backward_bias_cast_kernel(
    src_ptr,
    dst_ptr,
    N,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < N
    vals = tl.load(src_ptr + offs, mask=mask, other=0.0)
    tl.store(dst_ptr + offs, vals.to(dst_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Flat launcher cache.  The kernels above take a few microseconds on device,
# so the per-launch Python dispatch is the dominant cost on small shapes.  The
# driver's flat launcher takes the compiled kernel ABI directly; binding it
# once per (kernel, signature, grid) cuts the host cost several-fold.  The
# driver's cache is keyed by the current device and ``acquire`` also returns
# the caller's current stream, so this module caches neither device nor stream:
# every replay re-acquires both.  When the runtime does not expose the cache,
# the normal JIT launch is used instead.
# ---------------------------------------------------------------------------
_FLAT_LAUNCHERS = None
_FLAT_RESOLVED = False


def _flat_launchers():
    global _FLAT_LAUNCHERS, _FLAT_RESOLVED
    if not _FLAT_RESOLVED:
        _FLAT_RESOLVED = True
        if _triton_driver is not None:
            try:
                _FLAT_LAUNCHERS = getattr(_triton_driver.active, "flat_launchers", None)
            except Exception:  # noqa: BLE001 - older runtimes have no flat launcher
                _FLAT_LAUNCHERS = None
    return _FLAT_LAUNCHERS


def _flat_launch(kernel_fn, key, operands):
    """Replay a bound flat launch on the current device and stream."""
    launchers = _flat_launchers()
    if launchers is None:
        return False
    try:
        launch, stream = launchers.acquire(kernel_fn, key)
    except Exception:  # noqa: BLE001 - older runtimes have no flat launcher
        return False
    if launch is None:
        return False
    launch(stream, *operands())
    return True


def _bind_flat(kernel_fn, key, grid, result):
    launchers = _flat_launchers()
    if launchers is None or result is None:
        return
    kernel = result[0] if isinstance(result, tuple) else result
    if not hasattr(kernel, "run") or not hasattr(kernel, "packed_metadata"):
        return
    try:
        launchers.bind(kernel_fn, key, kernel, grid)
    except Exception:  # noqa: BLE001 - fall back to the normal launch path
        pass


def _validate_inputs(grad_hy, grad_cy, cx, cy, workspace):
    if any(tensor.ndim != 2 for tensor in (cx, cy, workspace)):
        raise RuntimeError("fused LSTM cell backward expects 2-D tensors")
    if cx.shape != cy.shape:
        raise RuntimeError("cx and cy must have the same shape")
    batch_size, hidden_size = cx.shape
    if workspace.numel() != batch_size * 4 * hidden_size:
        raise RuntimeError(
            "workspace must have " f"{batch_size * 4 * hidden_size} elements"
        )
    for name, grad in (("grad_hy", grad_hy), ("grad_cy", grad_cy)):
        if grad is not None and grad.shape != cx.shape:
            raise RuntimeError(f"{name} and cx must have the same shape")
    for name, tensor in (("cx", cx), ("cy", cy), ("workspace", workspace)):
        if tensor.device != workspace.device:
            raise RuntimeError(f"{name} and workspace must be on the same device")
        if tensor.dtype != workspace.dtype:
            raise RuntimeError(f"{name} and workspace must have the same dtype")
    for name, grad in (("grad_hy", grad_hy), ("grad_cy", grad_cy)):
        if grad is not None:
            if grad.device != workspace.device:
                raise RuntimeError(f"{name} and workspace must be on the same device")
            if grad.dtype != workspace.dtype:
                raise RuntimeError(f"{name} and workspace must have the same dtype")


def _tle_bias_plan(rows, gate_width, dtype):
    """Return ``(NBLOCK, KBLOCK)`` for the tle fold, or ``None``.

    The fold requires ``n_rows % NBLOCK == 0`` (no mask on the reduction axis),
    ``KBLOCK`` a power of two <= gate_width, and ``NBLOCK * KBLOCK`` within the
    LM tile budget.  A 1024-wide K block keeps 8 programs busy on an 8192-wide
    gate row, which measured best on the large shapes.
    """
    if not _TLE_AVAILABLE or dtype not in _TLE_TL_DTYPE:
        return None
    if rows < 32 or gate_width < 64:
        return None
    if rows * gate_width < _TLE_FOLD_MIN_ELEMENTS:
        return None
    kblock = min(_npo2(gate_width), 1024)
    # Keep the grid at least 4 programs wide on narrow rows so no core group
    # sits idle; wide rows keep the 1024-wide tile, which measured best there.
    while kblock > 256 and gate_width // kblock < 4:
        kblock >>= 1
    while kblock > gate_width:
        kblock >>= 1
    if kblock < 64:
        return None
    nblock = min(16 if rows >= 256 else 4, _TLE_FOLD_TILE // kblock)
    while nblock > 1 and rows % nblock != 0:
        nblock >>= 1
    if nblock < 2:
        return None
    return nblock, kblock


def _launch_gates(
    grad_hy_c,
    grad_cy_c,
    cx_c,
    cy_c,
    workspace_c,
    grad_gates,
    grad_cx,
    n_elements,
    hidden_size,
    gate_width,
    hidden_ws,
    gate_step,
    has_grad_hy,
    has_grad_cy,
    is_fp64,
    general,
    flat_layout,
    masked,
    block,
):
    grid = (triton.cdiv(n_elements, block),)
    key = (
        "gates",
        n_elements,
        workspace_c.dtype,
        grad_hy_c.dtype,
        grad_cy_c.dtype,
        hidden_size,
        gate_width,
        hidden_ws,
        gate_step,
        has_grad_hy,
        has_grad_cy,
        is_fp64,
        general,
        flat_layout,
        masked,
        block,
        grid,
    )

    def operands():
        return (
            grad_hy_c.data_ptr(),
            grad_cy_c.data_ptr(),
            cx_c.data_ptr(),
            cy_c.data_ptr(),
            workspace_c.data_ptr(),
            grad_gates.data_ptr(),
            grad_cx.data_ptr(),
            n_elements,
        )

    if _flat_launch(_lstm_cell_backward_gates_kernel, key, operands):
        return
    result = _lstm_cell_backward_gates_kernel[grid](
        grad_hy_c,
        grad_cy_c,
        cx_c,
        cy_c,
        workspace_c,
        grad_gates,
        grad_cx,
        n_elements,
        hidden_size,
        gate_width,
        hidden_ws,
        GATE_STEP=gate_step,
        HAS_GRAD_HY=has_grad_hy,
        HAS_GRAD_CY=has_grad_cy,
        IS_FP64=is_fp64,
        GENERAL=general,
        FLAT_LAYOUT=flat_layout,
        MASKED=masked,
        BLOCK=block,
        num_warps=4,
    )
    _bind_flat(_lstm_cell_backward_gates_kernel, key, grid, result)


def _bias_block_c(dtype):
    # The backend unroll pass rejects several block widths for the runtime row
    # loop; these are the widths that compile for each dtype.
    if dtype == torch.float16:
        return 2048
    return 1024


def _launch_bias_pointer(grad_gates, grad_bias, rows, gate_width, is_fp64, dtype):
    block_c = 64 if is_fp64 else _bias_block_c(dtype)
    grid = (triton.cdiv(gate_width, block_c),)
    key = ("bias", gate_width, dtype, is_fp64, block_c, grid)

    def operands():
        return (
            grad_gates.data_ptr(),
            grad_bias.data_ptr(),
            rows,
        )

    if _flat_launch(_lstm_cell_backward_bias_kernel, key, operands):
        return
    result = _lstm_cell_backward_bias_kernel[grid](
        grad_gates,
        grad_bias,
        rows,
        gate_width,
        IS_FP64=is_fp64,
        BLOCK_C=block_c,
        num_warps=4,
    )
    _bind_flat(_lstm_cell_backward_bias_kernel, key, grid, result)


def _launch_tle_bias(grad_gates, grad_bias, rows, gate_width, nblock, kblock):
    a = (
        grad_gates
        if grad_gates.ndim == 2 and grad_gates.shape == (rows, gate_width)
        else grad_gates.view(rows, gate_width)
    )
    partial = torch.empty(
        (nblock, gate_width), dtype=torch.float32, device=grad_gates.device
    )
    kblocks = triton.cdiv(gate_width, kblock)
    stages = (
        _TLE_FOLD_STAGES
        if nblock * kblock * a.element_size() >= _TLE_FOLD_MIN_STAGE_BYTES
        else 1
    )
    fold_grid = (kblocks,)
    fold_key = (
        "fold",
        rows,
        gate_width,
        a.dtype,
        nblock,
        kblock,
        kblocks,
        stages,
        fold_grid,
    )

    def fold_operands():
        # Rank-2 tensor descriptor on the cluster path expands to the base
        # pointer followed by `.shape` (2 x i32) and `.strides` (2 x i64).
        return (
            a.data_ptr(),
            rows,
            gate_width,
            gate_width,
            1,
            partial.data_ptr(),
            nblock,
            gate_width,
            gate_width,
            1,
            rows,
            gate_width,
            kblocks,
        )

    if not _flat_launch(_lstm_cell_backward_bias_fold_kernel, fold_key, fold_operands):
        result = _lstm_cell_backward_bias_fold_kernel[fold_grid](
            TensorDescriptor.from_tensor(a, block_shape=[nblock, kblock]),
            TensorDescriptor.from_tensor(partial, block_shape=[nblock, kblock]),
            rows,
            gate_width,
            kblocks,
            nblock,
            kblock,
            _TLE_TL_DTYPE[a.dtype],
            tl.float32,
            tl.float32,
            stages,
        )
        _bind_flat(_lstm_cell_backward_bias_fold_kernel, fold_key, fold_grid, result)

    block_c = 1024
    reduce_grid = (triton.cdiv(gate_width, block_c),)
    reduce_key = ("reduce", gate_width, nblock, block_c, reduce_grid)

    def reduce_operands():
        return (
            partial.data_ptr(),
            grad_bias.data_ptr(),
            nblock,
        )

    if grad_bias.dtype == torch.float32:
        if not _flat_launch(
            _lstm_cell_backward_bias_reduce_kernel, reduce_key, reduce_operands
        ):
            result = _lstm_cell_backward_bias_reduce_kernel[reduce_grid](
                partial,
                grad_bias,
                nblock,
                gate_width,
                BLOCK_C=block_c,
                num_warps=4,
            )
            _bind_flat(
                _lstm_cell_backward_bias_reduce_kernel,
                reduce_key,
                reduce_grid,
                result,
            )
        return

    # A fp32->fp16/bf16 truncating store inside the reduce loop does not compile
    # on this backend (the unroll pass fails for any block >= 128), so the
    # reduce stays fp32 and a separate cast kernel writes the final dtype.
    out_f32 = torch.empty((gate_width,), dtype=torch.float32, device=grad_gates.device)
    f32_key = ("reduce_f32", gate_width, nblock, block_c, reduce_grid)

    def f32_operands():
        return (
            partial.data_ptr(),
            out_f32.data_ptr(),
            nblock,
        )

    if not _flat_launch(_lstm_cell_backward_bias_reduce_kernel, f32_key, f32_operands):
        result = _lstm_cell_backward_bias_reduce_kernel[reduce_grid](
            partial,
            out_f32,
            nblock,
            gate_width,
            BLOCK_C=block_c,
            num_warps=4,
        )
        _bind_flat(_lstm_cell_backward_bias_reduce_kernel, f32_key, reduce_grid, result)

    cast_key = ("cast", gate_width, grad_bias.dtype, block_c, reduce_grid)

    def cast_operands():
        return (
            out_f32.data_ptr(),
            grad_bias.data_ptr(),
            gate_width,
        )

    if not _flat_launch(_lstm_cell_backward_bias_cast_kernel, cast_key, cast_operands):
        result = _lstm_cell_backward_bias_cast_kernel[reduce_grid](
            out_f32,
            grad_bias,
            gate_width,
            BLOCK_C=block_c,
            num_warps=4,
        )
        _bind_flat(_lstm_cell_backward_bias_cast_kernel, cast_key, reduce_grid, result)


def _compute_fused_lstm_cell_backward(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    """Launch the affine kernels and return ``(grad_gates, grad_cx, grad_biases)``.

    Called only by the five-output ``_thnn_fused_lstm_cell_backward`` wrapper in
    this module; the three-output ``_impl`` entry point is a separate
    implementation (``_thnn_fused_lstm_cell_backward_impl.py``).
    ``grad_biases`` is ``None`` when ``has_bias`` is false.
    """
    batch_size, hidden_size = cx.shape
    rows, gate_width = workspace.shape
    # The (rows, 4, cols/4) view mapping only exists when gate_width is a
    # multiple of four; other 2-D workspace shapes use the generic flat layout.
    view_2d = gate_width % 4 == 0
    hidden_ws = gate_width // 4 if view_2d else 1
    is_fp64 = workspace.dtype == torch.float64

    workspace_c = _as_contiguous(workspace)
    cx_c = _as_contiguous(cx)
    cy_c = _as_contiguous(cy)
    grad_hy_c = _as_contiguous(grad_hy) if grad_hy is not None else cx_c
    grad_cy_c = _as_contiguous(grad_cy) if grad_cy is not None else cx_c
    has_grad_hy = grad_hy is not None
    has_grad_cy = grad_cy is not None

    n_elements = batch_size * hidden_size
    general = view_2d and hidden_ws != hidden_size
    flat_layout = not view_2d
    gate_step = hidden_ws if general else hidden_size
    block = min(triton.next_power_of_2(max(n_elements, 1)), 8192)
    if workspace.dtype in (torch.float16, torch.bfloat16) and n_elements >= 524288:
        block = 16384
    block = max(block, 512)
    masked = n_elements % block != 0

    # One allocation for all same-dtype outputs: four separate `torch.empty`
    # calls cost more host time than the kernels on the small shapes.
    grad_gates_numel = workspace_c.numel()
    grad_cx_numel = cx_c.numel()
    bias_numel = gate_width if has_bias else 0
    with torch_device_fn.device(workspace.device):
        out_buf = torch.empty(
            grad_gates_numel + grad_cx_numel + bias_numel,
            dtype=workspace.dtype,
            device=workspace.device,
        )
        grad_gates = out_buf[:grad_gates_numel].view(workspace_c.shape)
        grad_cx = out_buf[grad_gates_numel : grad_gates_numel + grad_cx_numel].view(
            cx_c.shape
        )
        if has_bias:
            grad_bias = out_buf[grad_gates_numel + grad_cx_numel :]
        else:
            grad_bias = None

        if n_elements != 0:
            _launch_gates(
                grad_hy_c,
                grad_cy_c,
                cx_c,
                cy_c,
                workspace_c,
                grad_gates,
                grad_cx,
                n_elements,
                hidden_size,
                gate_width,
                hidden_ws,
                gate_step,
                has_grad_hy,
                has_grad_cy,
                is_fp64,
                general,
                flat_layout,
                masked,
                block,
            )

        if has_bias and gate_width != 0:
            plan = _tle_bias_plan(rows, gate_width, workspace.dtype)
            if plan is not None:
                _launch_tle_bias(
                    grad_gates, grad_bias, rows, gate_width, plan[0], plan[1]
                )
            else:
                _launch_bias_pointer(
                    grad_gates,
                    grad_bias,
                    rows,
                    gate_width,
                    is_fp64,
                    workspace.dtype,
                )

    return grad_gates, grad_cx, grad_bias


def thnn_fused_lstm_cell_backward(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    logger.debug("GEMS_KUNLUNXIN THNN_FUSED_LSTM_CELL_BACKWARD")

    if torch.is_grad_enabled():
        raise RuntimeError(
            "_thnn_fused_lstm_cell_backward may only be called with grad mode disabled"
        )
    if grad_hy is None and grad_cy is None:
        return None, None, None, None, None

    _validate_inputs(grad_hy, grad_cy, cx, cy, workspace)
    if workspace.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError("fused LSTM backward only supports FP16/BF16/FP32/FP64")

    grad_gates, grad_cx, grad_bias = _compute_fused_lstm_cell_backward(
        grad_hy, grad_cy, cx, cy, workspace, has_bias
    )

    if not has_bias:
        return grad_gates, grad_gates, grad_cx, None, None
    return grad_gates, grad_gates, grad_cx, grad_bias, grad_bias


def _thnn_fused_lstm_cell_backward(grad_hy, grad_cy, cx, cy, workspace, has_bias):
    warnings.warn(
        "_thnn_fused_lstm_cell_backward is deprecated "
        "and will be removed in a future release; "
        "use thnn_fused_lstm_cell_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return thnn_fused_lstm_cell_backward(grad_hy, grad_cy, cx, cy, workspace, has_bias)
