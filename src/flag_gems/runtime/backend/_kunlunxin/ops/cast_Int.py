"""Kunlunxin override for ``aten::_cast_Int`` (tensor -> torch.int32).

The generic implementation allocates its output through the FlagGems ``empty``
op (a Triton kernel); on this backend that kernel is launched with a fresh
callable grid on every call, and the grid is baked into the compile options, so
every allocation recompiles the kernel (~137 ms per call measured on the
official benchmark).  Its strided fallback kernel is also a flat gather/scatter
(1.24 ms on the (1024, 512) slice case against 0.016 ms native).

This override allocates with ``torch.empty_strided`` (host-side, no kernel) and
reproduces native ``_cast_Int``'s output layout from metadata only:

* a broadcast input (zero stride on a non-unit dim) yields a contiguous output;
* any other input yields the dense layout whose dimension order follows the
  input's ascending strides (``infer_dense_strides``), so a non-overlapping
  dense input keeps its own stride tuple.

Three device kernels cover every layout:

* ``_cast_flat_kernel``: dense input whose output strides equal the input
  strides, i.e. a plain linear sweep.
* ``_cast_pair_kernel``: rank-2 source with last stride 2, read as one wide
  contiguous element (covers ``x[:, ::2]``).
* ``_cast_rows_kernel``: row-major sweep for every remaining layout: each
  program touches BLOCK consecutive columns of one row and decomposes the row
  index from constexpr shape/stride scalars.

Unsupported inputs (complex, fp8, sparse/quantized/negative views, CPU) take
the generic fallback path.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cast_Int import _FP8_DTYPES as _GENERIC_FP8_DTYPES
from flag_gems.ops.cast_Int import cast_Int as _generic_cast_Int
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

__all__ = ["cast_Int"]

_MAX_LEAD = 4
_MAX_GRID_X = 2**31 - 1


@triton.jit
def _to_int32(x):
    # bfloat16 is read through a uint16 alias and rebuilt as f32 from the raw
    # bits: the natural bf16 -> f32 -> i32 chain is folded by LLVM InstCombine
    # into `fptosi bfloat`, which the XPU LLVM shipped with flagtree 0.7.0 (used
    # by CI) cannot select. Rebuilding from integer bits keeps the conversion as
    # `fptosi float`. Same workaround as cast_Byte / to.py.
    if x.dtype == tl.uint16:
        x = (x.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    elif x.dtype == tl.float16:
        x = x.to(tl.float32)
    return x.to(tl.int32)


@triton.jit
def _cast_flat_kernel(
    out_ptr,
    in_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        tl.store(out_ptr + offs, _to_int32(tl.load(in_ptr + offs)))
    else:
        mask = offs < n_elements
        tl.store(
            out_ptr + offs,
            _to_int32(tl.load(in_ptr + offs, mask=mask, other=0)),
            mask=mask,
        )


@triton.jit
def _cast_pair_kernel(
    out_ptr,
    in_ptr,
    n_elements,
    N_LAST: tl.constexpr,
    DELTA: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Rank-2 source with last stride 2, read as one contiguous wide element.

    ``o`` is the flat contiguous output index. The wanted source element sits at
    byte offset ``8 * ((o // N_LAST) * WIDE_ROW + (o % N_LAST))`` for 4-byte
    inputs (4 bytes for 2-byte inputs), so reinterpreting the source pointer as
    a wider integer and masking the gap bits turns a stride-2 gather into a
    fully contiguous read. MODE 0 = float32 (u64, low 32 bits), MODE 1 =
    float16 (u32, low 16 bits), MODE 2 = bfloat16 (u32, low 16 bits widened to
    float32 by a shift, since i16 -> bf16 bitcast is rejected by this backend).
    """
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_off = o + (o // N_LAST) * DELTA
    if MODE == 0:
        w = in_ptr.to(tl.pointer_type(tl.uint64))
        if EVEN:
            v = tl.load(w + in_off)
        else:
            v = tl.load(w + in_off, mask=o < n_elements, other=0)
        x = (v & 4294967295).to(tl.uint32).to(tl.float32, bitcast=True)
        y = x.to(tl.int32)
    else:
        w = in_ptr.to(tl.pointer_type(tl.uint32))
        if EVEN:
            v = tl.load(w + in_off)
        else:
            v = tl.load(w + in_off, mask=o < n_elements, other=0)
        bits = (v & 65535).to(tl.uint32)
        if MODE == 1:
            x = bits.to(tl.uint16).to(tl.float16, bitcast=True)
        else:
            x = (bits << 16).to(tl.float32, bitcast=True)
        y = x.to(tl.int32)
    if EVEN:
        tl.store(out_ptr + o, y)
    else:
        tl.store(out_ptr + o, y, mask=o < n_elements)


@triton.jit
def _cast_rows_kernel(
    out_ptr,
    in_ptr,
    N0: tl.constexpr,
    I0: tl.constexpr,
    O0: tl.constexpr,
    V0: tl.constexpr,
    N1: tl.constexpr,
    I1: tl.constexpr,
    O1: tl.constexpr,
    V1: tl.constexpr,
    N2: tl.constexpr,
    I2: tl.constexpr,
    O2: tl.constexpr,
    V2: tl.constexpr,
    N3: tl.constexpr,
    I3: tl.constexpr,
    O3: tl.constexpr,
    V3: tl.constexpr,
    RANK_LEAD: tl.constexpr,
    N_LAST: tl.constexpr,
    LAST_SIN: tl.constexpr,
    LAST_SOUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    N_COL_BLOCKS: tl.constexpr,
):
    # The grid is one-dimensional: row * N_COL_BLOCKS + column-block, because a
    # 2-D grid would put the row count in program_id(1) whose limit is 65535.
    flat_pid = tl.program_id(0)
    row = flat_pid // N_COL_BLOCKS
    pid = flat_pid % N_COL_BLOCKS

    in_base = 0
    out_base = 0
    if RANK_LEAD >= 1:
        idx = (row // V0) % N0
        in_base += idx * I0
        out_base += idx * O0
    if RANK_LEAD >= 2:
        idx = (row // V1) % N1
        in_base += idx * I1
        out_base += idx * O1
    if RANK_LEAD >= 3:
        idx = (row // V2) % N2
        in_base += idx * I2
        out_base += idx * O2
    if RANK_LEAD >= 4:
        idx = (row // V3) % N3
        in_base += idx * I3
        out_base += idx * O3

    cols = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    in_off = in_base + cols * LAST_SIN
    out_off = out_base + cols * LAST_SOUT
    if EVEN_N:
        tl.store(out_ptr + out_off, _to_int32(tl.load(in_ptr + in_off)))
    else:
        mask = cols < N_LAST
        tl.store(
            out_ptr + out_off,
            _to_int32(tl.load(in_ptr + in_off, mask=mask, other=0)),
            mask=mask,
        )


def _contiguous_strides(shape):
    out = [0] * len(shape)
    s = 1
    for d in range(len(shape) - 1, -1, -1):
        out[d] = s
        s *= shape[d]
    return tuple(out)


def _native_out_layout(shape, strides):
    """Strides of the tensor native ``_cast_Int`` returns for ``self``."""
    for s, n in zip(strides, shape):
        if s == 0 and n > 1:
            # broadcast view: native returns a C-contiguous result
            return _contiguous_strides(shape)
    order = sorted(range(len(shape)), key=strides.__getitem__)
    out = [0] * len(shape)
    s = 1
    for d in order:
        out[d] = s
        s *= shape[d]
    return tuple(out)


def _is_non_overlapping_and_dense(shape, strides):
    """Pure-metadata replica of TensorImpl::is_non_overlapping_and_dense()."""
    expected = 1
    for s, n in sorted(zip(strides, shape), key=lambda p: p[0]):
        if n > 1:
            if s != expected:
                return False
            expected *= n
        elif n == 0:
            return False
    return True


def _flat_config(n):
    if n <= 4096:
        return 1024, 4
    return 8192, 8


def _launch_flat(out, in_t, n):
    block, warps = _flat_config(n)
    even = (n % block) == 0
    grid = ((n + block - 1) // block,)
    _cast_flat_kernel[grid](out, in_t, n, BLOCK=block, EVEN=even, num_warps=warps)


def _try_pair(out, in_t, n, shape, strides):
    """Wide-element read for rank-2 float sources whose last stride is 2."""
    if len(shape) != 2:
        return False
    n_last = shape[1]
    if strides[1] != 2 or n_last < 2:
        return False
    if out.stride() != (n_last, 1):
        return False
    if strides[0] < 2 * n_last or strides[0] % 2:
        return False
    if in_t.dtype == torch.float32:
        mode, align = 0, 8
    elif in_t.dtype == torch.float16:
        mode, align = 1, 4
    elif in_t.dtype == torch.bfloat16:
        mode, align = 2, 4
    else:
        return False
    if in_t.data_ptr() % align:
        return False
    block, warps = _flat_config(n)
    even = (n % block) == 0
    grid = ((n + block - 1) // block,)
    _cast_pair_kernel[grid](
        out,
        in_t,
        n,
        N_LAST=n_last,
        DELTA=strides[0] // 2 - n_last,
        MODE=mode,
        BLOCK=block,
        EVEN=even,
        num_warps=warps,
    )
    return True


def _launch_rows(out, in_t):
    """Row-major kernel for one tensor pair whose rank is small enough."""
    shape = in_t.shape
    strides = in_t.stride()
    out_strides = out.stride()
    n_last = shape[-1]
    rows = in_t.numel() // n_last

    lead_shape = shape[:-1]
    rank_lead = len(lead_shape)
    divisors = [0] * rank_lead
    suffix = 1
    for d in range(rank_lead - 1, -1, -1):
        divisors[d] = suffix
        suffix *= lead_shape[d]

    vals = []
    for d in range(_MAX_LEAD):
        if d < rank_lead:
            vals.extend(
                (
                    int(lead_shape[d]),
                    int(strides[d]),
                    int(out_strides[d]),
                    int(divisors[d]),
                )
            )
        else:
            vals.extend((1, 0, 0, 1))

    block_n = min(1024, max(32, triton.next_power_of_2(n_last)))
    even_n = n_last == block_n
    n_col_blocks = (n_last + block_n - 1) // block_n
    total_programs = n_col_blocks * rows
    if total_programs > _MAX_GRID_X:
        _launch_rows_split(out, in_t, n_col_blocks, rows, shape)
        return
    grid = (total_programs,)
    _cast_rows_kernel[grid](
        out,
        in_t,
        *vals,
        RANK_LEAD=rank_lead,
        N_LAST=n_last,
        LAST_SIN=strides[-1],
        LAST_SOUT=out_strides[-1],
        BLOCK_N=block_n,
        EVEN_N=even_n,
        N_COL_BLOCKS=n_col_blocks,
        num_warps=max(1, min(8, block_n // 512)),
    )


def _launch_rows_split(out, in_t, n_col_blocks, rows, shape):
    """Split a leading extent so each launch stays under the 1-D grid limit."""
    for d in range(len(shape) - 1):
        if shape[d] <= 1:
            continue
        per_slice = rows // shape[d]
        chunk = max(1, _MAX_GRID_X // (n_col_blocks * per_slice))
        if chunk < shape[d]:
            for i in range(0, shape[d], chunk):
                index = [slice(None)] * len(shape)
                index[d] = slice(i, i + chunk)
                _launch_rows(out[tuple(index)], in_t[tuple(index)])
            return
    raise RuntimeError("_cast_Int: single launch exceeds the grid limit")


def _rows_dispatch(out, in_t):
    if len(in_t.shape) - 1 > _MAX_LEAD:
        for i in range(in_t.shape[0]):
            _rows_dispatch(out[i], in_t[i])
        return
    _launch_rows(out, in_t)


def cast_Int(self, non_blocking=False):
    logger.debug("GEMS_KUNLUNXIN CAST_INT")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "Expected a value of type 'Tensor' for argument 'self' but got '"
            + type(self).__name__
            + "'"
        )
    if not isinstance(non_blocking, bool):
        raise TypeError(
            "Expected a value of type 'bool' for argument 'non_blocking' but got '"
            + type(non_blocking).__name__
            + "'"
        )
    if self.dtype is torch.int32:
        return self
    if (
        self.device.type == "cpu"
        or self.layout != torch.strided
        or self.dtype in _GENERIC_FP8_DTYPES
        or self.is_complex()
        or self.is_quantized
        or self.is_neg()
        or (self.requires_grad and torch.is_grad_enabled())
    ):
        return _generic_cast_Int(self, non_blocking=non_blocking)

    n = self.numel()
    shape = self.shape
    if n == 0:
        # Native allocates a plain (PyTorch-rule) contiguous tensor for
        # zero-element inputs; the stride layout rule below is only defined on
        # non-empty shapes.
        return torch.empty(shape, dtype=torch.int32, device=self.device)
    strides = self.stride()
    out_strides = _native_out_layout(shape, strides)
    out = torch.empty_strided(shape, out_strides, dtype=torch.int32, device=self.device)

    with torch_device_fn.device(self.device):
        if out_strides == strides and _is_non_overlapping_and_dense(shape, strides):
            in_t = self.view(torch.uint16) if self.dtype == torch.bfloat16 else self
            _launch_flat(out, in_t, n)
            return out
        if _try_pair(out, self, n, shape, strides):
            return out
        # bfloat16 is read through a uint16 alias (same element size, so the
        # reinterpretation keeps size/strides) and widened from its raw bits in
        # the kernel -- see _to_int32.
        in_t = self.view(torch.uint16) if self.dtype == torch.bfloat16 else self
        _rows_dispatch(out, in_t)
    return out
