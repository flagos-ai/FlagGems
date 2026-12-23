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
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle.language as tle
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TLE = True
except ImportError:  # toolchain without the XPU tile-language extension
    _HAS_TLE = False

try:
    from triton.errors import TritonError
except ImportError:  # pragma: no cover - older toolchain layout
    TritonError = RuntimeError

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

# Two [XBLOCK, YBLOCK] operand tiles plus one [XBLOCK] accumulator share the LM
# budget. Keeping XBLOCK * YBLOCK at or below this measured the fastest plan for
# every core shape (a larger tile does not fit, a smaller one shortens YBLOCK).
_TILE_ELEMS = 30000
# Programs target roughly one per cluster; a longer row pulls XBLOCK down so the
# per-transfer YBLOCK can grow.
_WIDE_ROW = 32768
# Below this row length the tile kernel's short-row plans are not worth a special
# path; the pointer kernel is exact and the shapes are tiny anyway.
_TLE_MIN_D = 1024
# Latched when the toolchain fails to compile the tile kernel, so later calls
# in the same process go straight to the pointer kernel.
_TLE_DISABLED = False


def _npo2(x):
    return max(1, triton.next_power_of_2(int(x)))


def _floor_pow2(x):
    x = int(x)
    return 1 << (x.bit_length() - 1) if x > 0 else 1


def _geom(n, d):
    """Pick ``(XBLOCK, YBLOCK)``: rows per program and columns per transfer."""
    if d >= _WIDE_ROW:
        xblock = 64
    else:
        xblock = min(128, _npo2(-(-n // 8)))
    xblock = max(1, min(xblock, _npo2(n)))
    # YBLOCK must not exceed the row length: a tile block wider than the tensor
    # extent transfers nothing, which would zero the whole row.
    yblock = min(_floor_pow2(d), max(1, _floor_pow2(_TILE_ELEMS // xblock)))
    return xblock, yblock


@triton.jit
def _cosine_similarity_tle_kernel(
    x1_desc,
    x2_desc,
    out_desc,
    d,
    eps,
    XBLOCK: tl.constexpr,
    YBLOCK: tl.constexpr,
    IN_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    NEED_ZERO: tl.constexpr,
):
    pid = tl.program_id(0)
    row_off = pid * XBLOCK

    a1 = tle.gpu.alloc(
        [XBLOCK, YBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    a2 = tle.gpu.alloc(
        [XBLOCK, YBLOCK], dtype=IN_DTYPE, layout=None, scope=tle.gpu.lmem
    )
    c_lmem = tle.gpu.alloc([XBLOCK], dtype=OUT_DTYPE, layout=None, scope=tle.gpu.lmem)

    row_ids = tl.broadcast_to(tl.arange(0, XBLOCK)[:, None], (XBLOCK, YBLOCK))
    col_ids = tl.broadcast_to(tl.arange(0, YBLOCK)[None, :], (XBLOCK, YBLOCK))
    p1 = tle.gpu.local_ptr(a1, (row_ids, col_ids))
    p2 = tle.gpu.local_ptr(a2, (row_ids, col_ids))
    c_ptrs = tle.gpu.local_ptr(c_lmem, (tl.arange(0, XBLOCK),))

    dot = tl.zeros([XBLOCK], tl.float32)
    norm1 = tl.zeros([XBLOCK], tl.float32)
    norm2 = tl.zeros([XBLOCK], tl.float32)
    for coff in range(0, d, YBLOCK):
        # Only the last step can be short; the copy clamps, so the stale LM bytes
        # under it are what would corrupt the tail. Clear them once. Keep the
        # two fills in separate if-regions: TritonXPUVectorize fails when two
        # local-memory stores live in the same scf.if on this toolchain.
        if NEED_ZERO:
            if coff + YBLOCK > d:
                tl.store(p1, tl.zeros([XBLOCK, YBLOCK], IN_DTYPE))
            if coff + YBLOCK > d:
                tl.store(p2, tl.zeros([XBLOCK, YBLOCK], IN_DTYPE))
        tle.gpu.copy(x1_desc, a1, [XBLOCK, YBLOCK], [row_off, coff])
        tle.gpu.copy(x2_desc, a2, [XBLOCK, YBLOCK], [row_off, coff])
        a = tl.load(p1).to(tl.float32)
        b = tl.load(p2).to(tl.float32)
        dot += tl.sum(a * b, axis=1)
        norm1 += tl.sum(a * a, axis=1)
        norm2 += tl.sum(b * b, axis=1)

    denom1 = tl.maximum(tl.sqrt(norm1), eps)
    denom2 = tl.maximum(tl.sqrt(norm2), eps)
    tl.store(c_ptrs, (dot / (denom1 * denom2)).to(OUT_DTYPE))
    tle.gpu.copy(c_lmem, out_desc, [XBLOCK], [row_off])


@triton.jit
def _cosine_similarity_ptr_kernel(
    x1_ptr,
    x2_ptr,
    out_ptr,
    d,
    eps,
    BLOCK_D: tl.constexpr,
    EVEN: tl.constexpr,
    SINGLE: tl.constexpr,
):
    acc_dtype = tl.float64 if x1_ptr.dtype.element_ty == tl.float64 else tl.float32
    row = tl.program_id(0)
    base = row.to(tl.int64) * d
    if SINGLE:
        cols = tl.arange(0, BLOCK_D)
        if EVEN:
            a = tl.load(x1_ptr + base + cols)
            b = tl.load(x2_ptr + base + cols)
        else:
            mask = cols < d
            a = tl.load(x1_ptr + base + cols, mask=mask, other=0.0)
            b = tl.load(x2_ptr + base + cols, mask=mask, other=0.0)
        af = a.to(acc_dtype)
        bf = b.to(acc_dtype)
        dot = tl.sum(af * bf, axis=0)
        norm1 = tl.sum(af * af, axis=0)
        norm2 = tl.sum(bf * bf, axis=0)
    else:
        dot = tl.zeros((), dtype=acc_dtype)
        norm1 = tl.zeros((), dtype=acc_dtype)
        norm2 = tl.zeros((), dtype=acc_dtype)
        offs = tl.arange(0, BLOCK_D)
        nfull = d // BLOCK_D
        for blk in range(0, nfull):
            cols = blk * BLOCK_D + offs
            a = tl.load(x1_ptr + base + cols)
            b = tl.load(x2_ptr + base + cols)
            af = a.to(acc_dtype)
            bf = b.to(acc_dtype)
            dot += tl.sum(af * bf, axis=0)
            norm1 += tl.sum(af * af, axis=0)
            norm2 += tl.sum(bf * bf, axis=0)
        start = nfull * BLOCK_D
        if start < d:
            # Keep the masked tail outside the loop: on this toolchain a
            # partial masked block inside a runtime loop reads shifted
            # offsets for the last iteration.
            cols = start + offs
            mask = cols < d
            a = tl.load(x1_ptr + base + cols, mask=mask, other=0.0)
            b = tl.load(x2_ptr + base + cols, mask=mask, other=0.0)
            af = a.to(acc_dtype)
            bf = b.to(acc_dtype)
            dot += tl.sum(af * bf, axis=0)
            norm1 += tl.sum(af * af, axis=0)
            norm2 += tl.sum(bf * bf, axis=0)
    denom1 = tl.maximum(tl.sqrt(norm1), eps)
    denom2 = tl.maximum(tl.sqrt(norm2), eps)
    tl.store(out_ptr + row, (dot / (denom1 * denom2)).to(out_ptr.dtype.element_ty))


def _launch_ptr(x1, x2, out, n, d, eps):
    single = d <= 8192
    block_d = triton.next_power_of_2(d) if single else 4096
    _cosine_similarity_ptr_kernel[(n,)](
        x1,
        x2,
        out,
        d,
        float(eps),
        BLOCK_D=block_d,
        EVEN=(d % block_d == 0),
        SINGLE=single,
    )


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    global _TLE_DISABLED
    logger.debug("GEMS_KUNLUNXIN COSINE_SIMILARITY")
    assert x1.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), f"cosine_similarity: unsupported dtype {x1.dtype}"
    if x1.shape != x2.shape:
        shape = torch.broadcast_shapes(x1.shape, x2.shape)
        x1 = x1.expand(shape)
        x2 = x2.expand(shape)
    if x1.ndim == 0:
        # torch wraps a 0-d scalar as a one-element vector for dim validation.
        x1 = x1.reshape(1)
        x2 = x2.reshape(1)
    ndim = x1.ndim
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dim})"
        )
    dim = dim % ndim

    # Move the reduction dim to the last axis so it is contiguous, then flatten
    # the remaining (batch) dims into a single row index.
    if dim != ndim - 1:
        perm = [i for i in range(ndim) if i != dim] + [dim]
        x1 = x1.permute(perm)
        x2 = x2.permute(perm)
    x1 = x1.contiguous()
    x2 = x2.contiguous()

    d = x1.shape[-1]
    out_shape = x1.shape[:-1]
    n = math.prod(out_shape)
    if d == 0:
        return torch.zeros(out_shape, dtype=x1.dtype, device=x1.device)

    x1 = x1.reshape(n, d)
    x2 = x2.reshape(n, d)
    out = torch.empty((n,), dtype=x1.dtype, device=x1.device)
    if n == 0:
        return out.reshape(out_shape)

    with torch_device_fn.device(x1.device):
        if _HAS_TLE and not _TLE_DISABLED and d >= _TLE_MIN_D and x1.dtype in _TL_DTYPE:
            xblock, yblock = _geom(n, d)
            a1, a2, dk = x1, x2, d
            if d < yblock:
                # A descriptor block wider than the row extent cannot be used
                # directly; pad the rows to one YBLOCK. Only the real columns
                # are copied on device and the short tail is cleared, so the
                # padding never contributes to the dot product or the norms.
                dk = yblock
                a1 = torch.empty((n, dk), dtype=x1.dtype, device=x1.device)
                a2 = torch.empty((n, dk), dtype=x2.dtype, device=x2.device)
                a1[:, :d].copy_(x1)
                a2[:, :d].copy_(x2)
                a1[:, d:].zero_()
                a2[:, d:].zero_()
            try:
                _cosine_similarity_tle_kernel[(triton.cdiv(n, xblock),)](
                    TensorDescriptor.from_tensor(a1, [xblock, yblock]),
                    TensorDescriptor.from_tensor(a2, [xblock, yblock]),
                    TensorDescriptor.from_tensor(out, [xblock]),
                    dk,
                    float(eps),
                    XBLOCK=xblock,
                    YBLOCK=yblock,
                    IN_DTYPE=_TL_DTYPE[x1.dtype],
                    OUT_DTYPE=_TL_DTYPE[x1.dtype],
                    NEED_ZERO=(dk % yblock != 0),
                )
                return out.reshape(out_shape)
            except (RuntimeError, TritonError) as exc:
                # Only compile / toolchain lowering failures may fall back; any
                # other exception is a real bug and must propagate. Latch the
                # tile path off for the rest of the process.
                _TLE_DISABLED = True
                logger.warning(
                    "GEMS_KUNLUNXIN COSINE_SIMILARITY TLE tile kernel could not "
                    "be lowered (%s); using the pointer kernel for the rest of "
                    "this process",
                    exc,
                )
        _launch_ptr(x1, x2, out, n, d, eps)

    return out.reshape(out_shape)
