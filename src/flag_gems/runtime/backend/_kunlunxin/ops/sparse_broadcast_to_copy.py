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
"""Kunlunxin (XPU) implementation of ``aten::_sparse_broadcast_to_copy``.

The generic implementation cannot compile on this backend.  Its fused kernel
(``flag_gems/ops/sparse_broadcast_to.py::_sb_fused_kernel``) mixes an int64
2-D accumulator, a ``tl.sum`` reduction inside a runtime ``if`` and a
``tl.where`` over a Python list of runtime scalars; on XPU3 the pipeline dies
in ``TritonXPULegalize`` with

    'arith.addi' op requires the same type for all operands and results

so every case that actually replicates entries (``F > 1``) fails at compile
time and only the ``F == 1`` host-side shortcut works.

This override keeps the *semantics* of the generic operator (entry order
``e = j * F + c``, mixed-radix replication combos, bitwise payload copy
through the target dense strides, native coalesced flag) but rebuilds the
device work in the shape this backend runs fast:

* one flat 1-D kernel per output sparse dimension for the index rows, plus
  one flat 1-D kernel over ``nnz_new * V`` payload elements.  No per-dimension
  metadata tensor and no in-kernel select chain.
* **every address stays affine.**  Measured on XPU3 (1.26 M int64 stores,
  ``harness/perf_ir/sparse_broadcast_to_copy/probe4_mask_vs_clamp.log``):
  affine store 0.062 ms, affine + mask 0.069 ms, but a ``tl.minimum``-clamped
  address 2.54 ms (40x).  So the tail of the last block is *not* folded into
  the main grid with a clamp; the grid only covers whole blocks and the
  remainder gets its own single-program launch (``TAIL=True``) that may use
  masks and clamped addresses, because it is one program.
* no int64 comparison is emitted (int64 ``<``/``>=`` lowers to
  ``triton_xpu.cmpf`` and breaks the legalizer) and all index / combo
  arithmetic stays in int32.
* ``F``, ``V``, ``EXT`` and ``STRD`` are constexpr, so the mixed-radix
  decode folds into shifts / masks instead of runtime integer division.

The ``_copy`` variant always materialises fresh indices and values, so the
``F == 1`` zero-copy shortcut of the generic operator is deliberately *not*
used here.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_MAXDN = tl.constexpr(8)  # dense dims handled by the payload kernel
_MAXDN_HOST = 8
_BLOCK = 512


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _kx_sbtc_index_row_kernel(
    src_idx_ptr,
    dst_ptr,
    NNZ,
    NNZ_NEW,
    BASE,
    SRCROW,
    F: tl.constexpr,
    EXT: tl.constexpr,
    STRD: tl.constexpr,
    REPL: tl.constexpr,
    TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Write one output index row.

    ``e = j * F + c``; the row value is the replication combo digit when the
    output sparse dimension is expanded (``REPL``) and the source coordinate
    otherwise.
    """
    pid = tl.program_id(0)
    e = BASE + pid * BLOCK + tl.arange(0, BLOCK)
    if TAIL:
        m = e < NNZ_NEW
        es = tl.minimum(e, NNZ_NEW - 1)
    else:
        m = e < NNZ_NEW
        es = e

    j = es // F
    c = es - j * F

    if REPL:
        val = ((c // STRD) % EXT).to(tl.int64)
    else:
        if TAIL:
            val = tl.load(src_idx_ptr + SRCROW * NNZ + j, mask=m, other=0)
        else:
            val = tl.load(src_idx_ptr + SRCROW * NNZ + j)

    if TAIL:
        tl.store(dst_ptr + es, val, mask=m)
    else:
        tl.store(dst_ptr + es, val)


@triton.jit
def _kx_sbtc_payload_kernel(
    src_ptr,
    dst_ptr,
    TOTAL,
    BASE,
    STRIDE0,
    TS0,
    TS1,
    TS2,
    TS3,
    TS4,
    TS5,
    TS6,
    TS7,
    TT0,
    TT1,
    TT2,
    TT3,
    TT4,
    TT5,
    TT6,
    TT7,
    SS0,
    SS1,
    SS2,
    SS3,
    SS4,
    SS5,
    SS6,
    SS7,
    F: tl.constexpr,
    V: tl.constexpr,
    DN: tl.constexpr,
    TAIL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy the payload of every replicated entry.

    ``x = e * V + v`` is the flat output position; the source position is
    ``j * STRIDE0 + off(v)`` where ``off`` walks the target dense mixed radix
    and multiplies by the source values stride (0 for a broadcast dense
    singleton).
    """
    pid = tl.program_id(0)
    x = BASE + pid * BLOCK + tl.arange(0, BLOCK)
    if TAIL:
        m = x < TOTAL
        xs = tl.minimum(x, TOTAL - 1)
    else:
        m = x < TOTAL
        xs = x

    e = xs // V
    v = xs - e * V
    j = e // F

    if DN > 0:
        off = tl.zeros((BLOCK,), tl.int32)
        for k in tl.static_range(_MAXDN):
            if k < DN:
                off += (
                    (v // [TS0, TS1, TS2, TS3, TS4, TS5, TS6, TS7][k])
                    % [TT0, TT1, TT2, TT3, TT4, TT5, TT6, TT7][k]
                ) * [SS0, SS1, SS2, SS3, SS4, SS5, SS6, SS7][k]
        src = j * STRIDE0 + off
    else:
        src = j * STRIDE0

    if TAIL:
        val = tl.load(src_ptr + src, mask=m, other=0)
        tl.store(dst_ptr + xs, val, mask=m)
    else:
        val = tl.load(src_ptr + src)
        tl.store(dst_ptr + xs, val)


# ---------------------------------------------------------------------------
# Host helpers
# ---------------------------------------------------------------------------
def _as_size_tuple(size):
    """Validate ``size`` exactly like the native schema does."""
    if size is None:
        raise TypeError(
            "_sparse_broadcast_to_copy(): argument 'size' must be a tuple of "
            "ints, not NoneType"
        )
    if isinstance(size, torch.Size):
        size = tuple(size)
    if isinstance(size, (list, tuple)):
        out = []
        for i, x in enumerate(size):
            if isinstance(x, bool) or not isinstance(x, int):
                raise TypeError(
                    "_sparse_broadcast_to_copy(): argument 'size' must be a "
                    "tuple of ints, but found element of type "
                    f"{type(x).__name__} at pos {i}"
                )
            out.append(x)
        return tuple(out)
    raise TypeError(
        "_sparse_broadcast_to_copy(): argument 'size' (position 2) must be a "
        f"tuple of ints, not {type(size).__name__}"
    )


def _out_coalesced(src_flag, sp, dn, sp_new, ext):
    """Reproduce the native coalesced flag (same rule as the generic op)."""
    if sp == 0 and dn == 0:
        return True
    if not src_flag:
        return False
    changed = [d for d in range(sp_new) if ext[d] > 1]
    if changed and changed != list(range(changed[0], sp_new)):
        return False
    return True


def _launch(src_idx, src_val, out_idx, out_val, meta):
    nnz = meta["nnz"]
    nnz_new = meta["nnz_new"]
    F = meta["F"]
    V = meta["V"]
    sp_new = meta["sp_new"]
    dn = meta["dn"]

    # ---- index rows: one launch per output sparse dimension ---------------
    if sp_new > 0:
        whole = nnz_new // _BLOCK
        for d in range(sp_new):
            ext_d = meta["ext"][d]
            repl = ext_d > 1
            row = max(meta["srcrow"][d], 0)
            if whole > 0:
                _kx_sbtc_index_row_kernel[(whole,)](
                    src_idx,
                    out_idx[d],
                    nnz,
                    nnz_new,
                    0,
                    row,
                    F=F,
                    EXT=ext_d,
                    STRD=meta["strd"][d],
                    REPL=repl,
                    TAIL=False,
                    BLOCK=_BLOCK,
                )
            if nnz_new - whole * _BLOCK > 0:
                _kx_sbtc_index_row_kernel[(1,)](
                    src_idx,
                    out_idx[d],
                    nnz,
                    nnz_new,
                    whole * _BLOCK,
                    row,
                    F=F,
                    EXT=ext_d,
                    STRD=meta["strd"][d],
                    REPL=repl,
                    TAIL=True,
                    BLOCK=_BLOCK,
                )

    # ---- payload ----------------------------------------------------------
    if V > 0:
        total = nnz_new * V
        src_val = src_val if src_val.dim() > 0 else src_val.reshape(1)
        stride0 = src_val.stride(0)
        whole = total // _BLOCK
        args = (
            src_val,
            out_val,
            total,
            0,
            stride0,
            *(meta["tstrd"] + [1] * (_MAXDN_HOST - dn)),
            *(meta["tgt_dense"] + [1] * (_MAXDN_HOST - dn)),
            *(meta["sstrd"] + [0] * (_MAXDN_HOST - dn)),
        )
        if whole > 0:
            _kx_sbtc_payload_kernel[(whole,)](
                *args, F=F, V=V, DN=dn, TAIL=False, BLOCK=_BLOCK
            )
        if total - whole * _BLOCK > 0:
            tail_args = (args[0], args[1], args[2], whole * _BLOCK) + args[4:]
            _kx_sbtc_payload_kernel[(1,)](
                *tail_args, F=F, V=V, DN=dn, TAIL=True, BLOCK=_BLOCK
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def sparse_broadcast_to_copy(self, size, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_BROADCAST_TO_COPY")
    if not isinstance(self, torch.Tensor) or self.layout != torch.sparse_coo:
        raise NotImplementedError(
            "aten::_sparse_broadcast_to_copy: only sparse COO operands are " "supported"
        )

    tgt = _as_size_tuple(size)

    sp = self.sparse_dim()
    dn = self.dense_dim()
    if dn > _MAXDN_HOST:
        raise NotImplementedError(
            "aten::_sparse_broadcast_to_copy: dense_dim > 8 is not supported"
        )
    D = len(tgt)
    if D < sp + dn:
        raise RuntimeError(
            "the requested broadcast shape has fewer dimensions than the input"
        )

    src_shape = self.size()
    sp_new = D - dn
    lead = sp_new - sp

    for i in range(sp):
        s = src_shape[i]
        t = tgt[lead + i]
        if s != t and s != 1:
            raise RuntimeError(
                f"The input's length {s} at dimension {i} does not broadcast "
                f"over the requested shape of length {t} at dimension {lead + i}"
            )
    for k in range(dn):
        s = src_shape[sp + k]
        t = tgt[sp_new + k]
        if s != t and s != 1:
            raise RuntimeError(
                f"The input's length {s} at dimension {sp + k} does not "
                f"broadcast over the requested shape of length {t} at "
                f"dimension {sp_new + k}"
            )

    # ---- expansion factors, mixed-radix strides, source rows ---------------
    ext = [1] * sp_new
    srcrow = [-1] * sp_new
    for d in range(lead):
        ext[d] = tgt[d]
    for i in range(sp):
        d = lead + i
        if src_shape[i] == 1 and tgt[d] > 1:
            ext[d] = tgt[d]
        else:
            srcrow[d] = i
    strd = [1] * sp_new
    acc = 1
    for d in range(sp_new - 1, -1, -1):
        strd[d] = acc
        acc *= ext[d]
    F = acc

    # ---- output geometry ---------------------------------------------------
    tgt_dense = [tgt[sp_new + k] for k in range(dn)]
    src_dense = [src_shape[sp + k] for k in range(dn)]
    V = 1
    for en in tgt_dense:
        V *= en

    nnz = self._nnz()
    nnz_new = nnz * F

    device = self.device
    src_idx = self._indices()
    src_val = self._values()

    out_idx = torch.empty((sp_new, nnz_new), dtype=torch.int64, device=device)
    out_val = torch.empty(
        (nnz_new,) + tuple(tgt_dense), dtype=self.dtype, device=device
    )

    if nnz_new > 0 and (sp_new > 0 or V > 0):
        tstrd = [0] * dn
        acc = 1
        for k in range(dn - 1, -1, -1):
            tstrd[k] = acc
            acc *= tgt_dense[k]
        vstrides = src_val.stride() if src_val.dim() > 0 else ()
        sstrd = [0] * dn
        for k in range(dn):
            sstrd[k] = vstrides[k + 1] if src_dense[k] > 1 else 0

        meta = {
            "nnz": nnz,
            "nnz_new": nnz_new,
            "F": F,
            "V": V,
            "sp_new": sp_new,
            "dn": dn,
            "ext": ext,
            "strd": strd,
            "srcrow": srcrow,
            "tstrd": tstrd,
            "tgt_dense": tgt_dense,
            "sstrd": sstrd,
        }
        _launch(src_idx, src_val, out_idx, out_val, meta)

    out_flag = _out_coalesced(self.is_coalesced(), sp, dn, sp_new, ext)
    res = torch.sparse_coo_tensor(out_idx, out_val, tuple(tgt), is_coalesced=out_flag)

    if out is not None:
        # Data movement only: the freshly built result is copied into the
        # caller-provided buffer (which the accuracy test hands over on the
        # reference device).  No operator math runs here.
        out.copy_(res)
        return out
    return res
