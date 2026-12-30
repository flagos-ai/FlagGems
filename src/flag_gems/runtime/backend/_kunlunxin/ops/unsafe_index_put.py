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

"""Kunlunxin (XPU) specialization of ``unsafe_index_put`` and its VJP.

The generic implementation emits a 2-D tile scatter whose store mask is
derived from loaded index values.  On this backend:

* a data-dependent store/load mask is unreliable (``other=`` is not honoured
  and masked stores fire for masked-out lanes), so only geometric lane masks
  (``off < N``) are used here and every lane always touches an in-range
  address;
* 2-D tiles are far slower than flat 1-D tiles;
* cross-program ``tl.atomic_add`` loses updates whenever two programs hit the
  same address, so accumulation either uses a non-atomic add on provably
  unique targets, a sequential per-slice owner loop, or a single-program
  atomic loop;
* the generic VJP passes a tuple of index pointers to a kernel, which the XPU
  launcher rejects, and its prepared ``_overwrite_rows`` kernel uses
  ``tl.histogram`` (not lowerable on XPU).

All kernels here are generated per rank signature with scalar shape/stride
arguments and flat 1-D tiles.
"""

import importlib
import logging
import math
from typing import Callable

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import write_atomic
from flag_gems.utils.index_autograd import index_autograd
from flag_gems.utils.indexing import contiguous_strides, index_plan
from flag_gems.utils.kernel_utils import PreparedLaunch

logger = logging.getLogger(__name__)

_FULL_BLOCK = 256
_ROW_BLOCK_MAX = 4096
_VJP_BLOCK = 256
_COPY_BLOCK = 1024


def _device_indices(inp, indices):
    return [
        (
            index.to(inp.device)
            if index is not None and index.device != inp.device
            else index
        )
        for index in indices
    ]


# ---------------------------------------------------------------------------
# Generated flat scatter kernels (forward)
# ---------------------------------------------------------------------------


def _gen_scatter_source(R: int, L: int, Q: int) -> str:
    S = R - L
    nval = Q + S
    out: list[str] = []

    def w(line=""):
        out.append(line)

    w("import triton")
    w("import triton.language as tl")
    w("from flag_gems.utils import triton_lang_extension as ext")
    w("from flag_gems.utils.kernel_utils import PreparedLaunch")
    w("from flag_gems.utils.indexing import contiguous_strides")
    w("")

    ptr_args = ["out_ptr"] + [f"idx{i}_ptr" for i in range(L)] + ["values_ptr"]
    scalar_full = (
        [f"out_stride{i}" for i in range(L)]
        + [f"input_shape{i}" for i in range(L)]
        + [f"idx_shape{q}" for q in range(Q)]
        + [f"idx{i}_stride{q}" for i in range(L) for q in range(Q)]
        + [f"val_stride{q}" for q in range(Q)]
    )
    scalar_row = (
        [f"out_stride{i}" for i in range(R)]
        + [f"input_shape{i}" for i in range(L)]
        + [f"slice_shape{j}" for j in range(S)]
        + [f"idx_shape{q}" for q in range(Q)]
        + [f"idx{i}_stride{q}" for i in range(L) for q in range(Q)]
        + [f"val_stride{j}" for j in range(nval)]
    )

    def emit_scatter_body(indent, loop):
        pad = " " * indent
        if loop:
            w(f"{pad}for _tile in range(TILES):")
            pad = pad + "    "
            w(f"{pad}_base = _tile * BLOCK")
            w(f"{pad}off = _base + tl.arange(0, BLOCK)")
            w(f"{pad}live = off < M")
            w(f"{pad}safe_m = tl.where(live, off, _base)")
        else:
            w(f"{pad}off = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
            w(f"{pad}live = off < M")
            w(f"{pad}safe_m = tl.where(live, off, ext.program_id(0) * BLOCK)")
        if Q == 1:
            w(f"{pad}c0 = safe_m.to(tl.int64)")
        elif Q > 1:
            w(f"{pad}mcur = safe_m.to(tl.int64)")
            for q in range(Q - 1, -1, -1):
                w(f"{pad}c{q} = mcur % idx_shape{q}")
                if q > 0:
                    w(f"{pad}mcur = mcur // idx_shape{q}")
        for i in range(L):
            if Q > 0:
                terms = " + ".join(f"c{q} * idx{i}_stride{q}" for q in range(Q))
            else:
                terms = "0"
            w(f"{pad}i{i} = tl.load(idx{i}_ptr + {terms}).to(tl.int64)")
            w(f"{pad}i{i} = (i{i} + input_shape{i}) % input_shape{i}")
            w(f"{pad}i{i} = tl.minimum(tl.maximum(i{i}, 0), input_shape{i} - 1)")
        if L > 0:
            terms = " + ".join(f"i{i} * out_stride{i}" for i in range(L))
        else:
            terms = "0"
        w(f"{pad}tgt = {terms}")
        if Q > 0:
            terms = " + ".join(f"c{q} * val_stride{q}" for q in range(Q))
        else:
            terms = "0"
        w(f"{pad}val = tl.load(values_ptr + {terms})")
        if loop:
            w(f"{pad}z = tl.full(val.shape, 0, val.dtype)")
            w(f"{pad}vz = tl.where(live, val, z)")
            w(f'{pad}tl.atomic_add(out_ptr + tgt, vz, mask=live, sem="relaxed")')
        else:
            w(f"{pad}if MODE == 0:")
            w(f"{pad}    if NEED_MASK:")
            w(f"{pad}        tl.store(out_ptr + tgt, val, mask=live)")
            w(f"{pad}    else:")
            w(f"{pad}        tl.store(out_ptr + tgt, val)")
            w(f"{pad}else:")
            w(f"{pad}    cur_val = tl.load(out_ptr + tgt)")
            w(f"{pad}    z = tl.full(val.shape, 0, val.dtype)")
            w(f"{pad}    vz = tl.where(live, val, z)")
            w(f"{pad}    if NEED_MASK:")
            w(f"{pad}        tl.store(out_ptr + tgt, cur_val + vz, mask=live)")
            w(f"{pad}    else:")
            w(f"{pad}        tl.store(out_ptr + tgt, cur_val + vz)")

    def emit_slice_offsets(indent, n_expr):
        pad = " " * indent
        w(f"{pad}if OUT_LINEAR:")
        w(f"{pad}    out_slice = {n_expr}")
        w(f"{pad}else:")
        if S == 1:
            w(f"{pad}    out_slice = {n_expr} * out_stride{L}")
        else:
            w(f"{pad}    ocur = {n_expr}")
            for j in range(S - 1, -1, -1):
                w(f"{pad}    oc{j} = ocur % slice_shape{j}")
                if j > 0:
                    w(f"{pad}    ocur = ocur // slice_shape{j}")
            terms = " + ".join(f"oc{j} * out_stride{L + j}" for j in range(S))
            w(f"{pad}    out_slice = {terms}")
        w(f"{pad}if V_MODE == 1:")
        w(f"{pad}    vslice = 0")
        w(f"{pad}elif V_MODE == 3:")
        w(f"{pad}    vslice = {n_expr}")
        w(f"{pad}elif V_MODE == 2:")
        vlast = f"slice_shape{S - 1}"
        w(f"{pad}    if V_POW2:")
        w(f"{pad}        vslice = {n_expr} & ({vlast} - 1)")
        w(f"{pad}    else:")
        w(f"{pad}        vslice = {n_expr} % {vlast}")
        w(f"{pad}else:")
        if S == 1:
            w(f"{pad}    vslice = {n_expr} * val_stride{Q}")
        else:
            w(f"{pad}    vcur = {n_expr}")
            for j in range(S - 1, -1, -1):
                w(f"{pad}    vc{j} = vcur % slice_shape{j}")
                if j > 0:
                    w(f"{pad}    vcur = vcur // slice_shape{j}")
            terms = " + ".join(f"vc{j} * val_stride{Q + j}" for j in range(S))
            w(f"{pad}    vslice = {terms}")

    def emit_row_body(indent, loop):
        pad = " " * indent
        if loop:
            w(f"{pad}tile = ext.program_id(0)")
            w(f"{pad}n = tile * BLOCK + tl.arange(0, BLOCK)")
            w(f"{pad}live = n < N")
            w(f"{pad}n_safe = tl.where(live, n, tile * BLOCK).to(tl.int64)")
            emit_slice_offsets(indent, "n_safe")
            w(f"{pad}for m in range(MC):")
            inner = pad + "    "
        else:
            w(f"{pad}m = ext.program_id(0)")
            w(f"{pad}tile = ext.program_id(1)")
            inner = pad
            w(f"{inner}n = tile * BLOCK + tl.arange(0, BLOCK)")
            w(f"{inner}live = n < N")
            w(f"{inner}n_safe = tl.where(live, n, tile * BLOCK).to(tl.int64)")
            emit_slice_offsets(indent, "n_safe")
        if Q == 1:
            w(f"{inner}c0 = m.to(tl.int64)")
        elif Q > 1:
            w(f"{inner}mcur = m.to(tl.int64)")
            for q in range(Q - 1, -1, -1):
                w(f"{inner}c{q} = mcur % idx_shape{q}")
                if q > 0:
                    w(f"{inner}mcur = mcur // idx_shape{q}")
        for i in range(L):
            if Q > 0:
                terms = " + ".join(f"c{q} * idx{i}_stride{q}" for q in range(Q))
            else:
                terms = "0"
            w(f"{inner}i{i} = tl.load(idx{i}_ptr + {terms}).to(tl.int64)")
            w(f"{inner}i{i} = (i{i} + input_shape{i}) % input_shape{i}")
            w(f"{inner}i{i} = tl.minimum(tl.maximum(i{i}, 0), input_shape{i} - 1)")
        if L > 0:
            terms = " + ".join(f"i{i} * out_stride{i}" for i in range(L))
        else:
            terms = "0"
        w(f"{inner}base = {terms}")
        if Q > 0:
            terms = " + ".join(f"c{q} * val_stride{q}" for q in range(Q))
        else:
            terms = "0"
        w(f"{inner}vbase = {terms}")
        w(f"{inner}tgt = base + out_slice")
        w(f"{inner}val = tl.load(values_ptr + vbase + vslice)")
        if loop:
            w(f"{inner}cur_val = tl.load(out_ptr + tgt)")
            w(f"{inner}if NEED_MASK:")
            w(f"{inner}    tl.store(out_ptr + tgt, cur_val + val, mask=live)")
            w(f"{inner}else:")
            w(f"{inner}    tl.store(out_ptr + tgt, cur_val + val)")
        else:
            w(f"{inner}if MODE == 0:")
            w(f"{inner}    if NEED_MASK:")
            w(f"{inner}        tl.store(out_ptr + tgt, val, mask=live)")
            w(f"{inner}    else:")
            w(f"{inner}        tl.store(out_ptr + tgt, val)")
            w(f"{inner}else:")
            w(f"{inner}    cur_val = tl.load(out_ptr + tgt)")
            w(f"{inner}    z = tl.full(val.shape, 0, val.dtype)")
            w(f"{inner}    vz = tl.where(live, val, z)")
            w(f"{inner}    if NEED_MASK:")
            w(f"{inner}        tl.store(out_ptr + tgt, cur_val + vz, mask=live)")
            w(f"{inner}    else:")
            w(f"{inner}        tl.store(out_ptr + tgt, cur_val + vz)")

    def emit_decorator(dns_names):
        w("@triton.jit")

    # full kernel
    emit_decorator(scalar_full + ["M"])
    w("def _full_kernel(")
    for a in ptr_args + scalar_full + ["M"]:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("    MODE: tl.constexpr,")
    w("    NEED_MASK: tl.constexpr,")
    w("):")
    emit_scatter_body(4, False)
    w("")
    w("")

    emit_decorator(scalar_full + ["M"])
    w("def _full_acc_loop_kernel(")
    for a in ptr_args + scalar_full + ["M"]:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("    NEED_MASK: tl.constexpr,")
    w("    TILES: tl.constexpr,")
    w("):")
    emit_scatter_body(4, True)
    w("")
    w("")

    if S > 0:
        emit_decorator(scalar_row + ["M", "N"])
        w("def _row_kernel(")
        for a in ptr_args + scalar_row + ["M", "N"]:
            w(f"    {a},")
        w("    BLOCK: tl.constexpr,")
        w("    MODE: tl.constexpr,")
        w("    NEED_MASK: tl.constexpr,")
        w("    OUT_LINEAR: tl.constexpr,")
        w("    V_MODE: tl.constexpr,")
        w("    V_POW2: tl.constexpr,")
        w("):")
        emit_row_body(4, False)
        w("")
        w("")

        emit_decorator(scalar_row + ["M", "N"])
        w("def _row_acc_loop_kernel(")
        for a in ptr_args + scalar_row + ["M", "N"]:
            w(f"    {a},")
        w("    BLOCK: tl.constexpr,")
        w("    NEED_MASK: tl.constexpr,")
        w("    OUT_LINEAR: tl.constexpr,")
        w("    V_MODE: tl.constexpr,")
        w("    V_POW2: tl.constexpr,")
        w("    MC: tl.constexpr,")
        w("):")
        emit_row_body(4, True)
        w("")
        w("")

    # wrapper
    w("_PLANS = {}")
    w("")
    w("def _get_plan(key, kernel, grid, constants):")
    w("    p = _PLANS.get(key)")
    w("    if p is None:")
    w("        p = PreparedLaunch(kernel, grid, constants)")
    w("        _PLANS[key] = p")
    w("    return p")
    w("")
    w("def _call(out_view, indices, values, mode):")
    w("    input_shape = out_view.shape")
    w("    out_stride = out_view.stride()")
    for i in range(L):
        w(f"    indices{i}_shape = indices[{i}].shape")
        w(f"    indices{i}_stride = indices[{i}].stride()")
    w("    values_shape = values.shape")
    w("    values_stride = values.stride()")
    w("    M = indices[0].numel()")
    w("    N = 1")
    for j in range(S):
        w(f"    N *= input_shape[{L + j}]")
    w("    if M == 0 or N == 0:")
    w("        return out_view")
    w("    meta_key = (")
    w("        tuple(input_shape), tuple(out_stride),")
    for i in range(L):
        w(f"        tuple(indices{i}_shape), tuple(indices{i}_stride),")
    w("        tuple(values_shape), tuple(values_stride),")
    w("        out_view.dtype,")
    for i in range(L):
        w(f"        indices[{i}].dtype,")
    w("        values.dtype,")
    w("        out_view.data_ptr() & 15,")
    for i in range(L):
        w(f"        indices[{i}].data_ptr() & 15,")
    w("        values.data_ptr() & 15,")
    w("    )")
    # helper to emit runtime scalar argument list for kernel calls

    def emit_scalar_exprs(scalars, indent):
        for a in scalars:
            if a.startswith("out_stride"):
                idx = int(a[len("out_stride") :])
                w(f"{indent}out_stride[{idx}],")
            elif a.startswith("input_shape"):
                idx = int(a[len("input_shape") :])
                w(f"{indent}input_shape[{idx}],")
            elif a.startswith("slice_shape"):
                idx = int(a[len("slice_shape") :])
                w(f"{indent}input_shape[{L + idx}],")
            elif a.startswith("idx_shape"):
                idx = int(a[len("idx_shape") :])
                w(f"{indent}indices0_shape[{idx}],")
            elif a.startswith("val_stride"):
                idx = int(a[len("val_stride") :])
                w(f"{indent}values_stride[{idx}],")
            elif a == "M":
                w(f"{indent}M,")
            elif a == "N":
                w(f"{indent}N,")
            else:
                i = int(a[3 : a.index("_stride")])
                q = int(a[a.index("_stride") + 7 :])
                w(f"{indent}indices{i}_stride[{q}],")

    def emit_ptr_args(indent):
        w(f"{indent}out_view,")
        for i in range(L):
            w(f"{indent}indices[{i}],")
        w(f"{indent}values,")

    w("    if N == 1:")
    w("        if M >= 256:")
    w("            fblock = 256")
    w("        else:")
    w("            fblock = max(32, triton.next_power_of_2(M))")
    w("        fneed = (M % fblock) != 0")
    w("        grid = (triton.cdiv(M, fblock),)")
    w("        if mode == 2:")
    w("            scalars = (")
    emit_scalar_exprs(scalar_full + ["M"], "                ")
    w("            )")
    w("            grid = (1,)")
    w("            ntiles = triton.cdiv(M, fblock)")
    w('            key = ("fa", grid, fblock, fneed, ntiles, meta_key, scalars)')
    w("            p = _get_plan(")
    w("                key, _full_acc_loop_kernel, grid, (fblock, fneed, ntiles)")
    w("            )")
    w("            p(")
    emit_ptr_args("                ")
    w("                *scalars,")
    w("            )")
    w("        else:")
    w("            scalars = (")
    emit_scalar_exprs(scalar_full + ["M"], "                ")
    w("            )")
    w('            key = ("f", grid, fblock, mode, fneed, meta_key, scalars)')
    w("            p = _get_plan(")
    w("                key, _full_kernel, grid, (fblock, mode, fneed)")
    w("            )")
    w("            p(")
    emit_ptr_args("                ")
    w("                *scalars,")
    w("            )")
    if S > 0:
        w("    else:")
        w("        if N <= 1024:")
        w("            block = max(32, triton.next_power_of_2(N))")
        w("        else:")
        w(f"            block = {_ROW_BLOCK_MAX}")
        w("        nblocks = triton.cdiv(N, block)")
        w("        rneed = (N % block) != 0")
        w("        slice_dims = tuple(input_shape[%d:])" % L)
        w(
            "        out_linear = tuple(out_stride[%d:]) == contiguous_strides(slice_dims)"
            % L
        )
        w("        vstrides = tuple(values_stride[%d:])" % Q)
        w("        if all(s == 0 for s in vstrides):")
        w("            v_mode = 1")
        w("            v_pow2 = False")
        w("        elif vstrides == contiguous_strides(slice_dims):")
        w("            v_mode = 3")
        w("            v_pow2 = False")
        w("        elif all(s == 0 for s in vstrides[:-1]) and vstrides[-1] == 1:")
        w("            v_mode = 2")
        w("            vlast = int(input_shape[%d])" % (R - 1))
        w("            v_pow2 = vlast > 0 and (vlast & (vlast - 1)) == 0")
        w("        else:")
        w("            v_mode = 0")
        w("            v_pow2 = False")
        w("        scalars = (")
        emit_scalar_exprs(scalar_row + ["M", "N"], "            ")
        w("        )")
        w("        if mode == 2:")
        w("            grid = (nblocks,)")
        w("            key = (")
        w('                "ra", grid, block, rneed, out_linear, v_mode, v_pow2,')
        w("                meta_key, scalars,")
        w("            )")
        w("            p = _get_plan(")
        w("                key, _row_acc_loop_kernel, grid,")
        w("                (block, rneed, out_linear, v_mode, v_pow2, M),")
        w("            )")
        w("        else:")
        w("            grid = (M, nblocks)")
        w("            key = (")
        w('                "r", grid, block, mode, rneed, out_linear, v_mode,')
        w("                v_pow2, meta_key, scalars,")
        w("            )")
        w("            p = _get_plan(")
        w("                key, _row_kernel, grid,")
        w("                (block, mode, rneed, out_linear, v_mode, v_pow2),")
        w("            )")
        w("        p(")
        emit_ptr_args("            ")
        w("            *scalars,")
        w("        )")
    w("    return out_view")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Generated indexed gather / clear kernels (backward)
# ---------------------------------------------------------------------------


def _gen_indexed_source(R: int, L: int, q_rank: int, bpos, mapping, slots) -> str:
    B = len(bpos)
    out: list[str] = []

    def w(line=""):
        out.append(line)

    w("import triton")
    w("import triton.language as tl")
    w("from flag_gems.utils import triton_lang_extension as ext")
    w("from flag_gems.utils.kernel_utils import PreparedLaunch")
    w("")
    ptr_args = ["g_ptr", "o_ptr", "dv_ptr"] + [f"idx{i}_ptr" for i in range(L)]
    scalar_args = (
        [f"q_shape{j}" for j in range(q_rank)]
        + [f"self_shape{d}" for d in range(R) if slots[d] >= 0]
        + [f"g_stride{d}" for d in range(R)]
        + [f"istr_{slot}_{k}" for slot in range(L) for k in range(B)]
        + ["N"]
    )
    w("@triton.jit")
    w("def _indexed_kernel(")
    for a in ptr_args + scalar_args:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("    MODE: tl.constexpr,")
    w("    NEED_MASK: tl.constexpr,")
    w("):")
    w("    off = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
    w("    live = off < N")
    w("    safe = tl.where(live, off, ext.program_id(0) * BLOCK)")
    w("    _cur = safe.to(tl.int64)")
    for j in range(q_rank - 1, -1, -1):
        w(f"    coord{j} = _cur % q_shape{j}")
        if j > 0:
            w(f"    _cur = _cur // q_shape{j}")
    w("    addr = tl.zeros((BLOCK,), tl.int64)")
    for d in range(R):
        slot = slots[d]
        if slot >= 0:
            terms = (
                " + ".join(f"coord{bpos[k]} * istr_{slot}_{k}" for k in range(B))
                if B > 0
                else "0"
            )
            w(f"    v{d} = tl.load(idx{slot}_ptr + {terms}).to(tl.int64)")
            w(f"    v{d} = (v{d} + self_shape{d}) % self_shape{d}")
            w(f"    v{d} = tl.minimum(tl.maximum(v{d}, 0), self_shape{d} - 1)")
            w(f"    addr += v{d} * g_stride{d}")
        else:
            w(f"    addr += coord{mapping[d]} * g_stride{d}")
    w("    if MODE == 0:")
    w("        val = tl.load(g_ptr + addr)")
    w("        if NEED_MASK:")
    w("            tl.store(o_ptr + safe, val, mask=live)")
    w("        else:")
    w("            tl.store(o_ptr + safe, val)")
    w("    elif MODE == 2:")
    w("        val = tl.load(g_ptr + addr)")
    w("        z0 = tl.zeros((BLOCK,), dtype=o_ptr.dtype.element_ty)")
    w("        if NEED_MASK:")
    w("            tl.store(dv_ptr + safe, val, mask=live)")
    w("            tl.store(o_ptr + addr, z0, mask=live)")
    w("        else:")
    w("            tl.store(dv_ptr + safe, val)")
    w("            tl.store(o_ptr + addr, z0)")
    w("    else:")
    w("        z0 = tl.zeros((BLOCK,), dtype=o_ptr.dtype.element_ty)")
    w("        if NEED_MASK:")
    w("            tl.store(o_ptr + addr, z0, mask=live)")
    w("        else:")
    w("            tl.store(o_ptr + addr, z0)")
    w("")
    w("")
    w("_PLANS = {}")
    w("")
    w("def _get_plan(key, kernel, grid, constants):")
    w("    p = _PLANS.get(key)")
    w("    if p is None:")
    w("        p = PreparedLaunch(kernel, grid, constants)")
    w("        _PLANS[key] = p")
    w("    return p")
    w("")
    w("def _call(grad, out, indices, meta, mode, dv=None):")
    w("    if dv is None:")
    w("        dv = out")
    w("    q_shape, self_shape, g_stride, istrides, N = meta")
    w("    grid = (triton.cdiv(N, 256),)")
    w("    need = (N % 256) != 0")
    w("    scalars = (")
    for j in range(q_rank):
        w(f"        q_shape[{j}],")
    for d in range(R):
        if slots[d] >= 0:
            w(f"        self_shape[{d}],")
    for d in range(R):
        w(f"        g_stride[{d}],")
    for slot in range(L):
        for k in range(B):
            w(f"        istrides[{slot}][{k}],")
    w("        N,")
    w("    )")
    w("    key = (")
    w("        grid, mode, q_shape, self_shape, g_stride, istrides,")
    w("        grad.dtype, out.dtype, dv.dtype,")
    w("        grad.data_ptr() & 15, out.data_ptr() & 15, dv.data_ptr() & 15,")
    for i in range(L):
        w(f"        indices[{i}].dtype, indices[{i}].data_ptr() & 15,")
    w("        need, scalars,")
    w("    )")
    w("    p = _get_plan(key, _indexed_kernel, grid, (256, mode, need))")
    w("    p(")
    w("        grad,")
    w("        out,")
    w("        dv,")
    for i in range(L):
        w(f"        indices[{i}],")
    w("        *scalars,")
    w("    )")
    w("    return out")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Generated copy and reduction kernels
# ---------------------------------------------------------------------------


def _gen_copy_source(R: int) -> str:
    out: list[str] = []

    def w(line=""):
        out.append(line)

    w("import triton")
    w("import triton.language as tl")
    w("from flag_gems.utils import libentry")
    w("from flag_gems.utils import triton_lang_extension as ext")
    w("")
    w("@libentry()")
    w("@triton.jit")
    w("def _copy_kernel(")
    w("    src_ptr,")
    w("    dst_ptr,")
    for d in range(R):
        w(f"    shape{d},")
    for d in range(R):
        w(f"    stride{d},")
    w("    N,")
    w("    CONTIG: tl.constexpr,")
    w("    BLOCK: tl.constexpr,")
    w("):")
    w("    off = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
    w("    live = off < N")
    w("    safe = tl.where(live, off, ext.program_id(0) * BLOCK)")
    w("    if CONTIG:")
    w("        src_off = safe.to(tl.int64)")
    w("    else:")
    if R > 0:
        w("        _cur = safe.to(tl.int64)")
        for d in range(R - 1, -1, -1):
            w(f"        coord{d} = _cur % shape{d}")
            if d > 0:
                w(f"        _cur = _cur // shape{d}")
        terms = " + ".join(f"coord{d} * stride{d}" for d in range(R))
        w(f"        src_off = {terms}")
    else:
        w("        src_off = safe * 0")
    w("    val = tl.load(src_ptr + src_off)")
    w("    tl.store(dst_ptr + safe, val, mask=live)")
    w("")
    w("")
    w("def _call(src, dst, meta):")
    w("    shape, strides, n, contig = meta")
    w("    if n >= 2**19:")
    w("        block = 65536")
    w("    elif n >= 2**16:")
    w("        block = 32768")
    w("    elif n >= 2**13:")
    w("        block = 8192")
    w("    elif n >= 2**10:")
    w("        block = 4096")
    w("    else:")
    w("        block = 1024")
    w("    _copy_kernel[(triton.cdiv(n, block),)](")
    w("        src,")
    w("        dst,")
    for d in range(R):
        w(f"        shape[{d}],")
    for d in range(R):
        w(f"        strides[{d}],")
    w("        n,")
    w("        CONTIG=contig,")
    w("        BLOCK=block,")
    w("        num_warps=8,")
    w("    )")
    w("    return dst")
    return "\n".join(out) + "\n"


def _gen_reduce_source(R: int, out_rank: int, pad: int, axes) -> str:
    naxes = len(axes)
    out: list[str] = []

    def w(line=""):
        out.append(line)

    w("import triton")
    w("import triton.language as tl")
    w("from flag_gems.utils import triton_lang_extension as ext")
    w("from flag_gems.utils.kernel_utils import PreparedLaunch")
    w("")
    scalar_args = (
        [f"out_shape{j}" for j in range(out_rank)]
        + [f"v_stride{d}" for d in range(R)]
        + [f"r_shape{k}" for k in range(naxes)]
        + ["RN"]
    )
    w("@triton.jit")
    w("def _reduce_kernel(")
    w("    v_ptr,")
    w("    o_ptr,")
    for a in scalar_args:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("):")
    w("    oi = ext.program_id(0).to(tl.int64)")
    if out_rank == 0:
        w("    base = 0")
    else:
        w("    ocur = oi")
        for j in range(out_rank - 1, -1, -1):
            w(f"    oc{j} = ocur % out_shape{j}")
            if j > 0:
                w(f"    ocur = ocur // out_shape{j}")
        terms = " + ".join(f"oc{j} * v_stride{pad + j}" for j in range(out_rank))
        w(f"    base = {terms}")
    w("    acc = tl.full((), 0.0, tl.float32)")
    w("    for _tile in range((RN + BLOCK - 1) // BLOCK):")
    w("        j = _tile * BLOCK + tl.arange(0, BLOCK)")
    w("        live_r = j < RN")
    w("        j_safe = tl.where(live_r, j, RN - 1).to(tl.int64)")
    if naxes == 1:
        w("        rc0 = j_safe")
    elif naxes > 1:
        w("        rcur = j_safe")
        for k in range(naxes - 1, -1, -1):
            w(f"        rc{k} = rcur % r_shape{k}")
            if k > 0:
                w(f"        rcur = rcur // r_shape{k}")
    terms = " + ".join(f"rc{k} * v_stride{axes[k]}" for k in range(naxes))
    w(f"        off = base + {terms}")
    w("        val = tl.load(v_ptr + off).to(tl.float32)")
    w("        val = tl.where(live_r, val, 0.0)")
    w("        acc += tl.sum(val, axis=0)")
    w("    tl.store(o_ptr + oi, acc.to(o_ptr.dtype.element_ty))")
    w("")
    w("")
    w("_PLANS = {}")
    w("")
    w("def _get_plan(key, kernel, grid, constants):")
    w("    p = _PLANS.get(key)")
    w("    if p is None:")
    w("        p = PreparedLaunch(kernel, grid, constants)")
    w("        _PLANS[key] = p")
    w("    return p")
    w("")
    w("def _call(v, out, meta):")
    w("    out_shape, v_stride, r_shape, RN = meta")
    w("    grid = (out.numel(),)")
    w("    scalars = (")
    for j in range(out_rank):
        w(f"        out_shape[{j}],")
    for d in range(R):
        w(f"        v_stride[{d}],")
    for k in range(naxes):
        w(f"        r_shape[{k}],")
    w("        RN,")
    w("    )")
    w("    key = (")
    w("        grid, out_shape, v_stride, r_shape, RN,")
    w("        v.dtype, out.dtype, v.data_ptr() & 15, out.data_ptr() & 15, scalars,")
    w("    )")
    w("    p = _get_plan(key, _reduce_kernel, grid, (256,))")
    w("    p(v, out, *scalars)")
    w("    return out")
    return "\n".join(out) + "\n"


def _gen_pair_source(R: int, L: int, Q: int) -> str:
    out: list[str] = []

    def w(line=""):
        out.append(line)

    w("import triton")
    w("import triton.language as tl")
    w("from flag_gems.utils import triton_lang_extension as ext")
    w("from flag_gems.utils.kernel_utils import PreparedLaunch")
    w("")
    ptr_args = (
        ["src_ptr", "out_ptr"] + [f"idx{i}_ptr" for i in range(L)] + ["values_ptr"]
    )
    scalar_args = (
        [f"out_stride{i}" for i in range(L)]
        + [f"input_shape{i}" for i in range(L)]
        + [f"idx_shape{q}" for q in range(Q)]
        + [f"idx{i}_stride{q}" for i in range(L) for q in range(Q)]
        + [f"val_stride{q}" for q in range(Q)]
        + ["M"]
    )
    w("@triton.jit")
    w("def _pair_kernel(")
    for a in ptr_args + scalar_args:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("):")
    w("    off = tl.arange(0, BLOCK)")
    w("    live = off < M")
    w("    safe_m = tl.where(live, off, 0)")
    if Q == 1:
        w("    c0 = safe_m.to(tl.int64)")
    elif Q > 1:
        w("    mcur = safe_m.to(tl.int64)")
        for q in range(Q - 1, -1, -1):
            w(f"    c{q} = mcur % idx_shape{q}")
            if q > 0:
                w(f"    mcur = mcur // idx_shape{q}")
    for i in range(L):
        terms = (
            " + ".join(f"c{q} * idx{i}_stride{q}" for q in range(Q)) if Q > 0 else "0"
        )
        w(f"    i{i} = tl.load(idx{i}_ptr + {terms}).to(tl.int64)")
        w(f"    i{i} = (i{i} + input_shape{i}) % input_shape{i}")
        w(f"    i{i} = tl.minimum(tl.maximum(i{i}, 0), input_shape{i} - 1)")
    terms = " + ".join(f"i{i} * out_stride{i}" for i in range(L)) if L > 0 else "0"
    w(f"    tgt = {terms}")
    w("    acc = tl.zeros((BLOCK,), tl.float32)")
    w("    for j in range(0, M):")
    w("        jl = j.to(tl.int64)")
    if Q == 1:
        w("        jc0 = jl")
    elif Q > 1:
        w("        jcur = jl")
        for q in range(Q - 1, -1, -1):
            w(f"        jc{q} = jcur % idx_shape{q}")
            if q > 0:
                w(f"        jcur = jcur // idx_shape{q}")
    for i in range(L):
        terms = (
            " + ".join(f"jc{q} * idx{i}_stride{q}" for q in range(Q)) if Q > 0 else "0"
        )
        w(f"        ji{i} = tl.load(idx{i}_ptr + {terms}).to(tl.int64)")
        w(f"        ji{i} = (ji{i} + input_shape{i}) % input_shape{i}")
        w(f"        ji{i} = tl.minimum(tl.maximum(ji{i}, 0), input_shape{i} - 1)")
    terms = " + ".join(f"ji{i} * out_stride{i}" for i in range(L)) if L > 0 else "0"
    w(f"        jtgt = {terms}")
    terms = " + ".join(f"jc{q} * val_stride{q}" for q in range(Q)) if Q > 0 else "0"
    w(f"        jval = tl.load(values_ptr + {terms}).to(tl.float32)")
    w("        acc += tl.where((tgt == jtgt) & live, jval, 0.0)")
    w("    cur = tl.load(src_ptr + tgt)")
    w("    newv = (cur.to(tl.float32) + acc).to(cur.dtype)")
    w("    tl.store(out_ptr + tgt, newv, mask=live)")
    w("")
    w("")
    w("_PLANS = {}")
    w("")
    w("def _get_plan(key, kernel, grid, constants):")
    w("    p = _PLANS.get(key)")
    w("    if p is None:")
    w("        p = PreparedLaunch(kernel, grid, constants)")
    w("        _PLANS[key] = p")
    w("    return p")
    w("")
    w("def _call(out_view, indices, values, src_view):")
    w("    input_shape = out_view.shape")
    w("    out_stride = out_view.stride()")
    for i in range(L):
        w(f"    indices{i}_shape = indices[{i}].shape")
        w(f"    indices{i}_stride = indices[{i}].stride()")
    w("    values_stride = values.stride()")
    w("    M = indices[0].numel()")
    w("    block = max(32, triton.next_power_of_2(M))")
    w("    scalars = (")
    for i in range(L):
        w(f"        out_stride[{i}],")
    for i in range(L):
        w(f"        input_shape[{i}],")
    for q in range(Q):
        w(f"        indices0_shape[{q}],")
    for i in range(L):
        for q in range(Q):
            w(f"        indices{i}_stride[{q}],")
    for q in range(Q):
        w(f"        values_stride[{q}],")
    w("        M,")
    w("    )")
    w("    key = (")
    w("        block, M, tuple(input_shape), tuple(out_stride),")
    w("        tuple(values.stride()), out_view.dtype, values.dtype,")
    for i in range(L):
        w(f"        indices[{i}].dtype, indices[{i}].data_ptr() & 15,")
    w("        out_view.data_ptr() & 15, src_view.data_ptr() & 15,")
    w("        values.data_ptr() & 15, scalars,")
    w("    )")
    w("    p = _get_plan(key, _pair_kernel, (1,), (block,))")
    w("    p(")
    w("        src_view,")
    w("        out_view,")
    for i in range(L):
        w(f"        indices[{i}],")
    w("        values,")
    w("        *scalars,")
    w("    )")
    w("    return out_view")
    return "\n".join(out) + "\n"


def _gen_oc_source(R: int, L: int, Q: int) -> str:
    out: list[str] = []

    def w(line=""):
        out.append(line)

    w("import torch")
    w("import triton")
    w("import triton.language as tl")
    w("from flag_gems.utils import triton_lang_extension as ext")
    w("from flag_gems.utils.kernel_utils import PreparedLaunch")
    w("")
    w("@triton.jit")
    w("def _oc_fill_kernel(row_map, P, BLOCK: tl.constexpr):")
    w("    off = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
    w("    live = off < P")
    w("    tl.store(row_map + off, -1 + tl.zeros((BLOCK,), tl.int32), mask=live)")
    w("")
    w("")
    map_scalar = (
        [f"input_shape{i}" for i in range(L)]
        + [f"idx_shape{q}" for q in range(Q)]
        + [f"idx{i}_stride{q}" for i in range(L) for q in range(Q)]
        + ["M"]
    )
    w("@triton.jit")
    w("def _oc_map_kernel(")
    w("    row_map,")
    for i in range(L):
        w(f"    idx{i}_ptr,")
    for a in map_scalar:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("):")
    w("    off = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
    w("    live = off < M")
    w("    safe_m = tl.where(live, off, ext.program_id(0) * BLOCK)")
    if Q == 1:
        w("    c0 = safe_m.to(tl.int64)")
    elif Q > 1:
        w("    mcur = safe_m.to(tl.int64)")
        for q in range(Q - 1, -1, -1):
            w(f"    c{q} = mcur % idx_shape{q}")
            if q > 0:
                w(f"    mcur = mcur // idx_shape{q}")
    for i in range(L):
        terms = (
            " + ".join(f"c{q} * idx{i}_stride{q}" for q in range(Q)) if Q > 0 else "0"
        )
        w(f"    i{i} = tl.load(idx{i}_ptr + {terms}).to(tl.int64)")
        w(f"    i{i} = (i{i} + input_shape{i}) % input_shape{i}")
        w(f"    i{i} = tl.minimum(tl.maximum(i{i}, 0), input_shape{i} - 1)")
    if L == 1:
        w("    row = i0")
    else:
        w("    row = i0")
        for i in range(1, L):
            w(f"    row = row * input_shape{i} + i{i}")
    w("    tl.store(row_map + row, off, mask=live)")
    w("")
    w("")
    row_scalar = (
        [f"idx_shape{q}" for q in range(Q)]
        + [f"val_stride{q}" for q in range(Q)]
        + ["row_stride"]
    )
    w("@triton.jit")
    w("def _oc_row_kernel(")
    w("    out_ptr,")
    w("    row_map,")
    w("    values_ptr,")
    for a in row_scalar:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("    LOOP: tl.constexpr,")
    w("    LAST: tl.constexpr,")
    w("):")
    w("    r = ext.program_id(0)")
    w("    m = tl.load(row_map + r)")
    w("    if m >= 0:")
    if Q == 1:
        w("        vbase = m.to(tl.int64) * val_stride0")
    elif Q > 1:
        w("        mcur = m.to(tl.int64)")
        for q in range(Q - 1, -1, -1):
            w(f"        c{q} = mcur % idx_shape{q}")
            if q > 0:
                w(f"        mcur = mcur // idx_shape{q}")
        terms = " + ".join(f"c{q} * val_stride{q}" for q in range(Q))
        w(f"        vbase = {terms}")
    else:
        w("        vbase = 0")
    w("        rr = tl.arange(0, BLOCK)")
    w("        val = tl.load(values_ptr + vbase + (rr & (LAST - 1)))")
    w("        base = r.to(tl.int64) * row_stride")
    w("        for k in range(LOOP):")
    w("            tl.store(out_ptr + base + k * BLOCK + rr, val)")
    w("")
    w("")
    w("_PLANS = {}")
    w("")
    w("def _get_plan(key, kernel, grid, constants):")
    w("    p = _PLANS.get(key)")
    w("    if p is None:")
    w("        p = PreparedLaunch(kernel, grid, constants)")
    w("        _PLANS[key] = p")
    w("    return p")
    w("")
    w("def _call(out_view, indices, values, P, N, last):")
    w("    input_shape = out_view.shape")
    w("    out_stride = out_view.stride()")
    for i in range(L):
        w(f"    indices{i}_shape = indices[{i}].shape")
        w(f"    indices{i}_stride = indices[{i}].stride()")
    w("    values_shape = values.shape")
    w("    values_stride = values.stride()")
    w("    M = indices[0].numel()")
    w("    row_stride = N")
    w("    BLOCK = 4096")
    w("    LOOP = N // BLOCK")
    w("    base_key = (P, N, last, out_view.dtype, values.dtype,")
    for i in range(L):
        w(f"        indices[{i}].dtype,")
    w("    )")
    w("    row_map = torch.empty(P, dtype=torch.int32, device=out_view.device)")
    w('    fill_key = ("fill", P, out_view.device, row_map.data_ptr() & 15)')
    w("    fp = _get_plan(fill_key, _oc_fill_kernel, (triton.cdiv(P, 1024),), (1024,))")
    w("    fp(row_map, P)")
    w("    map_scalars = (")
    for i in range(L):
        w(f"        input_shape[{i}],")
    for q in range(Q):
        w(f"        indices0_shape[{q}],")
    for i in range(L):
        for q in range(Q):
            w(f"        indices{i}_stride[{q}],")
    w("        M,")
    w("    )")
    w(
        '    map_key = ("map", tuple(input_shape), tuple(indices0_shape), map_scalars, base_key,'
    )
    for i in range(L):
        w(f"        indices[{i}].data_ptr() & 15,")
    w("        row_map.data_ptr() & 15,")
    w("    )")
    w("    mp = _get_plan(")
    w("        map_key, _oc_map_kernel, (triton.cdiv(M, 256),), (256,)")
    w("    )")
    w("    mp(")
    w("        row_map,")
    for i in range(L):
        w(f"        indices[{i}],")
    w("        *map_scalars,")
    w("    )")
    w("    row_scalars = (")
    for q in range(Q):
        w(f"        indices0_shape[{q}],")
    for q in range(Q):
        w(f"        values_stride[{q}],")
    w("        row_stride,")
    w("    )")
    w('    row_key = ("row", P, N, last, last, row_scalars, base_key,')
    w("        out_view.data_ptr() & 15, values.data_ptr() & 15,")
    w("        row_map.data_ptr() & 15,")
    w("    )")
    w("    rp = _get_plan(")
    w("        row_key, _oc_row_kernel, (P,), (BLOCK, LOOP, last)")
    w("    )")
    w("    rp(out_view, row_map, values, *row_scalars)")
    w("    return out_view")
    return "\n".join(out) + "\n"


def _gen_mapped_source(R: int, L: int, Q: int) -> str:
    out: list[str] = []

    def w(line=""):
        out.append(line)

    w("import triton")
    w("import triton.language as tl")
    w("from flag_gems.utils.kernel_utils import PreparedLaunch")
    w("from flag_gems.utils import triton_lang_extension as ext")
    w("")
    ptr_args = (
        ["out_ptr", "row_ids_ptr"] + [f"idx{i}_ptr" for i in range(L)] + ["values_ptr"]
    )
    scalar_args = (
        [f"out_stride{i}" for i in range(L)]
        + [f"input_shape{i}" for i in range(L)]
        + [f"idx_shape{q}" for q in range(Q)]
        + [f"idx{i}_stride{q}" for i in range(L) for q in range(Q)]
        + [f"val_stride{q}" for q in range(Q)]
        + ["COUNT"]
    )
    w("@triton.jit")
    w("def _mapped_kernel(")
    for a in ptr_args + scalar_args:
        w(f"    {a},")
    w("    BLOCK: tl.constexpr,")
    w("):")
    w("    off = ext.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
    w("    live = off < COUNT")
    w("    safe_m = tl.where(live, off, ext.program_id(0) * BLOCK)")
    w("    m = tl.load(row_ids_ptr + safe_m).to(tl.int64)")
    if Q == 1:
        w("    c0 = m")
    elif Q > 1:
        w("    mcur = m")
        for q in range(Q - 1, -1, -1):
            w(f"    c{q} = mcur % idx_shape{q}")
            if q > 0:
                w(f"    mcur = mcur // idx_shape{q}")
    for i in range(L):
        terms = (
            " + ".join(f"c{q} * idx{i}_stride{q}" for q in range(Q)) if Q > 0 else "0"
        )
        w(f"    i{i} = tl.load(idx{i}_ptr + {terms}).to(tl.int64)")
        w(f"    i{i} = (i{i} + input_shape{i}) % input_shape{i}")
        w(f"    i{i} = tl.minimum(tl.maximum(i{i}, 0), input_shape{i} - 1)")
    terms = " + ".join(f"i{i} * out_stride{i}" for i in range(L)) if L > 0 else "0"
    w(f"    tgt = {terms}")
    terms = " + ".join(f"c{q} * val_stride{q}" for q in range(Q)) if Q > 0 else "0"
    w(f"    val = tl.load(values_ptr + {terms})")
    w("    cur = tl.load(out_ptr + tgt)")
    w("    tl.store(out_ptr + tgt, cur + val, mask=live)")
    w("")
    w("")
    w("_PLANS = {}")
    w("")
    w("def _get_plan(key, kernel, grid, constants):")
    w("    p = _PLANS.get(key)")
    w("    if p is None:")
    w("        p = PreparedLaunch(kernel, grid, constants)")
    w("        _PLANS[key] = p")
    w("    return p")
    w("")
    w("def _call(out_view, indices, values, row_ids):")
    w("    input_shape = out_view.shape")
    w("    out_stride = out_view.stride()")
    for i in range(L):
        w(f"    indices{i}_shape = indices[{i}].shape")
        w(f"    indices{i}_stride = indices[{i}].stride()")
    w("    values_stride = values.stride()")
    w("    COUNT = row_ids.numel()")
    w("    grid = (triton.cdiv(COUNT, 256),)")
    w("    scalars = (")
    for i in range(L):
        w(f"        out_stride[{i}],")
    for i in range(L):
        w(f"        input_shape[{i}],")
    for q in range(Q):
        w(f"        indices0_shape[{q}],")
    for i in range(L):
        for q in range(Q):
            w(f"        indices{i}_stride[{q}],")
    for q in range(Q):
        w(f"        values_stride[{q}],")
    w("        COUNT,")
    w("    )")
    w("    key = (")
    w("        grid, COUNT, tuple(input_shape), tuple(out_stride),")
    w("        tuple(values.stride()), out_view.dtype, values.dtype,")
    w("        row_ids.dtype, row_ids.data_ptr() & 15,")
    for i in range(L):
        w(f"        indices[{i}].dtype, indices[{i}].data_ptr() & 15,")
    w("        out_view.data_ptr() & 15, values.data_ptr() & 15, scalars,")
    w("    )")
    w("    p = _get_plan(key, _mapped_kernel, grid, (256,))")
    w("    p(")
    w("        out_view,")
    w("        row_ids,")
    for i in range(L):
        w(f"        indices[{i}],")
    w("        values,")
    w("        *scalars,")
    w("    )")
    w("    return out_view")
    return "\n".join(out) + "\n"


_generated: dict = {}


def _load_generated(key: str, source: str, entry: str) -> Callable:
    mod_cache = _generated.get(key)
    if mod_cache is not None:
        return mod_cache
    file_name = f"kx_unsafe_index_put_{key}.py"
    file_path = code_cache_dir() / file_name
    write_atomic(file_path, source)
    spec = importlib.util.spec_from_file_location(
        f"_kx_unsafe_index_put_{key}", file_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, entry)
    _generated[key] = fn
    return fn


def _get_scatter(R: int, L: int, Q: int) -> Callable:
    key = f"scatter_r{R}_l{L}_q{Q}"
    fn = _generated.get(key)
    if fn is None:
        fn = _load_generated(key, _gen_scatter_source(R, L, Q), "_call")
    return fn


def _get_indexed(R: int, L: int, q_rank: int, bpos, mapping, slots) -> Callable:
    key = "idx_r{}_l{}_q{}_b{}_m{}_s{}".format(
        R,
        L,
        q_rank,
        "".join(map(str, bpos)),
        "".join(map(str, mapping)),
        "".join("-" if s < 0 else str(s) for s in slots),
    )
    fn = _generated.get(key)
    if fn is None:
        src = _gen_indexed_source(R, L, q_rank, bpos, mapping, slots)
        fn = _load_generated(key, src, "_call")
    return fn


def _get_copy(R: int) -> Callable:
    key = f"copy_r{R}"
    fn = _generated.get(key)
    if fn is None:
        fn = _load_generated(key, _gen_copy_source(R), "_call")
    return fn


def _get_reduce(R: int, out_rank: int, pad: int, axes) -> Callable:
    key = f"reduce_r{R}_or{out_rank}_p{pad}_a{'-'.join(map(str, axes))}"
    fn = _generated.get(key)
    if fn is None:
        src = _gen_reduce_source(R, out_rank, pad, tuple(axes))
        fn = _load_generated(key, src, "_call")
    return fn


def _get_mapped(R: int, L: int, Q: int) -> Callable:
    key = f"mapped_r{R}_l{L}_q{Q}"
    fn = _generated.get(key)
    if fn is None:
        fn = _load_generated(key, _gen_mapped_source(R, L, Q), "_call")
    return fn


def _get_pair(R: int, L: int, Q: int) -> Callable:
    key = f"pair_r{R}_l{L}_q{Q}"
    fn = _generated.get(key)
    if fn is None:
        fn = _load_generated(key, _gen_pair_source(R, L, Q), "_call")
    return fn


def _get_oc(R: int, L: int, Q: int) -> Callable:
    key = f"oc_r{R}_l{L}_q{Q}"
    fn = _generated.get(key)
    if fn is None:
        fn = _load_generated(key, _gen_oc_source(R, L, Q), "_call")
    return fn


# ---------------------------------------------------------------------------
# Hand-written flat kernels: copy, bool mask blend, bool mask gather
# ---------------------------------------------------------------------------


def _klx_copy_tensor(src: torch.Tensor) -> torch.Tensor:
    shape = tuple(src.shape)
    out = torch.empty(shape, dtype=src.dtype, device=src.device)
    numel = src.numel()
    if numel == 0:
        return out
    if src.is_contiguous():
        block = _pick_copy_block(numel)
        with torch_device_fn.device(src.device):
            _copy_flat_plan(shape, tuple(src.stride()), numel, True, src, out, block)
        return out
    meta = (shape, tuple(src.stride()), numel, False)
    with torch_device_fn.device(src.device):
        _get_copy(len(shape))(src, out, meta)
    return out


@triton.jit
def _klx_copy_flat_kernel(
    src_ptr, dst_ptr, n, BLOCK: tl.constexpr, NEED_MASK: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = off < n
        tl.store(dst_ptr + off, tl.load(src_ptr + off, mask=mask), mask=mask)
    else:
        tl.store(dst_ptr + off, tl.load(src_ptr + off))


def _pick_copy_block(n: int) -> int:
    if n >= 2**19:
        return 65536
    if n >= 2**16:
        return 32768
    if n >= 2**13:
        return 8192
    if n >= 2**10:
        return 4096
    return 1024


_COPY_PLANS: dict = {}


def _copy_flat_plan(shape, strides, n, contig, src, dst, block):
    from flag_gems.utils.kernel_utils import PreparedLaunch

    grid = (triton.cdiv(n, block),)
    need = (n % block) != 0
    key = (
        grid,
        block,
        need,
        n,
        src.dtype,
        dst.dtype,
        src.data_ptr() & 15,
        dst.data_ptr() & 15,
        tuple(shape),
        tuple(strides),
        contig,
    )
    p = _COPY_PLANS.get(key)
    if p is None:
        p = PreparedLaunch(
            _klx_copy_flat_kernel,
            grid,
            (block, need),
            {"num_warps": 32, "unroll_num": 8, "buffer_size_limit": 1024},
        )
        _COPY_PLANS[key] = p
    p(src, dst, n)


@libentry()
@triton.jit
def _klx_bool_count_kernel(mask_ptr, counts_ptr, numel, BLOCK: tl.constexpr):
    pid = ext.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    live = off < numel
    safe = tl.where(live, off, numel - 1)
    m = (tl.load(mask_ptr + safe) != 0) & live
    cnt = tl.sum(m.to(tl.int32), axis=0)
    tl.store(counts_ptr + pid, cnt)


@libentry()
@triton.jit
def _klx_bool_total_kernel(counts_ptr, nb, out_ptr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.int32)
    for start in range(0, nb, BLOCK):
        idx = start + i
        live = idx < nb
        safe = tl.where(live, idx, 0)
        c = tl.load(counts_ptr + safe)
        acc += tl.where(live, c, 0)
    tl.store(out_ptr, tl.sum(acc, axis=0))


@libentry()
@triton.jit
def _klx_bool_scan_kernel(counts_ptr, base_ptr, nb, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    safe_i = tl.where(i < nb, i, nb - 1)
    c = tl.load(counts_ptr + safe_i)
    c = tl.where(i < nb, c, 0)
    base = tl.cumsum(c, axis=0) - c
    tl.store(base_ptr + i, base)


@libentry()
@triton.jit
def _klx_bool_blend_kernel(
    inp_ptr,
    mask_ptr,
    vals_ptr,
    base_ptr,
    out_ptr,
    numel,
    vnumel,
    IS_ACC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    live = off < numel
    safe = tl.where(live, off, numel - 1)
    m = (tl.load(mask_ptr + safe) != 0) & live
    one = m.to(tl.int32)
    rank = tl.cumsum(one, axis=0) - one + tl.load(base_ptr + pid)
    rank_s = tl.where(m, rank, 0)
    rank_s = tl.minimum(rank_s, vnumel - 1)
    cur = tl.load(inp_ptr + safe)
    v = tl.load(vals_ptr + rank_s)
    if IS_ACC:
        new_val = cur + v
    else:
        new_val = v
    out_val = tl.where(m, new_val, cur)
    tl.store(out_ptr + off, out_val)


@triton.jit
def _klx_bool_blend_single_kernel(
    inp_ptr,
    mask_ptr,
    vals_ptr,
    out_ptr,
    numel,
    vnumel,
    IS_ACC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    off = tl.arange(0, BLOCK)
    live = off < numel
    safe = tl.where(live, off, numel - 1)
    m = (tl.load(mask_ptr + safe) != 0) & live
    one = m.to(tl.int32)
    rank = tl.cumsum(one, axis=0) - one
    rank_s = tl.where(m, rank, 0)
    rank_s = tl.minimum(rank_s, vnumel - 1)
    cur = tl.load(inp_ptr + safe)
    v = tl.load(vals_ptr + rank_s)
    if IS_ACC:
        new_val = cur + v
    else:
        new_val = v
    out_val = tl.where(m, new_val, cur)
    tl.store(out_ptr + off, out_val)


_BOOL_SINGLE_PLANS: dict = {}


@libentry()
@triton.jit
def _klx_bool_gather_kernel(
    grad_ptr,
    mask_ptr,
    base_ptr,
    out_ptr,
    K,
    numel,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    live = off < numel
    safe = tl.where(live, off, numel - 1)
    m = (tl.load(mask_ptr + safe) != 0) & live
    one = m.to(tl.int32)
    rank = tl.cumsum(one, axis=0) - one + tl.load(base_ptr + pid)
    rank_s = tl.where(m, rank, K)
    val = tl.load(grad_ptr + safe)
    z = tl.full(val.shape, 0, val.dtype)
    val = tl.where(m, val, z)
    tl.store(out_ptr + rank_s, val)


@libentry()
@triton.jit
def _klx_bool_zero_kernel(
    dense_ptr,
    mask_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    pid = ext.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    live = off < numel
    safe = tl.where(live, off, pid * BLOCK)
    m = (tl.load(mask_ptr + safe) != 0) & live
    g = tl.load(dense_ptr + safe)
    z = tl.full(g.shape, 0, g.dtype)
    v = tl.where(m, z, g)
    tl.store(out_ptr + safe, v, mask=live)


def _bool_blend_block(numel: int):
    if numel <= 1024:
        block = max(64, triton.next_power_of_2(numel))
    else:
        block = 8192
    nb = triton.cdiv(numel, block)
    if nb > 1024:
        return None, None, None
    tile = max(64, triton.next_power_of_2(nb))
    return block, nb, tile


def _try_bool_blend(inp, indices, values, accumulate):
    if len(indices) != 1:
        return None
    mask = indices[0]
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        return None
    if mask.device != inp.device or values.device != inp.device:
        return None
    if tuple(mask.shape) != tuple(inp.shape):
        return None
    if not inp.is_contiguous() or not mask.is_contiguous():
        return None
    if values.dtype != inp.dtype or values.ndim > 1 or not values.is_contiguous():
        return None
    numel = inp.numel()
    vnumel = values.numel()
    if numel == 0:
        return _klx_copy_tensor(inp)
    if vnumel == 0:
        return None
    if numel <= 4096:
        block = max(32, triton.next_power_of_2(numel))
        out_buf = torch.empty(block, dtype=inp.dtype, device=inp.device)
        key = (
            block,
            bool(accumulate),
            numel,
            vnumel,
            inp.dtype,
            values.dtype,
            inp.data_ptr() & 15,
            mask.data_ptr() & 15,
            values.data_ptr() & 15,
        )
        p = _BOOL_SINGLE_PLANS.get(key)
        if p is None:
            p = PreparedLaunch(
                _klx_bool_blend_single_kernel,
                (1,),
                (bool(accumulate), block),
            )
            _BOOL_SINGLE_PLANS[key] = p
        with torch_device_fn.device(inp.device):
            p(inp, mask, values, out_buf, numel, vnumel)
        return out_buf[:numel].view(inp.shape)
    block, nb, tile = _bool_blend_block(numel)
    if block is None:
        return None
    out_buf = torch.empty(nb * block, dtype=inp.dtype, device=inp.device)
    counts = torch.empty(nb, dtype=torch.int32, device=inp.device)
    base = torch.empty(tile, dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        _klx_bool_count_kernel[(nb,)](mask, counts, numel, BLOCK=block)
        _klx_bool_scan_kernel[(1,)](counts, base, nb, BLOCK=tile)
        _klx_bool_blend_kernel[(nb,)](
            inp,
            mask,
            values,
            base,
            out_buf,
            numel,
            vnumel,
            IS_ACC=bool(accumulate),
            BLOCK=block,
        )
    return out_buf[:numel].view(inp.shape)


def _bool_mask_grads(grad_output, self, mask, values_shape, accumulate):
    if not mask.is_contiguous():
        mask = mask.contiguous()
    numel = self.numel()
    base_block = 1024 if numel <= 4096 else 8192
    nb = max(1, triton.cdiv(numel, base_block)) if numel else 1
    tile = max(64, triton.next_power_of_2(nb))
    grad_dense = _klx_copy_tensor(grad_output)
    if accumulate:
        dx = grad_output
    else:
        dx = torch.empty_like(grad_dense)
        if numel:
            with torch_device_fn.device(self.device):
                _klx_bool_zero_kernel[(nb,)](
                    grad_dense, mask, dx, numel, BLOCK=base_block
                )
        else:
            dx = grad_dense
    counts = None
    if numel:
        counts = torch.empty(nb, dtype=torch.int32, device=self.device)
        total_buf = torch.empty(1, dtype=torch.int32, device=self.device)
        with torch_device_fn.device(self.device):
            _klx_bool_count_kernel[(nb,)](mask, counts, numel, BLOCK=base_block)
            _klx_bool_total_kernel[(1,)](counts, nb, total_buf, BLOCK=256)
        K = int(total_buf.item())
    else:
        K = 0
    if K == 0:
        dv_q = torch.empty((0,), dtype=grad_output.dtype, device=grad_output.device)
    else:
        base = torch.empty(tile, dtype=torch.int32, device=self.device)
        dv_buf = torch.empty(K + 1, dtype=grad_output.dtype, device=self.device)
        with torch_device_fn.device(self.device):
            _klx_bool_scan_kernel[(1,)](counts, base, nb, BLOCK=tile)
            _klx_bool_gather_kernel[(nb,)](
                grad_dense, mask, base, dv_buf, K, numel, BLOCK=base_block
            )
        dv_q = dv_buf[:K]
    dv = _reduce_values(dv_q, values_shape)
    return dx, dv


def _reduce_values(value, values_shape):
    shape = tuple(values_shape)
    if tuple(value.shape) == shape:
        return value
    padded = (1,) * (value.ndim - len(shape)) + shape
    if len(padded) != value.ndim or any(
        (t != v and t != 1 for (t, v) in zip(padded, value.shape))
    ):
        raise RuntimeError("gradient cannot reduce to values shape")
    axes = [d for d, (t, v) in enumerate(zip(padded, value.shape)) if t == 1 and v != 1]
    out = torch.empty(shape, dtype=value.dtype, device=value.device)
    out_numel = math.prod(shape) if shape else 1
    if out_numel == 0:
        return out
    RN = 1
    for d in axes:
        RN *= value.shape[d]
    if RN == 0:
        return torch.zeros(shape, dtype=value.dtype, device=value.device)
    pad = value.ndim - len(shape)
    meta = (
        shape,
        tuple(value.stride()),
        tuple(value.shape[d] for d in axes),
        RN,
    )
    with torch_device_fn.device(value.device):
        _get_reduce(value.ndim, len(shape), pad, tuple(axes))(value, out, meta)
    return out


# ---------------------------------------------------------------------------
# Host indexed gather / clear helpers
# ---------------------------------------------------------------------------


def _indexed_meta(self, grad, indices, clear: bool):
    q, ptrs, bpos, mapping, slots, istrides = index_plan(self, indices, None)
    istrides_arg = tuple(tuple(int(s) for s in t) for t in istrides)
    g_stride = contiguous_strides(tuple(self.shape)) if clear else tuple(grad.stride())
    n = math.prod(q) if q else 1
    meta = (
        tuple(q),
        tuple(int(s) for s in self.shape),
        g_stride,
        istrides_arg,
        n,
    )
    key_args = (
        len(tuple(self.shape)),
        len(ptrs),
        len(q),
        tuple(bpos),
        tuple(mapping),
        tuple(slots),
    )
    return ptrs, meta, key_args


def _indexed_gather(grad_output, self, indices):
    q, ptrs, bpos, mapping, slots, istrides = index_plan(self, indices, None)
    out = torch.empty(tuple(q), dtype=grad_output.dtype, device=grad_output.device)
    n = math.prod(q) if q else 1
    if n == 0 or self.numel() == 0:
        return out
    meta = (
        tuple(q),
        tuple(int(s) for s in self.shape),
        tuple(grad_output.stride()),
        tuple(tuple(int(s) for s in t) for t in istrides),
        n,
    )
    fn = _get_indexed(
        len(tuple(self.shape)),
        len(ptrs),
        len(q),
        tuple(bpos),
        tuple(mapping),
        tuple(slots),
    )
    with torch_device_fn.device(grad_output.device):
        fn(grad_output, out, ptrs, meta, 0)
    return out


def _indexed_clear(out, self, indices):
    q, ptrs, bpos, mapping, slots, istrides = index_plan(self, indices, None)
    n = math.prod(q) if q else 1
    if n == 0 or self.numel() == 0:
        return out
    meta = (
        tuple(q),
        tuple(int(s) for s in self.shape),
        contiguous_strides(tuple(self.shape)),
        tuple(tuple(int(s) for s in t) for t in istrides),
        n,
    )
    fn = _get_indexed(
        len(tuple(self.shape)),
        len(ptrs),
        len(q),
        tuple(bpos),
        tuple(mapping),
        tuple(slots),
    )
    with torch_device_fn.device(out.device):
        fn(out, out, ptrs, meta, 1)
    return out


def _index_put_grads(grad_output, self, indices, values_shape, accumulate):
    indices = _device_indices(self, list(indices))
    if (
        len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
        and indices[0].dtype == torch.bool
        and tuple(indices[0].shape) == tuple(self.shape)
    ):
        return _bool_mask_grads(grad_output, self, indices[0], values_shape, accumulate)
    if accumulate:
        dx = grad_output
    else:
        dx = _klx_copy_tensor(grad_output)
    q, ptrs, bpos, mapping, slots, istrides = index_plan(self, indices, None)
    q_arg = tuple(q)
    dv = torch.empty(q_arg, dtype=grad_output.dtype, device=grad_output.device)
    n = math.prod(q) if q else 1
    if n and self.numel():
        R = len(tuple(self.shape))
        self_shape = tuple(int(s) for s in self.shape)
        istrides_arg = tuple(tuple(int(s) for s in t) for t in istrides)
        fn = _get_indexed(
            R,
            len(ptrs),
            len(q),
            tuple(bpos),
            tuple(mapping),
            tuple(slots),
        )
        with torch_device_fn.device(grad_output.device):
            if not accumulate and grad_output.is_contiguous():
                meta_f = (
                    q_arg,
                    self_shape,
                    tuple(grad_output.stride()),
                    istrides_arg,
                    n,
                )
                fn(grad_output, dx, ptrs, meta_f, 2, dv)
            else:
                if not accumulate:
                    meta_c = (
                        q_arg,
                        self_shape,
                        contiguous_strides(self_shape),
                        istrides_arg,
                        n,
                    )
                    fn(dx, dx, ptrs, meta_c, 1)
                meta_g = (
                    q_arg,
                    self_shape,
                    tuple(grad_output.stride()),
                    istrides_arg,
                    n,
                )
                fn(grad_output, dv, ptrs, meta_g, 0)
    dv = _reduce_values(dv, values_shape)
    return dx, dv


def unsafe_index_put_backward(grad_output, self, indices, values, accumulate=False):
    return _index_put_grads(grad_output, self, indices, values.shape, accumulate)


# ---------------------------------------------------------------------------
# Forward
# ---------------------------------------------------------------------------


def _target_layers(tensors, sizes):
    """Return occurrence layers when targets repeat, or None when unique.

    Rows in layer k hit pairwise distinct target elements, so a non-atomic
    scatter-add is safe for each layer in turn.
    """
    if not tensors:
        return None
    M = tensors[0].numel()
    if M <= 1:
        return None
    prod = 1
    for s in sizes:
        prod *= int(s)
    if prod > (1 << 62) or prod <= 0:
        return False
    try:
        key = np.zeros(M, dtype=np.int64)
        for t, s in zip(tensors, sizes):
            s = int(s)
            if s <= 0:
                return False
            a = t.detach().cpu().contiguous().reshape(-1).numpy()
            a = a.astype(np.int64, copy=False)
            a = (a + s) % s
            key = key * s + a
        order = np.argsort(key, kind="stable")
        sk = key[order]
        newgroup = np.empty(M, dtype=bool)
        newgroup[0] = True
        if M > 1:
            newgroup[1:] = sk[1:] != sk[:-1]
        starts = np.flatnonzero(newgroup)
        group_ids = np.cumsum(newgroup) - 1
        occ = np.arange(M, dtype=np.int64) - starts[group_ids]
        max_mult = int(occ.max()) + 1
        if max_mult <= 1:
            return None
        if max_mult > 8:
            return False
        layer = np.empty(M, dtype=np.int64)
        layer[order] = occ
        return [np.flatnonzero(layer == lv) for lv in range(max_mult)]
    except Exception:
        return False


def _unsafe_index_put_forward_impl(inp, indices, values, accumulate=False):
    indices = list(indices)
    if not indices:
        raise ValueError("At least one index tensor is required")
    indices = _device_indices(inp, indices)
    if values.device != inp.device:
        values = values.to(inp.device)
    fast = _try_bool_blend(inp, indices, values, accumulate)
    if fast is not None:
        return fast

    processed = []
    for idx in indices:
        if idx is None:
            processed.append(None)
        elif torch.is_tensor(idx) and idx.dtype in (torch.bool, torch.int8):
            import flag_gems

            fn = getattr(flag_gems, "nonzero", None)
            if fn is not None:
                coords = fn(idx, as_tuple=True)
            else:
                coords = idx.nonzero(as_tuple=True)
            processed.extend(coords)
        elif torch.is_tensor(idx):
            processed.append(idx)
        else:
            raise TypeError(
                "tensors used as indices must be long, int, byte or bool tensors"
            )
    indices = processed
    if len(indices) < inp.ndim:
        indices.extend([None] * (inp.ndim - len(indices)))
    if len(indices) > inp.ndim:
        raise IndexError("too many indices for tensor of dimension {}".format(inp.ndim))
    tensor_pos = [i for i, x in enumerate(indices) if x is not None]
    if not tensor_pos:
        raise ValueError("At least one non-None index tensor is required")
    tensor_indices = [indices[i] for i in tensor_pos]
    if len(tensor_indices) > 1:
        shapes = [tuple(t.shape) for t in tensor_indices]
        if any(sh != shapes[0] for sh in shapes[1:]):
            broadcasted = torch.broadcast_tensors(*tensor_indices)
            for pos, b in zip(tensor_pos, broadcasted):
                indices[pos] = b

    is_contiguous = (tensor_pos[-1] - tensor_pos[0] + 1) == len(tensor_pos)
    starts_with_none = indices[0] is None
    need_transpose = not is_contiguous or starts_with_none
    if need_transpose:
        perm_order = tensor_pos + [i for i, x in enumerate(indices) if x is None]
        inp_view = inp.permute(perm_order)
        final_indices = [indices[i] for i in tensor_pos] + [None] * (
            len(indices) - len(tensor_pos)
        )
    else:
        perm_order = None
        inp_view = inp
        final_indices = indices

    tensors = [x for x in final_indices if x is not None]
    broadcast_shape = list(tensors[0].shape)
    slice_shape = [inp_view.shape[i] for i, x in enumerate(final_indices) if x is None]
    target_shape = list(broadcast_shape) + list(slice_shape)
    if need_transpose and is_contiguous:
        num_before = tensor_pos[0]
        before_dims = slice_shape[:num_before]
        after_dims = slice_shape[num_before:]
        natural_shape = list(before_dims) + list(broadcast_shape) + list(after_dims)
        values = values.broadcast_to(tuple(natural_shape))
        B = len(before_dims)
        T = len(broadcast_shape)
        val_perm = (
            list(range(B, B + T)) + list(range(0, B)) + list(range(B + T, values.ndim))
        )
        values = values.permute(val_perm)
    else:
        values = values.broadcast_to(tuple(target_shape))

    out = inp.clone()
    out_view = out.permute(perm_order) if need_transpose else out

    M = tensors[0].numel()
    L = len(tensors)
    R = out_view.ndim
    Q = len(broadcast_shape)
    N = 1
    for j in range(L, R):
        N *= out_view.shape[j]
    if M == 0 or N == 0:
        return out
    if accumulate:
        if (
            N == 1
            and M <= 64
            and inp.is_contiguous()
            and tuple(inp_view.stride()) == tuple(out_view.stride())
        ):
            src_view = inp.permute(perm_order) if need_transpose else inp
            with torch_device_fn.device(inp.device):
                _get_pair(R, L, Q)(out_view, tensors, values, src_view)
            return out
        if N > 1:
            mode = 2
        else:
            layers = _target_layers(tensors, out_view.shape[:L])
            if layers is None:
                mode = 1
            elif layers is False:
                mode = 2
            else:
                with torch_device_fn.device(inp.device):
                    mapped = _get_mapped(R, L, Q)
                    for rows in layers:
                        row_ids = torch.tensor(
                            rows, dtype=torch.int32, device=inp.device
                        )
                        mapped(out_view, tensors, values, row_ids)
                return out
    else:
        if N > 1 and M * N >= (1 << 20) and out_view.is_contiguous():
            slice_dims = tuple(int(s) for s in out_view.shape[L:])
            last = slice_dims[-1] if slice_dims else 0
            vstrides = tuple(values.stride()[Q:])
            if (
                slice_dims
                and last > 0
                and (last & (last - 1)) == 0
                and last <= 4096
                and 4096 % last == 0
                and N % 4096 == 0
                and len(vstrides) == len(slice_dims)
                and all(s == 0 for s in vstrides[:-1])
                and vstrides[-1] == 1
            ):
                P = 1
                for sz in out_view.shape[:L]:
                    P *= int(sz)
                if 0 < P <= (1 << 20):
                    with torch_device_fn.device(inp.device):
                        _get_oc(R, L, Q)(out_view, tensors, values, P, N, last)
                    return out
        mode = 0
    with torch_device_fn.device(inp.device):
        _get_scatter(R, L, Q)(out_view, tensors, values, mode)
    return out


def _invoke(inputs, p):
    return _unsafe_index_put_forward_impl(
        inputs[0], p["indices"], inputs[1], p["accumulate"]
    )


def _vjp(grad, inputs, p):
    return _index_put_grads(
        grad, grad, p["indices"], p["values_shape"], p["accumulate"]
    )


def _prepare_index(inputs, p, slots):
    return None


def unsafe_index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_KUNLUNXIN UNSAFE_INDEX_PUT")
    return index_autograd(
        [inp, values],
        {
            "indices": indices,
            "accumulate": accumulate,
            "values_shape": tuple(values.shape),
        },
        _invoke,
        _prepare_index,
        _vjp,
        save_inputs=False,
    )


__all__ = ["unsafe_index_put", "unsafe_index_put_backward"]
