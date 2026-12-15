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
"""Kunlunxin (XPU) specialization of aten::_sparse_softmax_backward_data.

The native sparse kernel is unavailable on this backend and the generic
Triton implementation does not compile on XPU (runtime-bound loop inside the
coalescer, global atomics in the reduction, generic segmented scan).
This implementation keeps all sparse bookkeeping on device:

* row-major sparse keys are computed with a static-unrolled Triton kernel and
  sorted with the vendor dense sort kernel captured before ``use_gems``;
* boundary flags / compact group slots / unique coordinates are produced by
  small Triton kernels writing padded buffers (no data-dependent masks);
* duplicate coalescing and group sums use the vendor dense scatter-add kernel
  captured before ``use_gems`` (no hand-rolled atomics);
* the per-element backward formulas are Triton elementwise kernels, and the
  hybrid dense-last-dim reduction uses the vendor dense reduce captured before
  ``use_gems`` or a 1-D segmented scatter for other hybrid dims.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime

logger = logging.getLogger(__name__)

_BLOCK = 1024
_ELEM_BLOCK = 4096

# Capture the vendor dense kernels at import time (before any use_gems()/
# enable() override is installed on the device dispatch key).  They are used as
# dense primitives; call_boxed bypasses the dispatcher so the overrides do not
# re-enter.
_DISPATCH_KEY = runtime.device.dispatch_key
_KEYSET = torch._C.DispatchKeySet(getattr(torch._C.DispatchKey, _DISPATCH_KEY))


def _capture(op):
    try:
        return torch.library.get_kernel(op, _DISPATCH_KEY)
    except Exception:  # pragma: no cover - defensive fallback
        return None


_N_SORT = _capture(torch.ops.aten.sort.default)
_N_INDEX_SELECT = _capture(torch.ops.aten.index_select.default)
_N_SCATTER_ADD = _capture(torch.ops.aten.scatter_add_.default)
_N_SUM = _capture(torch.ops.aten.sum.dim_IntList)
_N_EQUAL = _capture(torch.ops.aten.equal.default)
_N_SEARCHSORTED = _capture(torch.ops.aten.searchsorted.Tensor)
_N_NONZERO = _capture(torch.ops.aten.nonzero.default)


def _native_sort(keys):
    return _N_SORT.call_boxed(_KEYSET, keys, -1, False)


def _native_index_select(src, dim, index):
    return _N_INDEX_SELECT.call_boxed(_KEYSET, src, dim, index)


def _native_scatter_add(dst, dim, index, src):
    return _N_SCATTER_ADD.call_boxed(_KEYSET, dst, dim, index, src)


def _native_sum_dim1(x):
    return _N_SUM.call_boxed(_KEYSET, x, [1], True)


def _native_equal(a, b):
    return bool(_N_EQUAL.call_boxed(_KEYSET, a, b))


def _native_searchsorted(seq, values):
    return _N_SEARCHSORTED.call_boxed(_KEYSET, seq, values)


def _native_nonzero(x):
    return _N_NONZERO.call_boxed(_KEYSET, x)


# ---------------------------------------------------------------------------
# Triton kernels
# ---------------------------------------------------------------------------


@triton.jit
def _zero_kernel(ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    z = tl.zeros([BLOCK], dtype=ptr.dtype.element_ty)
    tl.store(ptr + offs, z)


@triton.jit
def _keys_kernel(
    idx_ptr,
    keys_ptr,
    nnz,
    SD: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    safe = tl.minimum(offs, nnz - 1)
    kd = keys_ptr.dtype.element_ty
    k = tl.zeros([BLOCK], dtype=kd)
    for s in tl.static_range(SD):
        c = tl.load(idx_ptr + s * nnz + safe).to(kd)
        k += c * STRIDES[s]
    tl.store(keys_ptr + offs, k)


@triton.jit
def _boundary_kernel(
    keys_ptr,
    flags_ptr,
    btot_ptr,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    safe = tl.minimum(p, n - 1)
    key = tl.load(keys_ptr + safe)
    psafe = tl.maximum(tl.minimum(p - 1, n - 1), 0)
    prev = tl.load(keys_ptr + psafe)
    first = (p == 0) | (key != prev)
    f = tl.where((p < n) & first, 1, 0).to(tl.int32)
    tl.store(flags_ptr + p, f)
    tl.store(btot_ptr + pid, tl.sum(f, axis=0))


@triton.jit
def _boff_kernel(btot_ptr, boff_ptr, total_ptr, nb, NB: tl.constexpr):
    i = tl.arange(0, NB)
    m = i < nb
    safe = tl.minimum(i, nb - 1)
    v = tl.load(btot_ptr + safe)
    v = tl.where(m, v, 0)
    cs = tl.cumsum(v, axis=0)
    tl.store(boff_ptr + i, cs - v)
    tl.store(total_ptr, tl.sum(v, axis=0))


@triton.jit
def _slots_kernel(flags_ptr, boff_ptr, slots_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    f = tl.load(flags_ptr + p)
    cs = tl.cumsum(f, axis=0)
    off = tl.load(boff_ptr + pid)
    slots = (off + cs - 1).to(tl.int64)
    tl.store(slots_ptr + p, slots)


@triton.jit
def _gkey_contrib_kernel(
    keys_ptr,
    y_ptr,
    dy_ptr,
    gkey_ptr,
    contrib_ptr,
    n_elem,
    uo,
    D: tl.constexpr,
    STRIDE_K: tl.constexpr,
    SIZE_K: tl.constexpr,
    USE_I32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    row = offs // D
    off = offs - row * D
    key = tl.load(keys_ptr + tl.minimum(row, uo - 1)).to(tl.int64)
    span = STRIDE_K * SIZE_K
    if USE_I32:
        full32 = key.to(tl.int32) * D + off.to(tl.int32)
        gk32 = (full32 // span) * STRIDE_K + (full32 % STRIDE_K)
        gk = gk32.to(tl.int64)
    else:
        full = key * D + off
        gk = (full // span) * STRIDE_K + (full % STRIDE_K)
    y = tl.load(y_ptr + offs, mask=m, other=0.0)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0)
    tl.store(gkey_ptr + offs, gk, mask=m)
    tl.store(contrib_ptr + offs, dy * y, mask=m)


@triton.jit
def _apply_kernel(
    y_ptr,
    dy_ptr,
    s_ptr,
    out_ptr,
    n_elem,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    y = tl.load(y_ptr + offs, mask=m, other=0.0)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0)
    s = tl.load(s_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, y * (dy - s), mask=m)


@triton.jit
def _local_kernel(
    y_ptr,
    dy_ptr,
    out_ptr,
    n_elem,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    y = tl.load(y_ptr + offs, mask=m, other=0.0)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, y * (dy - dy * y), mask=m)


@triton.jit
def _mul_kernel(y_ptr, dy_ptr, out_ptr, n_elem, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    y = tl.load(y_ptr + offs, mask=m, other=0.0)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0)
    tl.store(out_ptr + offs, y * dy, mask=m)


@triton.jit
def _apply_row_kernel(
    y_ptr,
    dy_ptr,
    s_ptr,
    out_ptr,
    n_elem,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    row = offs // D
    y = tl.load(y_ptr + offs, mask=m, other=0.0)
    dy = tl.load(dy_ptr + offs, mask=m, other=0.0)
    s = tl.load(s_ptr + row, mask=m, other=0.0)
    tl.store(out_ptr + offs, y * (dy - s), mask=m)


@triton.jit
def _match_kernel(
    out_keys_ptr,
    grad_keys_ptr,
    pos_ptr,
    gmatch_ptr,
    uo,
    ug,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    m = p < uo
    needle = tl.load(out_keys_ptr + p, mask=m, other=0)
    pos = tl.load(pos_ptr + p, mask=m, other=0).to(tl.int64)
    in_range = pos < ug
    psafe = tl.maximum(tl.minimum(pos, ug - 1), 0)
    gv = tl.load(grad_keys_ptr + psafe)
    match = m & in_range & (gv == needle)
    gm = tl.where(match, pos, -1)
    tl.store(gmatch_ptr + p, gm, mask=m)


@triton.jit
def _gather_rows_kernel(
    gvals_ptr,
    gmatch_ptr,
    dy_ptr,
    n_elem,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    row = offs // D
    col = offs - row * D
    gm = tl.load(gmatch_ptr + tl.minimum(row, n_elem // D - 1))
    valid = gm >= 0
    gsafe = tl.where(valid, gm, 0)
    val = tl.load(gvals_ptr + gsafe * D + col, mask=m & valid, other=0.0)
    val = tl.where(valid, val, 0.0)
    tl.store(dy_ptr + offs, val, mask=m)


# ---------------------------------------------------------------------------
# host helpers
# ---------------------------------------------------------------------------


def _prod(xs):
    r = 1
    for x in xs:
        r *= int(x)
    return r


def _row_major_strides(size):
    strides = []
    stride = 1
    for extent in reversed([int(x) for x in size]):
        strides.append(stride)
        stride *= extent
    strides.reverse()
    return strides, stride


def _sparse_strides(size, sparse_dim):
    strides = []
    stride = 1
    for extent in reversed([int(x) for x in size[:sparse_dim]]):
        strides.append(stride)
        stride *= extent
    strides.reverse()
    return strides


def _pad_len(n, block=_BLOCK):
    return ((max(int(n), 1) + block - 1) // block) * block


def _zeros_flat(n, dtype, device, block=_ELEM_BLOCK):
    """Zeroed allocated prefix view (padded, unmasked Triton store)."""
    if n == 0:
        return torch.empty(0, dtype=dtype, device=device)
    pad = ((int(n) + block - 1) // block) * block
    buf = torch.empty(pad, dtype=dtype, device=device)
    _zero_kernel[(pad // block,)](buf, BLOCK=block)
    return buf[:n]


def _wrap_dim(dim, rank):
    if rank == 0:
        if dim == -1:
            return 0
        raise IndexError(
            "Dimension out of range (expected to be in range of [-1, 0], but got "
            f"{dim})"
        )
    original = dim
    if dim < 0:
        dim += rank
    if dim < 0 or dim >= rank:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            f"[-{rank}, {rank - 1}], but got {original})"
        )
    return dim


def _key_dtype(domain):
    return torch.int32 if domain <= (2**31 - 1) else torch.int64


def _compute_keys(idx, nnz, sparse_dim, sstrides, key_dtype, device):
    pad_n = _pad_len(nnz)
    keys_pad = torch.empty(pad_n, dtype=key_dtype, device=device)
    _keys_kernel[(pad_n // _BLOCK,)](
        idx,
        keys_pad,
        nnz,
        SD=sparse_dim,
        STRIDES=tuple(int(x) for x in sstrides),
        BLOCK=_BLOCK,
    )
    return keys_pad[:nnz]


def _group_boundaries(sorted_keys, nnz, device):
    pad_n = _pad_len(nnz)
    nb = pad_n // _BLOCK
    flags = torch.empty(pad_n, dtype=torch.int32, device=device)
    btot = torch.empty(nb, dtype=torch.int32, device=device)
    _boundary_kernel[(nb,)](sorted_keys, flags, btot, nnz, BLOCK=_BLOCK)
    NB = triton.next_power_of_2(nb)
    boff = torch.empty(NB, dtype=torch.int32, device=device)
    total = torch.empty(1, dtype=torch.int32, device=device)
    _boff_kernel[(1,)](btot, boff, total, nb, NB=NB)
    ngroups = int(total.item())
    slots = torch.empty(pad_n, dtype=torch.int64, device=device)
    _slots_kernel[(nb,)](flags, boff, slots, BLOCK=_BLOCK)
    return flags, slots, ngroups


def _compact_results(sorted_keys, perm, idx, flags, nnz, need_idx, n):
    starts = _native_nonzero(flags[:n]).reshape(-1)
    ukeys = _native_index_select(sorted_keys, 0, starts)
    if need_idx:
        orig = _native_index_select(perm, 0, starts)
        out_idx = _native_index_select(idx, 1, orig)
    else:
        out_idx = None
    return ukeys, out_idx


def _coalesce_arrays(
    idx,
    vals2d,
    nnz,
    sparse_dim,
    dense_names,
    sizes,
    sstrides,
    key_dtype,
    device,
    need_idx,
):
    """Coalesce one sparse COO operand (nnz > 0, sparse_dim > 0, uncoalesced)."""
    keys = _compute_keys(idx, nnz, sparse_dim, sstrides, key_dtype, device)
    sorted_keys, perm = _native_sort(keys)
    flags, slots, ngroups = _group_boundaries(sorted_keys, nnz, device)
    ukeys, out_idx = _compact_results(
        sorted_keys, perm, idx, flags, nnz, need_idx, nnz
    )
    sorted_vals = _native_index_select(vals2d, 0, perm)
    D = int(vals2d.shape[1])
    uvals = sorted_vals
    if ngroups != nnz:
        buf = _zeros_flat(ngroups * D, vals2d.dtype, device)
        uvals = buf.view(ngroups, D)
        if D == 1:
            _native_scatter_add(
                uvals.view(-1), 0, slots[:nnz], sorted_vals.view(-1)
            )
        else:
            sidx = slots[:nnz].view(nnz, 1).expand(nnz, D)
            _native_scatter_add(uvals, 0, sidx, sorted_vals)
    return ukeys, uvals, out_idx, ngroups


def _coalesce_shared(
    idx,
    o_vals2d,
    g_vals2d,
    nnz,
    sparse_dim,
    sizes,
    sstrides,
    key_dtype,
    device,
):
    """Coalesce two operands with identical raw indices using one sort."""
    keys = _compute_keys(idx, nnz, sparse_dim, sstrides, key_dtype, device)
    sorted_keys, perm = _native_sort(keys)
    flags, slots, ngroups = _group_boundaries(sorted_keys, nnz, device)
    ukeys, out_idx = _compact_results(
        sorted_keys, perm, idx, flags, nnz, True, nnz
    )
    sorted_o = _native_index_select(o_vals2d, 0, perm)
    sorted_g = _native_index_select(g_vals2d, 0, perm)
    D = int(o_vals2d.shape[1])
    if ngroups == nnz:
        uov = sorted_o
        ugv = sorted_g
    else:
        buf = _zeros_flat(2 * ngroups * D, o_vals2d.dtype, device)
        uov = buf[: ngroups * D].view(ngroups, D)
        ugv = buf[ngroups * D : 2 * ngroups * D].view(ngroups, D)
        if D == 1:
            _native_scatter_add(
                uov.view(-1), 0, slots[:nnz], sorted_o.view(-1)
            )
            _native_scatter_add(
                ugv.view(-1),
                0,
                slots[:nnz],
                sorted_g.view(-1),
            )
        else:
            sidx = slots[:nnz].view(nnz, 1).expand(nnz, D)
            _native_scatter_add(uov, 0, sidx, sorted_o)
            _native_scatter_add(ugv, 0, sidx, sorted_g)
    return ukeys, uov, ugv, out_idx, ngroups


def _sd0_coalesce(vals2d, nnz, device):
    D = int(vals2d.shape[1])
    if nnz == 1:
        return vals2d
    buf = _zeros_flat(D, vals2d.dtype, device)
    uv = buf.view(1, D)
    z = _zeros_flat(nnz, torch.int64, device)
    if D == 1:
        _native_scatter_add(uv.view(-1), 0, z, vals2d.view(-1))
    else:
        sidx = z.view(nnz, 1).expand(nnz, D)
        _native_scatter_add(uv, 0, sidx, vals2d)
    return uv


def _join_grad_dy(
    o_keys,
    uo,
    g_keys,
    ug,
    g_vals2d,
    D,
    device,
):
    """Return dy rows (uo, D): grad rows matched by sparse key, zero if absent."""
    if uo == 0:
        return torch.empty((0, D), dtype=g_vals2d.dtype, device=device)
    if ug == 0:
        return _zeros_flat(uo * D, g_vals2d.dtype, device).view(uo, D)
    if uo == ug and _native_equal(o_keys, g_keys):
        return g_vals2d
    pos = _native_searchsorted(g_keys, o_keys)
    pad_u = _pad_len(uo)
    gm_pad = torch.empty(pad_u, dtype=torch.int64, device=device)
    _match_kernel[(pad_u // _BLOCK,)](
        o_keys, g_keys, pos, gm_pad, uo, ug, BLOCK=_BLOCK
    )
    n_elem = uo * D
    dy_flat = torch.empty(n_elem, dtype=g_vals2d.dtype, device=device)
    _gather_rows_kernel[((n_elem + _ELEM_BLOCK - 1) // _ELEM_BLOCK,)](
        g_vals2d, gm_pad, dy_flat, n_elem, D=D, BLOCK=_ELEM_BLOCK
    )
    return dy_flat.view(uo, D)


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------


def _sparse_softmax_backward_data(grad_output, output, dim, self, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_SOFTMAX_BACKWARD_DATA")
    if not torch.is_tensor(grad_output) or not grad_output.is_sparse:
        raise NotImplementedError(
            "Could not run 'aten::_sparse_softmax_backward_data' with arguments "
            "from the 'CUDA' backend: only SparseCUDA / SparseCPU kernels are "
            "registered for this operator"
        )
    if not torch.is_tensor(output) or not output.is_sparse:
        raise NotImplementedError(
            "Could not run 'aten::_sparse_softmax_backward_data' with arguments "
            "from the 'CUDA' backend: only SparseCUDA / SparseCPU kernels are "
            "registered for this operator"
        )
    if grad_output.size() != output.size():
        raise RuntimeError(
            "Expected tensor for argument #1 'grad' to have same size as tensor "
            "for argument #2 'output'; but "
            f"{list(grad_output.size())} does not equal {list(output.size())}"
        )
    sparse_dim = grad_output.sparse_dim()
    if sparse_dim != output.sparse_dim():
        raise RuntimeError("grad and output sparse dimensions must be equal")

    dtype = grad_output.dtype
    if dtype not in (torch.float32, torch.float64):
        raise RuntimeError(
            '"softmax_backward" not implemented for '
            f"'{str(dtype).split('.')[-1].capitalize()}'"
        )

    size = tuple(int(x) for x in grad_output.size())
    rank = len(size)
    k = _wrap_dim(int(dim), rank)
    original_negative = int(dim) < 0

    dense_shape = size[sparse_dim:]
    D = _prod(dense_shape)
    device = grad_output.device
    sd = sparse_dim

    def _finish(values, idx_t, ng):
        if sd == 0:
            idx_t = torch.empty((0, ng), dtype=torch.int64, device=device)
        res = torch.sparse_coo_tensor(
            idx_t,
            values,
            size,
            dtype=dtype,
            device=device,
        )
        res._coalesced_(True)
        if out is not None:
            out.copy_(res)
            return out
        return res

    # Zero-sized dense block: the native op returns an empty stored support.
    if D == 0:
        idx_t = torch.empty((sd, 0), dtype=torch.int64, device=device)
        vals = torch.empty((0,) + dense_shape, dtype=dtype, device=device)
        return _finish(vals, idx_t, 0)

    nnz_o = int(output._nnz())
    nnz_g = int(grad_output._nnz())

    if nnz_o == 0:
        idx_t = torch.empty((sd, 0), dtype=torch.int64, device=device)
        vals = torch.empty((0,) + dense_shape, dtype=dtype, device=device)
        return _finish(vals, idx_t, 0)

    o_idx = output._indices()
    g_idx = grad_output._indices()
    o_vals = output._values()
    g_vals = grad_output._values()
    o_vals2d = o_vals.reshape(nnz_o, D)
    g_vals2d = g_vals.reshape(nnz_g, D)

    strides, _ = _row_major_strides(size)
    sstrides = _sparse_strides(size, sd)
    if sd > 0:
        domain = _prod(size[:sd])
    else:
        domain = 1
    key_dtype = _key_dtype(domain)

    raw_equal = False
    if o_idx.shape == g_idx.shape:
        if sd == 0:
            raw_equal = nnz_o == nnz_g
        else:
            raw_equal = _native_equal(g_idx, o_idx)

    o_coalesced = bool(output.is_coalesced())
    g_coalesced = bool(grad_output.is_coalesced())

    if raw_equal and (o_coalesced or g_coalesced) and sd > 0:
        # Raw indices are a valid coalesced support: no sorting/duplication.
        keys = _compute_keys(o_idx, nnz_o, sd, sstrides, key_dtype, device)
        uo = nnz_o
        o_keys = keys
        y_vals = o_vals2d
        dy_vals = g_vals2d
        out_idx = o_idx
    elif raw_equal:
        if sd == 0:
            o_keys = torch.zeros(1, dtype=key_dtype, device=device)
            uo = 1
            y_vals = _sd0_coalesce(o_vals2d, nnz_o, device)
            dy_vals = _sd0_coalesce(g_vals2d, nnz_g, device)
            out_idx = None
        else:
            o_keys, y_vals, dy_vals, out_idx, uo = _coalesce_shared(
                o_idx,
                o_vals2d,
                g_vals2d,
                nnz_o,
                sd,
                size,
                sstrides,
                key_dtype,
                device,
            )
    else:
        if sd == 0:
            o_keys = torch.zeros(1, dtype=key_dtype, device=device)
            uo = 1
            y_vals = _sd0_coalesce(o_vals2d, nnz_o, device)
            g_keys = torch.zeros(1, dtype=key_dtype, device=device)
            ug = 1
            g_uniq = _sd0_coalesce(g_vals2d, nnz_g, device)
            out_idx = None
            dy_vals = _join_grad_dy(
                o_keys, uo, g_keys, ug, g_uniq, D, device
            )
        else:
            o_keys, y_vals, out_idx, uo = _coalesce_arrays(
                o_idx,
                o_vals2d,
                nnz_o,
                sd,
                dense_shape,
                size,
                sstrides,
                key_dtype,
                device,
                need_idx=True,
            )
            if nnz_g == 0:
                g_keys = torch.empty(0, dtype=key_dtype, device=device)
                g_uniq = torch.empty((0, D), dtype=dtype, device=device)
                ug = 0
            else:
                g_keys, g_uniq, _, ug = _coalesce_arrays(
                    g_idx,
                    g_vals2d,
                    nnz_g,
                    sd,
                    dense_shape,
                    size,
                    sstrides,
                    key_dtype,
                    device,
                    need_idx=False,
                )
            dy_vals = _join_grad_dy(
                o_keys, uo, g_keys, ug, g_uniq, D, device
            )

    # ensure contiguous views for the elementwise kernels
    y_flat = y_vals.reshape(-1)
    dy_flat = dy_vals.reshape(-1)
    n_elem = uo * D

    if original_negative:
        out_flat = torch.empty(n_elem, dtype=dtype, device=device)
        _local_kernel[((n_elem + _ELEM_BLOCK - 1) // _ELEM_BLOCK,)](
            y_flat, dy_flat, out_flat, n_elem, BLOCK=_ELEM_BLOCK
        )
        out_vals = out_flat.view(uo, D)
    else:
        dense_rank = rank - sd
        if k >= sd and dense_rank == 1:
            # whole dense block is one reduction group per coalesced entry
            prod_flat = torch.empty(n_elem, dtype=dtype, device=device)
            _mul_kernel[((n_elem + _ELEM_BLOCK - 1) // _ELEM_BLOCK,)](
                y_flat, dy_flat, prod_flat, n_elem, BLOCK=_ELEM_BLOCK
            )
            prod2d = prod_flat.view(uo, D)
            s = _native_sum_dim1(prod2d)
            s_flat = s.reshape(-1)
            out_flat = torch.empty(n_elem, dtype=dtype, device=device)
            _apply_row_kernel[((n_elem + _ELEM_BLOCK - 1) // _ELEM_BLOCK,)](
                y_flat,
                dy_flat,
                s_flat,
                out_flat,
                n_elem,
                D=D,
                BLOCK=_ELEM_BLOCK,
            )
            out_vals = out_flat.view(uo, D)
        else:
            stride_k = strides[k]
            size_k = int(size[k])
            total_numel = 1
            for x in size:
                total_numel *= x
            group_domain = max(1, total_numel // size_k)
            gkey_flat = torch.empty(n_elem, dtype=torch.int64, device=device)
            contrib_flat = torch.empty(n_elem, dtype=dtype, device=device)
            _gkey_contrib_kernel[((n_elem + _ELEM_BLOCK - 1) // _ELEM_BLOCK,)](
                o_keys,
                y_flat,
                dy_flat,
                gkey_flat,
                contrib_flat,
                n_elem,
                uo,
                D=D,
                STRIDE_K=stride_k,
                SIZE_K=size_k,
                USE_I32=total_numel < (2**31 - 1),
                BLOCK=_ELEM_BLOCK,
            )
            gsum = _zeros_flat(group_domain, dtype, device)
            _native_scatter_add(gsum, 0, gkey_flat, contrib_flat)
            s_flat = _native_index_select(gsum, 0, gkey_flat)
            out_flat = torch.empty(n_elem, dtype=dtype, device=device)
            _apply_kernel[((n_elem + _ELEM_BLOCK - 1) // _ELEM_BLOCK,)](
                y_flat, dy_flat, s_flat, out_flat, n_elem, BLOCK=_ELEM_BLOCK
            )
            out_vals = out_flat.view(uo, D)

    out_vals = out_vals.reshape((uo,) + dense_shape)
    if out_idx is None:
        out_idx = torch.empty((sd, uo), dtype=torch.int64, device=device)
    return _finish(out_vals, out_idx, uo)


def _sparse_softmax_backward_data_out(grad_output, output, dim, self, *, out):
    """``aten::_sparse_softmax_backward_data.out`` overload."""
    return _sparse_softmax_backward_data(grad_output, output, dim, self, out=out)
