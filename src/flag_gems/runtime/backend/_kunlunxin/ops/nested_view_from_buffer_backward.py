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

"""Kunlunxin implementation of ``_nested_view_from_buffer_backward``.

The generic implementation builds the per-component packed-start table inside
the Triton kernel (``tl.cumsum``) and then searches it per element.  On the XPU
Triton backend any ``tl.cumsum`` in a program corrupts the *later* vector
lanes of the same program: the table stores are still correct, but a plain
vector copy that follows only writes the first 32 lanes of every block
(``tests/test_nested_view_from_buffer_backward.py`` case1: 256/8000 elements
correct).  This backend therefore never builds the plan on the device: the
metadata is host-resident in practice (the native forward op consumes
``sizes``/``strides``/``offsets`` through CPU pointers), so the packed starts
and the layout flags are derived on the host and the kernels are chosen
without any runtime scalar branch or per-element search.

Three branch-free kernels cover the layouts:

* packed layout (contiguous components tiling the buffer) - one vector copy;
* contiguous components with gaps - one block per component tile;
* arbitrary strided components - same tiling plus a row-major index decode.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Element tile of the packed-copy kernel (in copied elements).  Swept on the
# XPU backend over the benchmark shapes: 16384 is the best or tied-best tile
# from 256K to 4M elements; larger tiles add no bandwidth.
_COPY_BLOCK = 16384
# Element tile of the per-component scatter kernels.  The benchmark payloads
# have power-of-two components, so 8192 keeps one to a few tiles per component
# while staying inside the XPU timer limits.
_SCATTER_BLOCK = 8192
# Scalar-component kernel tile (each program writes up to this many 0-D views).
_SCALAR_BLOCK = 1024
# Below this many component metadata entries the packed-start table is built in
# Python (about 2 us for a two-component table) instead of with a chain of
# small tensor ops (about 20 us of dispatch overhead).
_PY_PLAN_MAX_ENTRIES = 256

# Pure bit copies run faster in wider integer lanes on XPU (a 16-bit payload
# copied as int32 was 1.7x faster than the typed copy on the 4M element case).
_BIT_VIEW = {
    torch.float16: torch.int32,
    torch.bfloat16: torch.int32,
    torch.float32: torch.int64,
}

_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


@triton.jit
def _copy_prefix_kernel(
    src_ptr,
    dst_ptr,
    count,
    BLOCK: tl.constexpr,
    IDX64: tl.constexpr,
):
    """dst[i] = src[i] for i < count.

    One single predicate drives both the load and the store: the XPU backend
    drops one predicate when a kernel derives more than one mask, so a buffer
    tail is zero-initialised by the caller instead of being written here.
    """
    pid = tl.program_id(0)
    if IDX64:
        i = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < count
    v = tl.load(src_ptr + i, mask=m, other=0)
    tl.store(dst_ptr + i, v, mask=m)


@triton.jit
def _scatter_contig_kernel(
    src_ptr,
    dst_ptr,
    starts_ptr,
    offsets_ptr,
    nb,
    BLOCK: tl.constexpr,
    IDX64: tl.constexpr,
):
    """Copy every component's packed chunk into its contiguous buffer view.

    Program ``pid`` owns tile ``b`` of component ``c = pid // nb``.  ``starts``
    holds the exclusive packed prefix (``C + 1`` entries).
    """
    pid = tl.program_id(0)
    c = pid // nb
    b = pid - c * nb
    if IDX64:
        jj = b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        start = tl.load(starts_ptr + c)
        end = tl.load(starts_ptr + c + 1)
        off = tl.load(offsets_ptr + c)
    else:
        jj = b * BLOCK + tl.arange(0, BLOCK)
        start = tl.load(starts_ptr + c).to(tl.int32)
        end = tl.load(starts_ptr + c + 1).to(tl.int32)
        off = tl.load(offsets_ptr + c).to(tl.int32)
    m = jj < (end - start)
    v = tl.load(src_ptr + start + jj, mask=m, other=0)
    tl.store(dst_ptr + off + jj, v, mask=m)


@triton.jit
def _scalar_scatter_kernel(
    src_ptr,
    dst_ptr,
    offsets_ptr,
    count,
    BLOCK: tl.constexpr,
):
    """Write packed scalar gradients ``src[c]`` to ``dst[offsets[c]]``.

    0-D components (``D == 0``) have one element per component at the storage
    offset of that component.  The single predicate drives both the load and
    the store, as required by the XPU backend.
    """
    pid = tl.program_id(0)
    c = pid * BLOCK + tl.arange(0, BLOCK)
    m = c < count
    off = tl.load(offsets_ptr + c, mask=m, other=0)
    v = tl.load(src_ptr + c, mask=m, other=0)
    tl.store(dst_ptr + off, v, mask=m)


@triton.jit
def _scatter_strided_kernel(
    src_ptr,
    dst_ptr,
    starts_ptr,
    offsets_ptr,
    sizes_ptr,
    strides_ptr,
    nb,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    IDX64: tl.constexpr,
):
    """Copy chunk ``c`` into ``as_strided(sizes[c], strides[c], offsets[c])``.

    The row-major decode runs on scalars broadcast from component ``c``'s
    metadata row, so there is no per-element gather and no runtime branch.
    """
    pid = tl.program_id(0)
    c = pid // nb
    b = pid - c * nb
    if IDX64:
        jj = b.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        start = tl.load(starts_ptr + c)
        end = tl.load(starts_ptr + c + 1)
        pos = tl.load(offsets_ptr + c)
    else:
        jj = b * BLOCK + tl.arange(0, BLOCK)
        start = tl.load(starts_ptr + c).to(tl.int32)
        end = tl.load(starts_ptr + c + 1).to(tl.int32)
        pos = tl.load(offsets_ptr + c).to(tl.int32)
    tmp = jj
    for d in tl.static_range(D):
        k = D - 1 - d
        if IDX64:
            sz = tl.load(sizes_ptr + c * D + k)
            st = tl.load(strides_ptr + c * D + k)
        else:
            sz = tl.load(sizes_ptr + c * D + k).to(tl.int32)
            st = tl.load(strides_ptr + c * D + k).to(tl.int32)
        # A zero-sized component is fully masked out; avoid a division by zero
        # while its lanes are still decoded.
        sz = tl.where(sz > 0, sz, 1)
        r = tmp % sz
        tmp = tmp // sz
        pos = pos + r * st
    m = jj < (end - start)
    v = tl.load(src_ptr + start + jj, mask=m, other=0)
    tl.store(dst_ptr + pos, v, mask=m)


def _metadata_cpu(t):
    """Return ``t`` as a contiguous int64 CPU tensor (the native op's contract)."""
    if t.device.type != "cpu":
        t = t.detach().to("cpu")
    if t.dtype != torch.int64:
        t = t.to(torch.int64)
    return t.contiguous()


def _plan_python(sizes, strides, offsets, D):
    """Host plan for a small component count (plain Python, no dispatch)."""
    sizes_l = sizes.tolist()
    strides_l = strides.tolist()
    offsets_l = offsets.tolist()
    C = len(sizes_l)
    starts = []
    numels = []
    total = 0
    for c in range(C):
        numel = 1
        for s in sizes_l[c]:
            numel *= int(s)
        starts.append(total)
        numels.append(numel)
        total += numel
    all_contig = True
    for c in range(C):
        if numels[c] == 0:
            continue
        exp = 1
        for k in range(D - 1, -1, -1):
            if int(strides_l[c][k]) != exp:
                all_contig = False
                break
            exp *= int(sizes_l[c][k])
        if not all_contig:
            break
    identity = all_contig and all(int(offsets_l[c]) == starts[c] for c in range(C))
    return starts, numels, total, all_contig, identity


def _plan_torch(sizes, strides, offsets, D):
    """Host plan for a large component count (vectorized small tensor ops)."""
    numels = sizes.prod(dim=1)
    starts = numels.cumsum(0) - numels
    total = int(numels.sum())
    live = numels > 0
    all_contig = True
    suffix = torch.ones(sizes.shape[0], dtype=torch.int64)
    for k in range(D - 1, -1, -1):
        if not bool(((strides[:, k] == suffix) | ~live).all()):
            all_contig = False
            break
        suffix = suffix * sizes[:, k]
    identity = all_contig and bool((offsets == starts).all())
    return starts, numels, total, all_contig, identity


def _plan(nested_size, nested_strides, offsets, D):
    sizes = _metadata_cpu(nested_size)
    strides = _metadata_cpu(nested_strides)
    offs = _metadata_cpu(offsets)
    C = sizes.shape[0]
    if C * D <= _PY_PLAN_MAX_ENTRIES:
        return _plan_python(sizes, strides, offs, D) + (sizes, strides, offs)
    return _plan_torch(sizes, strides, offs, D) + (sizes, strides, offs)


def _view_as_bits(tensor, dtype):
    """Bit-view a contiguous tensor into wider integer lanes, if possible."""
    wide = _BIT_VIEW.get(dtype)
    if wide is None or not tensor.is_contiguous():
        return None
    try:
        return tensor.view(wide)
    except RuntimeError:
        return None


def nested_view_from_buffer_backward(
    grad_output: torch.Tensor,
    self_: torch.Tensor,
    nested_size: torch.Tensor,
    nested_strides: torch.Tensor,
    offsets: torch.Tensor,
):
    """Restore the flat buffer's gradient from packed component gradients.

    Backward of ``aten::_nested_view_from_buffer``.  Component ``c`` occupies
    packed gradient elements ``[starts[c], starts[c] + numel_c)`` and views the
    buffer at ``(sizes[c], strides[c], offsets[c])``; buffer positions that no
    component covers keep a zero gradient.
    """
    logger.debug("GEMS_KUNLUNXIN NESTED_VIEW_FROM_BUFFER_BACKWARD")

    if grad_output.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"unsupported dtype for _nested_view_from_buffer_backward: "
            f"{grad_output.dtype}"
        )

    C = int(nested_size.shape[0])
    D = int(nested_size.shape[1])
    total = int(grad_output.numel())
    if C <= 0 or total <= 0:
        return torch.zeros(self_.shape, dtype=self_.dtype, device=self_.device)
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()

    device = self_.device
    n = int(self_.numel())
    if n <= 0:
        return torch.zeros(self_.shape, dtype=self_.dtype, device=device)

    # 0-D components: every component is a scalar view at offsets[c], so its
    # single packed gradient element belongs directly at that offset.  This is
    # a live layout, distinct from the empty (C == 0) input handled above.
    if D == 0:
        out = torch.zeros(self_.shape, dtype=self_.dtype, device=device)
        dst = out.view(-1)
        count = min(C, total)
        offs_dev = _metadata_cpu(offsets).to(device, non_blocking=True)
        grid = (max(1, triton.cdiv(count, _SCALAR_BLOCK)),)
        _scalar_scatter_kernel[grid](
            grad_output,
            dst,
            offs_dev,
            count,
            BLOCK=_SCALAR_BLOCK,
            num_warps=4,
        )
        return out

    starts, numels, plan_total, all_contig, identity, sizes, strides, offs = _plan(
        nested_size, nested_strides, offsets, D
    )

    idx64 = max(total, n) >= 2**31 - 1

    # Fully packed layout: the restore is one vector copy into the buffer; a
    # buffer tail past the packed gradient stays at its zero initialisation.
    if identity:
        if n == total:
            out = torch.empty(self_.shape, dtype=self_.dtype, device=device)
            dst = out.view(-1)
            same_dtype = grad_output.dtype == self_.dtype
            if same_dtype:
                src = _view_as_bits(grad_output, grad_output.dtype)
                dstv = _view_as_bits(dst, grad_output.dtype)
                if src is not None and dstv is not None:
                    nv = int(src.numel())
                    grid = (max(1, triton.cdiv(nv, _COPY_BLOCK)),)
                    _copy_prefix_kernel[grid](
                        src,
                        dstv,
                        nv,
                        BLOCK=_COPY_BLOCK,
                        IDX64=nv >= 2**31 - 1,
                        num_warps=4,
                    )
                    return out
            grid = (max(1, triton.cdiv(n, _COPY_BLOCK)),)
            _copy_prefix_kernel[grid](
                grad_output,
                dst,
                total,
                BLOCK=_COPY_BLOCK,
                IDX64=idx64,
                num_warps=4,
            )
            return out
        out = torch.zeros(self_.shape, dtype=self_.dtype, device=device)
        dst = out.view(-1)
        grid = (max(1, triton.cdiv(total, _COPY_BLOCK)),)
        _copy_prefix_kernel[grid](
            grad_output,
            dst,
            total,
            BLOCK=_COPY_BLOCK,
            IDX64=idx64,
            num_warps=4,
        )
        return out

    max_numel = max(numels) if isinstance(numels, list) else int(numels.max())
    if plan_total <= 0 or max_numel <= 0:
        return torch.zeros(self_.shape, dtype=self_.dtype, device=device)

    # Components cover only part of the buffer (gaps) or use strided views;
    # zero first so uncovered buffer positions keep a zero gradient.
    out = torch.zeros(self_.shape, dtype=self_.dtype, device=device)
    dst = out.view(-1)
    nb = triton.cdiv(max_numel, _SCATTER_BLOCK)
    if isinstance(starts, list):
        starts_t = torch.tensor(starts + [plan_total], dtype=torch.int64)
    else:
        starts_t = torch.tensor(starts.tolist() + [plan_total], dtype=torch.int64)
    starts_dev = starts_t.to(device, non_blocking=True)
    offs_dev = offs.to(device, non_blocking=True)
    grid = (C * nb,)
    if all_contig:
        _scatter_contig_kernel[grid](
            grad_output,
            dst,
            starts_dev,
            offs_dev,
            nb,
            BLOCK=_SCATTER_BLOCK,
            IDX64=idx64,
            num_warps=4,
        )
    else:
        sizes_dev = sizes.to(device, non_blocking=True)
        strides_dev = strides.to(device, non_blocking=True)
        _scatter_strided_kernel[grid](
            grad_output,
            dst,
            starts_dev,
            offs_dev,
            sizes_dev,
            strides_dev,
            nb,
            D=D,
            BLOCK=_SCATTER_BLOCK,
            IDX64=idx64,
            num_warps=4,
        )
    return out


def _nested_view_from_buffer_backward(
    grad_output: torch.Tensor,
    self_: torch.Tensor,
    nested_size: torch.Tensor,
    nested_strides: torch.Tensor,
    offsets: torch.Tensor,
):
    warnings.warn(
        "_nested_view_from_buffer_backward is deprecated and will be removed in a future release; "
        "use nested_view_from_buffer_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return nested_view_from_buffer_backward(
        grad_output, self_, nested_size, nested_strides, offsets
    )


__all__ = ["_nested_view_from_buffer_backward", "nested_view_from_buffer_backward"]
