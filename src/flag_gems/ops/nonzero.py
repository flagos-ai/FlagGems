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

import functools
import importlib.util
import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.copy import _copy_to_bool_kernel
from flag_gems.ops.cumsum import cumsum
from flag_gems.ops.logical_or import logical_or_func
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic

logger = logging.getLogger(__name__)


@triton.jit
def nonzero_kernel(
    mask, prefix, out, n, shape, ndim: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    # The C++ launcher passes a device shape pointer and a row-major output.
    idx = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    live = idx < n
    selected = tl.load(mask + idx, live, other=0) != 0
    row = tl.load(prefix + idx, live, other=0) - 1
    remaining = idx
    for axis in tl.static_range(ndim - 1, -1, -1):
        size = tl.load(shape + axis)
        tl.store(out + row * ndim + axis, remaining % size, live & selected)
        remaining = remaining // size


@functools.lru_cache(maxsize=32)
def _nonzero_kernel(rank):
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry, triton_lang_extension as ext")
    args = ["n", "count"] + [f"size{d}" for d in range(rank)]
    code.writeline("@libentry()")
    code.writeline(f"@triton.jit(do_not_specialize={args!r})")
    signature = (
        ["mask", "prefix", "out"]
        + [f"{p}: tl.int64" for p in args]
        + ["BLOCK: tl.constexpr"]
    )
    code.writeline(f"def kernel({', '.join(signature)}):")
    with code.indent():
        code.writeline("start = tl.program_id(0).to(tl.int64) * BLOCK")
        code.writeline("step = tl.num_programs(0).to(tl.int64) * BLOCK")
        code.writeline("for offset in range(start, n, step):")
        with code.indent():
            code.writeline("i = offset + tl.arange(0, BLOCK).to(tl.int64)")
            code.writeline("valid = i < n")
            # Some backends load torch.bool storage as an integer.
            code.writeline("selected = tl.load(mask + i, valid, 0) != 0")
            code.writeline("row = tl.load(prefix + i, valid, 0) - 1")
            code.writeline("rem = i")
            for d in reversed(range(rank)):
                code.writeline(f"coord = rem % size{d}")
                code.writeline(f"rem = rem // size{d}")
                code.writeline(
                    f"tl.store(out + row + ext.column_offset(count, {d}), coord, valid & selected)"
                )
    path = code_cache_dir() / f"nonzero_column_major_{rank}.py"
    write_atomic(path, code.getvalue())
    spec = importlib.util.spec_from_file_location(f"nonzero_column_major_{rank}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


@triton.jit
def _nonzero_count(
    X, Counts, N, STRIDE: tl.constexpr, WIDE: tl.constexpr, B: tl.constexpr
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * B + tl.arange(0, B)
    present = tl.load(X + pos * STRIDE, pos < N, 0) != 0
    tl.store(Counts + pid, tl.sum(present.to(tl.int32), 0))


@triton.jit
def _nonzero_write(
    X,
    Counts,
    Out,
    N,
    NNZ,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    WIDE: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * B + tl.arange(0, B)
    present = tl.load(X + pos * STRIDE, pos < N, 0) != 0
    base = tl.load(Counts + pid - 1, pid > 0, 0)
    rank = base + tl.cumsum(present.to(tl.int32), 0) - 1
    if WIDE or len(SHAPE) > 1:
        rank = rank.to(tl.int64)
    remaining = pos
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = remaining % SHAPE[dim]
        remaining //= SHAPE[dim]
        tl.store(Out + ext.column_offset(NNZ, dim) + rank, coordinate, present)


def _nonzero_dense(inp, n, rank):
    stride = inp.stride(0) if rank == 1 else 1
    wide = max(n, n * stride) >= 2**31
    # A single program counts a small input. Larger inputs use 1024 per tile.
    block = triton.next_power_of_2(n) if n <= 4096 else 1024
    tiles = triton.cdiv(n, block)
    counts = torch.empty(tiles, dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        _nonzero_count[(tiles,)](inp, counts, n, stride, wide, block, num_warps=4)
        if tiles > 1:
            counts = cumsum(counts, 0, dtype=torch.int64 if wide else torch.int32)
        nnz = counts[-1].item()
        # Match ATen's column-major strides and exact output allocation.
        out = torch.empty_strided(
            (nnz, rank), (1, nnz), dtype=torch.int64, device=inp.device
        )
        if rank and nnz:
            _nonzero_write[(tiles,)](
                inp,
                counts,
                out,
                n,
                nnz,
                tuple(inp.shape),
                stride,
                wide,
                block,
                num_warps=4,
            )
    return out


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS NONZERO")

    # NumPy/as_tuple treats a scalar as a one-element vector.
    if as_tuple and inp.ndim == 0:
        inp = inp.reshape(1)
    rank, n = inp.ndim, inp.numel()
    if n == 0:
        out = torch.empty_strided(
            (0, rank), (1, 0), dtype=torch.int64, device=inp.device
        )
    elif (
        runtime.device.vendor_name == "nvidia"
        and (rank <= 1 or inp.is_contiguous())
        and inp.dtype
        in (
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        )
    ):
        out = _nonzero_dense(inp, n, rank)
    else:
        predicate = torch.empty(inp.shape, dtype=torch.bool, device=inp.device)
        # Negation and conjugation cannot change the zero predicate. Clear
        # the metadata before viewing complex storage as real/imaginary pairs.
        if inp.is_neg():
            inp = inp._neg_view()
        if inp.is_complex():
            parts = torch.view_as_real(inp.conj() if inp.is_conj() else inp)
            logical_or_func(parts.select(-1, 0), parts.select(-1, 1), out0=predicate)
        else:
            _copy_to_bool_kernel(inp, out0=predicate)
        predicate = predicate.view(-1)
        prefix = cumsum(predicate, dim=0, dtype=torch.int64)
        # This is the dynamic-output API. Exact allocation avoids retaining an
        # N*rank capacity view; the shape readback is also present in ATen.
        count = int(prefix[-1].item())
        out = torch.empty_strided(
            (count, rank), (1, count), dtype=torch.int64, device=inp.device
        )
        if count and rank:
            with torch_device_fn.device(inp.device):
                _nonzero_kernel(rank)[(min(triton.cdiv(n, 256), 65535),)](
                    predicate, prefix, out, n, count, *inp.shape, BLOCK=256
                )
    return out.unbind(1) if as_tuple else out
