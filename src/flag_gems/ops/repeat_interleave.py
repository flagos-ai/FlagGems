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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import IndentedBuffer, write_atomic
from flag_gems.utils.indexing_kernels import copy_strided

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(debug=True, do_not_specialize=["count", "total"])
def _validate_repeats(repeats, prefix, count, total, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = i < count
    value = tl.load(repeats + i, active, 0)
    tl.device_assert((~active) | (value >= 0), "repeats must be non-negative")
    actual = tl.load(prefix + count - 1)
    tl.device_assert(
        actual == total, "repeat_interleave output_size does not match repeats"
    )


@functools.lru_cache(maxsize=128)
def _repeat_kernel(rank, dim, kind):
    code = IndentedBuffer()
    code.writeline("import triton")
    code.writeline("import triton.language as tl")
    code.writeline("from flag_gems.utils import libentry")
    params = (
        ["n", "count", "factor"]
        + [f"s{d}" for d in range(rank)]
        + [f"st{d}" for d in range(rank)]
    )
    code.writeline("@libentry()")
    code.writeline(f"@triton.jit(do_not_specialize={params!r})")
    signature = (
        ["inp", "prefix", "out"]
        + [f"{p}: tl.int64" for p in params]
        + ["BLOCK: tl.constexpr"]
    )
    code.writeline(f"def kernel({', '.join(signature)}):")
    with code.indent():
        code.writeline("start = tl.program_id(0).to(tl.int64) * BLOCK")
        code.writeline("step = tl.num_programs(0).to(tl.int64) * BLOCK")
        code.writeline("for offset in range(start, n, step):")
        with code.indent():
            code.writeline("i = offset + tl.arange(0, BLOCK).to(tl.int64)")
            code.writeline("active = i < n")
            code.writeline("rem = i")
            for d in reversed(range(rank)):
                code.writeline(f"c{d} = rem % s{d}")
                code.writeline(f"rem = rem // s{d}")
            if kind == "uniform":
                code.writeline(f"selected = c{dim} // factor")
            else:
                code.writeline("low = tl.full((BLOCK,), 0, tl.int64)")
                code.writeline("high = tl.full((BLOCK,), count, tl.int64)")
                code.writeline(
                    "while tl.sum(((low < high) & active).to(tl.int32), 0) > 0:"
                )
                with code.indent():
                    code.writeline("mid = (low + high) // 2")
                    code.writeline("search = active & (low < high)")
                    code.writeline(
                        "end = tl.load(prefix + mid, search & (mid < count), 0)"
                    )
                    code.writeline(f"advance = end <= c{dim}")
                    code.writeline("low = tl.where(search & advance, mid + 1, low)")
                    code.writeline("high = tl.where(search & (~advance), mid, high)")
                code.writeline("selected = low")
            # A separate validation launch is asynchronous. Never rely on its
            # assertion to make a later source load in-bounds.
            code.writeline("valid = active & (selected >= 0) & (selected < count)")
            if kind == "indices":
                code.writeline("value = selected")
            else:
                parts = [
                    f"{'selected' if d == dim else 'c' + str(d)} * st{d}"
                    for d in range(rank)
                ]
                code.writeline(f"source_offset = {' + '.join(parts)}")
                code.writeline("value = tl.load(inp + source_offset, valid, 0)")
            code.writeline("tl.store(out + i, value, active)")
    key = f"{rank}_{dim}_{kind}"
    path = code_cache_dir() / f"repeat_interleave_v1_{key}.py"
    write_atomic(path, code.getvalue())
    spec = importlib.util.spec_from_file_location(f"repeat_interleave_v1_{key}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


def _launch(inp, prefix, out, dim, count, factor=1, kind="tensor"):
    if out.numel():
        kernel = _repeat_kernel(out.ndim, dim, kind)
        with torch_device_fn.device(out.device):
            kernel[(min(triton.cdiv(out.numel(), 256), 65535),)](
                inp,
                prefix,
                out,
                out.numel(),
                count,
                factor,
                *out.shape,
                *(inp.stride() if kind != "indices" else [1]),
                BLOCK=256,
            )
    return out


def _input_dim(inp, dim):
    if inp.ndim == 0:
        inp = inp.reshape(1)
    if dim is None:
        if not inp.is_contiguous():
            flat = torch.empty(inp.numel(), dtype=inp.dtype, device=inp.device)
            copy_strided(inp, flat.view(inp.shape))
            inp = flat
        else:
            inp = inp.view(-1)
        dim = 0
    if not -inp.ndim <= dim < inp.ndim:
        raise IndexError("repeat_interleave dimension out of range")
    return inp, dim % inp.ndim


def _prefix(repeats, output_size):
    from flag_gems.ops.cumsum import cumsum

    if repeats.dtype not in (torch.int32, torch.int64):
        raise RuntimeError("repeats must have int32 or int64 dtype")
    dense = torch.empty(repeats.shape, dtype=repeats.dtype, device=repeats.device)
    copy_strided(repeats, dense)
    if dense.numel() == 0:
        if output_size not in (None, 0):
            raise RuntimeError(
                "repeat_interleave output_size does not match empty repeats"
            )
        return dense, 0
    prefix = cumsum(dense, dim=0, dtype=torch.int64)
    # Dynamic output shape requires a readback only when the caller omitted it.
    total = int(prefix[-1].item()) if output_size is None else output_size
    if total < 0:
        raise RuntimeError("repeat_interleave output_size must be non-negative")
    with torch_device_fn.device(repeats.device):
        _validate_repeats[(triton.cdiv(dense.numel(), 256),)](
            dense, prefix, dense.numel(), total, BLOCK=256
        )
    return prefix, total


def repeat_interleave_self_int(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_SELF_INT")
    inp, dim = _input_dim(inp, dim)
    if repeats < 0:
        raise RuntimeError("repeats must be non-negative")
    shape = list(inp.shape)
    shape[dim] *= repeats
    if output_size is not None and output_size != shape[dim]:
        raise RuntimeError("repeat_interleave output_size does not match repeats")
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    return _launch(inp, inp, out, dim, inp.shape[dim], repeats, "uniform")


def repeat_interleave_tensor(repeats, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_TENSOR")
    if repeats.ndim != 1:
        raise RuntimeError("repeat_interleave expects a one-dimensional repeats tensor")
    prefix, total = _prefix(repeats, output_size)
    out = torch.empty((total,), dtype=repeats.dtype, device=repeats.device)
    return _launch(repeats, prefix, out, 0, repeats.numel(), kind="indices")


def repeat_interleave_self_tensor(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_SELF_TENSOR")
    inp, dim = _input_dim(inp, dim)
    if repeats.ndim > 1:
        raise RuntimeError("repeats must be a scalar or vector")
    if repeats.device != inp.device:
        if repeats.device.type != "cpu":
            raise RuntimeError("repeats must be on CPU or the input device")
        repeats = repeats.to(device=inp.device)
    if repeats.numel() == 1:
        repeats = repeats.reshape(1).expand(inp.shape[dim])
    elif repeats.numel() != inp.shape[dim]:
        raise RuntimeError("repeats length must match the input dimension")
    prefix, total = _prefix(repeats, output_size)
    shape = list(inp.shape)
    shape[dim] = total
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    return _launch(inp, prefix, out, dim, inp.shape[dim])
