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
# Ascend implementation imported from the tuned operator batch
# host entry points below mirror the generic
# flag_gems names so the backend registrar can pick them up.

# SPDX-License-Identifier: Apache-2.0
"""Triton truncation toward zero (torch.fix), preserving special values for non-contiguous inputs.

Numerical approach: `trunc(x) = copysign(floor(|x|), x)`: floor the absolute
value first, then restore the original sign bit. Restoring the sign bit also
preserves NaN/Inf and -0.0 bit-for-bit.
* fp16/bf16: process the magnitude and sign bit in the 16-bit domain
  (`u & 0x7FFF` / `u & 0x8000`, two 16-bit vector instructions), and use fp32
  only for floor. In measurements, 16.7M elements improved from 44.8us to
  35.1us by avoiding the two fp32 instructions used by the previous approach,
  which upcast the entire input before applying the bit manipulation.
* fp32: apply the same masking and floor directly in the fp32 domain.

Note: The Ascend backend eliminates the `x.to(int32).to(x.dtype)` conversion
pair entirely (the fp16 round trip becomes an identity). The magic-number
expression `(x+C)-C` is also constant-folded, and libdevice does not implement
trunc/rint for fp16, so integer-conversion truncation is not usable here.

Performance approach:
* Small inputs: one program processes one tile without masking when BLOCK
  divides n, and the input is split into at least four programs; otherwise,
  only one core is used.
* Large inputs: use a persistent multi-tile kernel. The number of programs is
  based on the device vector_core_num, capped by the available tile count, and
  each program streams through multiple tiles.
  The loop pipeline is expressed with `tl.range(num_stages=2)` in the kernel
  body rather than in the launch, so warmup remains a validated simple call and
  can obtain the cached raw launch.
* Large inputs use the persistent path only when a cached raw launch is
  available; otherwise, they fall back to the single-tile kernel to avoid
  slowing medium and small inputs with JIT dispatch overhead.
* The host warms up only once and then reuses the compiled artifact and launch
  metadata. It reallocates the output for each call, checks pointer alignment,
  and reads the current stream.
  The raw launch requires tensor arguments so the profiler can read their
  shapes. constexpr arguments also occupy argument slots, so the recorded
  trailing constants are expanded from the entry.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from .. import native_runtime

logger = logging.getLogger(__name__)

_OK_DTYPE = frozenset((torch.float16, torch.bfloat16, torch.float32))
_empty_like = torch.empty_like
# 8192 fp32 lanes are the UB (196KB) limit: 16384 overflows when floor's
# intermediate results are live at the same time. The 16-bit path uses the same
# limit because input and output each consume half the space.
_MAX_BLOCK = 8192
_LOOP_MIN_N = 8 * _MAX_BLOCK  # Consider the persistent path only for >= 8 tiles.

_RAW = native_runtime.get_raw_stream_no_wait()
if _RAW is None:

    def _raw_stream(dev):
        from triton.runtime import driver

        return driver.active.get_current_stream(dev)

else:
    _raw_stream = _RAW


@triton.jit
def _trunc(v, IS16: tl.constexpr):
    """Truncate toward zero while preserving NaN/Inf and zero sign bits."""
    if IS16:
        u = v.to(tl.uint16, bitcast=True)
        fl = tl.floor((u & 0x7FFF).to(v.dtype, bitcast=True).to(tl.float32))
        y = (fl.to(v.dtype).to(tl.uint16, bitcast=True) | (u & 0x8000)).to(
            v.dtype, bitcast=True
        )
    else:
        f = v.to(tl.float32)
        u = f.to(tl.uint32, bitcast=True)
        mag = (u & 0x7FFFFFFF).to(tl.float32, bitcast=True)
        y = (tl.floor(mag).to(tl.uint32, bitcast=True) | (u & 0x80000000)).to(
            tl.float32, bitcast=True
        )
    return y


@triton.jit
def _tile_fix(X, Y, index, IS16: tl.constexpr):
    x = tl.load(X + index)
    tl.store(Y + index, _trunc(x, IS16).to(Y.dtype.element_ty))


@triton.jit
def _fix_nomask(X, Y, BLOCK: tl.constexpr, IS16: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index)
    tl.store(Y + index, _trunc(x, IS16).to(Y.dtype.element_ty))


@triton.jit
def _fix_masked(X, Y, N, BLOCK: tl.constexpr, IS16: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index, index < N, other=0)
    tl.store(Y + index, _trunc(x, IS16).to(Y.dtype.element_ty), index < N)


@triton.jit
def _fix_strided(
    X,
    Y,
    N,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
    IS16: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    remainder = index
    offset = tl.full((BLOCK,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = remainder % SHAPE[axis]
        remainder = remainder // SHAPE[axis]
        offset += coordinate.to(tl.int64) * STRIDES[axis]
    x = tl.load(X + offset, index < N, other=0)
    tl.store(Y + index, _trunc(x, IS16).to(Y.dtype.element_ty), index < N)


@triton.jit
def _fix_loop(X, Y, TILES: tl.constexpr, BLOCK: tl.constexpr, IS16: tl.constexpr):
    """Persistent kernel for n divisible by BLOCK; stride by launched programs."""
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for tile in tl.range(pid, TILES, step, num_stages=2):
        _tile_fix(X, Y, tile * BLOCK + tl.arange(0, BLOCK), IS16)


@triton.jit
def _fix_loop_tail(
    X, Y, N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr, IS16: tl.constexpr
):
    """Persistent kernel with a masked tail tile handled by program 0."""
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for tile in tl.range(pid, TILES - 1, step, num_stages=2):
        _tile_fix(X, Y, tile * BLOCK + tl.arange(0, BLOCK), IS16)
    if pid == 0:
        index = (TILES - 1) * BLOCK + tl.arange(0, BLOCK)
        keep = index < N
        x = tl.load(X + index, keep, other=0)
        tl.store(Y + index, _trunc(x, IS16).to(Y.dtype.element_ty), keep)


@triton.jit
def _fix_loop_p(X, Y, TILES: tl.constexpr, BLOCK: tl.constexpr, IS16: tl.constexpr):
    """Same as above, with pipeline staging left to the compiler default."""
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for tile in tl.range(pid, TILES, step):
        _tile_fix(X, Y, tile * BLOCK + tl.arange(0, BLOCK), IS16)


@triton.jit
def _fix_loop_tail_p(
    X, Y, N: tl.constexpr, TILES: tl.constexpr, BLOCK: tl.constexpr, IS16: tl.constexpr
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for tile in tl.range(pid, TILES - 1, step):
        _tile_fix(X, Y, tile * BLOCK + tl.arange(0, BLOCK), IS16)
    if pid == 0:
        index = (TILES - 1) * BLOCK + tl.arange(0, BLOCK)
        keep = index < N
        x = tl.load(X + index, keep, other=0)
        tl.store(Y + index, _trunc(x, IS16).to(Y.dtype.element_ty), keep)


_ENTRIES = {}
_CORES = {}
_L2 = {}


def _vector_cores(dev):
    """Return device vector-core count, or 0 so the workload can infer it."""
    try:
        return _CORES[dev]
    except KeyError:
        pass
    cores = 0
    try:
        props = torch_device_fn.get_device_properties(dev)
        for attr in ("vector_core_num", "multi_processor_count"):
            value = getattr(props, attr, None)
            if value:
                cores = int(value)
                break
    except Exception:
        cores = 0
    _CORES[dev] = cores
    return cores


def _l2_bytes(dev):
    """Return device L2 capacity in bytes, or 0 if the query fails."""
    try:
        return _L2[dev]
    except KeyError:
        pass
    try:
        size = int(torch_device_fn.get_device_properties(dev).L2_cache_size)
    except Exception:
        size = 0
    _L2[dev] = size
    return size


def _is16(self, n):
    """Choose the 16-bit magnitude/sign-bit path.

    This path processes magnitude and sign bits in the 16-bit domain using two
    16-bit instructions. It is about 20% faster than the fp32 bit-manipulation
    path for 16.7M elements, but its extra dependency chain is about 1.5% slower
    when HBM traffic hides the computation. Use it only when input and output
    fit in L2.
    """
    dtype = self.dtype
    if dtype is torch.float32:
        return 0
    l2 = _l2_bytes(self.device.index)
    if l2 > 0:
        return 1 if 2 * n * dtype.itemsize <= l2 else 0
    return 1


def _grid_for(tiles, dev):
    cores = _vector_cores(dev)
    if cores <= 0:
        cores = max(
            1, tiles // 32
        )  # Infer from workload size; do not hard-code core count.
    return tiles if tiles < cores else cores


def _usable(compiled):
    runner = compiled.run
    return not (
        getattr(runner, "compile_only", False)
        or getattr(runner, "enable_msprof_register_tensor", False)
        or getattr(runner.metadata, "debug_enabled", False)
        or getattr(runner.metadata, "debug", False)
    )


def _build_loop(self, out, n, dev):
    """Compile and cache a persistent kernel raw launch; return None on failure."""
    block = _MAX_BLOCK
    is16 = _is16(self, n)
    tiles = (n + block - 1) // block
    if n % block:
        variants = (
            (_fix_loop_tail, {"N": n}, (n, tiles, block)),
            (_fix_loop_tail_p, {"N": n}, (n, tiles, block)),
        )
        mode = 3
    else:
        variants = ((_fix_loop, {}, (tiles, block)), (_fix_loop_p, {}, (tiles, block)))
        mode = 2
    gridx = _grid_for(tiles, dev)
    for kern, extra, tailargs in variants:
        cexpr = dict(extra)
        cexpr["TILES"] = tiles
        cexpr["BLOCK"] = block
        cexpr["IS16"] = is16
        try:
            compiled = kern.warmup(self, out, grid=(gridx,), **cexpr)
            if not _usable(compiled):
                continue
            launch = compiled.run.launch
            if launch is None:
                continue
        except Exception:
            continue
        # Match raw-launch trailing arguments to X, Y, <extra>, TILES, BLOCK, IS16.
        return [
            gridx,
            kern[(gridx,)],
            launch,
            compiled.function,
            compiled.packed_metadata,
            dev,
            block,
            mode,
            n,
            cexpr,
            tailargs + (is16,),
        ]
    return None


def _build_tile(self, out, n, dev):
    """One program per tile for small inputs and persistent-path fallback."""
    is16 = _is16(self, n)
    low = n & -n
    if low >= 512:
        block = low if low < _MAX_BLOCK else _MAX_BLOCK
        # A single program leaves other cores idle for small inputs: use at most
        # 1024 elements per program (for n=4096, 1024x4 measured 1.11us vs 1.34us).
        while block > 1024 and n // block < 4:
            block //= 2
        masked = False
        kern = _fix_nomask
    else:
        block = 1024 if n > 1024 else 256
        masked = True
        kern = _fix_masked
    gridx = (n + block - 1) // block
    launch = func = meta = None
    try:
        if masked:
            compiled = kern.warmup(self, out, n, BLOCK=block, IS16=is16, grid=(1,))
        else:
            compiled = kern.warmup(self, out, BLOCK=block, IS16=is16, grid=(1,))
        if _usable(compiled):
            launch = compiled.run.launch
            func = compiled.function
            meta = compiled.packed_metadata
    except Exception:
        launch = None
    cexpr = {"BLOCK": block, "IS16": is16}
    tailargs = (n, block, is16) if masked else (block, is16)
    return [
        gridx,
        kern[(gridx,)],
        launch,
        func,
        meta,
        dev,
        block,
        1 if masked else 0,
        n,
        cexpr,
        tailargs,
    ]


def _build(self, out, n):
    """Compile once and cache launch metadata.

    entry = [gridx, jit, launch, func, meta, dev, block, mode, n, cexpr, tailargs]
    mode: 0/1 single tile (unmasked/masked); 2/3 persistent (full/tail tile)
    """
    dev = self.device.index
    entry = None
    if n >= _LOOP_MIN_N:
        entry = _build_loop(self, out, n, dev)
    if entry is None:
        entry = _build_tile(self, out, n, dev)
    _ENTRIES[(self.dtype, n, dev)] = entry
    return entry


def _raw_launch(entry, inp, out):
    """Launch ``entry``'s compiled kernel on the raw stream with integer pointers.

    Returns True when the fast path ran. On any launcher error it clears the
    cached launch and returns False so the caller takes the regular kernel
    launch. The error is not limited to TypeError: a launcher that expects
    tensor arguments raises ``AttributeError: 'int' object has no attribute
    'size'`` when handed the integer pointers this path passes, and a metadata
    mismatch raises RuntimeError.
    """
    launch = entry[2]
    if launch is None:
        return False
    xp = inp.data_ptr()
    yp = out.data_ptr()
    if (xp | yp) & 15:
        return False
    try:
        launch(
            entry[0],
            1,
            1,
            _raw_stream(entry[5]),
            entry[3],
            entry[4],
            None,
            None,
            None,
            xp,
            yp,
            *entry[10],
        )
        return True
    except Exception:
        entry[2] = None
        return False


def run(self):
    dtype = self.dtype
    if dtype not in _OK_DTYPE:
        raise TypeError("Supported floating dtypes: float16, bfloat16, float32")
    n = self.numel()
    if not n:
        return _empty_like(self)
    if not self.is_contiguous():
        out = torch.empty(self.shape, dtype=dtype, device=self.device)
        _fix_strided[((n + 255) // 256,)](
            self,
            out,
            n,
            tuple(self.shape),
            tuple(self.stride()),
            BLOCK=256,
            IS16=_is16(self, n),
        )
        return out
    out = _empty_like(self)
    key = (dtype, n, self.device.index)
    entry = _ENTRIES.get(key)
    if entry is None:
        entry = _build(self, out, n)
    if _raw_launch(entry, self, out):
        return out
    mode = entry[7]
    if mode == 2 or mode == 3:
        entry[1](self, out, **entry[9])
    elif mode == 1:
        entry[1](self, out, n, BLOCK=entry[6], IS16=entry[9]["IS16"])
    else:
        entry[1](self, out, BLOCK=entry[6], IS16=entry[9]["IS16"])
    return out


# --------------------------------------------------------------------------- #
# FlagGems entry points
# --------------------------------------------------------------------------- #
def fix(*args, **kwargs):
    logger.debug("GEMS_ASCEND FIX")
    if args and torch.is_tensor(args[0]) and not args[0].is_floating_point():
        # ATen fix accepts integer/bool (and complex) inputs; the Ascend
        # fp16/bf16/fp32 truncation kernel only covers floats, so delegate
        # other dtypes to the generic path (copy for integers, complex
        # fallback for complex).
        from flag_gems.ops.fix import fix as _generic_fix

        return _generic_fix(*args, **kwargs)
    return run(*args, **kwargs)
