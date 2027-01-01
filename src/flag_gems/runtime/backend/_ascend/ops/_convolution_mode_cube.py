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

"""Triton Load3D convolution with runtime grouping and an FP32 bias epilogue."""

import functools
import re
import threading
from types import SimpleNamespace

import torch
import triton
import triton.language as tl
from triton.compiler.compiler import make_backend
from triton.language.extra.cann import extension as al

from flag_gems.utils import libentry

from ._convolution_load3d import _HALF_L0A_BYTES, _L1_BYTES, _bitcode, _pack, _register

_LOCK = threading.Lock()
_KERNELS = {}
_OUTPUT_TILE_BYTES = 32 * 1024
_TYPES = {
    torch.float16: "half",
    torch.bfloat16: "bfloat16_t",
    torch.float32: "float",
}
_TILES = {
    (dtype, filters): _register(
        f"tile_{element}_{filters}", symbol="convolution_load3d_tile"
    )
    for dtype, element in _TYPES.items()
    for filters in (16, 32)
}


@functools.lru_cache(None)
def _tile(dtype, filters):
    op = _TILES[dtype, filters]
    cube, _, identity = _bitcode(_TYPES[dtype], filters)
    op.bitcode = str(cube)
    return op.name, identity


@triton.jit(
    do_not_specialize="tiles h width oh ow ci co kh kw sh sw dh dw top left right rows cap groups".split()
)
def _load3d(
    X,
    W,
    Y,
    tiles,
    h,
    width,
    oh,
    ow,
    ci,
    co,
    kh,
    kw,
    sh,
    sw,
    dh,
    dw,
    top,
    left,
    right,
    rows,
    cap,
    groups,
    OP: tl.constexpr,
    BITCODE_ID: tl.constexpr,
):
    block = tl.program_id(0)
    blocks = tl.num_programs(0)
    with al.scope(core_mode="cube"):
        al.custom(
            OP,
            X,
            W,
            Y,
            block,
            blocks,
            tiles.to(tl.int64),
            h,
            width,
            oh,
            ow,
            ci,
            co,
            kh,
            kw,
            sh,
            sw,
            dh,
            dw,
            top,
            left,
            right,
            rows,
            cap,
            groups,
        )


def _compiled(args, programs):
    # Only pointer type and filter tile affect the Cube program. All scalar
    # arguments have the same runtime signature with do_not_specialize.
    key = (args[0].device, *args[-2:])
    with _LOCK:
        if key in _KERNELS:
            return _KERNELS[key]
        kernel = _load3d.warmup(
            *args,
            grid=(programs,),
            num_warps=4,
            enable_auto_blockify=False,
            mix_mode="aic",
        )
        if kernel.metadata.bs_task_type != 20:
            raise RuntimeError("Load3D requires a Cube binary")
        # Like the mixed Load3D op, FlagTree can label the binary as Vector.
        # Correct the launcher metadata before the first device load.
        if kernel.metadata.mix_mode != "aic":
            if kernel.module is not None or kernel.function is not None:
                raise RuntimeError("Load3D was loaded with the wrong core type")
            kernel.metadata = kernel.metadata._replace(mix_mode="aic")
            kernel.packed_metadata = make_backend(kernel.metadata.target).pack_metadata(
                kernel.metadata
            )
        _KERNELS[key] = kernel
        return kernel


def _compatible_launcher(driver, source, metadata):
    # The Ascend launcher may omit FFTS or add hidden fields. Never submit a
    # kernel compiled for another packed argument layout.
    code = driver.make_launcher(source.constants, source.signature, metadata)
    match = re.search(
        r"struct __attribute__\(\(packed\)\)\s*\{(.*?)\}\s*args\s*=", code, re.S
    )
    if not match:
        return False
    fields = re.sub(r"/\*.*?\*/|//[^\n]*", "", match[1], flags=re.S)
    fields = re.sub(r"\s+", "", fields)
    expected = [
        ("void*", n, 8) for n in ("ffts_addr", "syncBlockLock", "workspace_addr")
    ]
    expected.extend(
        ("void*", f"arg{i}", 8) if ty.startswith("*") else ("int32_t", f"arg{i}", 4)
        for i, ty in source.signature.items()
    )
    expected.extend(("int32_t", "grid" + axis, 4) for axis in "XYZ")
    return fields == "".join(
        f"{ty}{field}__attribute__((aligned({alignment})));"
        for ty, field, alignment in expected
    )


@functools.lru_cache(None)
def _cann90_launcher(device, dtype, filters):
    # Like Ascend argsort, keep both handles alive and select the current
    # stream on every invocation. Do not reuse handles between devices.
    from triton.backends.ascend import driver

    d = triton.runtime.driver.active
    if not hasattr(driver, "make_launcher") or not hasattr(driver, "NPULauncher"):
        return None
    element = _TYPES[dtype]
    name = f"conv_mode_{element}_{filters}"
    ty = {torch.float16: "*fp16", torch.bfloat16: "*bf16", torch.float32: "*fp32"}[
        dtype
    ]
    obj, _, identity = _bitcode(element, filters, entry=name)
    binary = obj.read_bytes()
    md = SimpleNamespace(
        arch=d.get_current_target().arch,
        debug=False,
        mix_mode="aic",
        parallel_mode="simd",
        force_simt_only=False,
        compile_on_910_95=False,
        shared=1,
        shared_mem_dynamic_size=0,
        bs_task_type=0,
        enable_auto_blockify=None,
        name=name,
        kernel_name=name,
        hash=identity,
        workspace_size=0,
        lock_num=0,
        lock_init_value=0,
    )
    sig = dict(enumerate([ty] * 3 + ["i32"] * 19))
    source = SimpleNamespace(signature=sig, constants={})
    if not _compatible_launcher(driver, source, md):
        return None
    launcher = driver.NPULauncher(source, md)
    handles = d.utils.load_binary(name, binary, 0, device, "aic")
    if not handles[0] or not handles[1]:
        raise RuntimeError("Failed to load " + name)

    def run(progs, *args):
        launcher(
            progs,
            1,
            1,
            d.get_current_stream(device),
            handles[1],
            {"kernel_name": name, "tensor_kinds": [0, 0, 1]},
            None,
            None,
            None,
            *args,
        )

    return run


@libentry()
@triton.jit(do_not_specialize=["tiles", "oc", "filters", "oh", "ow", "rows"])
def _unpack(
    X,
    Y,
    B,
    tiles,
    oc,
    filters,
    oh,
    ow,
    rows,
    T: tl.constexpr,
    CAP: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    per = tl.cdiv(oh, rows)
    chunks = tl.cdiv(filters, T)
    parts: tl.constexpr = tl.cdiv(CAP, BLOCK)
    for task in range(tl.program_id(0), tiles * parts, tl.num_programs(0)):
        ti = task // parts
        off = (task % parts) * BLOCK
        ng, t = ti // per // chunks, ti % per
        ch0 = (ti // per % chunks) * T
        # The input-channel ranges are adjacent in both packed
        # operands. Combine their FP32 sums before bias and conversion.
        pos = ti.to(tl.int64)
        if SPLIT_K > 1:
            pos += (ti // per).to(tl.int64) * per * (SPLIT_K - 1)
        lane = off * T + tl.arange(0, BLOCK * T)
        ptr = X + pos * CAP * T + lane
        if SPLIT_K > 1:
            step = per.to(tl.int64) * CAP * T
            valid = lane < CAP * T
            acc = tl.load(ptr, valid, 0.0) + tl.load(ptr + step, valid, 0.0)
            if SPLIT_K == 4:
                acc += tl.load(ptr + 2 * step, valid, 0.0) + tl.load(
                    ptr + 3 * step, valid, 0.0
                )
        else:
            acc = tl.load(ptr)
        a = tl.reshape(acc, (BLOCK, T))
        start = t * rows * ow + off
        count = tl.maximum(0, tl.minimum(rows * ow - off, oh * ow - start))
        nchan = tl.minimum(filters - ch0, T)
        ch = ng.to(tl.int64) * filters + ch0
        db = tl.make_block_ptr(
            Y + ch * oh * ow + start,
            (nchan, count),
            (oh * ow, 1),
            (0, 0),
            (T, BLOCK),
            (1, 0),
        )
        values = tl.trans(a)
        if HAS_BIAS:
            ii = tl.arange(0, T)
            values = values + tl.load(B + ch % oc + ii, ii < nchan, 0.0)[:, None]
        tl.store(db, values.to(Y.dtype.element_ty), boundary_check=(0, 1))


def convolution_cube(
    x, w, bias, stride, pad, dilation, groups, oh, ow, cores, pack_dt, backend
):
    """Run Load3D, returning None if the tile or launcher is unsupported."""
    aic, aiv = cores
    n, _, h, width = x.shape
    oc, ci, kh, kw = w.shape
    filters = oc // groups
    sh, sw = stride
    dh, dw = dilation
    pt, _, pl, pr = pad
    elem = pack_dt.itemsize
    c0 = 32 // elem
    tile = 16 if filters <= 16 else 32
    chunks = triton.cdiv(filters, tile)
    taps = kh * kw
    if (
        # Load3D consumes whole 32-byte channel blocks.
        ci % c0 != 0
        or h * width > 2**31 - 1
        or max(h, width) > 65535
        or max(sh, sw) > 63
        or max(pad) > 255
        or max(dilation) > 255
        or max(kh, kw) > 255
        or taps > 64
        or oh * ow > 2**31 - 1
    ):
        return None
    channel_groups = ci // c0
    # Bound FP32 accumulation error for long reductions. With a single
    # filter tile the packed weight order already matches the channel splits.
    splits = 1
    if (
        pack_dt == torch.float32
        and ci * taps > 1024
        and chunks == 1
        and channel_groups % 2 == 0
    ):
        splits = 4 if channel_groups % 4 == 0 else 2
    channels = ci // splits
    weight = tile * channels * taps
    # L1 holds one complete filter tile and at least one window with halo.
    # The Cube code double buffers the window when the second copy fits.
    max_rows = (_L1_BYTES - weight * elem) // (channels * width * elem)
    halo = (kh - 1) * dh + 1
    # One half of L0A must hold at least a 16-column reduction step.
    max_points = _HALF_L0A_BYTES // (16 * elem)
    # Keep two channel blocks per MAD on wide 16-bit filter tiles. A
    # single output row can still use all of L0A's half-buffer if needed.
    if elem == 2 and tile == 32 and kw == kh == 3:
        max_points = min(max_points, max(ow, _HALF_L0A_BYTES // (2 * c0 * elem)))
    limit = min((max_rows - halo) // sh + 1, max_points // ow)
    if limit < 1:
        return None
    rows = min(oh, 1 << (limit.bit_length() - 1))
    output_block = _OUTPUT_TILE_BYTES // (elem * tile)
    if elem == 4 and rows * ow > output_block and rows > 1:
        # A half tile fits a single vector store. Use it if the extra tiles
        # fit in the same number of Cube waves, keeping short MADs out.
        half = rows // 2
        planes = n * groups * chunks
        waves = triton.cdiv(planes * triton.cdiv(oh, rows), aic)
        if half * ow >= 128 and planes * triton.cdiv(oh, half) <= waves * aic:
            rows = half
    # Load3D rounds the spatial dimension to 16. Keep that stride for
    # partial sums to avoid reading power-of-two padding for every split.
    points = triton.cdiv(rows * ow, 16) * 16
    vector_points = triton.next_power_of_2(points)
    cap = points if splits > 1 else vector_points
    # Four input tiles and the transposed output fit in the 192 KiB UB.
    block = min(vector_points, output_block)
    # When successive FP32 planes start off a 32-byte boundary, splitting
    # the stores doubles the number of unaligned transfers. A single 64 KiB
    # tile and its transpose fit in UB without double buffering.
    wide_store = (
        elem == 4
        and splits == 1
        and bias is None
        and vector_points > block
        and (oh * ow) % c0 != 0
    )
    if wide_store:
        block = vector_points
    tiles = n * groups * chunks * triton.cdiv(oh, rows)
    if tiles * splits > 2**31 - 1:
        return None
    launch = None
    if backend == "launcher":
        launch = _cann90_launcher(x.device.index, pack_dt, tile)
        if launch is None:
            return None
    # Grouped inputs fold group into batch. Filters are padded per group.
    xp = x.new_empty(n * groups * ci * h * width, dtype=pack_dt)
    wp = w.new_empty(groups * splits * chunks * weight, dtype=pack_dt)
    tmp = x.new_empty(tiles * splits * cap * tile, dtype=pack_dt)
    y = x.new_empty((n, oc, oh, ow))
    # Each position is one 32-byte C0 block. On small planes keep two
    # input tiles only when a single tile would leave vector cores idle.
    span = 512 if h * width <= 1024 else 1024
    if 512 < h * width <= 1024 and n * groups * channel_groups >= aiv:
        span = 1024
    if backend == "custom" and splits > 1 and h * width >= 2048:
        # CANN 9.0 double buffers both sides of the transpose. Keep its
        # tile at 32 KiB so that four buffers fit in a 192 KiB UB.
        # Newer compilers can use one 64 KiB tile and its transpose.
        span = 2048
    pack_tiles = n * groups * channel_groups * triton.cdiv(
        h * width, span
    ) + groups * channel_groups * chunks * (tile // 8)
    _pack[(min(pack_tiles, aiv),)](
        x,
        w,
        xp,
        wp,
        n * groups,
        ci,
        filters,
        h * width,
        taps,
        1,
        triton.next_power_of_2(taps),
        c0,
        tile,
        span,
        span,
        8,
        groups,
        num_warps=4,
    )
    programs = min(aic, tiles * splits)
    args = (
        xp,
        wp,
        tmp,
        tiles * splits,
        h,
        width,
        oh,
        ow,
        channels,
        filters,
        kh,
        kw,
        sh,
        sw,
        dh,
        dw,
        pt,
        pl,
        pr,
        rows,
        cap,
        groups * splits,
    )
    if launch is None:
        args += _tile(pack_dt, tile)
        kernel = _compiled(args, programs)
        kernel[(programs, 1, 1)](*args)
    else:
        launch(programs, *args)
    _unpack[(min(tiles * triton.cdiv(cap, block), aiv),)](
        tmp,
        y,
        bias if bias is not None else y,
        tiles,
        oc,
        filters,
        oh,
        ow,
        rows,
        tile,
        cap,
        block,
        splits,
        bias is not None,
        multibuffer=not wide_store,
    )
    return y
