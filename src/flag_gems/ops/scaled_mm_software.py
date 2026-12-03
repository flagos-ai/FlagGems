# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Scaled matrix multiplication on packed E4M3FN storage."""

from functools import lru_cache
from importlib import import_module

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn

_SOFTWARE_TARGETS = {
    "ascend": ("ops",),
    "enflame": ("gcu300", "ops"),
    "hygon": ("ops",),
    "iluvatar": ("ops",),
    "kunlunxin": ("ops",),
    "metax": ("ops",),
    "nvidia": ("ampere", "ops"),
    "thead": ("ops",),
    # Keep packed FP8 usable with the pinned compiler's TX81 support.
    "tsingmicro": ("tx81",),
}


def _is_software_target(vendor, index):
    if vendor == "enflame":
        props = triton.runtime.driver.active.utils.get_device_properties(index)
        return props.get("arch_name") == "dtu-enflame-tops--gcu300"
    if vendor == "kunlunxin":
        props = triton.runtime.driver.active.utils.get_device_properties(index)
        # FlagTree reports the XPU generation here (KL3), not the SDK model ID.
        return props.get("device_model") == 3
    if vendor == "nvidia":
        return torch_device_fn.get_device_capability(index) == (8, 0)
    if vendor == "ascend":
        name = torch_device_fn.get_device_name(index).lower()
        return name in ("ascend910_9382", "ascend910c")
    if vendor == "tsingmicro":
        return runtime.device.name == "txda"

    props = torch_device_fn.get_device_properties(index)
    if vendor == "hygon":
        return getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"
    name = props.name.lower()
    if vendor == "iluvatar":
        return "bi-v150" in name and (props.major, props.minor) == (7, 1)
    if vendor == "metax":
        return name == "metax c550"
    return "zw810e" in name


@lru_cache(maxsize=None)
def _software_launcher(vendor, index):
    path = _SOFTWARE_TARGETS.get(vendor)
    if path is None or not _is_software_target(vendor, index):
        return None
    # Share the vendor package already loaded by the backend registrar.
    package = runtime.backend.get_vendor_module(vendor)
    module = ".".join((package.__name__, *path, "scaled_mm_software"))
    return import_module(module).launch_scaled_mm


def get_software_launcher(device):
    if device.type == runtime.device.name and device.index is not None:
        return _software_launcher(runtime.device.vendor_name, device.index)
    return None


def try_software_scaled_mm(a, b, scale_a, scale_b, bias, out, *, row_a, row_b):
    fp8 = torch.float8_e4m3fn
    if a.dtype != fp8 or b.dtype != fp8:
        return False
    if out.dtype not in (fp8, torch.float16, torch.bfloat16, torch.float32):
        return False
    vendor = runtime.device.vendor_name
    if (row_a or row_b) and vendor not in ("hygon", "nvidia"):
        return False
    launch = get_software_launcher(a.device)
    if launch is None:
        return False
    # Reinterpret the existing storage. The accelerator need not support any
    # FP8 operations, and no expanded copy of either input is created here.
    fp8_output = out.dtype == fp8
    packed_a = a.view(torch.uint8)
    packed_b = b.view(torch.uint8)
    target = out.view(torch.uint8) if fp8_output else out
    if row_a or row_b:
        launch_packed_tiled(
            packed_a,
            packed_b,
            scale_a,
            scale_b,
            bias,
            target,
            fp8_output=fp8_output,
            row_a=row_a,
            row_b=row_b,
        )
    else:
        launch(
            packed_a, packed_b, scale_a, scale_b, bias, target, fp8_output=fp8_output
        )
    return True


@triton.jit
def _decode_e4m3fn(raw, KEEP_SCALED: tl.constexpr = False):
    # The bit pattern reinterpreted as FP16 represents the value at 2**-8
    # scale. Widen before rescaling to preserve the FP8 subnormal range.
    byte = raw.to(tl.uint16)
    magnitude = byte & 0x7F
    bits = tl.where(magnitude == 0x7F, 0x7E00, magnitude << 7).to(tl.uint16)
    small = (bits | ((byte & 0x80) << 8)).to(tl.float16, bitcast=True)
    if KEEP_SCALED:
        return small
    return (small.to(tl.float32) * 256.0).to(tl.float16)


@triton.jit
def _encode_e4m3fn(value):
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    exponent = (magnitude >> 23).to(tl.int32) - 120
    # Round once, including for subnormals, with ties to even.
    shift = tl.minimum(20 + tl.maximum(1 - exponent, 0), 31).to(tl.uint32)
    significand = (magnitude & 0x7FFFFF) | 0x800000
    unit = tl.full((), 1, tl.uint32) << shift
    rounded = significand >> shift
    remainder = significand & (unit - 1)
    half = unit >> 1
    round_up = (remainder > half) | ((remainder == half) & ((rounded & 1) != 0))
    code = ((tl.maximum(exponent, 1) - 1).to(tl.uint32) << 3) + rounded + round_up
    # Scaled GEMM uses finite saturation, with a separate encoding for NaN.
    code = tl.where(magnitude > 0x7F800000, 0x7F, tl.minimum(code, 0x7E))
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _epilogue(
    acc,
    scale_a,
    scale_b,
    bias,
    cols,
    n,
    k: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
):
    # CUDA returns zeros for an empty K before applying scales or bias.
    value = acc
    if k > 0:
        value *= tl.load(scale_a) * tl.load(scale_b)
        if HAS_BIAS:
            value += tl.load(bias + cols.to(tl.int64) * bias_stride, cols < n, other=0)
    if FP8_OUTPUT:
        value = _encode_e4m3fn(value)
    return value


@triton.jit
def _scaled_mv(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    n: tl.constexpr,
    k: tl.constexpr,
    am: tl.constexpr,
    ak: tl.constexpr,
    bk: tl.constexpr,
    bn: tl.constexpr,
    om: tl.constexpr,
    on: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    pa = a + row * am + inner[None, :] * ak
    pb = b + cols[:, None].to(tl.int64) * bn + inner[None, :] * bk
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if k % BLOCK_K == 0 and n % BLOCK_N == 0:
            x = tl.load(pa)
            y = tl.load(pb)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tl.load(pa, active, other=0)
            y = tl.load(pb, (cols[:, None] < n) & active, other=0)
        acc += _decode_e4m3fn(x).to(tl.float32) * _decode_e4m3fn(y).to(tl.float32)
        pa += BLOCK_K * ak
        pb += BLOCK_K * bk
    value = _epilogue(
        tl.sum(acc, axis=1),
        scale_a,
        scale_b,
        bias,
        cols,
        n,
        k,
        bias_stride,
        HAS_BIAS,
        FP8_OUTPUT,
    )
    tl.store(out + row * om + cols.to(tl.int64) * on, value, cols < n)


@triton.jit
def _scaled_mm_e4m3fn_kernel(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    ROW_A: tl.constexpr,
    ROW_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    ap = a + rows[:, None] * AM + inner[None, :] * AK
    bp = b + inner[:, None] * BK + cols[None, :] * BN
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK_K)):
        active = inner < K - tile * BLOCK_K
        lhs = tl.load(ap, (rows[:, None] < M) & active[None, :], other=0)
        rhs = tl.load(bp, active[:, None] & (cols[None, :] < N), other=0)
        acc = tl.dot(_decode_e4m3fn(lhs), _decode_e4m3fn(rhs), acc)
        ap += BLOCK_K * AK
        bp += BLOCK_K * BK

    value = acc
    if K > 0:
        sa = (
            tl.load(scale_a + rows, rows < M, other=0)[:, None]
            if ROW_A
            else tl.load(scale_a)
        )
        sb = (
            tl.load(scale_b + cols, cols < N, other=0)[None, :]
            if ROW_B
            else tl.load(scale_b)
        )
        value *= sa * sb
        if HAS_BIAS:
            value += tl.load(bias + cols, cols < N, other=0)[None, :]
    if FP8_OUT:
        value = _encode_e4m3fn(value)
    dst = out + rows[:, None] * OM + cols[None, :] * ON
    tl.store(dst, value, (rows[:, None] < M) & (cols[None, :] < N))


def launch_packed_tiled(
    a, b, scale_a, scale_b, bias, out, *, fp8_output, row_a=False, row_b=False
):
    """Decode uint8 views in tiles and write directly to the caller's output."""
    m, k = a.shape
    n = b.shape[1]
    block_m = max(16, min(128, triton.next_power_of_2(m)))
    block_n, block_k = 32, 128
    _scaled_mm_e4m3fn_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        a,
        b,
        scale_a,
        scale_b,
        scale_a if bias is None else bias,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        row_a,
        row_b,
        bias is not None,
        fp8_output,
        block_m,
        block_n,
        block_k,
        num_warps=4,
        num_stages=2,
    )
