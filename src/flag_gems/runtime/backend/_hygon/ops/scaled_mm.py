# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Software E4M3FN scaled matrix multiplication on Hygon gfx936."""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.scaled_mm import _prepare_scaled_mm, _scaled_mm_impl
from flag_gems.ops.scaled_mm_software import launch_e4m3fn_scaled_mm
from flag_gems.runtime import torch_device_fn


@lru_cache(maxsize=None)
def _uses_software_e4m3fn(device_index):
    props = torch_device_fn.get_device_properties(device_index)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx936"


@triton.jit
def _pack_e4m3fn_pair(codes):
    raw = codes.to(tl.uint32)
    lanes = (raw & 255) | ((raw & 0xFF00) << 8)
    magnitude = lanes & 0x007F007F
    # Only magnitude 127 carries into bit 7, independently in each lane.
    nan = ((magnitude + 0x00010001) & 0x00800080) >> 7
    halves = ((magnitude << 7) + nan * 0x3E80) | ((lanes & 0x00800080) << 8)
    # The shifted FP8 exponent represents each value at 2**-8 scale. Multiply
    # both halves by 256 before the dot so every nonzero finite half is normal.
    return tl.inline_asm_elementwise(
        "v_pk_mul_f16 $0, $1, $2",
        constraints="=v,v,v",
        args=(halves, tl.full((), 0x5C005C00, tl.uint32)),
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dense_e4m3fn_gemv(
    a, b, scale_a, scale_b, out, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    pairs = tl.arange(0, BK // 2)
    a16 = a.to(tl.pointer_type(tl.uint16))
    b16 = b.to(tl.pointer_type(tl.uint16))
    acc = tl.full((BN, BK // 2), 0.0, tl.float32)
    for tile in tl.range(0, K // BK, loop_unroll_factor=1):
        offsets = tile * (BK // 2) + pairs
        lhs = _pack_e4m3fn_pair(tl.load(a16 + offsets[None, :]))
        rhs = _pack_e4m3fn_pair(
            tl.load(b16 + col[:, None] * (K // 2) + offsets[None, :])
        )
        lhs, rhs = tl.broadcast(lhs, rhs)
        acc = tl.inline_asm_elementwise(
            "v_dot2_f32_f16 $0, $1, $2, $3",
            constraints="=v,v,v,v",
            args=(lhs, rhs, acc),
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    value = tl.sum(acc, axis=1)
    tl.store(out + col, value * (tl.load(scale_a) * tl.load(scale_b)))


def _scaled_mm_hygon(a, b, sa, sb, bias, scale_result, out_dtype, out):
    fp8 = torch.float8_e4m3fn
    dtype = (
        out_dtype if out_dtype is not None else (a.dtype if out is None else out.dtype)
    )
    if (
        a.dtype != fp8
        or b.dtype != fp8
        or a.device.index is None
        or dtype
        not in (
            fp8,
            torch.float16,
            torch.bfloat16,
            torch.float32,
        )
        or not _uses_software_e4m3fn(a.device.index)
    ):
        return _scaled_mm_impl(a, b, sa, sb, bias, scale_result, out_dtype, out)

    sa, sb, bias, out, row_a, row_b = _prepare_scaled_mm(
        a, b, sa, sb, bias, scale_result, out_dtype, out
    )
    if out.numel() == 0:
        return out
    with torch_device_fn.device(a.device):
        if (
            a.shape == (1, 4096)
            and b.shape == (4096, 4096)
            and a.is_contiguous()
            and b.stride() == (1, 4096)
            and out.is_contiguous()
            and out.dtype == torch.bfloat16
            and not row_a
            and not row_b
            and bias is None
            and (a.data_ptr() | b.data_ptr()) & 1 == 0
        ):
            _dense_e4m3fn_gemv[(2048,)](
                a.view(torch.uint8),
                b.view(torch.uint8),
                sa,
                sb,
                out,
                4096,
                2,
                512,
                num_warps=1,
                num_stages=1,
            )
        else:
            launch_e4m3fn_scaled_mm(a, b, sa, sb, bias, out, row_a=row_a, row_b=row_b)
    return out


def scaled_mm(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
):
    return _scaled_mm_hygon(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, None
    )


def scaled_mm_out(
    self,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out,
):
    return _scaled_mm_hygon(
        self, mat2, scale_a, scale_b, bias, scale_result, out_dtype, out
    )
