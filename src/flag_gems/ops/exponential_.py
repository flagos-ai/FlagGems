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

import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.flip import copy_func
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)

logger = logging.getLogger(__name__)


@triton.jit
def safe_fast_log_f32(x):
    # FLT_MIN does not round-trip through float32, so Triton keeps the bare
    # literal at float64 and the whole expression is promoted with it. Backends
    # without double support reject that outright (Cambricon MLU: "MLU
    # unsupported floating-point type fp64"), hence the explicit fp32 constant.
    min_normal = (x * 0.0 + tl.full((), 1.17549435e-38, tl.float32)).to(tl.float32)
    max_u = x * 0.0 + 0.99999994
    x = tl.minimum(tl.maximum(x, min_normal), max_u)
    bits = x.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) - 127
    mantissa = (bits & 0x7FFFFF).to(tl.float32) * (1.0 / 8388608.0) + 1.0
    # Reduce the mantissa to [sqrt(1/2), sqrt(2)) and fold the adjustment into
    # the exponent. Without this step u just below 1 has exponent -1 and
    # mantissa ~2, so ln(u) is the difference of two ~0.69 terms and the
    # polynomial's ~1e-5 absolute error survives as an absolute error of the
    # result. That error is fatal for the left tail used by exponential-race
    # (Gumbel-max) sampling: q below ~1e-5 was compressed against a ~6.5e-6
    # floor, which made vLLM's sampler far more peaked than the categorical
    # distribution (Issue #7162). With the reduced range ln(m) is small when
    # u ~ 1, so the cancellation disappears.
    large = mantissa > 1.4142135623730951
    mantissa = tl.where(large, mantissa * 0.5, mantissa)
    exponent = exponent + tl.where(large, 1, 0)
    t = mantissa - 1.0
    # Degree-5 minimax polynomial for ln(1+t) on [sqrt(1/2) - 1, sqrt(2) - 1]
    p = 3.0102415366e-02
    p = p * t - 1.3011859043e-01
    p = p * t + 2.8330324636e-01
    p = p * t - 4.8915625549e-01
    p = p * t + 9.9901031459e-01
    # No constant term: the fit used to carry +2.2125781657e-05, so p(0) != 0 and
    # ln(1) was off by that offset (which also made y slightly negative for u
    # just below 1). Multiplying the whole polynomial by `t` restores p(0) == 0.
    # See Issue #7040.
    p = p * t
    return p + exponent.to(tl.float32) * 0.6931471805599453


@triton.jit
def safe_fast_log_f64(x):
    min_normal = x * 0.0 + 2.2250738585072014e-308
    max_u = x * 0.0 + (1.0 - 2.220446049250313e-16)
    x = tl.minimum(tl.maximum(x, min_normal), max_u)
    bits = x.to(tl.int64, bitcast=True)
    exponent = (bits >> 52) - 1023
    mantissa = (bits & 0x000FFFFFFFFFFFFF).to(tl.float64) * (
        1.0 / 4503599627370496.0
    ) + 1.0
    m1 = mantissa - 1.0
    return (
        m1 * (1.0 + m1 * (-0.5 + m1 * (0.3333333333333333 - m1 * 0.25)))
        + exponent.to(tl.float64) * 0.6931471805599453
    )


@triton.jit
def paste_u64(hi: tl.uint32, lo: tl.uint32):
    return (hi.to(tl.uint64) << 32) | lo.to(tl.uint64)


@triton.jit
def transform_exponential_f32_precise(u, inv_lambd, eps_minus):
    log = tl.where(u >= 1.0 + eps_minus, eps_minus, tl.math.log(u))
    # log = tl.log(tl.maximum(u, 1e-38))
    return -inv_lambd * log


@triton.jit
def transform_exponential_f32_fast(u, inv_lambd, eps_minus):
    # The guard may only special-case the u == 1 endpoint, like the precise
    # variant. It used to be `u >= 1.0 - 1e-4`, which pinned the whole
    # 1e-4-probability band next to 1 to `y == 0.5 * eps` (5.96e-8 for float32).
    # That single atom carried ~100x the true probability mass below 1e-5 and
    # broke exponential-race / Gumbel-max sampling. The wide band existed to
    # hide the polynomial's non-zero constant term, which is now removed in
    # `safe_fast_log_f32`. See Issue #7040.
    log = tl.where(u >= 1.0 + eps_minus, eps_minus, safe_fast_log_f32(u))
    return -inv_lambd * log


if device.vendor_name == "iluvatar":
    transform_exponential_f32 = transform_exponential_f32_precise
else:
    transform_exponential_f32 = transform_exponential_f32_fast

# Largest BLOCK among the autotune configs below. A launch grid rounds N up to
# whole programs and the masked tail lanes still draw from the philox stream, so
# a call may consume up to one extra program's worth of counters. The generator
# offset has to reserve at least what the kernel consumes, otherwise the next
# call replays part of this call's random stream. See Issue #7162.
_MAX_BLOCK = 512


@triton.jit
def transform_exponential_f64(u, inv_lambd, eps_minus):
    log = tl.where(u >= 1.0 + eps_minus, eps_minus, safe_fast_log_f64(u))
    return -inv_lambd * log


@libentry()
@libtuner(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 512}, num_warps=8, num_stages=3),
    ],
    key=["N"],
    strategy=["align32"],
)
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def fused_exponential_kernel_f32_unroll8(
    out_ptr, N, inv_lambd, eps_minus, philox_seed, philox_offset, BLOCK: tl.constexpr
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)

    pid = tl.program_id(0)
    block_start = pid * BLOCK * 2
    offsets = block_start + tl.arange(0, BLOCK)

    c0_first = c0 + offsets * 4
    c0_second = c0_first + BLOCK * 4
    z = c0_first * 0

    r0_0, r1_0, r2_0, r3_0 = tl.philox(philox_seed, c0_first, c1, z, z)
    r0_1, r1_1, r2_1, r3_1 = tl.philox(philox_seed, c0_second, c1, z, z)

    y0_0 = transform_exponential_f32(uint_to_uniform_float(r0_0), inv_lambd, eps_minus)
    y1_0 = transform_exponential_f32(uint_to_uniform_float(r1_0), inv_lambd, eps_minus)
    y2_0 = transform_exponential_f32(uint_to_uniform_float(r2_0), inv_lambd, eps_minus)
    y3_0 = transform_exponential_f32(uint_to_uniform_float(r3_0), inv_lambd, eps_minus)

    y0_1 = transform_exponential_f32(uint_to_uniform_float(r0_1), inv_lambd, eps_minus)
    y1_1 = transform_exponential_f32(uint_to_uniform_float(r1_1), inv_lambd, eps_minus)
    y2_1 = transform_exponential_f32(uint_to_uniform_float(r2_1), inv_lambd, eps_minus)
    y3_1 = transform_exponential_f32(uint_to_uniform_float(r3_1), inv_lambd, eps_minus)

    base_off = pid.to(tl.uint64) * BLOCK * 8
    off0 = base_off + tl.arange(0, BLOCK)
    off1 = off0 + BLOCK
    off2 = off1 + BLOCK
    off3 = off2 + BLOCK
    off4 = off3 + BLOCK
    off5 = off4 + BLOCK
    off6 = off5 + BLOCK
    off7 = off6 + BLOCK

    tl.store(out_ptr + off0, y0_0, mask=off0 < N)
    tl.store(out_ptr + off1, y1_0, mask=off1 < N)
    tl.store(out_ptr + off2, y2_0, mask=off2 < N)
    tl.store(out_ptr + off3, y3_0, mask=off3 < N)
    tl.store(out_ptr + off4, y0_1, mask=off4 < N)
    tl.store(out_ptr + off5, y1_1, mask=off5 < N)
    tl.store(out_ptr + off6, y2_1, mask=off6 < N)
    tl.store(out_ptr + off7, y3_1, mask=off7 < N)


@libentry()
@libtuner(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 512}, num_warps=8, num_stages=3),
    ],
    key=["N"],
    strategy=["align32"],
)
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def fused_exponential_kernel_f32(
    out_ptr, N, inv_lambd, eps_minus, philox_seed, philox_offset, BLOCK: tl.constexpr
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)

    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    c0 += i
    z = c0 * 0
    r0, r1, r2, r3 = tl.philox(philox_seed, c0, c1, z, z)

    y0 = transform_exponential_f32(uint_to_uniform_float(r0), inv_lambd, eps_minus)
    y1 = transform_exponential_f32(uint_to_uniform_float(r1), inv_lambd, eps_minus)
    y2 = transform_exponential_f32(uint_to_uniform_float(r2), inv_lambd, eps_minus)
    y3 = transform_exponential_f32(uint_to_uniform_float(r3), inv_lambd, eps_minus)

    start = pid.to(tl.uint64) * BLOCK * 4
    off0 = start + tl.arange(0, BLOCK)
    off1 = off0 + BLOCK
    off2 = off1 + BLOCK
    off3 = off2 + BLOCK

    tl.store(out_ptr + off0, y0, mask=off0 < N)
    tl.store(out_ptr + off1, y1, mask=off1 < N)
    tl.store(out_ptr + off2, y2, mask=off2 < N)
    tl.store(out_ptr + off3, y3, mask=off3 < N)


@libentry()
@libtuner(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 512}, num_warps=8, num_stages=3),
    ],
    key=["N"],
    strategy=["align32"],
)
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def fused_exponential_kernel_f32_small(
    out_ptr, N, inv_lambd, eps_minus, philox_seed, philox_offset, BLOCK: tl.constexpr
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)

    pid = tl.program_id(0)
    base_idx = pid * BLOCK * 4
    c0_i = c0 + tl.arange(0, BLOCK)
    z = c0_i * 0

    r0, r1, r2, r3 = tl.philox(philox_seed, c0_i, c1, z, z)

    y0 = transform_exponential_f32(uint_to_uniform_float(r0), inv_lambd, eps_minus)
    y1 = transform_exponential_f32(uint_to_uniform_float(r1), inv_lambd, eps_minus)
    y2 = transform_exponential_f32(uint_to_uniform_float(r2), inv_lambd, eps_minus)
    y3 = transform_exponential_f32(uint_to_uniform_float(r3), inv_lambd, eps_minus)

    off0 = base_idx + tl.arange(0, BLOCK)
    off1 = off0 + BLOCK
    off2 = off1 + BLOCK
    off3 = off2 + BLOCK

    tl.store(out_ptr + off0, y0, mask=off0 < N)
    tl.store(out_ptr + off1, y1, mask=off1 < N)
    tl.store(out_ptr + off2, y2, mask=off2 < N)
    tl.store(out_ptr + off3, y3, mask=off3 < N)


@libentry()
@libtuner(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 256}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK": 512}, num_warps=8, num_stages=3),
    ],
    key=["N"],
    strategy=["align32"],
)
@triton.jit(do_not_specialize=["philox_seed", "philox_offset", "N"])
def fused_exponential_kernel_f64(
    out_ptr, N, inv_lambd, eps_minus, philox_seed, philox_offset, BLOCK: tl.constexpr
):
    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)

    pid = tl.program_id(0)
    base_idx = pid * BLOCK * 4
    block_offset = tl.arange(0, BLOCK)
    c0_base = c0 + block_offset
    z = c0_base * 0

    r0_0, r1_0, r2_0, r3_0 = tl.philox(philox_seed, c0_base, c1, z, z)
    r0_1, r1_1, r2_1, r3_1 = tl.philox(philox_seed, c0_base + BLOCK, c1, z, z)

    u0_0 = uint_to_uniform_float(paste_u64(r0_0, r2_0))
    u1_0 = uint_to_uniform_float(paste_u64(r1_0, r3_0))
    u0_1 = uint_to_uniform_float(paste_u64(r0_1, r2_1))
    u1_1 = uint_to_uniform_float(paste_u64(r1_1, r3_1))

    y0_0 = transform_exponential_f64(u0_0, inv_lambd, eps_minus)
    y1_0 = transform_exponential_f64(u1_0, inv_lambd, eps_minus)
    y0_1 = transform_exponential_f64(u0_1, inv_lambd, eps_minus)
    y1_1 = transform_exponential_f64(u1_1, inv_lambd, eps_minus)

    off0 = base_idx + tl.arange(0, BLOCK)
    off1 = off0 + BLOCK
    off2 = off1 + BLOCK
    off3 = off2 + BLOCK

    tl.store(out_ptr + off0, y0_0, mask=off0 < N)
    tl.store(out_ptr + off1, y1_0, mask=off1 < N)
    tl.store(out_ptr + off2, y0_1, mask=off2 < N)
    tl.store(out_ptr + off3, y1_1, mask=off3 < N)


@triton.jit(do_not_specialize=["seed", "offset", "N"])
def _exponential_cuda(Out, N, inv_lambd, eps_minus, seed, offset, B: tl.constexpr):
    pid = tl.program_id(0)
    lane = tl.arange(0, B)
    counter = offset.to(tl.uint64) + pid.to(tl.uint64) * B + lane.to(tl.uint64)
    lo = counter.to(tl.uint32)
    hi = (counter >> 32).to(tl.uint32)
    zero = tl.full((B,), 0, tl.uint32)
    r0, r1, r2, r3 = tl.philox(seed.to(tl.uint64), lo, hi, zero, zero)
    y0 = transform_exponential_f32_fast(uint_to_uniform_float(r0), inv_lambd, eps_minus)
    y1 = transform_exponential_f32_fast(uint_to_uniform_float(r1), inv_lambd, eps_minus)
    y2 = transform_exponential_f32_fast(uint_to_uniform_float(r2), inv_lambd, eps_minus)
    y3 = transform_exponential_f32_fast(uint_to_uniform_float(r3), inv_lambd, eps_minus)
    pos = pid.to(tl.int64) * (4 * B) + lane
    tl.store(Out + pos, y0, pos < N)
    tl.store(Out + pos + B, y1, pos + B < N)
    tl.store(Out + pos + 2 * B, y2, pos + 2 * B < N)
    tl.store(Out + pos + 3 * B, y3, pos + 3 * B < N)


class _ExponentialInplace(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd, generator):
        ctx.mark_dirty(x)
        return _exponential_impl(x, lambd, generator=generator)

    @staticmethod
    def backward(ctx, grad_output):
        return torch.zeros_like(grad_output), None, None


def exponential_(x, lambd: float = 1.0, *, generator=None):
    logger.debug("GEMS EXPONENTIAL_")
    if torch.is_grad_enabled() and x.requires_grad:
        return _ExponentialInplace.apply(x, lambd, generator)
    result = _exponential_impl(x, lambd, generator=generator)
    torch.autograd.graph.increment_version(x)
    return result


def _exponential_impl(x, lambd: float = 1.0, *, generator=None):
    logger.debug("GEMS EXPONENTIAL_")

    dtype = x.dtype
    device = x.device
    inplace = x.is_contiguous()
    assert dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)

    N = x.numel()
    if N == 0:
        return x
    inv_lambd = 1.0 / lambd
    eps_minus = -0.5 * torch.finfo(dtype).eps

    out = x if inplace else torch.empty_like(x)

    if (
        runtime.device.vendor_name == "nvidia"
        and x.is_cuda
        and dtype is not torch.float64
        and N < 65536
    ):
        block = 64
        blocks = triton.cdiv(N, 4 * block)
        with torch_device_fn.device(device):
            seed, offset = philox_backend_seed_offset(
                blocks * block, generator=generator
            )
            _exponential_cuda[(blocks,)](
                out,
                N,
                inv_lambd,
                eps_minus,
                seed,
                offset,
                block,
                num_warps=4,
            )
    elif dtype is torch.float64:
        UNROLL = 2
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
        # This kernel consumes 2 * BLOCK counters per launched program and the
        # wrapper launches one program per 2 * BLOCK outputs, i.e. up to N + 2 *
        # BLOCK counters per call.
        increment = N + 2 * _MAX_BLOCK
        philox_seed, philox_offset = philox_backend_seed_offset(
            increment, generator=generator
        )
        with torch_device_fn.device(device):
            fused_exponential_kernel_f64[grid](
                out, N, inv_lambd, eps_minus, philox_seed, philox_offset
            )
    elif dtype in (torch.float16, torch.bfloat16) and N < 65536:
        UNROLL = 4
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
        # Each program consumes BLOCK counters; reserve the tail program.
        increment = triton.cdiv(N, UNROLL) + _MAX_BLOCK
        philox_seed, philox_offset = philox_backend_seed_offset(
            increment, generator=generator
        )
        with torch_device_fn.device(device):
            fused_exponential_kernel_f32_small[grid](
                out, N, inv_lambd, eps_minus, philox_seed, philox_offset
            )
    else:
        UNROLL = 8
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK"] * UNROLL),)
        # This kernel draws one counter per output element, so a call consumes
        # up to N + 8 * BLOCK counters (not N // UNROLL).
        increment = N + UNROLL * _MAX_BLOCK
        philox_seed, philox_offset = philox_backend_seed_offset(
            increment, generator=generator
        )
        with torch_device_fn.device(device):
            fused_exponential_kernel_f32_unroll8[grid](
                out, N, inv_lambd, eps_minus, philox_seed, philox_offset
            )

    if not inplace:
        copy_func(out, out0=x)
    return x
