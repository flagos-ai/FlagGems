"""Fused Triton implementation of aten::conv_tbc (time-batch-channel 1D conv).

out[t, b, co] = bias[co] + sum_{k, ci} x[t + k - pad, b, ci] * w[k, ci, co]

Single fused gather-GEMM kernel: (t, b) are flattened into the GEMM row index
m = t * B + b and (k, ci) form the reduction, so no im2col intermediate is
materialised. Because m = t * B + b, the row block feeding tap k is row block
(m + (k - pad) * B), so the zero padding is just a row-range test on that
linear index and never needs a padded copy of x. All four tensors are
addressed with explicit strides, so no contiguity assumption is baked in.

The reduction loop is always cdiv(Cin, BLOCK_K) blocks deep and every tile
load carries masks, which makes any (BLOCK_M, BLOCK_N, BLOCK_K) combination
numerically legal - that is what allows the launch geometry to be searched
freely below.

Launch geometry is currently produced by a bounded @triton.autotune search
keyed on (M, N, Cin) (Triton appends the argument dtypes to that key, so each
dtype is tuned separately). Every configuration in the list is sized so that
its single-buffered (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * dtype_size footprint
stays inside the 64 KB per-workgroup LDS limit of this target even at fp32
element width, because a 64x128 tile with BLOCK_K = Cin = 128 would need
(64*128 + 128*128)*4 = 96 KB and is rejected at launch with OutOfResources.

This backend only accepts tl.dot(input_precision="ieee"), so the fp32 path is an
FMA accumulate; there is no tf32 tensor-core dot on this target.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


_CONFIGS = [
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16}, num_warps=2, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=2, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=8, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=1
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=1
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=1
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=8, num_stages=1
    ),
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 16}, num_warps=4, num_stages=3
    ),
    # Pipelined medium tiles: the kW-tap loop is short, so a deeper BLOCK_K with
    # num_stages=2 is worth measuring where the LDS budget allows it at fp32.
    triton.Config(
        {"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=1
    ),
    # Same large tiles as above but with fewer warps, for higher occupancy.
    triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=2
    ),
    triton.Config(
        {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2
    ),
]


@triton.jit
def _conv_tbc_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    M,
    N,
    Cin,
    kW,
    B,
    T,
    pad,
    sxt,
    sxb,
    sxc,
    swk,
    swc,
    swn,
    sb,
    sot,
    sob,
    son,
    HAS_BIAS: tl.constexpr,
    SINGLE_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    # (t, b) decomposition, hoisted out of the reduction loop.
    t = offs_m // B
    b = offs_m % B
    x_row = t * sxt + b * sxb
    o_row = t * sot + b * sob
    n_off = offs_n * son
    n_woff = offs_n * swn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if SINGLE_K:
        ck = offs_k
        k_mask = ck < Cin
        x_col = ck * sxc
        w_row = ck * swc
        for k in range(0, kW):
            d = k - pad
            ts = t + d
            row_ok = m_mask & (ts >= 0) & (ts < T)
            src = x_row + d * sxt
            a = tl.load(
                x_ptr + src[:, None] + x_col[None, :],
                mask=row_ok[:, None] & k_mask[None, :],
                other=0.0,
            )
            wv = tl.load(
                w_ptr + k * swk + w_row[:, None] + n_woff[None, :],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc += tl.dot(a, wv, input_precision="ieee")
    else:
        nk = tl.cdiv(Cin, BLOCK_K)
        for k in range(0, kW):
            d = k - pad
            ts = t + d
            row_ok = m_mask & (ts >= 0) & (ts < T)
            src = x_row + d * sxt
            for ki in range(0, nk):
                ck = ki * BLOCK_K + offs_k
                k_mask = ck < Cin
                a = tl.load(
                    x_ptr + src[:, None] + (ck * sxc)[None, :],
                    mask=row_ok[:, None] & k_mask[None, :],
                    other=0.0,
                )
                wv = tl.load(
                    w_ptr + k * swk + (ck * swc)[:, None] + n_woff[None, :],
                    mask=k_mask[:, None] & n_mask[None, :],
                    other=0.0,
                )
                acc += tl.dot(a, wv, input_precision="ieee")

    if HAS_BIAS:
        bv = tl.load(bias_ptr + offs_n * sb, mask=n_mask, other=0.0)
        acc += bv.to(tl.float32)[None, :]

    tl.store(
        out_ptr + o_row[:, None] + n_off[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


_tuned_kernel = triton.autotune(configs=_CONFIGS, key=["M", "N", "Cin"])(
    _conv_tbc_kernel
)

# Per-(shape, dtype) memo of the configuration Triton's tuner selected. The
# tuner itself costs roughly 1.5-2us of Python per launch, which is a large
# fraction of the ~9-16us the launch-bound shapes take end to end, so the
# tuning is done once and the resulting configuration is then launched through
# the bare JIT kernel with no Autotuner in the dispatch path.
_TUNED = {}


def _cdiv(a, b):
    return (a + b - 1) // b


def conv_tbc(self=None, weight=None, bias=None, pad=0, out=None, **kwargs):
    logger.debug("GEMS_HYGON CONV_TBC")
    inp = self
    if inp is None:
        for name in ("input", "inp", "self", "x"):
            if name in kwargs:
                inp = kwargs.pop(name)
                break
    if weight is None and "weight" in kwargs:
        weight = kwargs.pop("weight")
    if bias is None and "bias" in kwargs:
        bias = kwargs.pop("bias")
    if "pad" in kwargs:
        pad = kwargs.pop("pad")

    pad = int(pad)
    T, B, Cin = inp.shape
    kW = weight.shape[0]
    Cout = weight.shape[2]
    Tout = T + 2 * pad - kW + 1

    if out is None:
        out = torch.empty((Tout, B, Cout), dtype=inp.dtype, device=inp.device)
    if Tout <= 0 or B == 0 or Cout == 0 or Cin == 0:
        return out

    M = Tout * B
    N = Cout
    has_bias = bias is not None and bias.numel() == N
    bias_arg = bias if has_bias else inp

    args = (
        inp,
        weight,
        bias_arg,
        out,
        M,
        N,
        Cin,
        kW,
        B,
        T,
        pad,
        inp.stride(0),
        inp.stride(1),
        inp.stride(2),
        weight.stride(0),
        weight.stride(1),
        weight.stride(2),
        bias.stride(0) if has_bias else 1,
        out.stride(0),
        out.stride(1),
        out.stride(2),
    )

    cfg = _TUNED.get((M, N, Cin, inp.dtype))
    if cfg is None:
        _tuned_kernel[
            lambda meta: (_cdiv(M, meta["BLOCK_M"]), _cdiv(N, meta["BLOCK_N"]))
        ](
            *args,
            HAS_BIAS=has_bias,
            SINGLE_K=False,
        )
        best = getattr(_tuned_kernel, "best_config", None)
        if best is not None:
            try:
                kw = best.kwargs
                _TUNED[(M, N, Cin, inp.dtype)] = (
                    kw["BLOCK_M"],
                    kw["BLOCK_N"],
                    kw["BLOCK_K"],
                    best.num_warps,
                    best.num_stages,
                )
            except Exception:
                pass
        return out

    bm, bn, bk, nw, ns = cfg
    _conv_tbc_kernel[(_cdiv(M, bm), _cdiv(N, bn))](
        *args,
        HAS_BIAS=has_bias,
        SINGLE_K=False,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out
