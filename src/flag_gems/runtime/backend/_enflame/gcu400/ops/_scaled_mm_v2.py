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

"""Recipe-driven scaled matrix multiplication (``aten::_scaled_mm_v2``).

This is the newer, recipe-driven spelling of the scaled matrix multiply.  It
computes ``mat_a @ mat_b`` where the operands are low precision (fp8/fp4) and
carry *decoding* scales which describe how the quantized values have to be
re-scaled:

* ``TensorWise``  -- one scalar factor per operand.
* ``RowWise``     -- one factor per row of ``mat_a`` / per column of ``mat_b``.

The recipes are handed over as integer lists (``recipe_a``/``recipe_b``),
optionally paired with a ``swizzle_a``/``swizzle_b`` describing how the scale
buffers have been shuffled in memory.

All arithmetic -- the contraction ``mat_a @ mat_b`` and the application of the
decoding scales -- happens inside the Triton kernels below; the Python wrapper
only validates the arguments and does shape/stride bookkeeping.

GCU400 note: the backend exposes a direct fp8 ``tl.dot`` only for
``float8_e4m3fn`` operands with non-fp8 outputs, where large ``BLOCK_K``
tiles (up to 512) are the dominant lever (the per-iteration SIP call cost
dominates small ``BLOCK_K``).  Every other combination -- fp8 outputs, or
``e5m2``/``fnuz`` operands -- routes to the production fp16-conversion
kernel from ``flag_gems.deprecated.cutlass_scaled_mm`` (shared with the
``aten::scaled_mm`` path), whose fp8 store lowering pins ``BLOCK_M``/``BLOCK_N``
to 32/64 for fp8 outputs.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.deprecated.cutlass_scaled_mm import _scaled_mm_fp8_kernel
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Decoding recipes accepted in ``recipe_a`` / ``recipe_b``.
RECIPE_TENSOR_WISE = 0
RECIPE_ROW_WISE = 1

# Swizzling patterns accepted in ``swizzle_a`` / ``swizzle_b``.
SWIZZLE_NONE = 0

# Scale granularity as seen by the kernel.
SCALE_TENSOR_WISE = 0
SCALE_ROW_WISE = 1

# The same modes, spelled as Triton compile-time constants.  A global read
# inside a ``@triton.jit`` body has to be an instantiated ``tl.constexpr``.
_SCALE_TENSOR_WISE = tl.constexpr(SCALE_TENSOR_WISE)

_MAT_B_TRANSPOSED_ERROR = "Expected mat2 to be transposed"
_OUT_DTYPE_ERROR = "Unsupported out_dtype for _scaled_mm_v2"
_CONTRACTION_DIM_ERROR = "contraction_dim is only supported for batched operands"

# GCU grid per-dimension hard limit (P19 family).
_GCU_GRID_LIMIT = 65535

# Direct-dot tile ladder, calibrated on GCU400/L600 with do_bench median
# (warmup 1000 ms / rep 100 ms), fp8 e4m3 operands + bf16 output:
#   128^3   -> (64, 128, BK<=512)  4.7/5.7 us   (launch-bound)
#   512^3   -> (128, 128, BK<=512)  6.5/7.1 us
#   1024^3  -> (128, 256, BK<=512) 14.3/15.5 us (vs 94.5/96.5 us baseline)
#   4096^3  -> (128, 256, BK<=512) 383/396 us   (359 TFLOPS)
# num_warps=2 beats 4 across the whole range; num_stages is flat.  BLOCK_K=1024
# is banned: no gain at 1024^3 and (128,256,1024) fails accuracy at 4096^3.
_SMALL_MN = 1 << 16
_MID_MN = 1 << 18
_TILE_SMALL = (64, 128)
_TILE_MID = (128, 128)
_TILE_LARGE = (128, 256)
_DIRECT_NUM_WARPS = 2


# Direct-dot BLOCK_K ladder.  Only these values are safe for the direct fp8
# dot on GCU400: a partial K-tail mask inside the dot loop miscompiles
# (silent NaN, data-dependent; reproduced on K=300/700 tails), and
# BLOCK_K=1024 miscompiles on 4096^3.  Shapes whose K is not divisible by
# any ladder entry fall back to the conversion kernel.
_DIRECT_BK_LADDER = (512, 256, 128)


@libentry()
@triton.jit
def _scaled_mm_v2_kernel(
    A,
    B,
    ScaleA,
    ScaleB,
    Bias,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    SCALE_A_MODE: tl.constexpr,
    SCALE_B_MODE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Tiled GEMM with the decoding scales folded into the accumulation.

    ``ScaleA``/``ScaleB`` are read according to ``SCALE_A_MODE``/``SCALE_B_MODE``
    (a single broadcast element for ``TensorWise``, one element per row/column
    for ``RowWise``) and multiply the accumulator before it is written out.
    The fp8 operands feed ``tl.dot`` directly with an fp32 accumulator.

    The host only launches this kernel when ``K % BLOCK_K == 0``: a partial
    K-tail mask inside the dot loop miscompiles on GCU (silent NaN columns,
    data-dependent), and ``BLOCK_K`` beyond 512 miscompiles as well, so both
    cases are routed to the conversion kernel instead.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs, mask=offs_m[:, None] < M, other=0.0)
        b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc, max_num_imprecise_acc=32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if SCALE_A_MODE == _SCALE_TENSOR_WISE:
        scale_a = tl.full((BLOCK_M,), tl.load(ScaleA), dtype=tl.float32)
    else:
        scale_a = tl.load(ScaleA + offs_m, mask=offs_m < M, other=0.0)

    if SCALE_B_MODE == _SCALE_TENSOR_WISE:
        scale_b = tl.full((BLOCK_N,), tl.load(ScaleB), dtype=tl.float32)
    else:
        scale_b = tl.load(ScaleB + offs_n, mask=offs_n < N, other=0.0)

    acc = acc * scale_a[:, None] * scale_b[None, :]

    if HAS_BIAS:
        acc += tl.load(Bias + offs_n, mask=offs_n < N, other=0.0)[None, :].to(
            tl.float32
        )

    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=c_mask)


def _float8_dtypes():
    return tuple(
        getattr(torch, name)
        for name in (
            "float8_e4m3fn",
            "float8_e5m2",
            "float8_e4m3fnuz",
            "float8_e5m2fnuz",
        )
        if hasattr(torch, name)
    )


def _is_float8_dtype(dtype):
    return dtype in _float8_dtypes()


def _fit_grid_axis(size, block):
    while triton.cdiv(size, block) > _GCU_GRID_LIMIT:
        if block >= 32768:
            raise ValueError(
                f"_scaled_mm_v2: grid limit {_GCU_GRID_LIMIT} exceeded "
                f"for extent {size}"
            )
        block *= 2
    return block


def _launch_config(m_size, n_size, k_size, mat_a_dtype, out_dtype):
    """Deterministic tile dispatch (no runtime autotuning).

    ``float8_e4m3fn`` operands with a non-fp8 output take the direct-dot
    ladder measured on GCU400 -- but only when ``K`` is a multiple of a safe
    ``BLOCK_K``; everything else (fp8 outputs, other fp8 encodings, ragged
    ``K``) reuses the validated fp16-conversion kernel and tile table of the
    ``scaled_mm`` path.
    """
    if out_dtype in _float8_dtypes():
        # fp8 store lowering requires 32/64 output tiles (m32 matrix write).
        return False, 32, 64, 32
    if mat_a_dtype != torch.float8_e4m3fn:
        # No direct fp8 dot for e5m2/fnuz encodings; convert through fp16.
        return False, 64, 128, 32

    block_k = 0
    for candidate in _DIRECT_BK_LADDER:
        if k_size % candidate == 0:
            block_k = candidate
            break
    if block_k == 0:
        # Ragged K cannot use the direct dot (K-tail mask miscompile);
        # the conversion kernel masks K natively and is production-proven.
        return False, 64, 128, 32

    if m_size * n_size <= _SMALL_MN:
        block_m, block_n = _TILE_SMALL
    elif m_size * n_size <= _MID_MN:
        block_m, block_n = _TILE_MID
    else:
        block_m, block_n = _TILE_LARGE
    block_m = _fit_grid_axis(m_size, block_m)
    block_n = _fit_grid_axis(n_size, block_n)
    return True, block_m, block_n, block_k


def _parse_recipe(recipe, name):
    """Normalise ``recipe_a``/``recipe_b`` into a single recipe constant."""
    if recipe is None or len(recipe) == 0:
        return RECIPE_ROW_WISE
    if len(recipe) != 1:
        raise ValueError(
            f"{name} must describe exactly one scaling recipe, got {len(recipe)}"
        )
    value = int(recipe[0])
    if value not in (RECIPE_TENSOR_WISE, RECIPE_ROW_WISE):
        raise ValueError(f"unsupported scaling recipe {value} for {name}")
    return value


def _parse_swizzle(swizzle, name):
    """Reject swizzled scale buffers; only a plain layout is supported."""
    if swizzle is None or len(swizzle) == 0:
        return SWIZZLE_NONE
    if len(swizzle) != 1:
        raise ValueError(
            f"{name} must describe exactly one swizzle pattern, got {len(swizzle)}"
        )
    value = int(swizzle[0])
    if value != SWIZZLE_NONE:
        raise ValueError(f"unsupported swizzle pattern {value} for {name}")
    return SWIZZLE_NONE


def _parse_scale_list(scales, name):
    if scales is None:
        raise ValueError(f"{name} must be a list of tensors")
    if len(scales) != 1:
        raise ValueError(f"{name} must contain exactly one tensor, got {len(scales)}")
    return scales[0]


def _prepare_scale(scale, *, recipe, length, name):
    """Validate a decoding scale and flatten it into the layout the kernel reads.

    ``TensorWise`` scales hold a single element; ``RowWise`` scales hold one
    factor per row of ``mat_a`` (or column of ``mat_b``) and may be handed over
    either 1D or in the ``(length, 1)`` / ``(1, length)`` shapes the operator
    documents.
    """
    if scale.dtype != torch.float32:
        raise ValueError(f"{name} must be float32, got {scale.dtype}")

    if recipe == RECIPE_TENSOR_WISE:
        if scale.numel() != 1:
            raise ValueError(f"{name} must hold one element, got {scale.numel()}")
        return scale.reshape(1).contiguous()

    if scale.numel() != length:
        raise ValueError(
            f"{name} must have the same length as mat, "
            f"got {scale.numel()} instead of {length}"
        )
    return scale.reshape(length).contiguous()


def _resolve_out_dtype(mat_a, out_dtype):
    if out_dtype is None:
        return mat_a.dtype
    supported = (torch.float32, torch.float16, torch.bfloat16) + _float8_dtypes()
    if out_dtype not in supported:
        raise ValueError(f"{_OUT_DTYPE_ERROR}: {out_dtype}")
    return out_dtype


def _scaled_mm_v2(
    mat_a,
    mat_b,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    bias=None,
    out_dtype=None,
    contraction_dim=None,
    use_fast_accum=False,
):
    logger.debug("GEMS_ENFLAME_GCU400 _SCALED_MM_V2")
    if contraction_dim:
        raise ValueError(_CONTRACTION_DIM_ERROR)

    if mat_a.dim() != 2 or mat_b.dim() != 2:
        raise ValueError("_scaled_mm_v2 expects 2D operands")
    if mat_a.dtype != mat_b.dtype:
        raise ValueError(
            f"mat_a and mat_b must have the same dtype, "
            f"got {mat_a.dtype} and {mat_b.dtype}"
        )
    if not _is_float8_dtype(mat_a.dtype):
        raise ValueError(f"expected mat_a to be a float8 matrix, got {mat_a.dtype}")

    m_size, k_size = mat_a.shape
    k_b, n_size = mat_b.shape
    if k_size != k_b:
        raise ValueError(
            f"mat_a and mat_b shapes cannot be multiplied ({k_size} and {k_b})"
        )
    # ``mat_b`` is contracted along its leading dimension, so it has to be
    # handed over in the transposed (column major) layout.
    if mat_b.stride(0) != 1:
        raise ValueError(_MAT_B_TRANSPOSED_ERROR)
    if mat_a.stride(1) != 1:
        mat_a = mat_a.contiguous()

    recipe_a = _parse_recipe(recipe_a, "recipe_a")
    recipe_b = _parse_recipe(recipe_b, "recipe_b")
    _parse_swizzle(swizzle_a, "swizzle_a")
    _parse_swizzle(swizzle_b, "swizzle_b")

    scale_a = _prepare_scale(
        _parse_scale_list(scale_a, "scale_a"),
        recipe=recipe_a,
        length=m_size,
        name="scale_a",
    )
    scale_b = _prepare_scale(
        _parse_scale_list(scale_b, "scale_b"),
        recipe=recipe_b,
        length=n_size,
        name="scale_b",
    )

    if bias is not None:
        if bias.numel() != n_size:
            raise ValueError(f"bias must have {n_size} elements, got {bias.numel()}")
        bias = bias.reshape(n_size).contiguous()

    out_dtype = _resolve_out_dtype(mat_a, out_dtype)
    out = torch.empty((m_size, n_size), dtype=out_dtype, device=mat_a.device)
    if out.numel() == 0:
        return out

    if k_size == 0:
        # An empty contraction is a zero matrix plus the decoding bias; a
        # GCU fp8-output kernel cannot compile with an empty K loop
        # (llvm.fptrunc -> i8), so serve the degenerate case on the host.
        if bias is not None:
            out.copy_(bias.reshape(1, n_size).expand(m_size, n_size))
        else:
            out.zero_()
        return out

    row_a = scale_a.numel() != 1
    row_b = scale_b.numel() != 1
    direct, block_m, block_n, block_k = _launch_config(
        m_size, n_size, k_size, mat_a.dtype, out_dtype
    )
    grid = (triton.cdiv(m_size, block_m), triton.cdiv(n_size, block_n))
    with torch_device_fn.device(mat_a.device):
        if direct:
            _scaled_mm_v2_kernel[grid](
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                bias,
                out,
                m_size,
                n_size,
                k_size,
                mat_a.stride(0),
                mat_a.stride(1),
                mat_b.stride(0),
                mat_b.stride(1),
                out.stride(0),
                out.stride(1),
                SCALE_A_MODE=(
                    SCALE_TENSOR_WISE
                    if recipe_a == RECIPE_TENSOR_WISE
                    else SCALE_ROW_WISE
                ),
                SCALE_B_MODE=(
                    SCALE_TENSOR_WISE
                    if recipe_b == RECIPE_TENSOR_WISE
                    else SCALE_ROW_WISE
                ),
                HAS_BIAS=bias is not None,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=_DIRECT_NUM_WARPS,
                num_stages=1,
            )
        else:
            _scaled_mm_fp8_kernel[grid](
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                bias,
                out,
                m_size,
                n_size,
                k_size,
                mat_a.stride(0),
                mat_a.stride(1),
                mat_b.stride(0),
                mat_b.stride(1),
                out.stride(0),
                out.stride(1),
                row_a,
                row_b,
                bias is not None,
                block_m,
                block_n,
                block_k,
                False,
            )
    return out
