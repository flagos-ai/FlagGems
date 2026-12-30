# Kunlunxin (XPU) override of `negative`.
#
# `negative` is functionally identical to `neg` (both compute -x), and kunlunxin
# already ships a tuned override for neg (`_kunlunxin/ops/neg.py`, a
# `pointwise_dynamic` with the XPU-tuned CodeGenConfig). But `negative` was NOT
# overridden, so it fell back to the generic hand-written kernel
# (`ops/negative.py`) with a fixed `BLOCK_SIZE=1024` + `grid=cdiv(n,1024)` and no
# XPU tuning -> launch-bound / discrete slow path on large shapes (IR baseline
# `harness/perf_ir_3/ir-negative-dev5.log`: large shapes gems 0.04-0.17, plus
# per-shape first-compile warmup spikes to 240-390ms).
#
# Fix: reuse the exact tuned neg recipe by delegating to it. Zero algorithm
# change (both are -x), zero correctness risk.
import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic
from .neg import neg_func

logger = logging.getLogger(__name__)

# The tuned neg_func enables vectorization for same-width dtypes, which lowers
# `-x` on narrow integers to vector subs (`v64i8 = sub`, `v128i16 = sub`); the
# XPU LLVM DAG selector cannot select those ("LLVM ERROR: Cannot select") once
# the dense tile is large enough to vectorize. Keep vectorization off for the
# 8/16-bit integer path with the same isCloseVectorization switch used for
# narrow-integer widen kernels; float negation stays on the tuned neg_func.
_INT_CONFIG = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=True,
    kunlunAutoGrid=True,
    unroll_num=8,
)

_UNVECTORIZED_INT_DTYPES = (torch.int8, torch.uint8, torch.int16)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=_INT_CONFIG)
@triton.jit
def negative_int_func(x):
    return -x


# bfloat16 negation is a pure sign-bit flip. neg_func compiles `-x` on bf16
# to a slow path (~0.76x native on the 16M-element core shapes); flipping the
# sign bits of two packed bf16 lanes per int32 word with a large 1D tile is
# bit-exact for +/-0, inf, NaN and subnormals and runs at fp16 speed (~0.94x).
_BF16_WORD_MASK = -2147450880  # 0x80008000
_XOR_SMALL_MAX = 1 << 16  # words; matches the validated packed-word cutoff
_XOR_SMALL_BLOCK, _XOR_SMALL_WARPS = 1024, 4
_XOR_LARGE_BLOCK, _XOR_LARGE_WARPS = 262144, 16


@triton.jit
def _neg_bf16_xor_kernel(in_ptr, out_ptr, nw, MASK: tl.constexpr, BLOCK: tl.constexpr):
    ip = in_ptr.to(tl.pointer_type(tl.int32))
    op = out_ptr.to(tl.pointer_type(tl.int32))
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
    m = offs < nw
    x = tl.load(ip + offs, mask=m)
    tl.store(op + offs, x ^ MASK, mask=m)


def _try_launch_bf16_xor(src, out):
    """Launch the bit-exact packed bf16 sign-flip kernel when applicable."""
    if src.dtype != torch.bfloat16:
        return False
    if not (src.is_contiguous() and out.is_contiguous()):
        return False
    n = src.numel()
    if n == 0:
        return True
    # Two bf16 lanes share one int32 word; the odd element, an unaligned
    # storage offset, or an unaligned pointer falls back to neg_func.
    if (n & 1) or (src.storage_offset() & 1) or (out.storage_offset() & 1):
        return False
    if (src.data_ptr() & 3) or (out.data_ptr() & 3):
        return False
    nw = n >> 1
    if nw <= _XOR_SMALL_MAX:
        blk, warps = _XOR_SMALL_BLOCK, _XOR_SMALL_WARPS
    else:
        blk, warps = _XOR_LARGE_BLOCK, _XOR_LARGE_WARPS
    _neg_bf16_xor_kernel[((nw + blk - 1) // blk,)](
        src, out, nw, MASK=_BF16_WORD_MASK, BLOCK=blk, num_warps=warps
    )
    return True


def negative(A):
    logger.debug("GEMS_KUNLUNXIN NEGATIVE")
    if A.dtype in _UNVECTORIZED_INT_DTYPES:
        return negative_int_func(A)
    if A.is_floating_point():
        out = torch.empty_like(A)
        if _try_launch_bf16_xor(A, out):
            return out
        return neg_func(A, out0=out)
    return neg_func(A)
