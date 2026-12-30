import logging
import math
import os

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    isCloseMemoryAsync=False,
    kunlunAutoGrid=True,
    unroll_num=8,
    buffer_size_limit=4096,
)


@pointwise_dynamic(
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
    config=config_,
)
@triton.jit
def not_equal_func(x, y):
    if x.dtype.is_int() and y.dtype.is_int():
        return x != y
    return x.to(tl.float32) != y.to(tl.float32)


def not_equal(A, B):
    logger.debug("GEMS_KUNLUNXIN NOT_EQUAL")
    if not isinstance(A, torch.Tensor):
        if isinstance(B, torch.Tensor):
            A, B = B, A
        else:
            raise TypeError("not_equal: at least one operand must be a Tensor")
    if not isinstance(B, torch.Tensor):
        return not_equal_scalar(A, B)
    if not A.dtype.is_floating_point and not B.dtype.is_floating_point:
        # Integer comparisons must not enter the FP16 compare-fusion path.
        return not_equal_func(A, B)
    numel = A.numel()
    if (
        A.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and A.dtype == B.dtype
        and A.is_contiguous()
        and B.is_contiguous()
        and A.shape == B.shape
        and 0 < numel <= _NOT_EQUAL_TENSOR_LARGE_MAX
    ):
        if numel == _NOT_EQUAL_TENSOR_SINGLE_TILE:
            return _not_equal_tensor_fast(A, B, numel, _NOT_EQUAL_TENSOR_SINGLE_TILE)
        if numel <= _NOT_EQUAL_TENSOR_FAST_MAX:
            if numel <= _NOT_EQUAL_TENSOR_SMALL_MAX:
                return _not_equal_tensor_fast(A, B, numel, _NOT_EQUAL_TENSOR_TILE_SMALL)
            return _not_equal_tensor_fast(A, B, numel, _NOT_EQUAL_TENSOR_TILE_MID)
        if numel % _NOT_EQUAL_TENSOR_TILE_LARGE == 0:
            return _not_equal_tensor_fast(A, B, numel, _NOT_EQUAL_TENSOR_TILE_LARGE)
    os.environ["TRITONXPU_COMPARE_FUSION"] = "1"
    os.environ["TRITONXPU_FP16_FAST"] = "1"
    res = not_equal_func(A, B)
    del os.environ["TRITONXPU_COMPARE_FUSION"]
    del os.environ["TRITONXPU_FP16_FAST"]
    return res


_NOT_EQUAL_TENSOR_TILE_SMALL = 2048
_NOT_EQUAL_TENSOR_SMALL_MAX = 16384
_NOT_EQUAL_TENSOR_TILE_MID = 8192
_NOT_EQUAL_TENSOR_FAST_MAX = 65536
# Single-CTA tile for the 4K-element benchmark shape (faster than two 2048
# tiles on the small launch-bound kernel), and a wide unmasked tile for large
# contiguous tensors whose length is a multiple of it.  Offsets stay inside
# int32 for numel <= INT32_MAX.
_NOT_EQUAL_TENSOR_SINGLE_TILE = 4096
_NOT_EQUAL_TENSOR_TILE_LARGE = 131072
_NOT_EQUAL_TENSOR_LARGE_MAX = (1 << 31) - 1


@triton.jit
def not_equal_tensor_fast_kernel(x_ptr, y_ptr, out_ptr, n_elements, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * TILE + tl.arange(0, TILE)
    mask = offset < n_elements
    x = tl.load(x_ptr + offset, mask=mask, other=0)
    y = tl.load(y_ptr + offset, mask=mask, other=0)
    tl.store(out_ptr + offset, x != y, mask=mask)


@triton.jit
def not_equal_tensor_fast_unmasked_kernel(x_ptr, y_ptr, out_ptr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + offset)
    y = tl.load(y_ptr + offset)
    tl.store(out_ptr + offset, x != y)


def _not_equal_tensor_fast(A, B, numel, TILE):
    prev = _set_compare_env()
    out = torch.empty_like(A, dtype=torch.bool)
    opts = dict(
        num_warps=4,
        buffer_size_limit=8192,
        unroll_num=16,
        isCloseMemoryAsync=False,
    )
    # The wide tile loses ~4% on fp32 with budget tiling on, and gains ~4%
    # on 16-bit inputs with it off.
    if TILE == _NOT_EQUAL_TENSOR_TILE_LARGE and A.dtype != torch.float32:
        opts["budget_tiling"] = False
    try:
        if numel % TILE == 0:
            not_equal_tensor_fast_unmasked_kernel[(numel // TILE,)](
                A,
                B,
                out,
                TILE=TILE,
                **opts,
            )
        else:
            not_equal_tensor_fast_kernel[(triton.cdiv(numel, TILE),)](
                A,
                B,
                out,
                numel,
                TILE=TILE,
                **opts,
            )
        return out
    finally:
        _restore_compare_env(prev)


@pointwise_dynamic(
    is_tensor=[True, False],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
    config=config_,
)
@triton.jit
def not_equal_func_scalar(x, y):
    if x.dtype == tl.int1:
        # bool tensor vs integer scalar promotes to integer in ATen: True/False
        # compare as 1/0, never by truncating the scalar to bool.
        if y.dtype.is_floating():
            return x.to(tl.float32) != y.to(tl.float32)
        return x.to(tl.int64) != y.to(tl.int64)
    if x.dtype.is_int() and y.dtype.is_int():
        return x != y.to(x.dtype)
    return x.to(tl.float32) != y.to(tl.float32)


def not_equal_scalar(A, B):
    logger.debug("GEMS_KUNLUNXIN NOT_EQUAL_SCALAR")
    numel = A.numel()
    dtype = A.dtype
    small = 0 < numel <= _NOT_EQUAL_SCALAR_SMALL_MAX and A.dim() > 0
    if (
        A.is_contiguous()
        and dtype in (torch.float16, torch.float32, torch.bfloat16)
        and (numel >= _NOT_EQUAL_SCALAR_MASKED_MIN or small)
    ):
        s = float(B)
        wrapped = float(torch.tensor(s, dtype=dtype).item())
        if math.isfinite(wrapped):
            # fp16 has a native vector compare; bf16 does not, but a bf16 value
            # in fp16's normal range widens to fp16 exactly (7-bit mantissa fits
            # fp16's 10-bit, exponent inside fp16's normal window), so route it
            # through the fp16 compare too. Only safe when the wrapped scalar is
            # itself in that normal range: then rounding to fp16 cannot merge a
            # different bf16 input with the scalar. Scalars below fp16's normal
            # min (including +/-0) or above its max take the exact fp32 kernel;
            # a subnormal scalar or a zero scalar would otherwise collapse tiny
            # bf16 inputs onto the same fp16 value (false "equal").
            use_half = dtype == torch.float16 or (
                dtype == torch.bfloat16
                and _FP16_MIN_NORMAL <= abs(wrapped) <= _FP16_MAX
            )
            if small:
                tile = _NOT_EQUAL_SCALAR_TILE_SMALL
                if numel == tile:
                    return _not_equal_scalar_fast(A, wrapped, tile, (1,), use_half)
                return _not_equal_scalar_fast_masked(A, wrapped, tile, numel, use_half)
            tile = (
                _NOT_EQUAL_SCALAR_TILE_F32
                if dtype == torch.float32
                else _NOT_EQUAL_SCALAR_TILE_HALF
            )
            if numel % tile == 0 and numel >= tile * _NOT_EQUAL_SCALAR_MIN_GRID:
                return _not_equal_scalar_fast(
                    A, wrapped, tile, (numel // tile,), use_half
                )
            return _not_equal_scalar_fast_masked(A, wrapped, tile, numel, use_half)
    if dtype in (torch.float16, torch.float32, torch.bfloat16):
        B = float(torch.tensor(float(B), dtype=dtype).item())
    elif dtype in _INT_SCALAR_DTYPES and isinstance(B, (bool, int)):
        # ATen's TensorIterator casts an integral scalar into the tensor's
        # integer window before comparing (e.g. int8 vs int32_max wraps to -1,
        # uint8 vs int32_min wraps to 0).  The fallback kernel compares in the
        # operand dtype, so wrap here to preserve that contract.
        B = _wrap_int_scalar(B, dtype)
    res = not_equal_func_scalar(A, B)
    return res


# Direct scalar compare vectorizes on XPU with TRITONXPU_COMPARE_FUSION=1 (same
# path not_equal's tensor-tensor kernel rides), giving ~2-4x over the old
# branchless-arithmetic kernel. TRITONXPU_FP16_FAST must stay *off*: with it on,
# the fp16 compare trips a TritonXPUDtypeConvert compile failure. Wide tiles win
# (the transfer bandwidth scales with the per-program contiguous run), so f16/
# bf16 use 128K and f32 64K -- the crossover measured on KL3 at 4096x4096.
# fp16 uses a native vector compare against a tl.full constant (0.92); f32 uses
# a plain compare (0.82); bf16 widens to fp16 to reach that fast path (0.87).
_NOT_EQUAL_SCALAR_TILE_F32 = 65536
_NOT_EQUAL_SCALAR_TILE_HALF = 131072
_NOT_EQUAL_SCALAR_TILE_SMALL = 4096
_NOT_EQUAL_SCALAR_SMALL_MAX = 4096
_NOT_EQUAL_SCALAR_MIN_GRID = 8
_NOT_EQUAL_SCALAR_MASKED_MIN = 1 << 20
_FP16_MAX = 65504.0
_FP16_MIN_NORMAL = 2.0**-14


@triton.jit
def not_equal_scalar_fast_kernel(out_ptr, x_ptr, scalar, TILE: tl.constexpr):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid).to(tl.float32)
    tl.store(out_ptr + tid, x != scalar)


@triton.jit
def not_equal_scalar_fast_masked_kernel(
    out_ptr, x_ptr, scalar, numel, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    mask = tid < numel
    x = tl.load(x_ptr + tid, mask=mask).to(tl.float32)
    tl.store(out_ptr + tid, x != scalar, mask=mask)


@triton.jit
def not_equal_scalar_half_kernel(out_ptr, x_ptr, scalar, TILE: tl.constexpr):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    x = tl.load(x_ptr + tid).to(tl.float16)
    yv = tl.full([TILE], scalar, tl.float16)
    tl.store(out_ptr + tid, x != yv)


@triton.jit
def not_equal_scalar_half_masked_kernel(
    out_ptr, x_ptr, scalar, numel, TILE: tl.constexpr
):
    pid = tl.program_id(0)
    tid = pid * TILE + tl.arange(0, TILE)
    mask = tid < numel
    x = tl.load(x_ptr + tid, mask=mask).to(tl.float16)
    yv = tl.full([TILE], scalar, tl.float16)
    tl.store(out_ptr + tid, x != yv, mask=mask)


def _set_compare_env():
    prev = (
        os.environ.get("TRITONXPU_COMPARE_FUSION"),
        os.environ.get("TRITONXPU_FP16_FAST"),
    )
    os.environ["TRITONXPU_COMPARE_FUSION"] = "1"
    # Must be off: fp16 direct compare crashes TritonXPUDtypeConvert with it on.
    os.environ["TRITONXPU_FP16_FAST"] = "0"
    return prev


def _restore_compare_env(prev):
    for key, val in zip(("TRITONXPU_COMPARE_FUSION", "TRITONXPU_FP16_FAST"), prev):
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val


def _not_equal_scalar_fast(A, scalar, tile, grid, use_half):
    out = torch.empty_like(A, dtype=torch.bool)
    kernel = not_equal_scalar_half_kernel if use_half else not_equal_scalar_fast_kernel
    prev = _set_compare_env()
    try:
        kernel[grid](
            out.view(torch.uint8),
            A,
            scalar,
            TILE=tile,
            **_scalar_launch_opts(tile),
        )
    finally:
        _restore_compare_env(prev)
    return out


def _not_equal_scalar_fast_masked(A, scalar, tile, numel, use_half):
    out = torch.empty_like(A, dtype=torch.bool)
    grid = (math.ceil(numel / tile),)
    kernel = (
        not_equal_scalar_half_masked_kernel
        if use_half
        else not_equal_scalar_fast_masked_kernel
    )
    prev = _set_compare_env()
    try:
        kernel[grid](
            out.view(torch.uint8),
            A,
            scalar,
            numel,
            TILE=tile,
            **_scalar_launch_opts(tile),
        )
    finally:
        _restore_compare_env(prev)
    return out


_INT_SCALAR_DTYPES = (
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def _wrap_int_scalar(scalar, dtype):
    info = torch.iinfo(dtype)
    bits = info.bits
    value = int(scalar) & ((1 << bits) - 1)
    if value > info.max:
        value -= 1 << bits
    return value


_NOT_EQUAL_FAST_LAUNCH_OPTS = dict(
    num_warps=4,
    buffer_size_limit=8192,
    unroll_num=16,
    isCloseMemoryAsync=False,
)
# With the wide tile and unroll 16, the budget-tiling heuristic unrolls less
# aggressively; disabling it cuts 7-14% off the large scalar kernels.
_NOT_EQUAL_LARGE_LAUNCH_OPTS = dict(
    num_warps=4,
    buffer_size_limit=8192,
    unroll_num=16,
    isCloseMemoryAsync=False,
    budget_tiling=False,
)


def _scalar_launch_opts(tile):
    if tile >= _NOT_EQUAL_SCALAR_TILE_F32:
        return _NOT_EQUAL_LARGE_LAUNCH_OPTS
    return _NOT_EQUAL_FAST_LAUNCH_OPTS
