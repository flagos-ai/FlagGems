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

"""Independent strided complex reductions; no ATen reduction redispatch.

Complex pointers are reinterpreted as their physical real components. Lazy
conjugate/negative bits are applied explicitly, before casting each input to
the requested result dtype. The existing real reduction kernels and their
shared complex guard are deliberately left in place.
"""

import math
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.reduction_helpers import normalize_dims, prepare_out

_COMPONENT_DTYPE = {
    torch.complex32: torch.float16,
    torch.complex64: torch.float32,
    torch.complex128: torch.float64,
}
_TRITON_DTYPE = {
    torch.bool: tl.int1,
    torch.uint8: tl.uint8,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
    torch.int64: tl.int64,
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}
_BLOCK_M = 4
_BLOCK_N = 256


@triton.jit
def _strided_offset(index, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    remaining = index
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = remaining % SHAPE[d]
        remaining = remaining // SHAPE[d]
        offset += coordinate * STRIDES[d]
    return offset


@triton.jit
def _real_product(a, b):
    return a * b


@triton.jit
def _masked_complex_sum(ar, ai, av, br, bi, bv):
    # Keep the mask in the reduction itself. On XPU a masked gather can
    # contribute copies of the first source element from inactive lanes.
    real = tl.where(av, ar, 0) + tl.where(bv, br, 0)
    imag = tl.where(av, ai, 0) + tl.where(bv, bi, 0)
    return real, imag, av | bv


@triton.jit
def _complex_product(ar, ai, av, br, bi, bv):
    # Empty lanes are not complex (1, 0) multiplications: 0*inf would change
    # a valid nonfinite result. Select before arithmetic and preserve the
    # nonempty side. This is also the identity rule between partial tiles.
    both = av & bv
    sar = tl.where(both, ar, 0.0)
    sai = tl.where(both, ai, 0.0)
    sbr = tl.where(both, br, 0.0)
    sbi = tl.where(both, bi, 0.0)
    real = sar * sbr - sai * sbi
    imag = sar * sbi + sai * sbr
    real = tl.where(av, tl.where(bv, real, ar), br)
    imag = tl.where(av, tl.where(bv, imag, ai), bi)
    return real, imag, av | bv


@triton.jit
def _cast_real_component(
    real, imag, TARGET_DTYPE: tl.constexpr, ACC_DTYPE: tl.constexpr
):
    if TARGET_DTYPE == tl.int1:
        return ((real != 0) | (imag != 0)).to(ACC_DTYPE)
    elif TARGET_DTYPE == tl.uint8:
        # c10::convert<uint8_t> converts the real component through int64
        # to avoid backend-dependent negative float -> unsigned casts.
        return real.to(tl.int64).to(tl.uint8).to(ACC_DTYPE)
    elif TARGET_DTYPE == tl.float16 or TARGET_DTYPE == tl.bfloat16:
        # c10::Half/BFloat16 constructors take float. Preserve the
        # intermediate rounding when the source component is FP64.
        return real.to(tl.float32).to(TARGET_DTYPE).to(ACC_DTYPE)
    else:
        return real.to(TARGET_DTYPE).to(ACC_DTYPE)


@libentry()
@triton.jit
def _reduce_complex_tile(
    source,
    partial,
    M,
    N,
    SPLIT,
    ROW_SHAPE: tl.constexpr,
    ROW_STRIDES: tl.constexpr,
    RED_SHAPE: tl.constexpr,
    RED_STRIDES: tl.constexpr,
    INPUT_COMPLEX: tl.constexpr,
    OUTPUT_COMPLEX: tl.constexpr,
    INPUT_CONJ: tl.constexpr,
    INPUT_NEG: tl.constexpr,
    FIRST_STAGE: tl.constexpr,
    TARGET_DTYPE: tl.constexpr,
    XPU_SUM: tl.constexpr,
    PRODUCT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SEPARATE_TAIL: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    grid_split = SPLIT - 1 if SEPARATE_TAIL else SPLIT
    split = pid % grid_split
    rows = (pid // grid_split) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = split * BLOCK_N + tl.arange(0, BLOCK_N)
    row_offset = _strided_offset(rows, ROW_SHAPE, ROW_STRIDES)
    col_offset = _strided_offset(cols, RED_SHAPE, RED_STRIDES)
    offsets = row_offset[:, None] + col_offset[None, :]
    valid = (rows[:, None] < M) & (cols[None, :] < N)
    if INPUT_COMPLEX:
        offsets = 2 * offsets
    real = tl.load(source + offsets, valid, other=0)
    if INPUT_COMPLEX and (OUTPUT_COMPLEX or TARGET_DTYPE == tl.int1):
        imag = tl.load(source + offsets + 1, valid, other=0)
        if INPUT_CONJ:
            imag = -imag
    else:
        imag = tl.full((BLOCK_M, BLOCK_N), 0, real.dtype)
    if INPUT_NEG:
        real = -real
        imag = -imag
    acc_dtype: tl.constexpr = partial.dtype.element_ty
    if FIRST_STAGE:
        real = _cast_real_component(real, imag, TARGET_DTYPE, acc_dtype)
        if OUTPUT_COMPLEX:
            imag = imag.to(TARGET_DTYPE).to(acc_dtype)
    else:
        real = real.to(acc_dtype)
        imag = imag.to(acc_dtype)

    if PRODUCT:
        if OUTPUT_COMPLEX:
            if FIRST_STAGE:
                # A singleton follows the identity multiply used by the native
                # reduction. For nonempty pairs, an additional (1, 0) multiply
                # before the first combine can introduce a second NaN.
                first_real = real - 0.0 * imag
                first_imag = imag + 0.0 * real
                singleton = (N == 1) & (cols[None, :] == 0)
                real = tl.where(singleton, first_real, real)
                imag = tl.where(singleton, first_imag, imag)
            real, imag, _ = tl.reduce(
                (real, imag, valid), axis=1, combine_fn=_complex_product
            )
        else:
            real = tl.where(valid, real, 1)
            real = tl.reduce(real, axis=1, combine_fn=_real_product)
            imag = tl.full((BLOCK_M,), 0, acc_dtype)
    elif XPU_SUM:
        real, imag, _ = tl.reduce(
            (real, imag, valid), axis=1, combine_fn=_masked_complex_sum
        )
    else:
        real = tl.sum(tl.where(valid, real, 0), axis=1)
        if OUTPUT_COMPLEX:
            imag = tl.sum(tl.where(valid, imag, 0), axis=1)
        else:
            imag = tl.full((BLOCK_M,), 0, acc_dtype)
    destination = 2 * (rows * SPLIT + split)
    tl.store(partial + destination, real, rows < M)
    tl.store(partial + destination + 1, imag, rows < M)


@libentry()
@triton.jit
def _xpu_copy_singleton_partial(
    source,
    partial,
    M,
    N,
    SPLIT,
    ROW_SHAPE: tl.constexpr,
    ROW_STRIDES: tl.constexpr,
    RED_SHAPE: tl.constexpr,
    RED_STRIDES: tl.constexpr,
    INPUT_COMPLEX: tl.constexpr,
    OUTPUT_COMPLEX: tl.constexpr,
    INPUT_CONJ: tl.constexpr,
    INPUT_NEG: tl.constexpr,
    FIRST_STAGE: tl.constexpr,
    TARGET_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # The singleton is already a complete partial. Move one real/imag
    # pair per row, using the same one-dimensional tiles as short rows.
    # A 2-D [1, 1] lowering exceeds the Kunlun compiler's uni_sram limit.
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = rows < M
    last = tl.full((BLOCK,), 0, tl.int64) + (N - 1)
    offsets = _strided_offset(rows, ROW_SHAPE, ROW_STRIDES) + _strided_offset(
        last, RED_SHAPE, RED_STRIDES
    )
    if INPUT_COMPLEX:
        offsets = 2 * offsets
    real = tl.load(source + offsets, valid, other=0)
    if INPUT_COMPLEX and (OUTPUT_COMPLEX or (FIRST_STAGE and TARGET_DTYPE == tl.int1)):
        imag = tl.load(source + offsets + 1, valid, other=0)
        if INPUT_CONJ:
            imag = -imag
    else:
        imag = tl.full((BLOCK,), 0, real.dtype)
    if INPUT_NEG:
        real, imag = -real, -imag
    acc_dtype: tl.constexpr = partial.dtype.element_ty
    if FIRST_STAGE:
        real = _cast_real_component(real, imag, TARGET_DTYPE, acc_dtype)
        if OUTPUT_COMPLEX:
            imag = imag.to(TARGET_DTYPE).to(acc_dtype)
    if not OUTPUT_COMPLEX:
        imag = tl.full((BLOCK,), 0, acc_dtype)
    destination = 2 * (rows * SPLIT + SPLIT - 1)
    tl.store(partial + destination, real, valid)
    tl.store(partial + destination + 1, imag, valid)


@libentry()
@triton.jit
def _xpu_short_complex_rows(
    source,
    partial,
    M,
    ROW_SHAPE: tl.constexpr,
    ROW_STRIDES: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    CONJ: tl.constexpr,
    NEG: tl.constexpr,
    PRODUCT: tl.constexpr,
    OUTPUT_COMPLEX: tl.constexpr,
    FIRST_STAGE: tl.constexpr,
    TARGET_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # On XPU a padded tuple reduction can drop non-leading values of a
    # short row. Vectorize across rows, folding only live columns. Partial
    # inputs already have the accumulator dtype; do not cast them again.
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    active = rows < M
    offset = 2 * _strided_offset(rows, ROW_SHAPE, ROW_STRIDES)
    acc_dtype: tl.constexpr = partial.dtype.element_ty
    real = tl.full((BLOCK,), 0, acc_dtype)
    imag = tl.full((BLOCK,), 0, acc_dtype)
    for col in tl.static_range(WIDTH):
        address = source + offset + 2 * col * STRIDE
        a = tl.load(address, active, other=0)
        if OUTPUT_COMPLEX or (FIRST_STAGE and TARGET_DTYPE == tl.int1):
            b = tl.load(address + 1, active, other=0)
            if CONJ:
                b = -b
        else:
            b = tl.full((BLOCK,), 0, tl.float32)
        if NEG:
            a, b = -a, -b
        if FIRST_STAGE and not OUTPUT_COMPLEX:
            a = _cast_real_component(a, b, TARGET_DTYPE, acc_dtype)
            b = tl.full((BLOCK,), 0, acc_dtype)
        if col == 0:
            real, imag = a, b
        elif PRODUCT:
            if OUTPUT_COMPLEX:
                real, imag = real * a - imag * b, real * b + imag * a
            else:
                real = real * a
        else:
            real, imag = real + a, imag + b
    tl.store(partial + 2 * rows, real, active)
    tl.store(partial + 2 * rows + 1, imag, active)


@libentry()
@triton.jit
def _finish_complex_reduction(
    partial,
    output,
    M,
    N,
    OUTPUT_COMPLEX: tl.constexpr,
    MEAN: tl.constexpr,
    PRODUCT: tl.constexpr,
    EMPTY: tl.constexpr,
    BLOCK: tl.constexpr,
    METAX_GLOBAL_PROD: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < M
    if EMPTY:
        if MEAN:
            real = tl.full((BLOCK,), float("nan"), tl.float32)
            imag = real
        else:
            real = tl.full((BLOCK,), 1 if PRODUCT else 0, tl.int32)
            imag = tl.full((BLOCK,), 0, tl.int32)
    else:
        real = tl.load(partial + 2 * index, valid, other=0)
        imag = tl.load(partial + 2 * index + 1, valid, other=0)
        if MEAN:
            # ATen CUDA MeanOps projects with a real-valued factor. CPU's
            # composite complex div_ has different nonfinite component rules.
            factor = tl.full((), 1.0, real.dtype) / N
            real = real * factor
            imag = imag * factor
        elif METAX_GLOBAL_PROD:
            # MetaX global complex64 prod propagates a nonfinite component
            # across the pair, as in a final multiplication by (1, 0).
            # Keep finite values, including the signs of zeros, unchanged.
            finite = (tl.abs(real) < float("inf")) & (tl.abs(imag) < float("inf"))
            real, imag = (
                tl.where(finite, real, real - 0.0 * imag),
                tl.where(finite, imag, imag + 0.0 * real),
            )
    if OUTPUT_COMPLEX:
        tl.store(output + 2 * index, real, valid)
        tl.store(output + 2 * index + 1, imag, valid)
    elif tl.constexpr(output.dtype.element_ty == tl.int1):
        # A non-zero count is true even when its low byte is zero.
        tl.store(output + index, real != 0, valid)
    else:
        tl.store(output + index, real, valid)


@libentry()
@triton.jit
def _copy_reduction_result(
    source,
    output,
    M,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    COMPLEX: tl.constexpr,
    OUTPUT_CONJ: tl.constexpr,
    OUTPUT_NEG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = index < M
    destination = _strided_offset(index, SHAPE, STRIDES)
    if COMPLEX:
        real = tl.load(source + 2 * index, valid, other=0)
        imag = tl.load(source + 2 * index + 1, valid, other=0)
        if OUTPUT_CONJ:
            imag = -imag
        if OUTPUT_NEG:
            real = -real
            imag = -imag
        tl.store(output + 2 * destination, real, valid)
        tl.store(output + 2 * destination + 1, imag, valid)
    else:
        real = tl.load(source + index, valid, other=0)
        if OUTPUT_NEG:
            real = -real
        tl.store(output + destination, real, valid)


def _component_pointer(tensor):
    if tensor.is_complex():
        return triton.reinterpret(tensor, _TRITON_DTYPE[_COMPONENT_DTYPE[tensor.dtype]])
    return tensor


def complex_reduction(inp, dim, keepdim, *, dtype, operation, out=None):
    """Run only the complex-input/requested-complex-dtype entry path.

    All tensor-valued arithmetic is in the kernels above. Host work is tensor
    metadata, validation and allocation. ``out`` is written only after reduction,
    so an aliased output resize cannot invalidate the source being read.
    """
    dtype = inp.dtype if dtype is None else dtype
    if dtype == torch.complex32:
        raise NotImplementedError(
            "complex32 reduction results are not yet qualified; "
            "request complex64 or complex128 explicitly"
        )
    if operation == "mean" and not (dtype.is_floating_point or dtype.is_complex):
        raise RuntimeError("mean dtype must be floating point or complex")
    if out is not None and (out.dtype != dtype or out.device != inp.device):
        raise RuntimeError(
            f"{operation} out must match the requested dtype and input device"
        )
    component_dtype = _COMPONENT_DTYPE.get(dtype, dtype)
    if component_dtype not in _TRITON_DTYPE:
        raise NotImplementedError(
            f"complex reduction result dtype {dtype} is unsupported"
        )
    if inp.is_complex() and not dtype.is_complex and dtype != torch.bool:
        warnings.warn(
            "Casting complex values to real discards the imaginary part",
            UserWarning,
            stacklevel=3,
        )
    dims = sorted(normalize_dims(inp, dim))
    spectators = [d for d in range(inp.ndim) if d not in dims]
    row_shape = tuple(inp.shape[d] for d in spectators)
    row_strides = tuple(inp.stride(d) for d in spectators)
    red_shape = tuple(inp.shape[d] for d in dims)
    red_strides = tuple(inp.stride(d) for d in dims)
    M, N = math.prod(row_shape), math.prod(red_shape)
    shape = (
        tuple(1 if d in dims else inp.shape[d] for d in range(inp.ndim))
        if keepdim
        else row_shape
    )
    result = torch.empty(shape, dtype=dtype, device=inp.device)
    if M:
        acc_dtype = component_dtype
        if component_dtype in (torch.float16, torch.bfloat16):
            acc_dtype = torch.float32
        elif not component_dtype.is_floating_point:
            acc_dtype = torch.int64
        source = _component_pointer(inp)
        # The EMPTY finish specialization never reads partial, but the launch
        # ABI must still receive a real-component pointer, not complex dtype.
        partial = _component_pointer(result)
        with torch_device_fn.device(inp.device):
            if N:
                tile_options = {}
                xpu = device.vendor_name == "kunlunxin"
                xpu_sum = xpu and operation != "prod"
                if xpu and (xpu_sum or dtype.is_complex):
                    # Complex tuple reductions select live values on both
                    # arms, which the XPU reduction unroller cannot lower.
                    tile_options["isCloseUnrollControl"] = True
                # Keep one row per XPU program. Multi-row tuple reductions
                # can mix lanes from different rows for strided inputs.
                block_m = 1 if xpu else _BLOCK_M
                stage_n = N
                first_stage = True
                while True:
                    split = triton.cdiv(stage_n, _BLOCK_N)
                    partial = torch.empty(
                        (M, split, 2), dtype=acc_dtype, device=inp.device
                    )
                    short_input_row = (
                        xpu
                        and first_stage
                        and inp.dtype == torch.complex64
                        # Cast each live element before folding, including
                        # both components when converting to bool.
                        and dtype
                        in (
                            torch.complex64,
                            torch.float32,
                            torch.int16,
                            torch.uint8,
                            torch.bool,
                        )
                        # A single complex row can lose its non-leading
                        # lane. For prod, fold exactly one pair so association
                        # is unchanged.
                        and (
                            M > 1 or (dtype == torch.complex64 and (xpu_sum or N == 2))
                        )
                        and len(red_shape) == 1
                        and 2 <= N <= 8
                    )
                    # A pair needs exactly one product combine, without
                    # padded tuple lanes or a change in association.
                    short_partial_row = (
                        xpu
                        and not first_stage
                        and (stage_n == 2 or (xpu_sum and 2 <= stage_n <= 8))
                    )
                    if short_input_row or short_partial_row:
                        _xpu_short_complex_rows[(triton.cdiv(M, 128),)](
                            source,
                            partial,
                            M,
                            row_shape,
                            row_strides,
                            WIDTH=stage_n,
                            STRIDE=red_strides[0],
                            CONJ=inp.is_conj() if first_stage else False,
                            NEG=inp.is_neg() if first_stage else False,
                            PRODUCT=operation == "prod",
                            OUTPUT_COMPLEX=dtype.is_complex,
                            FIRST_STAGE=first_stage,
                            TARGET_DTYPE=_TRITON_DTYPE[component_dtype],
                            BLOCK=128,
                            num_warps=4,
                            enable_fp_fusion=False,
                        )
                        break
                    # XPU can include padded lanes when a tiled reduction
                    # has just one valid element. Write that last partial
                    # separately, without padding; the row stride stays SPLIT.
                    separate_tail = xpu and split > 1 and stage_n % _BLOCK_N == 1
                    row_blocks = triton.cdiv(M, block_m)
                    full_tiles = split - 1 if separate_tail else split
                    _reduce_complex_tile[(row_blocks * full_tiles,)](
                        source,
                        partial,
                        M,
                        stage_n,
                        split,
                        row_shape,
                        row_strides,
                        red_shape,
                        red_strides,
                        INPUT_COMPLEX=inp.is_complex() if first_stage else True,
                        OUTPUT_COMPLEX=dtype.is_complex,
                        INPUT_CONJ=inp.is_conj() if first_stage else False,
                        INPUT_NEG=inp.is_neg() if first_stage else False,
                        FIRST_STAGE=first_stage,
                        TARGET_DTYPE=_TRITON_DTYPE[component_dtype],
                        PRODUCT=operation == "prod",
                        XPU_SUM=xpu_sum,
                        BLOCK_M=block_m,
                        BLOCK_N=_BLOCK_N,
                        SEPARATE_TAIL=separate_tail,
                        num_warps=4,
                        enable_fp_fusion=False,
                        **tile_options,
                    )
                    if separate_tail:
                        _xpu_copy_singleton_partial[(triton.cdiv(M, 128),)](
                            source,
                            partial,
                            M,
                            stage_n,
                            split,
                            row_shape,
                            row_strides,
                            red_shape,
                            red_strides,
                            INPUT_COMPLEX=inp.is_complex() if first_stage else True,
                            OUTPUT_COMPLEX=dtype.is_complex,
                            INPUT_CONJ=inp.is_conj() if first_stage else False,
                            INPUT_NEG=inp.is_neg() if first_stage else False,
                            FIRST_STAGE=first_stage,
                            TARGET_DTYPE=_TRITON_DTYPE[component_dtype],
                            BLOCK=128,
                            num_warps=4,
                            enable_fp_fusion=False,
                        )
                    if split == 1:
                        break
                    source = partial
                    stage_n = split
                    row_shape, row_strides = (M,), (split,)
                    red_shape, red_strides = (split,), (1,)
                    first_stage = False
            _finish_complex_reduction[(triton.cdiv(M, 256),)](
                partial,
                _component_pointer(result),
                M,
                N,
                OUTPUT_COMPLEX=dtype.is_complex,
                MEAN=operation == "mean",
                PRODUCT=operation == "prod",
                EMPTY=N == 0,
                METAX_GLOBAL_PROD=(
                    device.vendor_name == "metax"
                    and operation == "prod"
                    and dim is None
                    and inp.dtype == dtype == torch.complex64
                ),
                BLOCK=256,
                num_warps=4,
            )
    if out is None:
        return result
    prepare_out(out, shape, dtype, inp.device)
    if M:
        with torch_device_fn.device(inp.device):
            _copy_reduction_result[(triton.cdiv(M, 256),)](
                _component_pointer(result),
                _component_pointer(out),
                M,
                tuple(shape),
                tuple(out.stride()),
                COMPLEX=dtype.is_complex,
                OUTPUT_CONJ=out.is_conj(),
                OUTPUT_NEG=out.is_neg(),
                BLOCK=256,
                num_warps=4,
            )
    return out
