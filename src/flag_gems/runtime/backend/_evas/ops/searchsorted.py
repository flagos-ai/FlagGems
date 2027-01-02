"""EVAS binary search: bounded counters and exact full-width comparisons."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.int64 import compare_words, fp32_from_words

logger = logging.getLogger(__name__)

_SUPPORTED_INPUT_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}


@triton.jit
def _load_pair(pointer, offsets, mask, WIDE: tl.constexpr):
    if WIDE:
        low = tl.load(pointer + 2 * offsets, mask, other=0).to(tl.uint32)
        high = tl.load(pointer + 2 * offsets + 1, mask, other=0).to(tl.uint32)
    else:
        low = tl.load(pointer + offsets, mask, other=0).to(tl.int32)
        high = tl.where(low < 0, -1, 0).to(tl.uint32)
        low = low.to(tl.uint32)
    return low, high


@triton.jit
def _double_key(low, high):
    nan = ((high & 0x7FF00000) == 0x7FF00000) & (((high & 0xFFFFF) | low) != 0)
    zero = ((high & 0x7FFFFFFF) | low) == 0
    low = tl.where(zero, 0, low).to(tl.uint32)
    high = tl.where(zero, 0, high).to(tl.uint32)
    negative = (high >> 31) != 0
    # Map IEEE doubles into signed lexicographic words; normalize +/-zero.
    return (
        tl.where(negative, ~low, low),
        tl.where(negative, ~high ^ 0x80000000, high),
        nan,
    )


@triton.jit
def _searchsorted_kernel(
    sorted_sequence,
    values,
    sorter,
    out,
    total_values: tl.constexpr,
    values_per_row: tl.constexpr,
    sequence_len: tl.constexpr,
    LOG_SEQUENCE_LEN: tl.constexpr,
    RIGHT: tl.constexpr,
    HAS_SORTER: tl.constexpr,
    IS_1D_SEQUENCE: tl.constexpr,
    KIND: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total_values
    if KIND:
        value_low, value_high = _load_pair(values, offsets, mask, WIDE)
        if KIND == 2:
            value_low, value_high, value_nan = _double_key(value_low, value_high)
    else:
        values_in = tl.load(values + offsets, mask, other=0).to(tl.float32)
    row_offsets = tl.full((BLOCK_SIZE,), 0, tl.int32)
    if not IS_1D_SEQUENCE:
        row_offsets = (offsets // values_per_row) * sequence_len
    low = tl.full((BLOCK_SIZE,), 0, tl.int32)
    high = low + sequence_len
    for _ in range(LOG_SEQUENCE_LEN):
        active = mask & (low < high)
        mid = low + (high - low) // 2
        sorted_offsets = row_offsets + mid
        if HAS_SORTER:
            sorted_index = tl.load(sorter + sorted_offsets, active, other=0)
            sorted_offsets = row_offsets + sorted_index
        if KIND:
            mid_low, mid_high = _load_pair(
                sorted_sequence, sorted_offsets, active, WIDE
            )
            if KIND == 2:
                mid_low, mid_high, mid_nan = _double_key(mid_low, mid_high)
            if RIGHT:
                go_left = compare_words(value_low, value_high, mid_low, mid_high, "lt")
            else:
                go_left = compare_words(value_low, value_high, mid_low, mid_high, "le")
            if KIND == 2:
                go_left &= ~(value_nan | mid_nan)
        else:
            mid_values = tl.load(sorted_sequence + sorted_offsets, active, other=0).to(
                tl.float32
            )
            if RIGHT:
                go_left = values_in < mid_values
            else:
                go_left = values_in <= mid_values
        high = tl.where(active & go_left, mid, high)
        low = tl.where(active & ~go_left, mid + 1, low)
    tl.store(out + offsets, low, mask)


@triton.jit
def _cast_int64(source, out, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    low, high = _load_pair(source, offsets, offsets < N, True)
    tl.store(out + offsets, fp32_from_words(low, high), offsets < N)


def _word_buffer(tensor):
    return StridedBuffer(
        tensor, shape=(2 * tensor.numel(),), strides=(1,), dtype=torch.int32
    )


def _promote(tensor, dtype):
    tensor = tensor.contiguous()
    if tensor.dtype == torch.int64 and dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        output = torch.empty(tensor.shape, dtype=dtype, device=tensor.device)
        if output.numel():
            _cast_int64[(triton.cdiv(output.numel(), 256),)](
                _word_buffer(tensor), output, output.numel(), 256
            )
        return output
    return tensor.to(dtype)


def _normalize_right(right: bool, side: str | None) -> bool:
    if side is None:
        return bool(right)
    if side == "left":
        if right:
            raise RuntimeError(
                "torch.searchsorted(): side and right can't be set to opposites, "
                "got side of left while right was True"
            )
        return False
    if side == "right":
        return True
    raise RuntimeError(
        f"torch.searchsorted(): side can only be 'left' or 'right' but got {side}"
    )


def _check_dtype(tensor: torch.Tensor, name: str):
    if tensor.dtype not in _SUPPORTED_INPUT_DTYPES:
        raise NotImplementedError(
            f"searchsorted is not implemented for {name} dtype {tensor.dtype}"
        )


def _check_tensor_values_shape(sorted_sequence: torch.Tensor, values: torch.Tensor):
    if sorted_sequence.dim() == 0:
        raise RuntimeError(
            "torch.searchsorted(): boundaries tensor should be 1 dimension or "
            "the first N-1 dimensions of boundaries tensor and input value tensor "
            "must match"
        )
    if sorted_sequence.dim() == 1:
        return
    if values.dim() != sorted_sequence.dim() or (
        tuple(values.shape[:-1]) != tuple(sorted_sequence.shape[:-1])
    ):
        raise RuntimeError(
            "torch.searchsorted(): boundaries tensor should be 1 dimension or "
            "the first N-1 dimensions of boundaries tensor and input value tensor "
            "must match, but we got boundaries tensor "
            f"{list(sorted_sequence.shape)} and input value tensor {list(values.shape)}"
        )


def _check_scalar_values_shape(sorted_sequence: torch.Tensor):
    if sorted_sequence.dim() != 1:
        raise RuntimeError(
            "torch.searchsorted(): input value can be a scalar only when boundaries "
            "tensor dimension is 1, but we got boundaries tensor "
            f"dim({sorted_sequence.dim()}) and input value's dim(0) numel(1)"
        )


def _check_sorter(sorted_sequence: torch.Tensor, sorter: torch.Tensor | None):
    if sorter is None:
        return
    if tuple(sorter.shape) != tuple(sorted_sequence.shape):
        raise RuntimeError(
            "torch.searchsorted(): boundary and sorter must have the same size, "
            f"but got boundary tensor {list(sorted_sequence.shape)}"
            f"and got sorter tensor {list(sorter.shape)}"
        )
    if sorter.dtype != torch.int64:
        raise RuntimeError(
            "torch.searchsorted(): sorter must be a tensor of long dtype but got "
            f"dtype {sorter.dtype}"
        )
    if sorter.device != sorted_sequence.device:
        raise RuntimeError(
            "torch.searchsorted(): sorter and boundary tensors must be on the same device"
        )
    # Sorter is index metadata. Validate the full-width values before narrowing,
    # including empty query tensors that do not launch a search kernel.
    indices = sorter.detach().to("cpu")
    if bool(((indices < 0) | (indices >= sorted_sequence.shape[-1])).any()):
        raise RuntimeError("torch.searchsorted(): sorter index out of range")


def _prepare_out(
    values: torch.Tensor,
    out_int32: bool,
    out: torch.Tensor | None,
):
    out_dtype = torch.int32 if out_int32 else torch.int64
    if out is None:
        return torch.empty(values.shape, dtype=out_dtype, device=values.device)
    if out.dtype != out_dtype:
        raise RuntimeError(
            "torch.searchsorted(): output tensor's dtype is wrong, it can only be "
            "Int(int32) or Long(int64) depending on whether out_int32 flag is True"
        )
    if out.device != values.device:
        raise RuntimeError(
            "torch.searchsorted(): output tensor must be on the same device as input"
        )
    if tuple(out.shape) != tuple(values.shape):
        out.resize_(values.shape)
    return out


def _searchsorted_impl(
    sorted_sequence: torch.Tensor,
    values: torch.Tensor,
    *,
    out_int32: bool,
    right: bool,
    side: str | None,
    sorter: torch.Tensor | None,
    out: torch.Tensor | None = None,
):
    right = _normalize_right(right, side)
    _check_dtype(sorted_sequence, "sorted_sequence")
    _check_dtype(values, "values")
    _check_tensor_values_shape(sorted_sequence, values)
    _check_sorter(sorted_sequence, sorter)
    if values.device != sorted_sequence.device:
        raise RuntimeError(
            "torch.searchsorted(): sorted_sequence and values must be on the same device"
        )

    out = _prepare_out(values, out_int32, out)
    if values.numel() == 0:
        return out
    if sorted_sequence.shape[-1] == 0:
        out.zero_()
        return out

    if max(values.numel(), sorted_sequence.numel()) >= 2147483647:
        raise OverflowError("EVAS searchsorted offsets exceed int32")
    common = torch.result_type(sorted_sequence, values)
    sorted_sequence_contiguous = _promote(sorted_sequence, common)
    values_contiguous = _promote(values, common)
    sorter_contiguous = None
    if sorter is not None:
        sorter_contiguous = sorter.to(torch.int32).contiguous()
    wide = common in (torch.int64, torch.float64)
    kind = 2 if common == torch.float64 else 0 if common.is_floating_point else 1
    kernel_out = torch.empty(values.shape, dtype=torch.int32, device=values.device)
    sequence_len = sorted_sequence.shape[-1]
    values_per_row = values.shape[-1] if sorted_sequence.dim() != 1 else values.numel()
    with torch_device_fn.device(sorted_sequence.device):
        _searchsorted_kernel[(triton.cdiv(values.numel(), 256),)](
            (
                _word_buffer(sorted_sequence_contiguous)
                if wide
                else sorted_sequence_contiguous
            ),
            _word_buffer(values_contiguous) if wide else values_contiguous,
            sorter_contiguous if sorter_contiguous is not None else kernel_out,
            kernel_out,
            values.numel(),
            values_per_row,
            sequence_len,
            LOG_SEQUENCE_LEN=sequence_len.bit_length(),
            RIGHT=right,
            HAS_SORTER=sorter_contiguous is not None,
            IS_1D_SEQUENCE=sorted_sequence.dim() == 1,
            KIND=kind,
            WIDE=wide,
            BLOCK_SIZE=256,
        )
    out.copy_(kernel_out)
    return out


def searchsorted(
    sorted_sequence,
    self,
    *,
    out_int32=False,
    right=False,
    side=None,
    sorter=None,
):
    logger.debug("GEMS_EVAS SEARCHSORTED")
    return _searchsorted_impl(
        sorted_sequence,
        self,
        out_int32=out_int32,
        right=right,
        side=side,
        sorter=sorter,
    )


def searchsorted_out(
    sorted_sequence,
    self,
    *,
    out_int32=False,
    right=False,
    side=None,
    sorter=None,
    out,
):
    logger.debug("GEMS_EVAS SEARCHSORTED_OUT")
    return _searchsorted_impl(
        sorted_sequence,
        self,
        out_int32=out_int32,
        right=right,
        side=side,
        sorter=sorter,
        out=out,
    )


def _scalar_value(sorted_sequence, value):
    # A Python float arrives as a double. Do not round it to the default
    # float32 before promoting against Double boundaries. Integral scalars
    # first use int64 so conversions to smaller integers retain ATen wrapping.
    common = torch.result_type(sorted_sequence, value)
    dtype = torch.float64 if isinstance(value, float) else None
    return (
        torch.tensor(value, dtype=dtype, device="cpu")
        .to(common)
        .to(sorted_sequence.device)
    )


def searchsorted_scalar(
    sorted_sequence,
    self,
    *,
    out_int32=False,
    right=False,
    side=None,
    sorter=None,
):
    logger.debug("GEMS_EVAS SEARCHSORTED_SCALAR")
    _check_scalar_values_shape(sorted_sequence)
    values = _scalar_value(sorted_sequence, self)
    return _searchsorted_impl(
        sorted_sequence,
        values,
        out_int32=out_int32,
        right=right,
        side=side,
        sorter=sorter,
    )


def searchsorted_scalar_out(
    sorted_sequence,
    self,
    *,
    out_int32=False,
    right=False,
    side=None,
    sorter=None,
    out,
):
    logger.debug("GEMS_EVAS SEARCHSORTED_SCALAR_OUT")
    _check_scalar_values_shape(sorted_sequence)
    values = _scalar_value(sorted_sequence, self)
    return _searchsorted_impl(
        sorted_sequence,
        values,
        out_int32=out_int32,
        right=right,
        side=side,
        sorter=sorter,
        out=out,
    )
