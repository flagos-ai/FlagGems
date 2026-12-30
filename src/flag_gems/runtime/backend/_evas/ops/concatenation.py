"""Strided concatenation with static coordinates and complete storage copies."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.inference_views import materialize_detached_inference_view
from ..utils.int64 import fp32_from_words
from .gather import _word_buffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _copy_piece_contig_1d(
    src,
    dst,
    col_offset,
    count,
    BLOCK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tiles = tl.cdiv(count, BLOCK)
    for tile_id in range(pid, total_tiles, NUM_PROGS):
        offs = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offs < count
        val = tl.load(src + offs, mask=mask, other=0)
        tl.store(dst + col_offset + offs, val, mask=mask)


@libentry()
@triton.jit
def _copy_piece_contig_2d(
    src,
    dst,
    outer,
    inner_in,
    inner_out,
    col_offset,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    pid = tl.program_id(0)
    num_r_tiles = tl.cdiv(outer, BLOCK_R)
    num_c_tiles = tl.cdiv(inner_in, BLOCK_C)
    total_tiles = num_r_tiles * num_c_tiles
    for tile_id in range(pid, total_tiles, NUM_PROGS):
        r_tile = tile_id // num_c_tiles
        c_tile = tile_id % num_c_tiles
        rows = r_tile * BLOCK_R + tl.arange(0, BLOCK_R)
        cols = c_tile * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = (rows[:, None] < outer) & (cols[None, :] < inner_in)
        vals = tl.load(
            src + rows[:, None] * inner_in + cols[None, :],
            mask=mask,
            other=0,
        )
        tl.store(
            dst + rows[:, None] * inner_out + (col_offset + cols[None, :]),
            vals,
            mask=mask,
        )


@libentry()
@triton.jit
def _copy_piece_2d(
    src,
    dst,
    s1,
    ss0,
    ss1,
    ds0,
    ds1,
    dst_base,
    count,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int32)
    valid = lanes < count
    c1 = lanes % s1
    c0 = lanes // s1
    source = c0 * ss0 + c1 * ss1
    destination = dst_base + c0 * ds0 + c1 * ds1
    for word in tl.static_range(WORDS):
        value = tl.load(src + source * WORDS + word, valid, other=0)
        tl.store(dst + destination * WORDS + word, value, valid)


@libentry()
@triton.jit
def _copy_piece(
    src,
    dst,
    shape: tl.constexpr,
    src_strides: tl.constexpr,
    dst_strides: tl.constexpr,
    dim: tl.constexpr,
    start,
    count,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int32)
    valid = lanes < count
    remaining = lanes
    source = tl.zeros((BLOCK,), tl.int32)
    destination = tl.zeros((BLOCK,), tl.int32) + start * dst_strides[dim]
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        remaining //= shape[axis]
        source += coordinate * src_strides[axis]
        destination += coordinate * dst_strides[axis]
    for word in tl.static_range(WORDS):
        value = tl.load(src + source * WORDS + word, valid, other=0)
        tl.store(dst + destination * WORDS + word, value, valid)


@libentry()
@triton.jit
def _cast_values(
    src,
    dst,
    shape: tl.constexpr,
    strides: tl.constexpr,
    count: tl.constexpr,
    SRC_KIND: tl.constexpr,
    DST_KIND: tl.constexpr,
    UNSIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = lanes < count
    remaining = lanes
    source = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        remaining //= shape[axis]
        source += coordinate * strides[axis]
    imag = tl.zeros((BLOCK,), tl.float32)
    if SRC_KIND == "int64" or SRC_KIND == "complex64":
        value = tl.load(src + source * 2, valid, other=0)
        high = tl.load(src + source * 2 + 1, valid, other=0)
        if SRC_KIND == "int64":
            real = fp32_from_words(value, high)
        else:
            real = value.to(tl.float32, bitcast=True)
            imag = high.to(tl.float32, bitcast=True)
    else:
        value = tl.load(src + source, valid, other=0)
        if SRC_KIND == "float32":
            real = value.to(tl.float32, bitcast=True)
        elif SRC_KIND == "complex32":
            bits = value.to(tl.uint32)
            real = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            imag = (
                (bits >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
            )
        else:
            real = value.to(tl.float32)
    if DST_KIND == "int64":
        low = value.to(tl.int32)
        tl.store(dst + lanes * 2, low, valid)
        high = tl.full((BLOCK,), 0, tl.int32)
        if not UNSIGNED:
            high = tl.where(low < 0, -1, 0)
        tl.store(dst + lanes * 2 + 1, high, valid)
    elif DST_KIND == "integer":
        # Integer narrowing uses the low word, without an FP32 round trip.
        tl.store(dst + lanes, value, valid)
    elif DST_KIND == "complex64":
        tl.store(dst + lanes * 2, real.to(tl.int32, bitcast=True), valid)
        tl.store(dst + lanes * 2 + 1, imag.to(tl.int32, bitcast=True), valid)
    elif DST_KIND == "complex32":
        low = real.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
        high = imag.to(tl.float16).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(dst + lanes, low | (high << 16), valid)
    elif DST_KIND == "float32":
        tl.store(dst + lanes, real.to(tl.int32, bitcast=True), valid)
    else:
        tl.store(dst + lanes, real, valid)


def _cast_kind(dtype):
    if dtype in (torch.int64, torch.float32, torch.complex32, torch.complex64):
        return str(dtype).split(".")[-1]
    return "native" if dtype.is_floating_point else "integer"


def _cast_input(tensor, dtype):
    if tensor.dtype == dtype:
        return tensor
    if tensor.dtype in (torch.float64, torch.complex128) or dtype in (
        torch.float64,
        torch.complex128,
    ):
        # These arithmetic types are outside the EVAS compute capabilities.
        # Retain the device runtime's conversions when it implements them.
        return tensor.to(dtype)
    result = torch.empty(tensor.shape, dtype=dtype, device=tensor.device)
    if tensor.numel():
        _cast_values[(triton.cdiv(tensor.numel(), 512),)](
            _word_buffer(tensor, max(tensor.element_size() // 4, 1)),
            _word_buffer(result, max(result.element_size() // 4, 1)),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            tensor.numel(),
            SRC_KIND=_cast_kind(tensor.dtype),
            DST_KIND=_cast_kind(dtype),
            UNSIGNED=tensor.dtype in (torch.bool, torch.uint8),
            BLOCK=512,
            num_warps=1,
            num_stages=1,
        )
    return result


def _prepare(tensors, dim):
    tensors = tuple(tensors)
    if not tensors:
        raise RuntimeError("cat expects a non-empty TensorList")
    device, dtype = tensors[0].device, tensors[0].dtype
    for tensor in tensors:
        if tensor.ndim == 0:
            raise RuntimeError("zero-dimensional tensor cannot be concatenated")
        if tensor.device != device:
            raise RuntimeError("cat expects all tensors on the same device")
        dtype = torch.promote_types(dtype, tensor.dtype)
    pieces = tuple(t for t in tensors if tuple(t.shape) != (0,))
    reference = pieces[0] if pieces else tensors[0]
    if not -reference.ndim <= dim < reference.ndim:
        raise IndexError("cat dimension out of range")
    dim %= reference.ndim
    shape = list(reference.shape)
    shape[dim] = 0
    for tensor in pieces:
        if tensor.ndim != reference.ndim or any(
            size != reference.shape[axis]
            for axis, size in enumerate(tensor.shape)
            if axis != dim
        ):
            raise RuntimeError(
                "Sizes of tensors must match except in concatenation dimension"
            )
        shape[dim] += tensor.shape[dim]
    return tensors, pieces, tuple(shape), dim, dtype, device


def _geometry(tensor, dim, min_ndim, stacked):
    padding = max(min_ndim - tensor.ndim, 0)
    shape = (1,) * padding + tuple(tensor.shape)
    strides = (0,) * padding + tuple(tensor.stride())
    if stacked:
        shape = shape[:dim] + (1,) + shape[dim:]
        strides = strides[:dim] + (0,) + strides[dim:]
    return shape, strides


def _copy_pieces(pieces, out, dim, min_ndim=0, stacked=False):
    start = 0
    words = max(out.element_size() // 4, 1)
    destination = _word_buffer(out, words)
    out_contig_dense = (
        words == 1
        and out.is_contiguous()
        and out.storage_offset() == 0
        and out.numel() < (1 << 30)
    )
    for tensor in pieces:
        shape, _ = _geometry(tensor, dim, min_ndim, stacked)
        if tensor.numel():
            tensor = materialize_detached_inference_view(tensor)
            source = _cast_input(tensor, out.dtype)
            shape, strides = _geometry(source, dim, min_ndim, stacked)
            out_strides = tuple(out.stride())
            if (
                out_contig_dense
                and source.is_contiguous()
                and source.storage_offset() == 0
            ):
                outer = math.prod(shape[:dim])
                inner_in = math.prod(shape[dim:])
                inner_out = math.prod(out.shape[dim:])
                col_offset = start * math.prod(out.shape[dim + 1 :])
                src_buf = _word_buffer(source, 1)
                num_progs = 32
                if outer == 1:
                    block = 1024
                    total_tiles = triton.cdiv(inner_in, block)
                    _copy_piece_contig_1d[(min(total_tiles, num_progs),)](
                        src_buf,
                        destination,
                        col_offset,
                        inner_in,
                        BLOCK=block,
                        NUM_PROGS=num_progs,
                        num_warps=1,
                        num_stages=1,
                    )
                else:
                    block_c = min(
                        1024 // source.element_size(),
                        max(64, triton.next_power_of_2(inner_in)),
                    )
                    block_r = min(16, max(4, triton.next_power_of_2(outer)))
                    total_tiles = triton.cdiv(outer, block_r) * triton.cdiv(
                        inner_in, block_c
                    )
                    _copy_piece_contig_2d[(min(total_tiles, num_progs),)](
                        src_buf,
                        destination,
                        outer,
                        inner_in,
                        inner_out,
                        col_offset,
                        BLOCK_R=block_r,
                        BLOCK_C=block_c,
                        NUM_PROGS=num_progs,
                        num_warps=1,
                        num_stages=1,
                    )
            elif len(shape) == 2:
                _copy_piece_2d[(triton.cdiv(source.numel(), 512),)](
                    _word_buffer(source, words),
                    destination,
                    shape[1],
                    strides[0],
                    strides[1],
                    out_strides[0],
                    out_strides[1],
                    start * out_strides[dim],
                    source.numel(),
                    WORDS=words,
                    BLOCK=512,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                _copy_piece[(triton.cdiv(source.numel(), 512),)](
                    _word_buffer(source, words),
                    destination,
                    shape,
                    strides,
                    out_strides,
                    dim,
                    start,
                    source.numel(),
                    WORDS=words,
                    BLOCK=512,
                    num_warps=1,
                    num_stages=1,
                )
        start += shape[dim]
    return out


def _byte_span(tensor):
    low = tensor.storage_offset() * tensor.element_size()
    high = (
        low
        + sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        * tensor.element_size()
    )
    return low, high + tensor.element_size()


def _validate_out(out, tensors, shape, dtype, device):
    if out.device != device:
        raise RuntimeError("cat out must be on the input device")
    if not torch.can_cast(dtype, out.dtype):
        raise RuntimeError("cat result type cannot be cast to out dtype")
    if has_internal_overlapping(out) == MemOverlap.Yes:
        raise RuntimeError("cat out has internal overlap")
    count = 1
    for extent in shape:
        count *= extent
    resized = tuple(out.shape) != shape
    for tensor in tensors:
        if count and tensor.numel() and torch._C._overlaps(out, tensor):
            a, b = _byte_span(out), _byte_span(tensor)
            if resized:
                begin = out.storage_offset() * out.element_size()
                a = (begin, begin + count * out.element_size())
            if max(a[0], b[0]) < min(a[1], b[1]):
                raise RuntimeError("cat out overlaps an input tensor")
    if resized:
        if out.requires_grad:
            raise RuntimeError("cannot resize an output that requires grad")
        root = out
        while root._base is not None and torch._C._overlaps(root, root._base):
            root = root._base
        if root is not out and (
            out.storage_offset() * out.element_size() + count * out.element_size()
            <= root.numel() * root.element_size()
        ):
            # A view with sufficient backing storage needs only new metadata;
            # keep its alias relationship with the caller's original buffer.
            if out.storage_offset() == 0:
                out.resize_(shape)
            else:
                # Native resize_/set_ reject nonzero double-die offsets.
                # Split the zero-offset view first, then select the original
                # start. No allocation or data movement changes its alias.
                strides = [0] * len(shape)
                stride = 1
                for axis in range(len(shape) - 1, -1, -1):
                    strides[axis] = stride
                    stride *= max(shape[axis], 1)
                offset = out.storage_offset()
                typed_root = root if root.dtype == out.dtype else root.view(out.dtype)
                view = torch.as_strided(
                    typed_root, (offset + 1, *shape), (1, *strides), 0
                ).select(0, offset)
                if not torch._C._overlaps(view, root):
                    raise RuntimeError("output resize must retain its backing storage")
                # The public data setter updates Native view metadata while
                # preserving out's identity and its original Autograd owner.
                out.data = view
                torch.autograd.graph.increment_version(out)
            return
        # Native resize_ can keep the old physical shard descriptors when
        # growing a nonempty tensor. set_ refreshes them with the allocation.
        out.set_(torch.empty(shape, dtype=out.dtype, device=out.device))


def _concatenate(tensors, dim, out=None, min_ndim=0, stacked=False):
    tensors = tuple(tensors)
    if (
        out is not None
        and torch.is_grad_enabled()
        and (out.requires_grad or any(t.requires_grad for t in tensors))
    ):
        raise RuntimeError("concatenation with out does not support autograd")
    layouts = []
    for tensor in tensors:
        shape, strides = _geometry(tensor, dim, min_ndim, stacked)
        # Describe singleton dimensions without creating a Native view below
        # Autograd: those views can lose the owning base of a strided input.
        layouts.append(StridedBuffer(tensor, shape=shape, strides=strides))
    _, _, shape, dim, dtype, device = _prepare(layouts, dim)
    pieces = tuple(
        t for t, layout in zip(tensors, layouts) if tuple(layout.shape) != (0,)
    )
    if out is None:
        out = torch.empty(shape, dtype=dtype, device=device)
    else:
        _validate_out(out, tensors, shape, dtype, device)
    return _copy_pieces(pieces, out, dim, min_ndim, stacked)


def cat(tensors, dim=0):
    logger.debug("GEMS_EVAS CAT")
    tensors = tuple(tensors)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _ConcatAutograd.apply(dim, 0, *tensors)
    return _concatenate(tensors, dim)


def cat_out(tensors, dim=0, *, out):
    logger.debug("GEMS_EVAS CAT_OUT")
    return _concatenate(tensors, dim, out=out)


def concatenate(tensors, dim=0):
    logger.debug("GEMS_EVAS CONCATENATE")
    return cat(tensors, dim)


def concat(tensors, dim=0):
    logger.debug("GEMS_EVAS CONCAT")
    return concatenate(tensors, dim)


def concatenate_out(tensors, dim=0, *, out):
    logger.debug("GEMS_EVAS CONCATENATE_OUT")
    return cat_out(tensors, dim, out=out)


def _stack_inputs(tensors, dim):
    tensors = tuple(tensors)
    if not tensors:
        raise RuntimeError("stack expects a non-empty TensorList")
    rank = tensors[0].ndim
    if not -rank - 1 <= dim <= rank:
        raise IndexError("stack dimension out of range")
    dim %= rank + 1
    if any(t.shape != tensors[0].shape for t in tensors):
        raise RuntimeError("stack expects each tensor to be equal size")
    return tensors, dim


def stack_backward(grad_output, dim=0, *, needs_input_grad=None):
    """Split the upstream gradient into views along the inserted axis."""
    logger.debug("GEMS_EVAS STACK_BACKWARD")
    return tuple(
        (
            grad_output.select(dim, i)
            if needs_input_grad is None or needs_input_grad[i]
            else None
        )
        for i in range(grad_output.size(dim))
    )


class _StackAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dim, *tensors):
        ctx.dim = dim
        return _concatenate(tensors, dim, stacked=True)

    @staticmethod
    def backward(ctx, grad_output):
        grads = stack_backward(
            grad_output, ctx.dim, needs_input_grad=ctx.needs_input_grad[1:]
        )
        return (None, *grads)


def stack(tensors, dim=0):
    logger.debug("GEMS_EVAS STACK")
    tensors, dim = _stack_inputs(tensors, dim)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _StackAutograd.apply(dim, *tensors)
    return _concatenate(tensors, dim, stacked=True)


def stack_out(tensors, dim=0, *, out):
    logger.debug("GEMS_EVAS STACK_OUT")
    tensors, dim = _stack_inputs(tensors, dim)
    return _concatenate(tensors, dim, out=out, stacked=True)


def _hstack_dim(tensors):
    return 0 if not tensors or tensors[0].ndim <= 1 else 1


def hstack(tensors):
    logger.debug("GEMS_EVAS HSTACK")
    tensors = tuple(tensors)
    dim = _hstack_dim(tensors)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _ConcatAutograd.apply(dim, 1, *tensors)
    return _concatenate(tensors, dim, min_ndim=1)


def hstack_out(tensors, *, out):
    logger.debug("GEMS_EVAS HSTACK_OUT")
    tensors = tuple(tensors)
    return _concatenate(tensors, _hstack_dim(tensors), out=out, min_ndim=1)


def vstack(tensors):
    logger.debug("GEMS_EVAS VSTACK")
    tensors = tuple(tensors)
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return _ConcatAutograd.apply(0, 2, *tensors)
    return _concatenate(tensors, 0, min_ndim=2)


def vstack_out(tensors, *, out):
    logger.debug("GEMS_EVAS VSTACK_OUT")
    return _concatenate(tensors, 0, out=out, min_ndim=2)


@libentry()
@triton.jit
def _split_piece(
    src,
    dst,
    shape: tl.constexpr,
    src_strides: tl.constexpr,
    dst_strides: tl.constexpr,
    dim: tl.constexpr,
    start,
    count,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int32)
    valid = lanes < count
    remaining = lanes
    source = tl.zeros((BLOCK,), tl.int32) + start * src_strides[dim]
    destination = tl.zeros((BLOCK,), tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = remaining % shape[axis]
        remaining //= shape[axis]
        source += coordinate * src_strides[axis]
        destination += coordinate * dst_strides[axis]
    for word in tl.static_range(WORDS):
        value = tl.load(src + source * WORDS + word, valid, other=0)
        tl.store(dst + destination * WORDS + word, value, valid)


class _ConcatAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dim, min_ndim, *tensors):
        result = _concatenate(tensors, dim, min_ndim=min_ndim)
        ctx.dim = dim % result.ndim
        ctx.min_ndim = min_ndim
        ctx.shapes = tuple(tuple(t.shape) for t in tensors)
        ctx.dtypes = tuple(t.dtype for t in tensors)
        return result

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        gradients = []
        start = 0
        words = max(grad.element_size() // 4, 1)
        source = _word_buffer(grad, words)
        for i, (original_shape, dtype) in enumerate(zip(ctx.shapes, ctx.dtypes)):
            padding = max(ctx.min_ndim - len(original_shape), 0)
            shape = (1,) * padding + original_shape
            # Empty one-dimensional tensors are ignored by cat, including
            # when another input supplies the operation's higher rank.
            ignored = shape == (0,)
            if not ctx.needs_input_grad[i + 2]:
                gradients.append(None)
            else:
                piece = torch.empty(
                    original_shape, dtype=grad.dtype, device=grad.device
                )
                if piece.numel():
                    strides = (0,) * padding + tuple(piece.stride())
                    _split_piece[(triton.cdiv(piece.numel(), 512),)](
                        source,
                        _word_buffer(piece, words),
                        shape,
                        tuple(grad.stride()),
                        strides,
                        ctx.dim,
                        start,
                        piece.numel(),
                        WORDS=words,
                        BLOCK=512,
                        num_warps=1,
                        num_stages=1,
                    )
                gradients.append(_cast_input(piece, dtype))
            if not ignored:
                start += shape[ctx.dim]
        return None, None, *gradients
