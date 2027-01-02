# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl
from torch import is_inference_mode_enabled

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM


@triton.jit(do_not_specialize=["n", "shape", "strides"])
def _store_words(
    src,
    dst,
    n,
    shape,
    strides,
    WORDS: tl.constexpr,
    NEG: tl.constexpr,
    CONJ: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = n.to(tl.int64) if WIDE else n
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        start = (tile.to(tl.int64) if WIDE else tile) * BLOCK
        i = start + tl.arange(0, BLOCK)
        lane = i % WORDS
        rem = i // WORDS
        offset = lane
        for dim in tl.static_range(len(shape) - 1, -1, -1):
            size = (shape[dim] - 3) >> 1
            coordinate = rem if dim == 0 else rem % size
            offset += coordinate * ((strides[dim] - 3) >> 1) * WORDS
            if dim != 0:
                rem //= size
        value = tl.load(src + i, i < count, 0)
        # The high word carries the sign. A conjugate view flips only the
        # imaginary component, while a negative view flips both components.
        if NEG or CONJ:
            flip = ((lane & 1) != 0) if NEG else (lane < 0)
            if CONJ:
                flip = flip ^ (lane == 3)
            value ^= tl.where(flip, -2147483648, 0)
        tl.store(dst + offset, value, i < count)


def _scatter(result, out):
    physical = out._neg_view() if out.is_neg() else out
    if physical.is_conj():
        physical = physical.conj()
    span = 1 + sum((size - 1) * stride for size, stride in zip(out.shape, out.stride()))
    target = physical.as_strided((span,), (1,)).view(torch.int32)
    src = result.reshape(-1).view(torch.int32)
    words = out.element_size() // 4
    block = 256
    grid = min(CORE_NUM, triton.cdiv(src.numel(), block))
    with torch_device_fn.device(out.device):
        _store_words[(grid,)](
            src,
            target,
            src.numel(),
            tuple(2 * s + 3 for s in out.shape),
            tuple(2 * s + 3 for s in out.stride()),
            words,
            out.is_neg(),
            out.is_conj(),
            max(words * span, src.numel() + block) >= 2**31,
            block,
        )


def _shares_storage(lhs, rhs):
    # Check backing storage byte-range overlap via public storage APIs so out=
    # calls detect view/storage aliases without relying on private internals.
    lhs_storage = lhs.untyped_storage()
    rhs_storage = rhs.untyped_storage()
    lhs_start = lhs_storage.data_ptr()
    rhs_start = rhs_storage.data_ptr()
    lhs_end = lhs_start + lhs_storage.nbytes()
    rhs_end = rhs_start + rhs_storage.nbytes()
    return lhs_start < rhs_end and rhs_start < lhs_end


def _check_overlap(out, source):
    if not source.numel() or not out.numel() or not _shares_storage(source, out):
        return False
    # TensorIterator checks dense inputs after type promotion. Other aliases
    # must read the original data before writing any part of the destination.
    if (
        source.dtype == out.dtype
        and torch.ops.aten.is_non_overlapping_and_dense(source)
        and torch.ops.aten.is_non_overlapping_and_dense(out)
    ):
        a, b = source.data_ptr(), out.data_ptr()
        ae, be = (
            a + source.numel() * source.element_size(),
            b + out.numel() * out.element_size(),
        )
        if (
            a < be
            and b < ae
            and (a != b or ae != be or source.stride() != out.stride())
        ):
            raise RuntimeError(
                "unsupported operation: some elements of the input tensor and "
                "the written-to tensor refer to a single memory location"
            )
    return True


def _prepare(base, exponent, out):
    tensor = torch.is_tensor(exponent)
    complex_result = base.is_complex() or (
        exponent.is_complex() if tensor else isinstance(exponent, complex)
    )
    dtype = torch.complex128 if complex_result else torch.float64
    if out.dtype != dtype:
        expected = "ComplexDouble" if complex_result else "Double"
        raise RuntimeError(
            f"the output given to float_power has dtype {out.dtype} "
            f"but the operation's result requires dtype {expected}"
        )
    args = (base, exponent) if tensor else (base,)
    if torch.is_grad_enabled() and (
        out.requires_grad or any(x.requires_grad for x in args)
    ):
        raise RuntimeError(
            "pow(): functions with out=... arguments don't support "
            "automatic differentiation, but one of the arguments requires grad."
        )
    if any(x.device != out.device for x in args):
        raise RuntimeError("Expected all tensors to be on the same device")
    # An inference tensor has no version counter. Reject the mutation before
    # resizing or passing its storage to a raw kernel.
    if out.is_inference() and not is_inference_mode_enabled():
        raise RuntimeError(
            "Inplace update to inference tensor outside InferenceMode is not allowed."
        )
    shape = torch.broadcast_shapes(*(x.shape for x in args))
    if out.numel() and any(
        size > 1 and stride == 0 for size, stride in zip(out.shape, out.stride())
    ):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
        )
    alias = False
    for arg in args:
        alias |= _check_overlap(out, arg)
    direct = (
        not (alias or complex_result or out.is_neg() or out.is_conj())
        and out.is_contiguous()
        and out.shape == shape
    )
    return out if direct else None


def _finish(result, out):
    resized = out.shape != result.shape
    if resized:
        out.resize_(result.shape)
    if result is not out and out.numel():
        _scatter(result, out)
    # A raw kernel does not bump the version. resize_ already did so.
    if not resized:
        torch.autograd.graph.increment_version(out)
    return out
