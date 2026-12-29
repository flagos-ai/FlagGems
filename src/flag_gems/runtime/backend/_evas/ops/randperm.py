"""EVAS random-key permutation with existing exact radix sort and block shuffle."""

import logging

import torch
import triton
import triton.language as tl
from triton.language.random import philox_impl

from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import philox_backend_seed_offset

from .index_select import index_select as _index_select
from .sort import sort as _sort

logger = logging.getLogger(__name__)
device_ = device

_MIN_INT8_VAL = tl.constexpr(torch.iinfo(torch.int8).min)
_MAX_INT8_VAL = tl.constexpr(torch.iinfo(torch.int8).max)
_MIN_INT16_VAL = tl.constexpr(torch.iinfo(torch.int16).min)
_MAX_INT16_VAL = tl.constexpr(torch.iinfo(torch.int16).max)
_MIN_INT32_VAL = tl.constexpr(torch.iinfo(torch.int32).min)
_MAX_INT32_VAL = tl.constexpr(torch.iinfo(torch.int32).max)
_MIN_INT64_VAL = tl.constexpr(torch.iinfo(torch.int64).min)
_MAX_INT64_VAL = tl.constexpr(torch.iinfo(torch.int64).max)
_MAX_UINT32_VAL = tl.constexpr((1 << 32) - 1)
_MIN_UINT32_VAL = tl.constexpr(0)
_MIN_INT24_VAL = tl.constexpr(-(2**23))
_MAX_INT24_VAL = tl.constexpr(2**23 - 1)


@libentry()
@triton.jit
def _low24_keys(key, out, N: tl.constexpr, BLOCK: tl.constexpr):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < N
    value = tl.load(key + position, valid, other=0)
    tl.store(out + position, value & 0xFFFFFF, valid)


@triton.jit
def _bitonic_indices(keys, BLOCK: tl.constexpr, LEVELS: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    order = lane
    for stage in tl.static_range(1, LEVELS + 1):
        if stage < LEVELS:
            flip = ((lane >> stage) & 1) != 0
        else:
            flip = tl.full((BLOCK,), False, tl.int1)
        for step in tl.static_range(stage):
            distance = 1 << (stage - step - 1)
            partner = lane ^ distance
            partner_key = tl.gather(keys, partner, 0)
            partner_index = tl.gather(order, partner, 0)
            is_left = (lane & distance) == 0
            left = tl.where(is_left, keys, partner_key)
            right = tl.where(is_left, partner_key, keys)
            # The original descending subsequences also exchange equal keys.
            exchange = (left > right) ^ flip
            keys = tl.where(exchange, partner_key, keys)
            order = tl.where(exchange, partner_index, order)
    return order


@libentry()
@triton.jit
def _small_key_order(
    key, out, N: tl.constexpr, BLOCK: tl.constexpr, LEVELS: tl.constexpr
):
    lane = tl.arange(0, BLOCK)
    loaded = tl.load(key + lane, lane < N, other=0).to(tl.int32)
    # Actual small-host keys are I8/I16. I32 padding stays strictly greater
    # than every valid key and avoids any padding/value tie.
    loaded = tl.where(lane < N, loaded, 2147483647)
    order = _bitonic_indices(loaded, BLOCK, LEVELS)
    tl.store(out + lane, order, lane < N)


@libentry()
@triton.jit(do_not_specialize=["seed_low", "seed_high", "offset_low", "offset_high"])
def _shuffle_blocks(
    order,
    N,
    seed_low: tl.uint32,
    seed_high: tl.uint32,
    offset_low: tl.uint32,
    offset_high: tl.uint32,
    BLOCK: tl.constexpr,
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < N
    values = tl.load(order + position, valid, other=0)
    # Preserve the original Philox counter and modulo arithmetic, including
    # its absence of carry from the low offset word into the high word.
    counter = tl.add(
        offset_low.to(tl.uint32), position.to(tl.uint32), sanitize_overflow=False
    )
    zero = counter * 0
    random, _, _, _ = philox_impl(
        counter,
        offset_high.to(tl.uint32),
        zero,
        zero,
        seed_low.to(tl.uint32),
        seed_high.to(tl.uint32),
    )
    rank_key = (random % BLOCK).to(tl.int32)
    rank_key = tl.where(valid, rank_key, 2147483647)
    permutation = _bitonic_indices(rank_key, BLOCK, 9)
    destination = tl.program_id(0) * BLOCK + permutation
    tl.store(order + destination, values, destination < N)


def sort_by_key(key, value, valid_bits, generator=None):
    count = key.numel()
    if count == 0:
        return value
    if count > 2048 and valid_bits == 24:
        # The original radix code sorts the low24 bits of its I32 normalized
        # keys. The I32 sign bit lies outside that range and is discarded.
        low24 = torch.empty_like(key)
        with torch_device_fn.device(key.device):
            _low24_keys[(triton.cdiv(count, 512),)](key, low24, count, 512)
        key = low24
    if count <= 2048 and key.dtype in (torch.int8, torch.int16):
        order = torch.empty((count,), dtype=torch.int32, device=key.device)
        block = triton.next_power_of_2(count)
        with torch_device_fn.device(key.device):
            _small_key_order[(1,)](key, order, count, block, block.bit_length() - 1)
    else:
        _, order = _sort(key, dim=0)
        order = order.to(torch.int32)
    if count > 2048:
        seed, offset = philox_backend_seed_offset(count, generator=generator)
        with torch_device_fn.device(key.device):
            _shuffle_blocks[(triton.cdiv(count, 512),)](
                order,
                count,
                seed & 0xFFFFFFFF,
                (seed >> 32) & 0xFFFFFFFF,
                offset & 0xFFFFFFFF,
                (offset >> 32) & 0xFFFFFFFF,
                512,
                num_warps=1,
                num_stages=1,
            )
    # Shuffle the bounded indices before selecting values: this is the same
    # permutation as shuffling sorted values and keeps all value bits intact.
    return _index_select(value, 0, order)


def randperm(
    n,
    *,
    generator=None,
    out=None,
    dtype=torch.int64,
    layout=torch.strided,
    device=None,
    requires_grad=False,
    pin_memory=False,
):
    logger.debug("GEMS_EVAS RANDPERM")
    assert dtype == torch.int16 or dtype == torch.int32 or dtype == torch.int64
    assert n <= _MAX_INT64_VAL, "n exceeds maximum int64"

    if device is None:
        device = torch.device(device_.name)
    in_range = torch.arange(n, dtype=dtype, device=device)

    u8max = 2**8
    u16max = 2**16
    u24max = 2**24
    u32max = 2**32

    if n <= u8max:
        valid_bits = 8
        key_dtype = torch.int8
        keymin = _MIN_INT8_VAL
        keymax = _MAX_INT8_VAL
    elif n <= u16max:
        valid_bits = 16
        key_dtype = torch.int16
        keymin = _MIN_INT16_VAL
        keymax = _MAX_INT16_VAL
    elif n <= u24max:
        valid_bits = 24
        key_dtype = torch.int32
        keymin = _MIN_INT24_VAL
        keymax = _MAX_INT24_VAL
    elif n <= u32max:
        valid_bits = 32
        key_dtype = torch.int32
        keymin = _MIN_INT32_VAL
        keymax = _MAX_INT32_VAL
    else:
        valid_bits = 64
        key_dtype = torch.int64
        keymin = _MIN_INT64_VAL
        keymax = _MAX_INT64_VAL

    rand_key = torch.randint(  # allow-torch-compute: dispatched via FlagGems
        low=keymin, high=keymax, size=[n], dtype=key_dtype, device=device
    )
    perm_range = sort_by_key(rand_key, in_range, valid_bits, generator=generator)
    return perm_range
