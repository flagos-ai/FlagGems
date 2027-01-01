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
import math

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.ops.uniform import _mix32
from flag_gems.utils import libentry
from flag_gems.utils.random_utils import philox_backend_seed_offset

logger = logging.getLogger(__name__)

_U64_MASK = (1 << 64) - 1


@triton.jit(
    do_not_specialize=["out", "inp", "n", "key_lo", "key_hi", "cutoff", "errors"]
)
def _bernoulli_kernel(
    out,
    inp,
    n,
    key_lo,
    key_hi,
    cutoff,
    sizes,
    strides,
    errors,
    BLOCK: tl.constexpr,
    SCALAR: tl.constexpr,
    NEGATIVE: tl.constexpr,
    INDEX: tl.constexpr,
    RANK: tl.constexpr,
    ENDPOINT: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    pid = tl.program_id(0)
    invalid = 0
    for tile in range(pid, (n - 1) // BLOCK + 1, tl.num_programs(0)):
        index = tile.to(INDEX) * BLOCK + lane
        address = index
        if RANK > 0:
            # Keep tuple elements in the kernel scope. FlagTree cannot
            # capture runtime shape tuples across a nested JIT call.
            rest = index
            address = tl.full(index.shape, 0, index.dtype)
            for dim in tl.static_range(RANK - 1, 0, -1):
                size = (sizes[dim] - 3) >> 1
                stride = (strides[dim] - 3) >> 1
                address += (rest % size) * stride
                rest = rest // size
            address += rest * ((strides[0] - 3) >> 1)
        # Key each call independently. Also separate 32-bit counter epochs
        # when a single tensor spans more than 2**32 elements.
        lo = key_lo.to(tl.uint32)
        hi = key_hi.to(tl.uint32)
        if INDEX == tl.int64:
            hi += _mix32((index >> 32).to(tl.uint32))
        word = _mix32(index.to(tl.uint32) + lo) + hi
        if SCALAR:
            if ENDPOINT >= 0:
                value = tl.full((BLOCK,), ENDPOINT, tl.float32)
            else:
                ordered = (word ^ 0x80000000).to(tl.int32, bitcast=True)
                value = tl.where(ordered < cutoff, 1.0, 0.0)
            if NEGATIVE:
                value = -value
        else:
            probability = tl.load(inp + address, index < n, other=0).to(tl.float32)
            address = index
            if NEGATIVE:
                probability = -probability
            valid = (probability >= 0.0) & (probability <= 1.0)
            invalid |= tl.max((~valid).to(tl.int32), axis=0)
            # Compare the full 32-bit midpoint without rounding it to 1.0.
            mantissa = (word >> 9) & 0x7FFFFF
            upper = (mantissa | 0x3F800000).to(tl.float32, bitcast=True) - 1.0
            low_bits = ((word & 0x1FF) | 0x3F800000).to(tl.float32, bitcast=True)
            lower = (low_bits - (1.0 - 2.0**-24)) * 2.0**-9
            value = tl.where(probability - upper > lower, 1.0, 0.0)
        tl.store(out + address, value, index < n)
    if not SCALAR:
        tl.store(errors + pid, invalid)


def _stream_key(seed, offset):
    # SplitMix64 finalizer. The generator advances by a fixed number of words
    # per call on TorchNPU, so offset must select a stream, not a lane range.
    value = (seed + (offset + 1) * 0x9E3779B97F4A7C15) & _U64_MASK
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return value ^ (value >> 31)


def _signed_word(value):
    # A Python int above INT32_MAX otherwise changes the JIT signature to i64.
    return ((value + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _layout_args(values):
    # Triton recursively specializes tuple members even for do_not_specialize.
    # Tag each nonnegative value as odd and greater than one, so neither
    # alignment nor unit dimensions become specializations.
    return tuple(2 * value + 3 for value in values)


def _sample(x, p, generator):
    scalar = p is not None
    out = x if scalar else torch.empty_like(x, memory_format=torch.contiguous_format)
    n = x.numel()
    if generator is not None:
        device = generator.device
        if device.type != x.device.type or (
            device.index is not None and device.index != x.device.index
        ):
            raise RuntimeError("Expected a generator on the same device as self")
    with torch_device_fn.device(x.device):
        # Both native overloads reserve 12 words, including empty calls.
        seed, offset = philox_backend_seed_offset(12, generator=generator)
        cutoff = 0
        endpoint = -1
        if scalar:
            if not 0.0 <= p <= 1.0:
                raise RuntimeError("bernoulli_ expects p to be in [0, 1]")
            threshold = math.ceil(p * (1 << 32) - 0.5)
            if threshold in (0, 1 << 32):
                endpoint = int(threshold != 0)
            else:
                cutoff = threshold - (1 << 31)
        if n == 0:
            return out

        sizes, strides = (), ()
        wide = n >= (1 << 31) - 4096
        if not x.is_contiguous():
            sizes = _layout_args(x.shape)
            strides = _layout_args(x.stride())
            wide |= sum((s - 1) * t for s, t in zip(x.shape, x.stride())) >= 2**31
        cores = driver.active.utils.get_device_properties(x.device.index)[
            "num_vectorcore"
        ]
        # Aim for two waves on short inputs and cap live vector storage.
        capacity = 1024 if sizes or wide else 4096
        block = min(
            capacity, max(128, triton.next_power_of_2(triton.cdiv(n, 2 * cores)))
        )
        grid = min(cores, triton.cdiv(n, block))
        key = _stream_key(seed, offset)
        errors = (
            None if scalar else torch.empty(grid, device=x.device, dtype=torch.int32)
        )
        _bernoulli_kernel[(grid,)](
            out,
            x,
            n,
            _signed_word(key),
            _signed_word(key >> 32),
            cutoff,
            sizes,
            strides,
            errors,
            BLOCK=block,
            SCALAR=scalar,
            NEGATIVE=x.is_neg(),
            INDEX=tl.int64 if wide else tl.int32,
            RANK=len(sizes),
            ENDPOINT=endpoint,
        )
        # Only read back one status word per worker. A device assertion on a
        # bad probability would poison the stream for subsequent operations.
        if not scalar and any(errors.tolist()):
            raise RuntimeError("bernoulli expects probabilities in [0, 1]")
    return out


@libentry()
@triton.jit
def _bernoulli_zero_kernel(out, n, BLOCK: tl.constexpr, NUM_PROGRAMS: tl.constexpr):
    pid = tl.program_id(0)
    for start in range(pid * BLOCK, n, NUM_PROGRAMS * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        tl.store(out + offs, tl.full((BLOCK,), 0, out.dtype.element_ty), mask=offs < n)


def _zero_gradient(shape, dtype, device):
    out = torch.empty(shape, dtype=dtype, device=device)
    n = out.numel()
    if n:
        block = 2048
        grid = (min(triton.cdiv(n, block), 1024),)
        with torch_device_fn.device(device):
            _bernoulli_zero_kernel[grid](out, n, BLOCK=block, NUM_PROGRAMS=grid[0])
    return out


class _Bernoulli(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, generator):
        result = _sample(x, p, generator)
        if p is not None:
            ctx.mark_dirty(x)
        ctx.zero_spec = None
        if ctx.needs_input_grad[0]:
            ctx.zero_spec = (x.shape, x.dtype, x.device)
        return result

    @staticmethod
    def backward(ctx, grad):
        if ctx.zero_spec is None:
            return None, None, None
        return _zero_gradient(*ctx.zero_spec), None, None


class _BernoulliTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, generator):
        from flag_gems.ops.bernoulli import bernoulli as generic_bernoulli
        from flag_gems.ops.copy import copy_

        x_spec = (x.shape, x.dtype, x.device) if ctx.needs_input_grad[0] else None
        p_spec = (p.shape, p.dtype, p.device) if ctx.needs_input_grad[1] else None
        ctx.gradient_factory = lambda: (
            _zero_gradient(*x_spec) if x_spec is not None else None,
            _zero_gradient(*p_spec) if p_spec is not None else None,
            None,
        )
        copy_(x, generic_bernoulli(p.expand(x.shape), generator=generator))
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return _BernoulliTensor._backward_once(ctx, grad)
        return ctx.gradient_factory()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def _backward_once(ctx, grad):
        return ctx.gradient_factory()


def _dispatch(x, p, generator):
    if p is not None:
        if x.is_inference() and not torch._C.is_inference_mode_enabled():
            raise RuntimeError(
                "Inplace update to inference tensor outside InferenceMode is not allowed"
            )
        if torch.is_grad_enabled() and x.requires_grad and x._base is not None:
            creation = torch._C._autograd._get_creation_meta(x)
            if creation != torch._C._autograd.CreationMeta.DEFAULT:
                raise RuntimeError(f"Cannot modify this view in place ({creation})")
    # Registered ATen calls already carry autograd and version handling.
    if torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    ):
        return _sample(x, p, generator)
    if torch.is_grad_enabled() and x.requires_grad:
        if p is not None:
            if x.is_leaf:
                raise RuntimeError(
                    "a leaf Variable that requires grad is being used in an in-place operation"
                )
            if x._base is not None and x._base.is_leaf and x._base.requires_grad:
                raise RuntimeError(
                    "a view of a leaf Variable that requires grad is being used in an in-place operation"
                )
        return _Bernoulli.apply(x, p, generator)
    result = _sample(x, p, generator)
    if p is not None:
        torch.autograd.graph.increment_version(x)
    return result


def bernoulli(self, *, generator=None):
    """Draw one sample per probability, preserving the input and its generator choice."""
    logger.debug("GEMS_ASCEND BERNOULLI")
    if self.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(f"bernoulli is not implemented for {self.dtype}")
    return _dispatch(self, None, generator)


def bernoulli_(self, p=0.5, *, generator=None):
    """Fill a writable view in place with samples from a scalar probability."""
    logger.debug("GEMS_ASCEND BERNOULLI_")
    if any(size > 1 and stride == 0 for size, stride in zip(self.shape, self.stride())):
        raise RuntimeError("unsupported operation: tensor has internal overlap")
    if isinstance(p, torch.Tensor):
        from flag_gems.ops.bernoulli_ import bernoulli_ as generic_bernoulli_
        from flag_gems.ops.bernoulli_ import check_inplace

        check_inplace(self)
        if torch.is_grad_enabled() and (self.requires_grad or p.requires_grad):
            return _BernoulliTensor.apply(self, p, generator)
        return generic_bernoulli_(self, p, generator=generator)
    return _dispatch(self, float(p), generator)
