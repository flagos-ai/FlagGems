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

"""Tuned single-launch elementwise multiply kernels for kunlunxin.

The shared pointwise executor is correct and reaches memory bandwidth on
large tensors, but its generated wrapper costs extra host time on small
shapes (the 64x64 core case measured ~7.3us for float16/bfloat16 against
~5.3us native).  The kernels below mirror the tuning already used by the
kunlunxin ``add`` override: one flat 1D tile kernel, cached inside the
JIT launch cache, replayed through the compiled launcher on the repeated
calls that dominate the small-shape benchmark.

Only contiguous, aligned, same-shape same-dtype operands on the XPU device
take this path.  Everything else (broadcast, mixed dtypes, non-contiguous
views, complex inputs, float64/int16/int32/int64, other devices) falls
back to the existing pointwise executor unchanged.

The int8/uint8 path widens to int32 before the multiply because the xpu3
llc cannot select a vector ``v64i8 = mul`` node; the store truncates back
to the byte dtype and keeps ATen's wrap-around semantics.

The scalar path evaluates in float32 for all floating dtypes so an int
scalar such as int32 max does not first round to the input dtype and
overflow to inf before the multiply (matching ATen's fp32 opmath and
round-at-store behavior).
"""

import torch
import triton
import triton.language as tl

try:
    _get_raw_stream = torch._C._cuda_getCurrentRawStream
except AttributeError:  # pragma: no cover - defensive: disables replay cache
    _get_raw_stream = None

# The direct bfloat16 multiply lowering is slower than the pointwise
# executor on large tensors on this backend (bfloat16 arithmetic is
# convert-bound), so bfloat16 only uses the direct kernel where it wins:
# the host-bound small shapes.  Larger bfloat16 tensors keep the existing
# pointwise path.
_BF16_DIRECT_MAX_ELEMS = 1 << 16

_FAST_TENSOR_DTYPES = (
    torch.float16,
    torch.float32,
    torch.bfloat16,
    torch.int8,
    torch.uint8,
)
_SCALAR_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)
_BYTE_DTYPES = (torch.int8, torch.uint8)

# Case-independent block geometry: small shapes avoid launching a 131072-wide
# masked tile, large shapes use the 131072-element tile that reaches ~1.8-2.0
# TB/s on P800 (same geometry as the tuned add kernel).
_SMALL_MAX_ELEMS = 1 << 16
_SMALL_BLOCK = 4096
_LARGE_BLOCK = 1 << 17
# The 1D kernel computes element offsets in int32; keep the fast path below
# the range where pid * BLOCK + BLOCK - 1 could overflow.
_MAX_FAST_ELEMS = 1 << 30

_LAUNCH_CACHE = {}


@triton.jit(do_not_specialize=["n"])
def _mul_tensor_kernel(A, B, Out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(A + offs, mask=mask)
    y = tl.load(B + offs, mask=mask)
    tl.store(Out + offs, x * y, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _mul_byte_kernel(A, B, Out, n, SIGNED: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    # Widen before multiplying: the xpu3 llc cannot select v64i8 mul.
    x = tl.load(A + offs, mask=mask).to(tl.int32)
    y = tl.load(B + offs, mask=mask).to(tl.int32)
    r = x * y
    if SIGNED:
        tl.store(Out + offs, r.to(tl.int8), mask=mask)
    else:
        tl.store(Out + offs, r.to(tl.uint8), mask=mask)


@triton.jit(do_not_specialize=["n", "s"])
def _mul_scalar_f32_kernel(A, Out, n, s, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(A + offs, mask=mask).to(tl.float32)
    tl.store(Out + offs, x * s, mask=mask)


def _block_config(dtype, n):
    if n <= _SMALL_MAX_ELEMS:
        block = triton.next_power_of_2(n) if n > 1024 else 1024
        if block > _SMALL_BLOCK:
            block = _SMALL_BLOCK
        return block, 8
    return _LARGE_BLOCK, 16


def _launch(kernel, grid, runtime_args, constexprs, num_warps, device_index, key):
    """Launch, replaying a cached compiled launcher when the specialization holds.

    ``JITFunction.__getitem__`` re-derives the specialization key and walks the
    launch cache on every call (~25us measured on this stack).  All tensor
    pointers reaching this helper are 16-byte aligned and ``n``/the scalar are
    ``do_not_specialize`` so the cached binary's specialization matches.
    """
    entry = _LAUNCH_CACHE.get(key)
    if _get_raw_stream is not None and entry is not None and device_index is not None:
        launcher, function, packed = entry
        try:
            launcher(
                grid[0],
                1,
                1,
                _get_raw_stream(device_index),
                function,
                packed,
                None,
                None,
                None,
                *runtime_args,
            )
        except Exception:
            _LAUNCH_CACHE.pop(key, None)
        else:
            return
    compiled = kernel[grid](
        *runtime_args,
        *constexprs,
        num_warps=num_warps,
        buffer_size_limit=2048,
    )
    if (
        _get_raw_stream is not None
        and compiled is not None
        and device_index is not None
        and hasattr(getattr(compiled, "run", None), "launch")
    ):
        _LAUNCH_CACHE[key] = (compiled.run, compiled.function, compiled.packed_metadata)


def _ranges_overlap(pa, na, pb, nb):
    return pa < pb + nb and pb < pa + na


def try_fast_tensor_mul(A, B, out):
    """Return the result of A * B, or None to let the caller fall back.

    ``out`` is None for the out-of-place entry point and is ``A`` for the
    in-place entry point.
    """
    if not (isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor)):
        return None
    if not A.is_cuda or not B.is_cuda or A.device != B.device:
        return None
    dtype = A.dtype
    if dtype is not B.dtype or dtype not in _FAST_TENSOR_DTYPES:
        return None
    if A.shape != B.shape:
        return None
    n = A.numel()
    if n > _MAX_FAST_ELEMS:
        return None
    if dtype is torch.bfloat16 and n > _BF16_DIRECT_MAX_ELEMS:
        return None
    if not (A.is_contiguous() and B.is_contiguous()):
        return None
    inplace = out is not None
    if inplace:
        if out is not A or out.dtype is not dtype or out.shape != A.shape:
            return None
    else:
        out = torch.empty_like(A)
    if n == 0:
        return out
    pa = A.data_ptr()
    pb = B.data_ptr()
    po = out.data_ptr()
    if (pa | pb | po) & 15:
        return None
    if pb != po:
        esz = A.element_size()
        if _ranges_overlap(pa, n * esz, pb, n * esz):
            # Partial aliasing between the receiver and the other operand:
            # leave it to the fallback.
            return None
        if inplace and po != pa:
            return None
    block, num_warps = _block_config(dtype, n)
    grid = ((n + block - 1) // block,)
    device_index = A.get_device()
    if dtype in _BYTE_DTYPES:
        signed = dtype is torch.int8
        _launch(
            _mul_byte_kernel,
            grid,
            (A, B, out, n),
            (signed, block),
            num_warps,
            device_index,
            ("byte", dtype, block, num_warps, device_index),
        )
    else:
        _launch(
            _mul_tensor_kernel,
            grid,
            (A, B, out, n),
            (block,),
            num_warps,
            device_index,
            ("tensor", dtype, block, num_warps, device_index),
        )
    return out


def try_fast_scalar_mul(A, scalar, inplace):
    """Return A * scalar (or None to fall back) for python bool/int/float."""
    if not isinstance(A, torch.Tensor):
        return None
    if not isinstance(scalar, (bool, int, float)):
        return None
    if not A.is_cuda:
        return None
    dtype = A.dtype
    if dtype not in _SCALAR_FLOAT_DTYPES:
        return None
    n = A.numel()
    if n > _MAX_FAST_ELEMS:
        return None
    if dtype is torch.bfloat16 and n > _BF16_DIRECT_MAX_ELEMS:
        return None
    if not A.is_contiguous():
        return None
    out = A if inplace else torch.empty_like(A)
    if n == 0:
        return out
    pa = A.data_ptr()
    if (pa | out.data_ptr()) & 15:
        return None
    block, num_warps = _block_config(dtype, n)
    grid = ((n + block - 1) // block,)
    device_index = A.get_device()
    value = float(scalar)
    _launch(
        _mul_scalar_f32_kernel,
        grid,
        (A, out, n, value),
        (block,),
        num_warps,
        device_index,
        ("scalar", dtype, block, num_warps, device_index),
    )
    return out
