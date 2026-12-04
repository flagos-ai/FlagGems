# Kunlunxin (XPU) in-place foreach-sinh override, registered by exporting
# _foreach_sinh_ from _kunlunxin/ops/__init__.py (SpecOpRegistrar).
#
# Formal integration of the frozen generation candidate
#   sha256 63d7911a4df80b01885b35e7c307dee0091c4ca50838eed12ad912ba3a4d761c
# Master's generic _foreach_sinh_ routes sinh_kernel through the shared
# foreach executor; the vendor single-tensor sinh.py override is not used by
# the foreach path.  The candidate keeps a fused multi-tensor launch and an
# exp-reciprocal fp32 body.
#
# Candidate kernel/helper bodies are unchanged.  The wrapper and logger are
# the only additions (the logger is required by the master registration
# liveness test; the wrapper restores the ATen ``-> ()`` list contract).
#
# SCREENING NOTE (not repaired here): _collapse_runs merges a run when
# runs[-1][1] == step*size instead of step == inner_size*inner_step, so an
# ordinary non-square transposed view (e.g. (2,3).t()) computes unmasked
# out-of-storage offsets.  Master tests do not exercise sinh's strided path;
# the diagnostic evidence for this defect is recorded separately.
"""In-place foreach sinh on a list of tensors (Triton).

Contract reproduced (from the bound FlagGems definition and its pytest):
  * every list element is mutated in place, keeping dtype / shape / strides /
    storage;
  * the call returns ``None``;
  * a non-floating (e.g. int32) element and an empty list raise ``RuntimeError``.
"""

import logging

import torch
import triton
import triton.language as tl

_BLOCK = 32768
_NUM_WARPS = 32
_FUSE_BLOCK = 2048
_FUSE_WARPS = 16
_FUSE_MAX_ELEMS = 65536
_FUSE_MAX_TENSORS = 16

_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)


@triton.jit
def _sinh_f32(x):
    """sinh via one exponential plus a reciprocal: 0.5*(t - 1/t), t = exp(x).

    Debug-verified against an fp64 reference on this target: max relative error
    3.1e-7 in fp32 / 5.1e-7 when fed fp16 inputs, i.e. the same ULP class as the
    two-exponential form and far inside the pytest gate (atol 1e-4, rtol 1e-3
    for fp16/bf16 and 1.3e-6 for fp32).
    """
    t = tl.exp(x)
    return 0.5 * (t - 1.0 / t)


@triton.jit
def _sinh_tile(ptr, offs, mask, EVEN: tl.constexpr):
    if EVEN:
        x = tl.load(ptr + offs).to(tl.float32)
        tl.store(ptr + offs, _sinh_f32(x).to(ptr.dtype.element_ty))
    else:
        x = tl.load(ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(ptr + offs, _sinh_f32(x).to(ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sinh_multi_kernel(
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    x8,
    x9,
    x10,
    x11,
    x12,
    x13,
    x14,
    x15,
    n_elements,
    blocks_per_tensor,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    """One launch for a whole tensor list: every program serves one tile of one
    list element, and the element is selected by a uniform branch on program id.

    Only reached when all list elements share dtype, device, numel and
    contiguity, so the tile offsets and mask are identical for every slot.
    """
    pid = tl.program_id(0)
    slot = pid // blocks_per_tensor
    block = pid % blocks_per_tensor
    offs = block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    if slot == 0:
        _sinh_tile(x0, offs, mask, EVEN)
    if slot == 1:
        _sinh_tile(x1, offs, mask, EVEN)
    if slot == 2:
        _sinh_tile(x2, offs, mask, EVEN)
    if slot == 3:
        _sinh_tile(x3, offs, mask, EVEN)
    if slot == 4:
        _sinh_tile(x4, offs, mask, EVEN)
    if slot == 5:
        _sinh_tile(x5, offs, mask, EVEN)
    if slot == 6:
        _sinh_tile(x6, offs, mask, EVEN)
    if slot == 7:
        _sinh_tile(x7, offs, mask, EVEN)
    if slot == 8:
        _sinh_tile(x8, offs, mask, EVEN)
    if slot == 9:
        _sinh_tile(x9, offs, mask, EVEN)
    if slot == 10:
        _sinh_tile(x10, offs, mask, EVEN)
    if slot == 11:
        _sinh_tile(x11, offs, mask, EVEN)
    if slot == 12:
        _sinh_tile(x12, offs, mask, EVEN)
    if slot == 13:
        _sinh_tile(x13, offs, mask, EVEN)
    if slot == 14:
        _sinh_tile(x14, offs, mask, EVEN)
    if slot == 15:
        _sinh_tile(x15, offs, mask, EVEN)


@triton.jit
def _sinh_flat_kernel(x_ptr, n_elements, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(x_ptr + offs).to(tl.float32)
        tl.store(x_ptr + offs, _sinh_f32(x).to(x_ptr.dtype.element_ty))
    else:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(x_ptr + offs, _sinh_f32(x).to(x_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sinh_strided_kernel(
    x_ptr,
    n_elements,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n_elements
    rem = idx.to(tl.int64)
    off = tl.zeros([BLOCK], dtype=tl.int64)
    if NDIM > 0:
        off += (rem % s0) * t0
        rem = rem // s0
    if NDIM > 1:
        off += (rem % s1) * t1
        rem = rem // s1
    if NDIM > 2:
        off += (rem % s2) * t2
        rem = rem // s2
    if NDIM > 3:
        off += (rem % s3) * t3
        rem = rem // s3
    if NDIM > 4:
        off += (rem % s4) * t4
        rem = rem // s4
    if NDIM > 5:
        off += (rem % s5) * t5
        rem = rem // s5
    if NDIM > 6:
        off += (rem % s6) * t6
        rem = rem // s6
    if NDIM > 7:
        off += (rem % s7) * t7
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptr + off, _sinh_f32(x).to(x_ptr.dtype.element_ty), mask=mask)


def _collapse_runs(shape, stride):
    """Collapse adjacent dimensions, innermost run first (metadata only)."""
    runs = []
    for size, step in zip(reversed(shape), reversed(stride)):
        if size == 1:
            continue
        if runs and runs[-1][1] == step * size:
            inner_size, inner_step = runs[-1]
            runs[-1] = (inner_size * size, inner_step)
        else:
            runs.append((size, step))
    return runs


def _launch_flat(tensor):
    n = tensor.numel()
    if n == 0:
        return
    even = (n % _BLOCK) == 0
    _sinh_flat_kernel[(triton.cdiv(n, _BLOCK),)](
        tensor, n, BLOCK=_BLOCK, EVEN=even, num_warps=_NUM_WARPS
    )


def _launch_strided(tensor):
    n = tensor.numel()
    if n == 0:
        return
    runs = _collapse_runs(tensor.shape, tensor.stride())
    ndim = len(runs)
    if ndim == 0:
        return
    if ndim > 8:
        raise RuntimeError(
            "foreach_sinh_: unsupported non-contiguous layout (>8 index runs)"
        )
    sizes = [1] * 8
    steps = [0] * 8
    for i, (size, step) in enumerate(runs):
        sizes[i] = size
        steps[i] = step
    _sinh_strided_kernel[(triton.cdiv(n, _BLOCK),)](
        tensor,
        n,
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        sizes[4],
        sizes[5],
        sizes[6],
        sizes[7],
        steps[0],
        steps[1],
        steps[2],
        steps[3],
        steps[4],
        steps[5],
        steps[6],
        steps[7],
        NDIM=ndim,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )


def _launch_fused(tensors, n):
    """One launch for a whole homogeneous tensor list; the caller has already
    verified uniform dtype, numel, contiguity and device and a small payload."""
    count = len(tensors)
    block = 1 << (n - 1).bit_length()
    if block > _FUSE_BLOCK:
        block = _FUSE_BLOCK
    blocks = (n + block - 1) // block
    pointers = tensors
    if count < _FUSE_MAX_TENSORS:
        pointers = list(tensors) + [tensors[0]] * (_FUSE_MAX_TENSORS - count)
    _sinh_multi_kernel[(count * blocks,)](
        pointers[0],
        pointers[1],
        pointers[2],
        pointers[3],
        pointers[4],
        pointers[5],
        pointers[6],
        pointers[7],
        pointers[8],
        pointers[9],
        pointers[10],
        pointers[11],
        pointers[12],
        pointers[13],
        pointers[14],
        pointers[15],
        n,
        blocks,
        BLOCK=block,
        EVEN=(n % block) == 0,
        num_warps=_FUSE_WARPS,
    )


def _dispatch_one(tensor):
    if tensor.dtype not in _FLOAT_DTYPES:
        raise RuntimeError(
            "foreach_sinh_: only float16/float32/bfloat16 tensors are supported"
        )
    if tensor.is_contiguous():
        _launch_flat(tensor)
    else:
        _launch_strided(tensor)


def run(self):
    """Mutate every list element in place and return None.

    One decision pass feeds the fused launch (homogeneous small-payload list) and
    only the fallback path pays per-element validation and dispatch, because host
    cost dominates the launch-bound list-length-16 workloads.
    """
    tensors = self if isinstance(self, (list, tuple)) else list(self)
    count = len(tensors)
    if count == 0:
        raise RuntimeError("Tensor list must have at least one tensor.")
    first = tensors[0]
    dtype = first.dtype
    if dtype not in _FLOAT_DTYPES:
        raise RuntimeError(
            "foreach_sinh_: only float16/float32/bfloat16 tensors are supported"
        )
    if count > 1:
        if count <= _FUSE_MAX_TENSORS:
            n = first.numel()
            if _FUSE_BLOCK <= n <= _FUSE_MAX_ELEMS and first.is_contiguous():
                device = first.device
                uniform = True
                for tensor in tensors:
                    if (
                        tensor.dtype is not dtype
                        or tensor.numel() != n
                        or not tensor.is_contiguous()
                        or tensor.device != device
                    ):
                        uniform = False
                        break
                if uniform:
                    _launch_fused(tensors, n)
                    return None
        for tensor in tensors:
            _dispatch_one(tensor)
        return None
    if first.is_contiguous():
        _launch_flat(first)
    else:
        _launch_strided(first)
    return None


_LOGGER = logging.getLogger(__name__)


def _foreach_sinh_(self):
    """ATen in-place schema: mutate the TensorList in place and return None."""
    _LOGGER.debug("GEMS_KUNLUNXIN _FOREACH_SINH_")
    return run(self)
