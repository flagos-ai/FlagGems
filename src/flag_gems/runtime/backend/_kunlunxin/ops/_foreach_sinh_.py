# Kunlunxin (XPU) in-place foreach-sinh override, registered by exporting
# _foreach_sinh_ from _kunlunxin/ops/__init__.py (SpecOpRegistrar).
#
# Integrated from the frozen generation candidate
#   sha256 63d7911a4df80b01885b35e7c307dee0091c4ca50838eed12ad912ba3a4d761c
# whose fused multi-tensor launch and flat/strided kernels are kept.  The
# screening run found two correctness defects in that frozen body, repaired
# here: ``_collapse_runs`` merged incompatible dimensions (an ordinary
# transposed view produced out-of-storage offsets), and the reciprocal
# exponential form overflowed for large negative fp32 inputs.  The fused path
# now also refuses aliased storages, and the strided kernel covers up to
# sixteen collapsed index runs.
"""In-place foreach sinh on a list of tensors (Triton).

Contract reproduced from the bound FlagGems definition and its pytest:
  * every list element is mutated in place, keeping dtype / shape / strides /
    storage; the call returns ``None``;
  * a non-floating (e.g. int32) element and an empty list raise ``RuntimeError``;
  * an internally overlapping view (``expand``) raises like ATen;
  * aliased/repeated list elements are applied sequentially, in list order.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils.foreach import has_internal_overlap, is_flat_addressable

_BLOCK = 32768
_NUM_WARPS = 32
_FUSE_BLOCK = 2048
_FUSE_WARPS = 16
_FUSE_MAX_ELEMS = 65536
_FUSE_MAX_TENSORS = 16

_FLOAT_DTYPES = (torch.float16, torch.float32, torch.bfloat16)

_OVERLAP_MSG = (
    "unsupported operation: more than one element of the written-to tensor "
    "refers to a single memory location. Please clone() the tensor before "
    "performing the operation."
)


@triton.jit
def _sinh_f32(x):
    """sinh(x) in fp32, finite over the whole fp32-representable range.

    For moderate ``|x|`` the two exponentials are both finite and accurate:
    ``0.5 * (exp(x) - exp(-x))``.  Computing ``1/exp(x)`` instead is not
    equivalent on this target: ``exp(-88)`` is subnormal and the reciprocal
    overflows (or is flushed), while sinh(-88) is a finite -8.26e37.

    For ``|x| > 20`` the ``exp(-|x|)`` tail is below fp32 resolution and
    ``exp(|x|)`` itself overflows above |x| ~ 88 even though sinh is still
    representable up to ~89.4.  ``exp(|x| - ln2)`` is exactly the half-sized
    magnitude and only overflows where sinh does.
    """
    ax = tl.abs(x)
    small = (tl.exp(x) - tl.exp(-x)) * 0.5
    large = tl.exp(ax - 0.6931471805599453)
    return tl.where(ax > 20.0, tl.where(x < 0.0, -large, large), small)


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
    s8,
    s9,
    s10,
    s11,
    s12,
    s13,
    s14,
    s15,
    t0,
    t1,
    t2,
    t3,
    t4,
    t5,
    t6,
    t7,
    t8,
    t9,
    t10,
    t11,
    t12,
    t13,
    t14,
    t15,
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
        rem = rem // s7
    if NDIM > 8:
        off += (rem % s8) * t8
        rem = rem // s8
    if NDIM > 9:
        off += (rem % s9) * t9
        rem = rem // s9
    if NDIM > 10:
        off += (rem % s10) * t10
        rem = rem // s10
    if NDIM > 11:
        off += (rem % s11) * t11
        rem = rem // s11
    if NDIM > 12:
        off += (rem % s12) * t12
        rem = rem // s12
    if NDIM > 13:
        off += (rem % s13) * t13
        rem = rem // s13
    if NDIM > 14:
        off += (rem % s14) * t14
        rem = rem // s14
    if NDIM > 15:
        off += (rem % s15) * t15
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    tl.store(x_ptr + off, _sinh_f32(x).to(x_ptr.dtype.element_ty), mask=mask)


def _collapse_runs(shape, stride):
    """Collapse adjacent dimensions, innermost run first (metadata only).

    A run ``(inner_size, inner_step)`` covers ``inner_size`` consecutive
    multiples of ``inner_step``.  The next (outer) dimension can join it only
    when its own stride continues that sequence exactly, i.e. when
    ``step == inner_size * inner_step``; otherwise it is a new run.  The
    previous screening predicate compared the inner stride with ``step*size``,
    which merged a transposed view into one dense run and read/wrote past the
    storage.
    """
    runs = []
    for size, step in zip(reversed(shape), reversed(stride)):
        if size == 1:
            continue
        if runs and step == runs[-1][0] * runs[-1][1]:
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


def _launch_strided(tensor, runs):
    n = tensor.numel()
    if n == 0 or not runs:
        return
    sizes = [1] * 16
    steps = [0] * 16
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
        sizes[8],
        sizes[9],
        sizes[10],
        sizes[11],
        sizes[12],
        sizes[13],
        sizes[14],
        sizes[15],
        steps[0],
        steps[1],
        steps[2],
        steps[3],
        steps[4],
        steps[5],
        steps[6],
        steps[7],
        steps[8],
        steps[9],
        steps[10],
        steps[11],
        steps[12],
        steps[13],
        steps[14],
        steps[15],
        NDIM=len(runs),
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )


def _launch_fused(tensors, n):
    """One launch for a whole homogeneous tensor list; the caller has already
    verified uniform dtype, numel, contiguity, device and disjoint storages."""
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


def _validate_one(tensor):
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("argument 'self' must be tuple of Tensors")
    if tensor.dtype not in _FLOAT_DTYPES:
        raise RuntimeError(
            "foreach_sinh_: only float16/float32/bfloat16 tensors are supported"
        )


def _dispatch_one(tensor):
    _validate_one(tensor)
    # Flat addressable (contiguous, transposed-dense, offset slice, permute):
    # the elements are exactly [data_ptr, data_ptr + numel), so in-place
    # memory-order traversal is correct and fastest.
    if is_flat_addressable(tensor):
        _launch_flat(tensor)
        return
    if has_internal_overlap(tensor):
        raise RuntimeError(_OVERLAP_MSG)
    runs = _collapse_runs(tensor.shape, tensor.stride())
    if len(runs) > 16:
        raise RuntimeError(
            "foreach_sinh_: unsupported non-contiguous layout (>16 index runs)"
        )
    _launch_strided(tensor, runs)


def _fusable(tensors):
    """Homogeneous small contiguous list with pairwise-distinct storages.

    Repeated/aliased members are applied sequentially on the fallback path so
    the observable ordering matches the reference; a fused launch would let
    programs for two aliases race.
    """
    count = len(tensors)
    if count < 2 or count > _FUSE_MAX_TENSORS:
        return False
    first = tensors[0]
    n = first.numel()
    if not (_FUSE_BLOCK <= n <= _FUSE_MAX_ELEMS) or not first.is_contiguous():
        return False
    dtype = first.dtype
    device = first.device
    storages = set()
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("argument 'self' must be tuple of Tensors")
        if (
            tensor.dtype is not dtype
            or tensor.numel() != n
            or not tensor.is_contiguous()
            or tensor.device != device
        ):
            return False
        storage = tensor.untyped_storage().data_ptr()
        if storage in storages:
            return False
        storages.add(storage)
    return True


def run(self):
    """Mutate every list element in place and return None."""
    tensors = self if isinstance(self, (list, tuple)) else list(self)
    count = len(tensors)
    if count == 0:
        raise RuntimeError("Tensor list must have at least one tensor.")
    _validate_one(tensors[0])
    if _fusable(tensors):
        _launch_fused(tensors, tensors[0].numel())
        return None
    # Validate the whole list before mutating any element: ATen is
    # all-or-nothing on a rejected TensorList.
    for tensor in tensors:
        _validate_one(tensor)
    for tensor in tensors:
        _dispatch_one(tensor)
    return None


_LOGGER = logging.getLogger(__name__)


def _foreach_sinh_(self):
    """ATen in-place schema: mutate the TensorList in place and return None."""
    _LOGGER.debug("GEMS_KUNLUNXIN _FOREACH_SINH_")
    return run(self)
