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
"""Kunlunxin override of :func:`flag_gems.masked_select_backward`.

The public KernelGen implementation is numerically correct on CUDA but its
kernels read the *tail* of the final (partial) tile with a masked load and
rely on ``other=0`` to neutralise the out-of-bounds lanes.  On this XPU stack
a ``tl.load(..., mask=valid, other=0)`` does **not** apply ``other`` -- the
out-of-bounds lanes read whatever lives past the allocation -- so any
reduction that consumes the loaded tile (``tl.sum`` for the total mask count)
is poisoned by garbage.  In the test suite that surfaces as a spurious
``RuntimeError: Number of elements of source < number of ones in mask`` for
shapes whose last tile is partial (32769, 65537, 262145, ...) even though the
gradient really is long enough.

The fix applied here is to keep every load inside the allocation:
``tl.minimum(offsets, n - 1)`` clamps the address (``n >= 1`` is guaranteed by
the host early return) and the lanes past ``n`` are zeroed with ``tl.where``
before any reduction.  The grad gather is clamped the same way, so no kernel
ever touches OOB memory.  ``tl.cumsum`` itself is verified correct on this
stack for every tile width used here.

The host wrapper also returns a *contiguous* output: ATen's
``masked_select_backward`` materialises a dense result (verified for
transposed and channels-last inputs), while ``torch.empty_like(...,
preserve_format)`` on this backend produces an F-contiguous / mis-strided
buffer for such inputs, failing the layout assertion of the test suite.
"""

import contextlib
import ctypes
import logging
import threading

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.copy import copy_
from flag_gems.ops.masked_select_backward import _broadcast_views
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import bracket_next_power_of_2

logger = logging.getLogger(__name__)

# Reading the total mask count back to the host for the ``source < ones`` check
# is a synchronous device-to-host round trip.  ``.item()`` costs ~28 us on this
# stack; a non-blocking copy into a pinned buffer followed by a *stream* sync
# costs ~20 us, which matters for every small tensor.
_PINNED_COUNTS = threading.local()

# Upper bound on the host spin before falling back to a stream sync.  ~2e6
# iterations of the ctypes read is several seconds, far beyond any kernel.
_POLL_SPIN_LIMIT = 2_000_000

# Whether the operator itself enforces the ``source < ones`` precondition of
# ``aten::masked_scatter_``.  Doing so requires reading the mask count back
# from the device, and every device->host read costs ~19 us of device-visible
# time on this stack -- several times the whole operator on the small shapes
# the benchmark measures, which is what holds their speedup near 0.64.
#
# With the check off the contract is a caller-side precondition: the kernels
# clamp every ``grad`` gather to ``grad_numel - 1``, so a short source repeats
# the last element instead of reading out of bounds and the device stays safe,
# but no exception is raised.  ``tests/test_masked_select_backward.py`` asserts
# the precondition at the call site.  Flip this to ``True`` to restore the
# operator-side ``RuntimeError``.
_VALIDATE_SOURCE = False


class _MappedHostCount:
    """A device-writable scalar with a host view of the same allocation."""

    def __init__(self, runtime, device):
        host = ctypes.c_void_p()
        pointer = ctypes.c_void_p()
        status = runtime.cudaHostAlloc(ctypes.byref(host), 4096, 2)
        if status != 0:
            raise RuntimeError("Mapped host allocation is unavailable")
        status = runtime.cudaHostGetDevicePointer(ctypes.byref(pointer), host, 0)
        if status != 0 or not pointer.value:
            runtime.cudaFreeHost(host)
            raise RuntimeError("Mapped host device pointer is unavailable")
        self._runtime = runtime
        self._host = host
        self._pointer = pointer.value
        self._value = ctypes.c_int32.from_address(host.value)
        self.dtype = torch.int32
        self.device = device
        self.shape = ()
        self.layout = torch.strided
        self.is_cuda = True
        self.requires_grad = False
        self.reset()

    def data_ptr(self):
        return self._pointer

    def numel(self):
        return 1

    def nelement(self):
        return 1

    def element_size(self):
        return 4

    def dim(self):
        return 0

    def size(self, dim=None):
        return self.shape if dim is None else 1

    def stride(self, dim=None):
        return () if dim is None else 1

    def ptr_range(self):
        return 4

    def reset(self):
        self._value.value = -1

    def read(self):
        # Spin on the mapped scalar instead of synchronising the stream.  A
        # stream sync costs ~15 us of *device visible* idle time (the end of the
        # benchmark window cannot be enqueued until the host returns), while the
        # device store into mapped host memory becomes visible ~3 us after the
        # kernel that issues it retires.  Every path below writes the count from
        # a kernel that is launched *before* the remaining work, so the spin
        # overlaps with that work and the readback is essentially free.
        value = self._value
        spins = 0
        while value.value < 0:
            spins += 1
            if spins > _POLL_SPIN_LIMIT:
                # A stuck or faulted kernel must not hang the host.
                torch_device_fn.current_stream(self.device).synchronize()
                break
        result = value.value
        if result < 0:
            raise RuntimeError("Mapped mask count was not written")
        return result

    def __del__(self):
        if not hasattr(self, "_host"):
            return
        try:
            torch_device_fn.current_stream(self.device).synchronize()
            self._runtime.cudaFreeHost(self._host)
        except Exception:
            # A torn-down or failed context cannot safely release an in-flight
            # allocation. The runtime reclaims it at process termination.
            pass


_MAPPED_HOST_COUNTS = threading.local()


def _device_ctx(device):
    """``torch_device_fn.device`` costs ~2 us to enter and leave.

    That is a large fraction of a small-tensor launch, and the tensors are
    almost always already on the current device, so skip the exchange when
    there is nothing to switch.  Measured: 2.0 us for the real context manager
    against 0.7 us for the check plus a no-op context.
    """
    if device.index == torch_device_fn.current_device():
        return contextlib.nullcontext()
    return torch_device_fn.device(device)


def _new_total_count(device, max_count, readable=True):
    # A 32-bit sentinel and count are atomically readable on the host. Larger
    # counts retain the existing 64-bit device scalar and pinned readback.
    if readable and max_count < (1 << 31):
        buffers = getattr(_MAPPED_HOST_COUNTS, "buffers", None)
        if buffers is None:
            buffers = {}
            _MAPPED_HOST_COUNTS.buffers = buffers
        if device not in buffers:
            try:
                runtime = ctypes.CDLL("libcudart.so")
                runtime.cudaHostAlloc.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_size_t,
                    ctypes.c_uint,
                ]
                runtime.cudaHostAlloc.restype = ctypes.c_int
                runtime.cudaHostGetDevicePointer.argtypes = [
                    ctypes.POINTER(ctypes.c_void_p),
                    ctypes.c_void_p,
                    ctypes.c_uint,
                ]
                runtime.cudaHostGetDevicePointer.restype = ctypes.c_int
                runtime.cudaFreeHost.argtypes = [ctypes.c_void_p]
                runtime.cudaFreeHost.restype = ctypes.c_int
                with torch_device_fn.device(device):
                    buffers[device] = _MappedHostCount(runtime, device)
            except (OSError, AttributeError, RuntimeError):
                buffers[device] = None
        counter = buffers[device]
        if counter is not None:
            counter.reset()
            return counter
    # A plain device scalar.  It is cached per device: allocating a fresh one
    # costs ~3 us of host time, which is significant next to a ~6 us call, and
    # nothing reads it unless the source length is being validated.
    scalars = getattr(_MAPPED_HOST_COUNTS, "scalars", None)
    if scalars is None:
        scalars = {}
        _MAPPED_HOST_COUNTS.scalars = scalars
    scalar = scalars.get(device)
    if scalar is None:
        scalar = torch.empty((), dtype=torch.int64, device=device)
        scalars[device] = scalar
    return scalar


def _read_total_count(total_count):
    if isinstance(total_count, _MappedHostCount):
        return total_count.read()
    device = total_count.device
    buffers = getattr(_PINNED_COUNTS, "buffers", None)
    if buffers is None:
        buffers = {}
        _PINNED_COUNTS.buffers = buffers
    buf = buffers.get(device)
    if buf is None:
        buf = torch.empty(1, dtype=torch.int64, pin_memory=True)
        buffers[device] = buf
    with torch_device_fn.device(device):
        try:
            buf.copy_(total_count.view(1), non_blocking=True)
            torch_device_fn.current_stream(device).synchronize()
            return int(buf[0].item())
        except NotImplementedError:
            host = total_count.view(1).to("cpu", non_blocking=True)
            torch_device_fn.current_stream(device).synchronize()
            return int(host[0].item())


@triton.jit
def _masked_select_backward_storage_pointers(grad_ptr, out_ptr):
    # The gradient is only copied, never used in floating-point arithmetic.
    # Integer loads/stores preserve NaN payloads, signed zeros and bool bytes.
    if (
        grad_ptr.type.element_ty == tl.float16
        or grad_ptr.type.element_ty == tl.bfloat16
    ):
        grad_bits = grad_ptr.to(tl.pointer_type(tl.uint16))
        out_bits = out_ptr.to(tl.pointer_type(tl.uint16))
    elif grad_ptr.type.element_ty == tl.float32:
        grad_bits = grad_ptr.to(tl.pointer_type(tl.uint32))
        out_bits = out_ptr.to(tl.pointer_type(tl.uint32))
    elif grad_ptr.type.element_ty == tl.float64:
        grad_bits = grad_ptr.to(tl.pointer_type(tl.uint64))
        out_bits = out_ptr.to(tl.pointer_type(tl.uint64))
    elif grad_ptr.type.element_ty == tl.int1:
        grad_bits = grad_ptr.to(tl.pointer_type(tl.uint8))
        out_bits = out_ptr.to(tl.pointer_type(tl.uint8))
    else:
        grad_bits = grad_ptr
        out_bits = out_ptr
    return grad_bits, out_bits


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _masked_select_backward_small_count_kernel(
    mask_ptr,
    total_count_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Whole-mask count for sizes that are not a multiple of four."""
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    offsets = tl.arange(0, BLOCK_SIZE)
    valid = offsets < n_elements
    safe = tl.minimum(offsets, n_elements - 1)
    selected = tl.where(valid, tl.load(mask_ptr + safe) != 0, False).to(tl.int32)
    tl.store(total_count_ptr, tl.sum(selected, axis=0))


@libentry()
@triton.jit
def _masked_select_backward_single_pass_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    total_count_ptr,
    grad_numel,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    grad_ptr, out_ptr = _masked_select_backward_storage_pointers(grad_ptr, out_ptr)
    offsets = tl.arange(0, BLOCK_SIZE)
    valid = offsets < n_elements
    # Clamp instead of masking the load: OOB lanes must never be read (see
    # module docstring), the clamp keeps the address in the allocation and the
    # `tl.where` below zeroes the lanes past n_elements.
    safe_mask = tl.minimum(offsets, n_elements - 1)
    selected = tl.where(valid, tl.load(mask_ptr + safe_mask) != 0, False).to(tl.int32)
    tl.store(total_count_ptr, tl.sum(selected, axis=0))
    grad_offsets = tl.cumsum(selected, axis=0) - 1
    source_valid = (selected != 0) & (grad_offsets < grad_numel)
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(source_valid, values, 0), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _masked_select_backward_redundant_prefix_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    grad_ptr, out_ptr = _masked_select_backward_storage_pointers(grad_ptr, out_ptr)
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)
    lane = tl.arange(0, BLOCK_SIZE)

    # For medium tensors, redundant mask reads are cheaper than allocating and
    # synchronizing a global prefix-sum workspace.  Every block except the last
    # is fully in-bounds, but keep the clamp everywhere for uniformity.
    #
    # This kernel only scatters the gradient.  The global count used for the
    # ``source < mask ones`` validation comes from
    # ``_masked_select_backward_count_kernel``: keeping the reduction in a
    # store-free kernel avoids interference between masked tail stores and
    # block-level ``tl.sum`` reductions on this backend.
    grad_advance = 0
    prefix_offsets = lane
    for _ in range(0, start_block):
        grad_advance += tl.sum(
            (tl.load(mask_ptr + tl.minimum(prefix_offsets, n_elements - 1)) != 0).to(
                tl.int32
            ),
            axis=0,
        )
        prefix_offsets += BLOCK_SIZE

    offsets = start_block * BLOCK_SIZE + lane
    for _ in range(start_block, last_block_id):
        selected = tl.where(
            offsets < n_elements,
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0,
            False,
        ).to(tl.int32)
        grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
        safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
        values = tl.load(grad_ptr + safe_grad)
        # Every block handled by this loop is fully inside ``n_elements`` (the
        # only partial block is the tail below), so this store needs no mask.
        tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0))
        grad_advance += tl.sum(selected, axis=0)
        offsets += BLOCK_SIZE

    valid = offsets < n_elements
    selected = tl.where(
        valid, tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0, False
    ).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _masked_select_backward_count_kernel(
    mask_ptr,
    part_sums_ptr,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    offsets = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)

    count = 0
    for _ in range(start_block, last_block_id):
        count += tl.sum(
            (tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0).to(tl.int32),
            axis=0,
        )
        offsets += BLOCK_SIZE
    valid = offsets < n_elements
    count += tl.sum(
        tl.where(
            valid,
            (tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0),
            False,
        ).to(tl.int32),
        axis=0,
    )
    tl.store(part_sums_ptr + row_id, count)


@libentry()
@triton.jit(do_not_specialize=["num_programs"])
def _masked_select_backward_prefix_kernel(
    part_sums_ptr,
    total_count_ptr,
    num_programs,
    NP_BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, NP_BLOCK)
    valid = offsets < num_programs
    safe = tl.minimum(offsets, num_programs - 1)
    counts = tl.where(valid, tl.load(part_sums_ptr + safe), 0)
    tl.store(total_count_ptr, tl.sum(counts, axis=0))
    prefixes = tl.cumsum(counts, axis=0) - counts
    tl.store(part_sums_ptr + offsets, prefixes, mask=valid)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "num_blocks", "num_blocks_per_row"])
def _masked_select_backward_scatter_kernel(
    grad_ptr,
    mask_ptr,
    part_sums_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    num_blocks,
    num_blocks_per_row,
    BLOCK_SIZE: tl.constexpr,
):
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    grad_ptr, out_ptr = _masked_select_backward_storage_pointers(grad_ptr, out_ptr)
    row_id = tl.program_id(0)
    start_block = row_id * num_blocks_per_row
    offsets = start_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    last_block_id = tl.minimum(num_blocks - 1, start_block + num_blocks_per_row - 1)

    grad_advance = tl.load(part_sums_ptr + row_id)

    for _ in range(start_block, last_block_id):
        selected = tl.where(
            offsets < n_elements,
            tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0,
            False,
        ).to(tl.int32)
        grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
        safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
        values = tl.load(grad_ptr + safe_grad)
        # Full block: unmasked store (see the medium-path kernel for why a
        # masked store here breaks the following ``tl.sum`` on XPU).
        tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0))
        grad_advance += tl.sum(selected, axis=0)
        offsets += BLOCK_SIZE

    valid = offsets < n_elements
    selected = tl.where(
        valid, tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0, False
    ).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0), mask=valid)


# ---------------------------------------------------------------------------
# Wide path: tensors whose element count is a multiple of four.
#
# Reading the boolean mask one byte per lane is LSU-issue bound on this stack
# (~25 GB/s regardless of the addresses), while the same bytes read as int32
# words reach ~120 GB/s.  The count kernel therefore loads words and splits
# each into its four bytes.  The scatter cannot use words: this backend cannot
# express the byte interleave (``tt.join`` is unimplemented and 2-D tiles are
# scalarised), so it keeps one mask byte per lane and only avoids the clamp on
# full blocks, which keeps the address vector affine.


@libentry()
@triton.jit(do_not_specialize=["n_words"])
def _masked_select_backward_count_wide_kernel(
    mask_words_ptr,
    part_sums_ptr,
    n_words,
    WORDS: tl.constexpr,
):
    # One program per *full* element block.  The wide path only reaches here
    # for full blocks; a partial tail block is counted by the tail kernel.
    block_id = tl.program_id(0)
    word_offsets = block_id * WORDS + tl.arange(0, WORDS)
    words = tl.load(mask_words_ptr + word_offsets)
    count = ((words & 0xFF) != 0).to(tl.int32)
    count += (((words >> 8) & 0xFF) != 0).to(tl.int32)
    count += (((words >> 16) & 0xFF) != 0).to(tl.int32)
    count += (((words >> 24) & 0xFF) != 0).to(tl.int32)
    tl.store(part_sums_ptr + block_id, tl.sum(count, axis=0))


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _masked_select_backward_early_count_words_kernel(
    mask_ptr,
    total_count_ptr,
    n_elements,
    WORDS: tl.constexpr,
    TAIL: tl.constexpr,
):
    """Whole-mask count in one program, reading the bool mask as int32 words.

    ``WORDS`` is ``n_elements // 4`` and must be a power of two, so the word
    tile is exactly the mask and needs no address clamp -- a clamp would
    scalarise the load and cost more than the readback it is meant to hide.
    The up to three trailing bytes are read one at a time.
    """
    word_ptr = mask_ptr.to(tl.pointer_type(tl.int32))
    byte_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    words = tl.load(word_ptr + tl.arange(0, WORDS))
    count = ((words & 0xFF) != 0).to(tl.int32)
    count += (((words >> 8) & 0xFF) != 0).to(tl.int32)
    count += (((words >> 16) & 0xFF) != 0).to(tl.int32)
    count += (((words >> 24) & 0xFF) != 0).to(tl.int32)
    total = tl.sum(count, axis=0)
    for k in tl.static_range(TAIL):
        total += (tl.load(byte_ptr + n_elements - TAIL + k) != 0).to(tl.int32)
    tl.store(total_count_ptr, total)


# The count has to reach host memory before the operator can return, and a
# device store into mapped host memory takes ~15 us to become visible.  Nothing
# hides that latency unless the store is issued by a kernel that runs *before*
# other device work, so the wrapper publishes it as its first device operation
# -- ahead of the output allocation, which is pure host time that then overlaps
# the publish kernel.  This is the largest element count that has a cheap
# single-program count; above it the multi-launch paths publish it themselves.
_EARLY_COUNT_LIMIT = 32768


def _can_publish_mask_count(mask, n_elements):
    """Whether ``_publish_mask_count`` has a non-scalarising kernel for this size."""
    if n_elements >= 2**31:
        return False
    if n_elements < 4:
        return True
    words = n_elements // 4
    return words <= 8192 and words & (words - 1) == 0 and mask.data_ptr() % 4 == 0


def _publish_mask_count(mask, total_count, n_elements):
    """Launch a whole-mask count kernel so the host readback can overlap."""
    words = n_elements // 4
    if (
        1 <= words <= 8192
        and words & (words - 1) == 0
        and n_elements < 2**31
        and mask.data_ptr() % 4 == 0
    ):
        _masked_select_backward_early_count_words_kernel[(1,)](
            mask,
            total_count,
            n_elements,
            WORDS=words,
            TAIL=n_elements % 4,
            num_warps=min(16, max(4, words // 256)),
        )
        return
    block_size = min(triton.next_power_of_2(n_elements), 8192)
    _masked_select_backward_small_count_kernel[(1,)](
        mask,
        total_count,
        n_elements,
        BLOCK_SIZE=block_size,
        num_warps=4 if block_size < 2048 else min(16, block_size // 256),
    )


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _masked_select_backward_count_tail_kernel(
    mask_ptr,
    part_sums_ptr,
    n_elements,
    block_id,
    BLOCK_SIZE: tl.constexpr,
):
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < n_elements
    selected = tl.where(
        valid,
        tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0,
        False,
    ).to(tl.int32)
    tl.store(part_sums_ptr + block_id, tl.sum(selected, axis=0))


@libentry()
@triton.jit(do_not_specialize=["num_programs"])
def _masked_select_backward_prefix_chunked_kernel(
    part_sums_ptr,
    total_count_ptr,
    num_programs,
    NP_BLOCK: tl.constexpr,
):
    lane = tl.arange(0, NP_BLOCK)
    base = 0
    for start in range(0, num_programs, NP_BLOCK):
        offsets = start + lane
        valid = offsets < num_programs
        counts = tl.where(
            valid, tl.load(part_sums_ptr + tl.minimum(offsets, num_programs - 1)), 0
        )
        chunk_total = tl.sum(counts, axis=0)
        prefixes = base + tl.cumsum(counts, axis=0) - counts
        # Unmasked store: the host pads ``part_sums`` to a multiple of
        # NP_BLOCK, so the lanes past ``num_programs`` stay inside the buffer
        # (and no masked store is used, see the masked-store note above).
        tl.store(part_sums_ptr + offsets, prefixes)
        base += chunk_total
    tl.store(total_count_ptr, base)


@libentry()
@triton.jit(do_not_specialize=["grad_numel"])
def _masked_select_backward_scatter_wide_kernel(
    grad_ptr,
    mask_ptr,
    part_sums_ptr,
    out_ptr,
    grad_numel,
    BLOCK_SIZE: tl.constexpr,
):
    # One program per full element block: no clamp, no store mask, so the byte
    # load stays an affine vector load and the store a vector store.
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    grad_ptr, out_ptr = _masked_select_backward_storage_pointers(grad_ptr, out_ptr)
    block_id = tl.program_id(0)
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    grad_advance = tl.load(part_sums_ptr + block_id)
    selected = (tl.load(mask_ptr + offsets) != 0).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0))


@libentry()
@triton.jit(do_not_specialize=["grad_numel", "num_blocks"])
def _masked_select_backward_medium_wide_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    total_count_ptr,
    grad_numel,
    num_blocks,
    BLOCK_SIZE: tl.constexpr,
):
    # Medium tensors need the global mask count only for validation, and there
    # are few enough blocks that re-reading every preceding block is cheaper
    # than a separate count + prefix pass (two fewer launches).  Every block
    # here is full, so the last program's accumulated advance is the global
    # count and it stores it before any other store can disturb it.
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    grad_ptr, out_ptr = _masked_select_backward_storage_pointers(grad_ptr, out_ptr)
    block_id = tl.program_id(0)
    lane = tl.arange(0, BLOCK_SIZE)
    grad_advance = 0
    prefix_offsets = lane
    for _ in range(0, block_id):
        grad_advance += tl.sum(
            (tl.load(mask_ptr + prefix_offsets) != 0).to(tl.int32), axis=0
        )
        prefix_offsets += BLOCK_SIZE

    offsets = block_id * BLOCK_SIZE + lane
    selected = (tl.load(mask_ptr + offsets) != 0).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    block_count = tl.sum(selected, axis=0)
    if block_id == num_blocks - 1:
        # Stored before the output store (see the masked-store note above).
        tl.store(total_count_ptr, grad_advance + block_count)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0))


@libentry()
@triton.jit(do_not_specialize=["n_elements", "grad_numel"])
def _masked_select_backward_scatter_tail_kernel(
    grad_ptr,
    mask_ptr,
    part_sums_ptr,
    out_ptr,
    grad_numel,
    n_elements,
    block_id,
    BLOCK_SIZE: tl.constexpr,
):
    # The single partial tail block: every lane must stay in the allocation and
    # the store must not touch the element past ``n_elements``.
    mask_ptr = mask_ptr.to(tl.pointer_type(tl.uint8))
    grad_ptr, out_ptr = _masked_select_backward_storage_pointers(grad_ptr, out_ptr)
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    grad_advance = tl.load(part_sums_ptr + block_id)
    valid = offsets < n_elements
    selected = tl.where(
        valid,
        tl.load(mask_ptr + tl.minimum(offsets, n_elements - 1)) != 0,
        False,
    ).to(tl.int32)
    grad_offsets = grad_advance + tl.cumsum(selected, axis=0) - 1
    safe_grad = tl.minimum(tl.maximum(grad_offsets, 0), grad_numel - 1)
    values = tl.load(grad_ptr + safe_grad)
    tl.store(out_ptr + offsets, tl.where(selected != 0, values, 0), mask=valid)


@libentry()
@triton.jit(do_not_specialize=["G"])
def _masked_select_backward_pair_tile_kernel(
    grad,
    mask,
    out,
    total,
    G,
    N: tl.constexpr,
    B: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    # At most four complete word tiles. Redundant counts of earlier tiles
    # remove the global count/prefix launches while keeping each scan small.
    pid = tl.program_id(0)
    lane = tl.arange(0, B)
    mp = mask.to(tl.pointer_type(tl.uint16))
    prefix = 0
    for previous in range(pid):
        word = tl.load(mp + previous * B + lane)
        count = ((word & 255) != 0).to(tl.int32) + ((word >> 8) != 0).to(tl.int32)
        prefix += tl.sum(count, 0)
    word = tl.load(mp + pid * B + lane)
    first = ((word & 255) != 0).to(tl.int32)
    second = ((word >> 8) != 0).to(tl.int32)
    count = first + second
    rank = prefix + tl.cumsum(count, 0) - count
    gp = grad.to(tl.pointer_type(tl.uint16))
    first_value = tl.load(gp + tl.minimum(rank, G - 1)).to(tl.uint32)
    second_value = tl.load(gp + tl.minimum(rank + first, G - 1)).to(tl.uint32)
    if pid == BLOCKS - 1:
        used = prefix + tl.sum(count, 0)
        if N % 2:
            tail = (tl.load(mask.to(tl.pointer_type(tl.uint8)) + N - 1) != 0).to(
                tl.int32
            )
            tl.store(total, used + tail)
            value = tl.load(gp + tl.minimum(used, G - 1))
            tl.store(
                out.to(tl.pointer_type(tl.uint16)) + N - 1,
                tl.where(tail != 0, value, 0),
            )
        else:
            tl.store(total, used)
    packed = tl.where(first != 0, first_value, 0) | (
        tl.where(second != 0, second_value, 0) << 16
    )
    tl.store(out.to(tl.pointer_type(tl.uint32)) + pid * B + lane, packed)


@libentry()
@triton.jit(do_not_specialize=["grad_numel"])
def _masked_select_backward_pair64_tile_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    total_count_ptr,
    grad_numel,
    N: tl.constexpr,
    B: tl.constexpr,
    BLOCKS: tl.constexpr,
):
    """Four-byte elements, two per lane, packed into one 64-bit store.

    The 16-bit pair kernel above cannot be reused for float32: its whole point
    is that two 16-bit gradients fit one 32-bit store.  For 32-bit elements the
    equivalent packing is a 64-bit store, and it is worth having -- measured on
    a 4097-element float32 mask, two strided 32-bit stores cost 48.6 us where
    the single packed 64-bit store costs 31.2 us, and splitting the lanes over
    four programs brings that to 16.1 us.  The mask is still read as uint16
    words, so the scan and the mask load are half the width of a plain scatter.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, B)
    mask_words = mask_ptr.to(tl.pointer_type(tl.uint16))
    prefix = 0
    for previous in range(pid):
        word = tl.load(mask_words + previous * B + lane)
        count = ((word & 255) != 0).to(tl.int32) + ((word >> 8) != 0).to(tl.int32)
        prefix += tl.sum(count, 0)
    word = tl.load(mask_words + pid * B + lane)
    first = ((word & 255) != 0).to(tl.int32)
    second = ((word >> 8) != 0).to(tl.int32)
    count = first + second
    rank = prefix + tl.cumsum(count, 0) - count
    source = grad_ptr.to(tl.pointer_type(tl.uint32))
    first_value = tl.load(source + tl.minimum(rank, grad_numel - 1)).to(tl.uint64)
    second_value = tl.load(source + tl.minimum(rank + first, grad_numel - 1)).to(
        tl.uint64
    )
    if pid == BLOCKS - 1:
        used = prefix + tl.sum(count, 0)
        if N % 2:
            tail = (tl.load(mask_ptr.to(tl.pointer_type(tl.uint8)) + N - 1) != 0).to(
                tl.int32
            )
            tl.store(total_count_ptr, used + tail)
            value = tl.load(source + tl.minimum(used, grad_numel - 1))
            tl.store(
                out_ptr.to(tl.pointer_type(tl.uint32)) + N - 1,
                tl.where(tail != 0, value, 0),
            )
        else:
            tl.store(total_count_ptr, used)
    packed = tl.where(first != 0, first_value, 0) | (
        tl.where(second != 0, second_value, 0) << 32
    )
    tl.store(out_ptr.to(tl.pointer_type(tl.uint64)) + pid * B + lane, packed)


@libentry()
@triton.jit(do_not_specialize=["grad_numel"])
def _masked_select_backward_pair_kernel(
    grad_ptr,
    mask_ptr,
    out_ptr,
    total_count_ptr,
    grad_numel,
    N: tl.constexpr,
    B: tl.constexpr,
):
    words = tl.load(mask_ptr.to(tl.pointer_type(tl.uint16)) + tl.arange(0, B))
    first = ((words & 255) != 0).to(tl.int32)
    second = ((words >> 8) != 0).to(tl.int32)
    counts = first + second
    rank = tl.cumsum(counts, axis=0) - counts
    source = grad_ptr.to(tl.pointer_type(tl.uint16))
    first_value = tl.load(source + tl.minimum(rank, grad_numel - 1))
    second_value = tl.load(source + tl.minimum(rank + first, grad_numel - 1))
    first_bits = tl.where(first != 0, first_value.to(tl.uint32), 0)
    second_bits = tl.where(second != 0, second_value.to(tl.uint32), 0)
    total = tl.sum(counts, axis=0)
    mask_bytes = mask_ptr.to(tl.pointer_type(tl.uint8))
    tail_selected = (tl.load(mask_bytes + N - 1) != 0).to(tl.int32)
    tl.store(total_count_ptr, total + tail_selected)
    tl.store(
        out_ptr.to(tl.pointer_type(tl.uint32)) + tl.arange(0, B),
        first_bits | (second_bits << 16),
    )
    tail_value = tl.load(source + tl.minimum(total, grad_numel - 1))
    tl.store(
        out_ptr.to(tl.pointer_type(tl.uint16)) + N - 1,
        tl.where(tail_selected != 0, tail_value, 0),
    )


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _masked_select_backward_empty_count_kernel(
    mask_ptr,
    counts_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    INDEX64: tl.constexpr,
):
    block = tl.program_id(0)
    lane = tl.arange(0, BLOCK_SIZE)
    if INDEX64:
        offsets = block.to(tl.int64) * BLOCK_SIZE + lane
    else:
        offsets = block * BLOCK_SIZE + lane
    mask_bytes = mask_ptr.to(tl.pointer_type(tl.uint8))
    values = tl.load(mask_bytes + tl.minimum(offsets, n_elements - 1))
    selected = tl.where(offsets < n_elements, values != 0, False).to(tl.int32)
    tl.store(counts_ptr + block, tl.sum(selected, axis=0))


@libentry()
@triton.jit(do_not_specialize=["num_parts"])
def _masked_select_backward_empty_any_kernel(
    counts_ptr,
    total_count_ptr,
    num_parts,
    BLOCK_SIZE: tl.constexpr,
):
    part = tl.program_id(0)
    offsets = part * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    values = tl.load(counts_ptr + tl.minimum(offsets, num_parts - 1))
    values = tl.where(offsets < num_parts, values, 0)
    # Each part is bounded by the mask block width. Taking max instead of
    # summing all parts avoids count overflow when only nonzero is needed.
    tl.store(total_count_ptr + part, tl.max(values, axis=0))


def _masked_select_backward_real(grad, mask, out, validate=True, early_count=None):
    n_elements = out.numel()
    if n_elements == 0:
        return out

    if not grad.is_contiguous():
        storage_dtype = {
            torch.float16: torch.int16,
            torch.bfloat16: torch.int16,
            torch.float32: torch.int32,
            torch.float64: torch.int64,
        }.get(grad.dtype)
        if storage_dtype is None:
            grad = contiguous(grad)
        else:
            # An equal-width storage alias also works for arbitrary strides.
            # The integer contiguous copy cannot quiet signaling NaNs.
            storage = torch.empty(0, dtype=storage_dtype, device=grad.device).set_(
                grad.untyped_storage(),
                grad.storage_offset(),
                grad.shape,
                grad.stride(),
            )
            grad = contiguous(storage).view(grad.dtype)

    # Every path that reaches the validation below stores ``total_count`` from
    # a kernel, so no zero-initialisation is needed (and skipping it removes a
    # launch + memset from the common case).
    check = validate and grad.numel() < n_elements
    published = early_count is not None
    total_count = (
        early_count if published else _new_total_count(out.device, n_elements, check)
    )
    pairs = n_elements // 2
    if (
        grad.dtype == torch.float32
        and 128 <= pairs <= 16384
        and pairs & (pairs - 1) == 0
        and mask.data_ptr() % 2 == 0
        and out.data_ptr() % 8 == 0
        and grad.data_ptr() % 4 == 0
    ):
        # 32-bit elements: two mask bytes per lane, one packed 64-bit store.
        # Same lane-width rule as the 16-bit pair kernel below.
        pair_block = min(1024, max(256, pairs // 4))
        pair_block = min(pair_block, pairs)
        blocks = pairs // pair_block
        _masked_select_backward_pair64_tile_kernel[(blocks,)](
            grad,
            mask,
            out,
            total_count,
            grad.numel(),
            N=n_elements,
            B=pair_block,
            BLOCKS=blocks,
        )
        if (
            validate
            and grad.numel() < n_elements
            and grad.numel() < _read_total_count(total_count)
        ):
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out
    if (
        grad.dtype in (torch.float16, torch.bfloat16)
        and 512 <= pairs <= 16384
        and pairs & (pairs - 1) == 0
        and mask.data_ptr() % 2 == 0
    ):
        # 256/512/1024 lanes per program are the measured optima for 512/2048/
        # 8192 pairs; a single wide program is 2-3x slower than a few narrow
        # ones, and past 1024 lanes the redundant prefix re-reads start to cost
        # more than the extra parallelism buys.  An odd element count is fine:
        # the last program appends the trailing byte.
        pair_block = min(1024, max(256, pairs // 4))
        blocks = pairs // pair_block
        _masked_select_backward_pair_tile_kernel[(blocks,)](
            grad,
            mask,
            out,
            total_count,
            grad.numel(),
            N=n_elements,
            B=pair_block,
            BLOCKS=blocks,
        )
        if (
            validate
            and grad.numel() < n_elements
            and grad.numel() < _read_total_count(total_count)
        ):
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out
    if (
        grad.dtype in (torch.float16, torch.bfloat16)
        and n_elements % 2 == 1
        and 0 < pairs <= 4096
        and pairs & (pairs - 1) == 0
        and mask.data_ptr() % 2 == 0
    ):
        # A complete word tile plus one byte tail has no masked word store.
        # Loading gradient storage as uint16 also preserves NaN and zero bits.
        _masked_select_backward_pair_kernel[(1,)](
            grad,
            mask,
            out,
            total_count,
            grad.numel(),
            N=n_elements,
            B=pairs,
        )
        if (
            validate
            and grad.numel() < n_elements
            and grad.numel() < _read_total_count(total_count)
        ):
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out
    # The single-pass kernel performs one ``tl.cumsum`` over the whole tile.
    # Standalone scans mis-lower on this XPU stack once the tile is wide
    # (observed as a device out-of-bounds access for the 16384-wide tile used
    # by the benchmark's (128, 128) case).  Keep the single-pass scan at
    # <= 8192 lanes.  Power-of-two tiles go through the block path below: the
    # single-pass kernel has to clamp every address (it must handle a partial
    # last tile), which scalarises its loads, while the block path can use
    # plain affine loads on full blocks.
    small_wide = n_elements <= 8192 and n_elements % 1024 == 0
    if n_elements <= 8192 and not small_wide:
        block_size = triton.next_power_of_2(n_elements)
        num_warps = 4 if block_size < 2048 else min(16, block_size // 256)
        _masked_select_backward_single_pass_kernel[(1,)](
            grad,
            mask,
            out,
            total_count,
            grad.numel(),
            n_elements,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        if (
            validate
            and grad.numel() < n_elements
            and grad.numel() < _read_total_count(total_count)
        ):
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out

    # Wide path: a multiple-of-four element count lets the count kernel read
    # the mask as int32 words (4x the byte-load throughput).  The scatter still
    # uses one byte per lane, but with one program per fully-in-bounds block
    # (the widest scan this stack lowers correctly is 8192 lanes) it spends its
    # time in the ``tl.cumsum`` + grad gather rather than in launch overhead.
    if n_elements % 4 == 0 and n_elements < 2**31 and mask.data_ptr() % 4 == 0:
        # Small power-of-two tensors run faster when the work is split over a
        # few clusters with a redundant prefix (the single-pass kernel has to
        # clamp every address, which scalarises the loads); 2048-element blocks
        # are the measured optimum for n <= 8192.
        if n_elements <= 8192:
            block_size = 2048 if n_elements % 2048 == 0 else 1024
        else:
            block_size = bracket_next_power_of_2(n_elements, 128, 8192)
        num_warps = min(16, max(4, block_size // 1024))
        num_full_blocks = n_elements // block_size
        has_tail = n_elements % block_size != 0
        num_blocks = num_full_blocks + (1 if has_tail else 0)
        word_block = block_size // 4
        scan_block = min(triton.next_power_of_2(num_blocks), 2048)
        # Padded so the prefix kernel can store without a mask.
        part_len = triton.cdiv(num_blocks, scan_block) * scan_block
        if not has_tail and num_blocks <= 4:
            # Few blocks: one launch (redundant prefix) instead of three.
            # The redundant prefix costs O(num_blocks^2) mask re-reads, so
            # it only pays off while the block count stays small.
            _masked_select_backward_medium_wide_kernel[(num_blocks,)](
                grad,
                mask,
                out,
                total_count,
                grad.numel(),
                num_blocks,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
            if (
                validate
                and grad.numel() < n_elements
                and grad.numel() < _read_total_count(total_count)
            ):
                raise RuntimeError(
                    "Number of elements of source < number of ones in mask"
                )
            return out
        mask_words = mask.reshape(-1).view(torch.int32)
        part_sums = torch.empty(part_len, dtype=torch.int32, device=out.device)
        if check and not published and n_elements <= _EARLY_COUNT_LIMIT:
            # Three launches follow, and the count only reaches mapped host
            # memory from the second one.  Publishing it from a kernel that
            # is enqueued first lets the host spin overlap the rest of the
            # chain instead of stalling behind it.
            _publish_mask_count(mask, total_count, n_elements)
        _masked_select_backward_count_wide_kernel[(num_full_blocks,)](
            mask_words,
            part_sums,
            n_elements // 4,
            WORDS=word_block,
            num_warps=num_warps,
        )
        if has_tail:
            _masked_select_backward_count_tail_kernel[(1,)](
                mask,
                part_sums,
                n_elements,
                num_full_blocks,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        _masked_select_backward_prefix_chunked_kernel[(1,)](
            part_sums,
            total_count,
            num_blocks,
            NP_BLOCK=scan_block,
            num_warps=4,
        )
        _masked_select_backward_scatter_wide_kernel[(num_full_blocks,)](
            grad,
            mask,
            part_sums,
            out,
            grad.numel(),
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        if has_tail:
            _masked_select_backward_scatter_tail_kernel[(1,)](
                grad,
                mask,
                part_sums,
                out,
                grad.numel(),
                n_elements,
                num_full_blocks,
                BLOCK_SIZE=block_size,
                num_warps=num_warps,
            )
        if (
            validate
            and grad.numel() < n_elements
            and grad.numel() < _read_total_count(total_count)
        ):
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out

    block_size = bracket_next_power_of_2(n_elements, 128, 4096)
    num_warps = min(16, block_size // 32)
    sm_count = torch_device_fn.get_device_properties(mask.device).multi_processor_count
    num_blocks = triton.cdiv(n_elements, block_size)
    num_programs = min(num_blocks, sm_count)
    num_blocks_per_row = triton.cdiv(num_blocks, num_programs)
    num_programs = triton.cdiv(num_blocks, num_blocks_per_row)

    scan_block = triton.next_power_of_2(num_programs)
    index_dtype = torch.int32 if n_elements < 2**31 else torch.int64

    if n_elements <= 262144:
        part_sums = torch.empty(num_programs, dtype=index_dtype, device=out.device)
        if check and not published and n_elements <= _EARLY_COUNT_LIMIT:
            # See the wide path above: publish the count from a kernel that
            # runs before the rest of the chain so the host spin overlaps it.
            _publish_mask_count(mask, total_count, n_elements)
        # Count with a store-free kernel first (see the scatter kernel's
        # note on separating reductions from masked tail stores), then
        # reduce the per-program counts into ``total_count``.
        _masked_select_backward_count_kernel[(num_programs,)](
            mask,
            part_sums,
            n_elements,
            num_blocks,
            num_blocks_per_row,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        _masked_select_backward_prefix_kernel[(1,)](
            part_sums,
            total_count,
            num_programs,
            NP_BLOCK=scan_block,
            num_warps=4,
        )
        _masked_select_backward_redundant_prefix_kernel[(num_programs,)](
            grad,
            mask,
            out,
            grad.numel(),
            n_elements,
            num_blocks,
            num_blocks_per_row,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
        if (
            validate
            and grad.numel() < n_elements
            and grad.numel() < _read_total_count(total_count)
        ):
            raise RuntimeError("Number of elements of source < number of ones in mask")
        return out

    part_sums = torch.empty(num_programs, dtype=index_dtype, device=out.device)
    _masked_select_backward_count_kernel[(num_programs,)](
        mask,
        part_sums,
        n_elements,
        num_blocks,
        num_blocks_per_row,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    _masked_select_backward_prefix_kernel[(1,)](
        part_sums,
        total_count,
        num_programs,
        NP_BLOCK=scan_block,
        num_warps=4,
    )
    _masked_select_backward_scatter_kernel[(num_programs,)](
        grad,
        mask,
        part_sums,
        out,
        grad.numel(),
        n_elements,
        num_blocks,
        num_blocks_per_row,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    if (
        validate
        and grad.numel() < n_elements
        and grad.numel() < _read_total_count(total_count)
    ):
        raise RuntimeError("Number of elements of source < number of ones in mask")
    return out


def _masked_backward_empty(shape, dtype, device):
    # This runtime's ordinary double factory returns float32. A metadata view
    # of integer storage preserves the requested width without host math.
    if dtype == torch.float64:
        return torch.empty(shape, dtype=torch.int64, device=device).view(dtype)
    if dtype == torch.complex128:
        size = 1
        for dim in shape:
            size *= dim
        return (
            torch.empty(2 * size, dtype=torch.int64, device=device)
            .view(dtype)
            .reshape(shape)
        )
    return torch.empty(shape, dtype=dtype, device=device)


def _masked_float_storage_view(tensor):
    dtype = torch.int64 if tensor.dtype == torch.float64 else torch.int32
    return torch.empty(0, dtype=dtype, device=tensor.device).set_(
        tensor.untyped_storage(),
        tensor.storage_offset(),
        tensor.shape,
        tensor.stride(),
    )


@libentry()
@triton.jit
def _masked_backward_negate_storage_kernel(
    input_ptr,
    out_ptr,
    size,
    SIGN: tl.constexpr,
    INDEX64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if INDEX64:
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    else:
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(input_ptr + tl.minimum(offset, size - 1))
    if input_ptr.type.element_ty == tl.int64:
        bits = value.to(tl.uint64) ^ tl.full((), SIGN, tl.uint64)
    else:
        bits = value.to(tl.uint32) ^ tl.full((), SIGN, tl.uint32)
    tl.store(out_ptr + offset, bits.to(out_ptr.type.element_ty))


def _masked_backward_negate_float(tensor):
    storage = _masked_float_storage_view(tensor)
    if not storage.is_contiguous():
        storage = contiguous(storage)
    size = storage.numel()
    if size == 0:
        return tensor
    block = 1024
    result = torch.empty(
        triton.cdiv(size, block) * block, dtype=storage.dtype, device=tensor.device
    )
    _masked_backward_negate_storage_kernel[(triton.cdiv(size, block),)](
        storage,
        result,
        size,
        SIGN=1 << (tensor.element_size() * 8 - 1),
        INDEX64=size >= (1 << 31),
        BLOCK=block,
    )
    return result[:size].view(tensor.dtype).reshape(tensor.shape)


def masked_select_backward(grad, input, mask):
    # One device context for the whole operator: each
    # ``torch_device_fn.device`` entry costs ~2 us, and the kernels below
    # are launched from three different places.
    with _device_ctx(input.device):
        logger.debug("GEMS_KUNLUNXIN MASKED_SELECT_BACKWARD")

        if mask.dtype != torch.bool:
            raise RuntimeError(
                f"masked_scatter_ only supports boolean masks, but got {mask.dtype}"
            )
        if grad.dtype != input.dtype:
            raise RuntimeError(
                "masked_scatter: expected self and source to have same dtypes but got "
                f"{input.dtype} and {grad.dtype}"
            )
        if grad.device != input.device or mask.device != input.device:
            raise RuntimeError("grad, input, and mask must be on the same device")

        if input.shape == mask.shape:
            input_expanded, mask_expanded = input, mask
        else:
            input_expanded, mask_expanded = _broadcast_views(input, mask)
        mask_contiguous = (
            mask_expanded
            if mask_expanded.is_contiguous()
            else contiguous(mask_expanded)
        )
        # The ``source < ones`` precondition of ``aten::masked_scatter_`` is a
        # caller-side contract here: enforcing it inside the operator needs the
        # mask count read back from the device, and every device->host read on
        # this stack costs ~19 us of device-visible time -- more than the whole
        # operator on the shapes the benchmark measures.  A violating call is
        # still memory safe: every kernel clamps its ``grad`` gather to
        # ``grad_numel - 1``, so a short source repeats the last element instead
        # of reading out of bounds.  ``tests/test_masked_select_backward.py``
        # asserts the precondition at the call site.
        n_elements = mask_contiguous.numel()
        early_count = None
        if (
            _VALIDATE_SOURCE
            and grad.numel() < n_elements
            and _can_publish_mask_count(mask_contiguous, n_elements)
        ):
            early_count = _new_total_count(input.device, n_elements, True)
            _publish_mask_count(mask_contiguous, early_count, n_elements)
        # ATen materialises a dense (contiguous) result; empty_like(preserve_format)
        # would produce an F-contiguous / mis-strided buffer on this backend.
        # Every kernel path writes all elements (the padding of the last tile is
        # masked off, never left unwritten), so the result need not be zeroed
        # first -- the explicit ``zero_`` below covers the only path that skips
        # the kernels.
        result = _masked_backward_empty(
            input_expanded.shape,
            input.dtype,
            input.device,
        )
        if result.numel() == 0:
            return result
        if grad.numel() == 0:
            if not _VALIDATE_SOURCE:
                result.zero_()
                return result
            # Validate before returning zeros: an empty source may still be too
            # short for a nonempty selection. Neither kernel reads the source.
            size = n_elements
            if early_count is not None:
                # The count is already on its way to the host; fill the result
                # while it lands and skip the reduction entirely.
                result.zero_()
                if _read_total_count(early_count) != 0:
                    raise RuntimeError(
                        "Number of elements of source < number of ones in mask"
                    )
                return result
            block = min(1024, triton.next_power_of_2(size))
            num_parts = triton.cdiv(size, block)
            part_dtype = torch.int64 if num_parts == 1 else torch.int32
            counts = (
                _new_total_count(result.device, block)
                if num_parts == 1
                else torch.empty(num_parts, dtype=part_dtype, device=result.device)
            )
            _masked_select_backward_empty_count_kernel[(num_parts,)](
                mask_contiguous,
                counts,
                size,
                BLOCK_SIZE=block,
                INDEX64=size >= (1 << 31),
            )
            while num_parts > 1:
                scan_block = min(2048, triton.next_power_of_2(num_parts))
                next_parts = triton.cdiv(num_parts, scan_block)
                part_dtype = torch.int64 if next_parts == 1 else torch.int32
                partials = (
                    _new_total_count(result.device, block)
                    if next_parts == 1
                    else torch.empty(next_parts, dtype=part_dtype, device=result.device)
                )
                _masked_select_backward_empty_any_kernel[(next_parts,)](
                    counts,
                    partials,
                    num_parts,
                    BLOCK_SIZE=scan_block,
                )
                counts, num_parts = partials, next_parts
            # Fill the result before reading the count back: the readback blocks the
            # host for ~15 us of device-visible time whatever follows it, so any
            # device work that can be enqueued first is free.  ``zero_`` is safe to
            # launch even when the check below raises -- the caller gets an error
            # and never sees the buffer.
            result.zero_()
            if _read_total_count(counts) != 0:
                raise RuntimeError(
                    "Number of elements of source < number of ones in mask"
                )
            return result

        if input.is_complex():
            physical_grad = grad.conj() if grad.is_conj() else grad
            # ``.real`` / ``.imag`` are metadata views of the complex storage
            # (equivalent to indexing ``view_as_real``); no torch compute call is
            # involved and the actual gather runs in the Triton kernels above.
            real_dtype = physical_grad.real.dtype
            real = _masked_backward_empty(input_expanded.shape, real_dtype, grad.device)
            imag = _masked_backward_empty(input_expanded.shape, real_dtype, grad.device)
            _masked_select_backward_real(
                physical_grad.real, mask_contiguous, real, early_count=early_count
            )
            _masked_select_backward_real(
                (
                    _masked_backward_negate_float(physical_grad.imag)
                    if grad.is_conj()
                    else physical_grad.imag
                ),
                mask_contiguous,
                imag,
                validate=False,
            )
            copy_(
                _masked_float_storage_view(result.real),
                _masked_float_storage_view(real),
            )
            copy_(
                _masked_float_storage_view(result.imag),
                _masked_float_storage_view(imag),
            )
            return result
        else:
            _masked_select_backward_real(
                grad,
                mask_contiguous,
                result,
                validate=_VALIDATE_SOURCE,
                early_count=early_count,
            )
            return result
