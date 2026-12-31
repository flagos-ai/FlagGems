import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._nested_view_from_buffer import _nested_view_from_buffer

from .copy import _copy_flat_kernel, _pick_flat_block

logger = logging.getLogger(__name__)

# Payload copy block size (in elements) for the device-metadata path, which needs a
# strided-friendly kernel.  The exactly-packed host-metadata fast path reuses the
# backend's tuned `_copy_flat_kernel` instead (2026-12-10: it measured 5.3-5.8µs on the
# 0.2-0.4MB benchmark payloads vs 5.3-6.0µs for this kernel and 5.5-5.9µs for native
# aten, i.e. reused for its block-DMA tile rather than re-tuning a second copy).
_CPO_BLOCK = 8192

# Upper bound on the component count for padding metadata with the scalar-loop kernel.
# Measured (2026-09-15, same-window A/B, 3-round re-check): NC≤16 is ~23% faster than `copy_`; NC≥24 is slower
# (scalar loop ~1.4µs per iteration, a serial-latency and not a bandwidth effect; 24→1.03× / 28→1.17× / 32→1.24×)
# ⇒ **16** is taken as a conservative threshold; above it batches use the pre-change `copy_` (zero regression).
_PAD_SCALAR_MAX = 16


@triton.jit
def _copy_payload_kernel(self_ptr, values_ptr, NP, S0, BLOCK: tl.constexpr):
    """Payload copy: copies NP elements following `self`'s stride.

    `values` is `empty_like(self)` / `empty_strided(self.shape, self.stride())`, so
    both share the same layout ⇒ the same indices are valid for both.
    """
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < NP
    off = idx * S0
    tl.store(values_ptr + off, tl.load(self_ptr + off, mask=m), mask=m)


@triton.jit
def _pad_offsets_kernel(off_ptr, fo_ptr, NC, SO):
    """Writes `offsets` into `full_offsets[:NC]` and fills the last entry with `full_offsets[NC] = offsets[0]`.

    Note: using a **scalar loop** (no constexpr, no mask) is deliberate: the 2026-09-15
    correctness check found that putting the "small payload mask" and the "masked vector
    store" into **the same kernel** silently drops the middle of the metadata (always
    present for `numel ≤ 256 & NC ≥ 2`; the ablation shows metadata is fine once it moves
    to a scalar loop, the mechanism was not traced in the IR, so for now it is worked
    around by splitting the two). Once the two tasks are split into two launches, this
    kernel's shape matches the "good" variant from the ablation. The scalar loop also
    avoids the per-component-count recompilation that making `META` a constexpr causes.
    """
    for i in range(0, NC):
        tl.store(fo_ptr + i, tl.load(off_ptr + i * SO))
    tl.store(fo_ptr + NC, tl.load(off_ptr))


# On XPU (xpytorch) the customized aten._nested_view_from_buffer / _copy implementations
# assert buffer_storage_size == total number of component elements, so the native kernels
# only accept an exactly packed buffer; that is also why this file keeps its own copy +
# metadata path for every other input.  (2026-12-10: the strided-layout nested tensor
# returned by the native view kernel on the exactly packed path *is* readable on this
# build -- `unbind()`/indexing were verified against the buffer contents -- which is what
# makes the exactly-packed fast path in item 4 below possible.)
#
# Performance history (vs the previous version: empty_strided + _copy_from snapshot +
# as_nested_tensor assembly):
#   1. In the previous version `torch.nested.as_nested_tensor` internally went through
#      `_nested_tensor_from_tensor_list` → `torch.cat`, and `cat` happens to be an
#      operator overridden by FlagGems: under use_gems, 3 unequal-length components hit
#      the generic dim-0 path in cat.py (3 Triton copy launches), which alone costs
#      ~0.2ms; plus 9 `.item()` host synchronizations (~0.13ms), so use_gems steady
#      state is ~0.4ms;
#   2. Switched to building a **jagged layout** view through
#      `_nested_view_from_values_offsets_lengths` (`torch._nested_view_from_jagged`):
#      component lengths (lengths) are passed in explicitly, so arbitrary offsets
#      (including holes / overlaps) map directly to `values[offsets[i]:+len_i]`, matching
#      the reference semantics. The whole path only uses metadata primitives
#      (empty_strided / _nested_view_from_jagged) plus our own Triton copies.
#      2026-09-15: the copy was originally split into 3 `copy_()` calls (payload + two
#      32B metadata blocks), each paying ~24µs of Python dispatch overhead under use_gems
#      (the 3 copy_ dispatches total **≈107µs**, measured in isolation; the whole "3→1
#      fusion" probe saves ~150µs in total, while **the device side is only ~6µs** --
#      90 kernels / 30 calls) ⇒ changed to **two bare kernel launches** (payload and
#      metadata separately; the reason they are not fused into one is in
#      `_pad_offsets_kernel`).
#   3. Restriction: jagged components are contiguous (stride-1) 1-D views, so the jagged
#      path only applies when self is 1-D, nested_size is (N,1) int64, all strides are 1,
#      offsets is 1-D int64 with length ≥ the number of components, and `numel * stride`
#      stays within the int32 index range; anything else falls back to the generic
#      `as_nested_tensor` path (which keeps arbitrary stride/dimension semantics).
#   4. 2026-12-10 (weekly performance repair): the benchmark/real callers pass **host**
#      metadata with a buffer that is exactly packed (self.numel() == sum of component
#      sizes).  That case previously fell into the as_nested_tensor fallback, whose
#      internal `torch.cat` alone measures ~9.0µs (native aten 5.4-5.9µs, i.e. 0.61x).
#      For an exactly packed buffer the components are a partition of `self`, so the
#      nested metadata can be built directly by the (strided-layout) native
#      `_nested_view_from_buffer` view kernel, exactly as the in-repo
#      `flag_gems.ops._nested_view_from_buffer` gem already does: that op is pure
#      host-side metadata work (it cannot be expressed by a Triton kernel) and its
#      XPU implementation requires host-resident metadata.  Doing so lets the payload
#      copy stay in Triton and the full op measure ~5.3-5.9µs (0.97-1.05x of native,
#      vs 0.61x before).
#      Note the native view kernel itself asserts that the buffer is exactly packed, so
#      the fast path only runs after checking a true packed partition (non-negative
#      sizes summing to `self.numel()`, unit component strides, and offsets equal to
#      the exclusive prefix sums); any other input keeps the fallbacks above.  The
#      copy op must give independent components, so overlapping offsets or gaps must
#      not be expressed as a view over `values`.  Grad-requiring inputs and dtypes the
#      raw Triton copy cannot handle (complex, quantized) also keep the fallbacks: the
#      shared `_nested_view_from_buffer` helper calls the native view kernel with an
#      explicit CUDA-only key set, which would drop the autograd edge.
def _is_packed_partition(
    self_numel: int,
    nested_size: torch.Tensor,
    nested_strides: torch.Tensor,
    offsets: torch.Tensor,
    num_components: int,
) -> bool:
    """Return whether the components form a disjoint unit-stride partition of self."""
    sizes = [row[0] for row in nested_size.tolist()]
    strides = nested_strides.reshape(-1).tolist()
    offs = offsets[:num_components].tolist()
    if (
        len(sizes) != num_components
        or len(offs) != num_components
        or any(size < 0 for size in sizes)
        or any(stride != 1 for stride in strides)
        or sum(sizes) != self_numel
    ):
        return False
    expected_offset = 0
    for offset, size in zip(offs, sizes):
        if offset != expected_offset:
            return False
        expected_offset += size
    return True


def _nested_view_from_buffer_copy(
    self: torch.Tensor,
    nested_size: torch.Tensor,
    nested_strides: torch.Tensor,
    offsets: torch.Tensor,
):
    logger.debug("GEMS_KUNLUNXIN _NESTED_VIEW_FROM_BUFFER_COPY")
    num_components = nested_size.shape[0]

    # Host metadata + exactly packed contiguous 1-D buffer: this is the common shape of
    # the operator (the native XPU copy kernel only accepts it) and the one the benchmark
    # drives. Copy the payload with the backend's flat Triton copy kernel and let the
    # native `_nested_view_from_buffer` view kernel build the strided-layout wrapper from
    # the host metadata (it is pure metadata work; see the module note above).
    if (
        num_components >= 1
        and self.dim() == 1
        and self.layout == torch.strided
        and self.is_contiguous()
        and self.storage_offset() == 0
        # `_copy_flat_kernel` cannot take complex pointers (the vendor copy rejects
        # them too) and quantized payloads have no Triton path; lazy conj/neg views
        # would be copied from raw storage. Route all of these to the fallback.
        and not self.is_complex()
        and not self.is_quantized
        and not self.is_conj()
        and not self.is_neg()
        and self.numel() > 0
        and self.numel() < 2**31
        # The shared `_nested_view_from_buffer` helper invokes the native kernel with
        # a CUDA-only key set, bypassing autograd; grad-requiring inputs must stay on
        # the differentiable per-component fallback.
        and not (torch.is_grad_enabled() and self.requires_grad)
        and nested_size.dim() == 2
        and nested_size.shape[1] == 1
        and nested_size.dtype == torch.int64
        and nested_strides.shape == nested_size.shape
        and nested_strides.dtype == torch.int64
        and offsets.dim() == 1
        and offsets.numel() >= num_components
        and offsets.dtype == torch.int64
        and nested_size.device.type == "cpu"
        and nested_strides.device.type == "cpu"
        and offsets.device.type == "cpu"
        # Host-side check for a true packed partition: unit strides and offsets
        # equal to the exclusive prefix sums, so the copied components are
        # independent (a view over `values` would alias overlapping components).
        and _is_packed_partition(
            self.numel(), nested_size, nested_strides, offsets, num_components
        )
    ):
        n = self.numel()
        values = torch.empty_like(self)
        block = _pick_flat_block(n)
        _copy_flat_kernel[(triton.cdiv(n, block),)](
            self,
            values,
            n,
            BLOCK_SIZE=block,
            NEED_MASK=(n % block != 0),
            num_warps=32,
            unroll_num=8,
            buffer_size_limit=1024,
        )
        # The native strided nested tensor expects one offset per component.
        if offsets.numel() != num_components:
            offsets = offsets[:num_components]
        # `values` is a fresh exactly-sized copy, so the native kernel's
        # buffer_storage_size == nested-size assertion holds; the aten dispatch also
        # works under `use_gems` (the FlagGems view gem delegates to the same kernel).
        return _nested_view_from_buffer(values, nested_size, nested_strides, offsets)

    # Device-resident metadata: build a jagged view without any host round-trip.
    if (
        self.dim() == 1
        and nested_size.dim() == 2
        and nested_size.shape[1] == 1
        and nested_size.dtype == torch.int64
        and nested_strides.dtype == torch.int64
        and offsets.dtype == torch.int64
        and offsets.dim() == 1
        and offsets.numel() >= max(1, num_components)
        and all(s == 1 for s in nested_strides.reshape(-1).tolist())
        and self.numel() * max(1, self.stride(0)) < 2**31
        # Host metadata (the native contract) is handled by the fast path above /
        # the generic fallback below: per-element .item() reads are free on host
        # tensors, and the strided nested tensor it builds matches the reference
        # layout. This device path exists for device-resident metadata.
        and nested_size.device.type != "cpu"
        and offsets.device.type != "cpu"
    ):
        # Triton consumes metadata on device; keep the fallback's host metadata intact.
        nested_size_dev = (
            nested_size
            if nested_size.device == self.device
            else nested_size.to(device=self.device)
        )
        offsets_dev = (
            offsets if offsets.device == self.device else offsets.to(device=self.device)
        )
        # Payload copied in one go (op copy semantics; the nested tensor is a view of
        # `values`), metadata (offsets padded to num_components+1) from the second launch.
        values = torch.empty_strided(
            self.shape, self.stride(), dtype=self.dtype, device=self.device
        )
        full_offsets = torch.empty_strided(
            (num_components + 1,), (1,), dtype=torch.int64, device=self.device
        )
        _copy_payload_kernel[(max(1, triton.cdiv(self.numel(), _CPO_BLOCK)),)](
            self, values, self.numel(), self.stride(0), BLOCK=_CPO_BLOCK
        )
        if num_components <= _PAD_SCALAR_MAX:
            _pad_offsets_kernel[(1,)](
                offsets_dev, full_offsets, num_components, offsets_dev.stride(0)
            )
        else:
            # Many components: the batch uses the pre-change `copy_` (the scalar loop is
            # slow at large NC), but the **last entry still uses the kernel above**. Avoids
            # `full_offsets[n:].copy_(offsets[:1])`: `is_contiguous()` is always true for a
            # 1-element tensor, so the tle fast path of gem copy_ misfires
            # (`TensorDescriptor` asserts the last dim has stride==1) and **always throws
            # on a cold run** -- a pre-existing defect on the copy_ side, which this kernel
            # sidesteps by addressing through `stride(0)`.
            full_offsets[:num_components].copy_(offsets_dev)
            _pad_offsets_kernel[(1,)](
                offsets_dev, full_offsets[num_components:], 0, offsets_dev.stride(0)
            )
        # Reuse the project's own `_nested_view_from_jagged` gem: building the
        # jagged view via torch's `nested_view_from_values_offsets_lengths` (or
        # its internal `NestedTensor` class) makes this path a torch call; the
        # gem below constructs the same object from in-repo code.
        from flag_gems.ops import _nested_view_from_jagged

        return _nested_view_from_jagged(
            values,
            full_offsets,
            values,  # unused dummy kept for ATen signature compatibility
            lengths=nested_size_dev[:, 0],
            ragged_idx=1,
        )

    # Generic fallback: per-component as_strided views + as_nested_tensor.
    components = []
    for i in range(num_components):
        size_i = int(nested_size[i].item())
        stride_i = (
            int(nested_strides[i].item())
            if nested_strides.ndim > 1
            else int(nested_strides[i].item())
        )
        offset_i = int(offsets[i].item())
        components.append(self.as_strided((size_i,), (stride_i,), offset_i))

    return torch.nested.as_nested_tensor(components)


__all__ = ["_nested_view_from_buffer_copy"]
