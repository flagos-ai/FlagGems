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

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import libentry

from ._quantized_tensor_gcu import set_per_tensor_qparams, wrap_int_tensor

logger = logging.getLogger(__name__)

_QUANT_TO_INT_DTYPE = {
    torch.quint8: torch.uint8,
    torch.qint8: torch.int8,
    torch.qint32: torch.int32,
}


# ---------------------------------------------------------------------------
# GCU quantized-tensor plumbing (torch_gcu has no Quantizedgcu kernels).
#
# A quantized tensor can be materialised on the GCU (the backend's
# ``quantize_per_tensor`` platform allocates with ``_empty_affine_quantized``
# and copies the integer payload), but torch_gcu registers no ``as_strided``
# for the quantized dispatch key.  View operators therefore fall back to the
# CPU, silently materialising a compacted copy, so ``transpose`` / ``permute``
# return a contiguous tensor instead of a strided view.  The shims below keep
# the ATen contract for the quantized + GCU domain only:
#
#   * ``to``        - the native cross-device translation, with an
#                     integer-payload fallback for builds that cannot
#                     translate quantized tensors themselves;
#   * ``int_repr``  - aliases the storage with the tensor's own strides
#                     instead of a CPU round trip;
#   * ``transpose`` / ``permute`` - restride through the integer view and
#                     rewrap the result as a ``QuantizedGcuTensor`` view.
#
# Everything outside that domain is forwarded to the original primitive
# untouched, and no layout is ever rebuilt through a cross-device
# ``Tensor.set_`` (torch >= 2.11 rejects one).
_QSHIM_ATTR = "_flaggems_gcu_quantized_shim"


def _get_qshim_shared():
    shared = torch.__dict__.get(_QSHIM_ATTR)
    if shared is None:
        shared = {}
        setattr(torch, _QSHIM_ATTR, shared)
    return shared


_QSHIM_SHARED = _get_qshim_shared()


def _is_gcu_quantized(t):
    return isinstance(t, torch.Tensor) and t.is_quantized and t.device.type == "gcu"


def _int_view(t, device=None):
    """Alias a quantized tensor's storage as a plain integer tensor view.

    ``int_repr()`` returns a *copy*, so it cannot be used as a kernel
    destination. Aliasing the storage with the tensor's own sizes and strides
    gives a view the kernel can store into, whatever layout it has.
    """
    if device is None:
        device = t.device
    return torch.empty(0, dtype=_QUANT_TO_INT_DTYPE[t.dtype], device=device).set_(
        t.untyped_storage(),
        t.storage_offset(),
        tuple(t.shape),
        t.stride(),
    )


def _set_q_storage(q, storage, offset, shape, stride):
    """``Tensor.set_`` for quantized tensors, tolerating the stale stub assert.

    Swapping a QuantizedCPU tensor onto a GCU storage already completes the
    storage/sizes/strides update before the CPU kernel table is consulted, and
    the leftover DispatchStub lookup for "gcu" raises a spurious INTERNAL
    ASSERT. Swallow exactly that error and verify the final state instead.
    """
    try:
        q.set_(storage, offset, tuple(shape), tuple(stride))
    except RuntimeError as err:
        if "DispatchStub" not in str(err):
            raise
    if (
        tuple(q.shape) != tuple(shape)
        or tuple(q.stride()) != tuple(stride)
        or q.untyped_storage().data_ptr() != storage.data_ptr()
    ):
        raise RuntimeError("quantized tensor storage swap failed")


def _q_to_cpu(q):
    """Move a GCU-quantized tensor to the CPU keeping sizes/strides/offset."""
    numel = q.untyped_storage().size() // q.element_size()
    gcu_flat = torch.empty(0, dtype=_QUANT_TO_INT_DTYPE[q.dtype], device=q.device).set_(
        q.untyped_storage(), 0, (numel,), (1,)
    )
    cpu_flat = gcu_flat.to("cpu")
    out = _QSHIM_SHARED["orig_empty_affine"](
        tuple(q.shape),
        scale=q.q_scale(),
        zero_point=q.q_zero_point(),
        dtype=q.dtype,
        device="cpu",
    )
    _set_q_storage(
        out, cpu_flat.untyped_storage(), q.storage_offset(), q.shape, q.stride()
    )
    return out


def _q_to_gcu(q, target):
    """Move a CPU-quantized tensor to the GCU keeping sizes/strides/offset.

    The whole underlying storage travels as one plain integer buffer, so the
    result can be re-strided to the source's exact layout without a
    cross-device ``Tensor.set_``.  The returned tensor is a
    ``QuantizedGcuTensor`` view, which keeps view operators working.
    """
    numel = q.untyped_storage().size() // q.element_size()
    cpu_flat = torch.empty(0, dtype=_QUANT_TO_INT_DTYPE[q.dtype], device="cpu").set_(
        q.untyped_storage(), 0, (numel,), (1,)
    )
    gcu_flat = cpu_flat.to(target)
    gcu_view = torch.empty(0, dtype=gcu_flat.dtype, device=gcu_flat.device).set_(
        gcu_flat.untyped_storage(),
        q.storage_offset(),
        tuple(q.shape),
        tuple(q.stride()),
    )
    return wrap_int_tensor(gcu_view, q.q_scale(), q.q_zero_point())


def _to_shim(self, *args, **kwargs):
    if not (isinstance(self, torch.Tensor) and self.is_quantized):
        return _QSHIM_SHARED["orig_to"](self, *args, **kwargs)
    target = kwargs.get("device")
    if target is None:
        for arg in args:
            if isinstance(arg, (str, torch.device, int)):
                target = arg
                break
    if (
        kwargs.get("dtype") is not None
        or kwargs.get("copy")
        or any(not isinstance(arg, (str, torch.device, int)) for arg in args)
        or self.qscheme() != torch.per_tensor_affine
    ):
        return _QSHIM_SHARED["orig_to"](self, *args, **kwargs)
    try:
        target_type = torch.device(target).type if target is not None else None
    except (TypeError, ValueError):
        return _QSHIM_SHARED["orig_to"](self, *args, **kwargs)
    # Current torch_gcu implements a native quantized ``.to`` across the
    # CPU/GCU boundary, while torch 2.13 rejects the cross-device ``set_`` the
    # older carrier relied on ("the devices must match"). The native
    # translation therefore runs first and the integer-payload helpers are only
    # a fallback for builds whose quantized ``.to`` is still unimplemented.
    try:
        return _QSHIM_SHARED["orig_to"](self, *args, **kwargs)
    except RuntimeError:
        if self.device.type == "gcu" and target_type == "cpu":
            return _q_to_cpu(self)
        if self.device.type == "cpu" and target_type == "gcu":
            return _q_to_gcu(self, target)
        raise


def _int_repr_shim(self):
    if not _is_gcu_quantized(self):
        return _QSHIM_SHARED["orig_int_repr"](self)
    # ATen's int_repr() returns a fresh copy; the .contiguous() snapshot in
    # the out= path relies on that copy being independent of the source.
    return _int_view(self).clone()


def _is_restridable(self):
    return _is_gcu_quantized(self) and self.qscheme() == torch.per_tensor_affine


def _restride(self, view):
    """Rewrap an integer view of ``self``'s storage as a quantized view."""
    return wrap_int_tensor(view, self.q_scale(), self.q_zero_point())


def _transpose_shim(self, dim0, dim1):
    # ``as_strided`` is not registered for the quantized dispatch key, so the
    # native ``transpose`` silently falls back to the CPU and returns a
    # compacted copy.  Restriding the integer view keeps the ATen view
    # semantics (shared storage, swapped strides).
    if not _is_restridable(self):
        return _QSHIM_SHARED["orig_transpose"](self, dim0, dim1)
    return _restride(self, _int_view(self).transpose(dim0, dim1))


def _permute_shim(self, *dims):
    if not _is_restridable(self):
        return _QSHIM_SHARED["orig_permute"](self, *dims)
    return _restride(self, _int_view(self).permute(*dims))


def _install_quantized_gcu_shims():
    if _QSHIM_SHARED.get("installed"):
        return
    _QSHIM_SHARED["orig_empty_affine"] = torch._empty_affine_quantized
    _QSHIM_SHARED["orig_to"] = torch.Tensor.to
    _QSHIM_SHARED["orig_int_repr"] = torch.Tensor.int_repr
    _QSHIM_SHARED["orig_transpose"] = torch.Tensor.transpose
    _QSHIM_SHARED["orig_permute"] = torch.Tensor.permute
    torch.Tensor.to = _to_shim
    torch.Tensor.int_repr = _int_repr_shim
    torch.Tensor.transpose = _transpose_shim
    torch.Tensor.permute = _permute_shim
    _QSHIM_SHARED["installed"] = True


_install_quantized_gcu_shims()


def max_pool1d_output_size(in_size, kernel_size, stride, padding, dilation, ceil_mode):
    effective_kernel_size = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - effective_kernel_size
    if ceil_mode:
        output_size = (numerator + stride - 1) // stride + 1
        if (output_size - 1) * stride >= in_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1
    return output_size


def _parse_params(kernel_size, stride, padding, dilation):
    """Normalise the int[1] arguments, mirroring aten's max_pool1d checks.

    aten validates every argument's *length* first and only then their values,
    so the ordering here is load bearing: it decides which message a call with
    two bad arguments reports.
    """

    def _length_check(param, name, message):
        if param is None or isinstance(param, int):
            return
        if not isinstance(param, (list, tuple)):
            raise RuntimeError(f"max_pool1d() {name} must be an int or a list of ints")
        if len(param) != 1:
            raise RuntimeError(message.format(size=len(param)))

    _length_check(
        kernel_size,
        "kernel_size",
        "max_pool1d() kernel_size must be an int, list of ints or tuple of ints "
        "of size 1 but got size {size}",
    )
    if not (stride is None or (isinstance(stride, (list, tuple)) and len(stride) == 0)):
        _length_check(
            stride,
            "stride",
            "max_pool1d() stride must be None, an int, list of ints, or tuple of "
            "ints of size 1 but got size {size}",
        )
    _length_check(
        padding,
        "padding",
        "max_pool1d() padding must be an int, list of ints, or tuple of ints of "
        "size 1 but got size {size}",
    )
    _length_check(
        dilation,
        "dilation",
        "max_pool1d() dilation must be an int, list of ints or tuple of ints of "
        "size 1 but got size {size}",
    )

    def _value(param, default):
        if param is None:
            return default
        if isinstance(param, int):
            return param
        if len(param) == 0:
            return default
        return param[0]

    kernel_size = _value(kernel_size, None)
    stride = _value(stride, kernel_size)
    padding = _value(padding, 0)
    dilation = _value(dilation, 1)

    if kernel_size <= 0:
        raise RuntimeError(
            f"max_pool1d() kernel_size must be greater than zero, but got {kernel_size}"
        )
    if stride <= 0:
        raise RuntimeError(
            f"max_pool1d() stride must be greater than zero, but got {stride}"
        )
    if padding < 0:
        raise RuntimeError(
            f"max_pool1d() padding must be non-negative, but got {padding}"
        )
    if padding > kernel_size // 2:
        raise RuntimeError(
            "max_pool1d() padding should be at most half of kernel size, but got "
            f"padding={padding} and kernel_size={kernel_size}"
        )
    if dilation <= 0:
        raise RuntimeError(
            f"max_pool1d() dilation must be greater than zero, but got {dilation}"
        )

    return kernel_size, stride, padding, dilation


def _int_dtype_for(qdtype):
    try:
        return _QUANT_TO_INT_DTYPE[qdtype]
    except KeyError:
        raise ValueError(f"Unsupported quantized dtype: {qdtype}") from None


def _neutral_for(int_dtype):
    """Padding fill value for max: the minimum of the underlying integer dtype.

    aten pads with ``std::numeric_limits<T>::lowest()`` of the *underlying*
    integer type, so quint8 pads with 0, qint8 with -128 and qint32 with
    -2147483648. Using -128 for qint32 loses to any real value below -128.
    """
    return torch.iinfo(int_dtype).min


def _check_input(input):
    if input.dtype not in _QUANT_TO_INT_DTYPE:
        raise ValueError(
            f"quantized_max_pool1d expects a quantized tensor, but got {input.dtype}"
        )
    if input.dim() not in (2, 3):
        raise RuntimeError(
            "max_pool1d() Expected 2D or 3D input tensor, but got "
            f"{list(input.shape)}"
        )
    if input.qscheme() != torch.per_tensor_affine:
        raise RuntimeError(
            "Expected quantizer->qscheme() == kPerTensorAffine to be true, but got "
            "false."
        )


def _check_shapes(input, out_l):
    """aten checks the computed output size before rejecting zero-sized dims."""
    if out_l <= 0:
        raise RuntimeError(f"max_pool1d() Invalid computed output size: {out_l}")
    # aten normalises a 2D (C, L) input to (1, C, L), so the batch dimension of
    # a 3D input may be zero but C and L may not.
    non_batch = input.shape if input.dim() == 2 else input.shape[1:]
    if any(size == 0 for size in non_batch):
        raise RuntimeError("input dimensions must be non-zero.")


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("quantized_max_pool1d"),
    key=["out_l", "kernel_size", "stride", "padding", "dilation"],
)
@triton.jit
def quantized_max_pool1d_forward_kernel(
    in_ptr,
    out_ptr,
    n,
    c,
    in_l,
    out_l,
    in_stride_n,
    in_stride_c,
    in_stride_l,
    out_stride_n,
    out_stride_c,
    out_stride_l,
    kernel_size: tl.constexpr,
    stride: tl.constexpr,
    padding: tl.constexpr,
    dilation: tl.constexpr,
    neutral: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid = tl.program_id(0)
    num_l_blocks = tl.cdiv(out_l, BLOCK_L)
    nc_idx = pid // num_l_blocks
    l_block_idx = pid % num_l_blocks
    n_idx = nc_idx // c
    c_idx = nc_idx % c

    l_out_offsets = l_block_idx * BLOCK_L + tl.arange(0, BLOCK_L)
    out_mask = l_out_offsets < out_l

    # Neutral element for max: the minimum of the underlying integer dtype, so
    # that padding never wins against a real value.
    max_acc = tl.full((BLOCK_L,), neutral, dtype=in_ptr.type.element_ty)

    in_base = n_idx * in_stride_n + c_idx * in_stride_c
    for k in tl.static_range(0, kernel_size):
        l_in = l_out_offsets * stride - padding + k * dilation
        in_mask = (l_in >= 0) & (l_in < in_l) & out_mask
        current = tl.load(
            in_ptr + in_base + l_in * in_stride_l, mask=in_mask, other=neutral
        )
        max_acc = tl.maximum(max_acc, current)

    out_base = n_idx * out_stride_n + c_idx * out_stride_c
    tl.store(out_ptr + out_base + l_out_offsets * out_stride_l, max_acc, mask=out_mask)


def _nc_strides(tensor):
    """Return (n, c, stride_n, stride_c) treating 2D as a single channel axis."""
    if tensor.dim() == 2:
        return tensor.shape[0], 1, tensor.stride(0), 0
    return tensor.shape[0], tensor.shape[1], tensor.stride(0), tensor.stride(1)


def _run_kernel(int_repr, out_int_repr, kernel_size, stride, padding, dilation):
    in_l = int_repr.shape[-1]
    out_l = out_int_repr.shape[-1]

    n, c, in_stride_n, in_stride_c = _nc_strides(int_repr)
    _, _, out_stride_n, out_stride_c = _nc_strides(out_int_repr)

    grid = lambda meta: (n * c * triton.cdiv(out_l, meta["BLOCK_L"]),)
    quantized_max_pool1d_forward_kernel[grid](
        int_repr,
        out_int_repr,
        n,
        c,
        in_l,
        out_l,
        in_stride_n,
        in_stride_c,
        int_repr.stride(-1),
        out_stride_n,
        out_stride_c,
        out_int_repr.stride(-1),
        kernel_size,
        stride,
        padding,
        dilation,
        _neutral_for(int_repr.dtype),
    )


def _contiguous_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


def _int_view_of(qtensor):
    """An integer tensor aliasing ``qtensor``'s exact layout.

    ``Tensor.int_repr()`` allocates a fresh contiguous copy, so writing to it
    would not touch the quantized tensor at all. ``set_`` on an integer tensor
    of the matching width gives a real view that honours ``qtensor``'s strides
    and storage offset.
    """
    return _int_view(qtensor)


def _resize_out(out, out_shape):
    """Resize ``out`` in place the way aten's out= wrapper does.

    ``Tensor.resize_`` and ``Tensor.set_(storage, ...)`` both lower to
    ``_copy_from_and_resize`` on GCU, which refuses to resize a quantized device
    tensor (``device side quantized resize_ is not implemented``). The storage
    itself can still grow, and ``as_strided_`` is a pure metadata rewrite that
    stays registered for quantized tensors: sizes become ``out_shape``, strides
    become contiguous, and the storage offset is preserved (growing the storage
    only when the new extent no longer fits).
    """
    if tuple(out.shape) == tuple(out_shape):
        return
    numel = 1
    for size in out_shape:
        numel *= size
    offset = out.storage_offset()
    storage = out.untyped_storage()
    needed = (offset + numel) * out.element_size()
    if storage.nbytes() < needed:
        storage.resize_(needed)
    out.as_strided_(tuple(out_shape), _contiguous_strides(tuple(out_shape)), offset)


def _sync_out_quantizer(out, scale, zero_point):
    """Give ``out`` the result's quantization parameters, as aten's out= does.

    A quantized tensor's scale/zero-point live in its quantizer, which cannot be
    reassigned from Python. GCU quantized tensors additionally refuse the
    ``set_``-built alias used below (it lowers to ``_copy_from_and_resize``,
    which will not resize a quantized device tensor), so the carrier path
    relabels ``out``'s own bytes with the target quantizer and swaps the
    implementations: the parameters move over without disturbing the bytes (or
    the neighbours of a view) and the caller's ``out`` object survives.
    """
    if out.q_scale() == scale and out.q_zero_point() == zero_point:
        return
    if _is_gcu_quantized(out):
        set_per_tensor_qparams(out, scale, zero_point)
        return
    alias = torch._empty_affine_quantized(
        (0,), scale=scale, zero_point=zero_point, dtype=out.dtype, device=out.device
    )
    _set_q_storage(
        alias,
        out.untyped_storage(),
        out.storage_offset(),
        tuple(out.shape),
        out.stride(),
    )
    out.copy_(alias)


def _may_overlap(input, out):
    """True when ``out`` could share bytes with ``input``."""
    return input.untyped_storage().data_ptr() == out.untyped_storage().data_ptr()


def _check_out(input, out):
    if not isinstance(out, torch.Tensor):
        raise RuntimeError(f"Expected out to be a Tensor, but got {type(out)}")
    if out.device != input.device:
        raise RuntimeError(
            f"Expected out tensor to have device {input.device}, but got "
            f"{out.device} instead"
        )
    if out.dtype != input.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {input.dtype}, but got {out.dtype} "
            "instead"
        )
    if out.qscheme() != torch.per_tensor_affine:
        raise RuntimeError("Quantized Copy only works with same qscheme")


def _plan(input, kernel_size, stride, padding, dilation, ceil_mode):
    _check_input(input)
    kernel_size, stride, padding, dilation = _parse_params(
        kernel_size, stride, padding, dilation
    )
    in_l = input.shape[-1]
    out_l = max_pool1d_output_size(
        in_l, kernel_size, stride, padding, dilation, ceil_mode
    )
    _check_shapes(input, out_l)
    out_shape = tuple(input.shape[:-1]) + (out_l,)
    return out_shape, kernel_size, stride, padding, dilation


def quantized_max_pool1d(
    input,
    kernel_size,
    stride=[],
    padding=[0],
    dilation=[1],
    ceil_mode=False,
):
    logger.debug("GEMS_ENFLAME_GCU400 QUANTIZED_MAX_POOL1D")

    out_shape, kernel_size, stride, padding, dilation = _plan(
        input, kernel_size, stride, padding, dilation, ceil_mode
    )

    int_dtype = _int_dtype_for(input.dtype)
    # Zero-copy fast path: when input is contiguous, directly use an int8 view of the same storage as the kernel input.
    # In this backend ``int_repr()`` requires a CPU round-trip plus another copy, measured to add a fixed
    # 25~50us per call (small shapes like (4,1024) account for over 95% of total time). The result tensor here is newly
    # allocated
    # and has no aliasing issue with input, so only contiguity needs checking.
    if input.is_contiguous():
        int_repr = _int_view(input)
    else:
        int_repr = input.int_repr().contiguous()
    out_int_repr = torch.empty(out_shape, dtype=int_dtype, device=int_repr.device)

    if out_int_repr.numel() > 0:
        _run_kernel(int_repr, out_int_repr, kernel_size, stride, padding, dilation)

    return torch._make_per_tensor_quantized_tensor(
        out_int_repr, scale=float(input.q_scale()), zero_point=int(input.q_zero_point())
    )


def quantized_max_pool1d_out(
    input,
    kernel_size,
    stride=[],
    padding=[0],
    dilation=[1],
    ceil_mode=False,
    *,
    out=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 QUANTIZED_MAX_POOL1D_OUT")

    if out is None:
        return quantized_max_pool1d(
            input, kernel_size, stride, padding, dilation, ceil_mode
        )

    out_shape, kernel_size, stride, padding, dilation = _plan(
        input, kernel_size, stride, padding, dilation, ceil_mode
    )
    _check_out(input, out)

    scale = float(input.q_scale())
    zero_point = int(input.q_zero_point())

    # Snapshot the input's integer representation *before* anything touches
    # ``out``. When ``out is input`` (a legal call that aten tolerates) the
    # pool changes the input's shape, and ``_resize_out`` rewrites the size and
    # strides in place -- reallocating the storage outright when the result is
    # larger. Reading ``int_repr()`` afterwards would then pool the resized
    # tensor: truncated (and stale at the tail) when it shrinks, all zeros when
    # it grows. ``int_repr()`` returns a fresh contiguous copy, so this snapshot
    # is unaffected by the resize and by the kernel's own output, which may
    # alias the input.
    # Zero-copy fast path: when input is contiguous and does not overlap with out, directly use an int8
    # view of the same storage as the kernel input. In this backend ``int_repr()`` requires a CPU round-trip plus
    # another copy, measured to add a fixed
    # 25~50us per call (small shapes like (4,1024) account for over 95% of total time).
    if not _may_overlap(input, out) and input.is_contiguous():
        int_repr = _int_view(input)
    else:
        int_repr = input.int_repr().contiguous()

    _resize_out(out, out_shape)
    _sync_out_quantizer(out, scale, zero_point)

    if out.numel() == 0:
        return out

    # A view over out's own storage, honouring its strides and storage offset,
    # so writing the result cannot clobber the neighbours of a strided out.
    out_int_view = _int_view_of(out)

    if _may_overlap(input, out):
        # aten tolerates an out that aliases the input. The snapshot above
        # already makes the read and the write independent -- the kernel reads
        # the copy, never ``out``'s bytes -- so this staging is belt-and-braces
        # rather than load bearing. It is kept so that the aliasing case is
        # handled explicitly instead of by relying on that indirect property.
        staged = torch.empty(
            out_shape, dtype=out_int_view.dtype, device=out_int_view.device
        )
        _run_kernel(int_repr, staged, kernel_size, stride, padding, dilation)
        out_int_view.copy_(staged)
    else:
        _run_kernel(int_repr, out_int_view, kernel_size, stride, padding, dilation)

    return out
