"""Triton implementation of aten::new_zeros plus its .out overload.

The host side only reproduces ATen's metadata/argument semantics (allocation via
``Tensor.new_empty``, which inherits dtype/device/layout and raises the same
exception classes for invalid extents, dtypes and layouts).  Every zero byte of
the returned buffer is written by the Triton memset kernels below; a host
(pinned) output is written through the host-mapped pointer of that same buffer so
the fill still happens in a device kernel.

This operator has no arithmetic: its cost is one allocation plus one memset
launch.  The dense hot path therefore avoids all per-call wrapper work (no tuple
coercion, no keyword scaffolding, no helper layers) and the unmasked kernel keeps
a single pointer argument, so the launch carries as few arguments as possible.
"""

import logging
import operator

import torch
import triton
import triton.language as tl

from flag_gems.ops.clone import _is_fake_or_meta
from flag_gems.ops.new_zeros import _new_zeros_out_impl, _zero_buffer
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BIG = 0x7FFFF000
_STRIDED = torch.strided
_CSR = torch.sparse_csr
_CSC = torch.sparse_csc
# cheapest available "is this buffer device-resident" predicate for this build:
# is_musa is a plain getter, while Tensor.device builds a device object first
_MUSA = hasattr(torch.Tensor, "is_musa")


@triton.jit
def _zeros_even(ptr, BLOCK: tl.constexpr):
    """Unmasked memset for a buffer that is an exact multiple of BLOCK."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + offs, tl.full([BLOCK], 0, ptr.dtype.element_ty))


@triton.jit
def _zeros_masked(ptr, n, BLOCK: tl.constexpr):
    """Masked memset; 64-bit indexing so any element count is safe."""
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    tl.store(ptr + offs, tl.full([BLOCK], 0, ptr.dtype.element_ty), mask=offs < n)


@triton.jit
def _zeros_strided(
    ptr,
    n,
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    r = offs
    i7 = r % x7
    r = r // x7
    i6 = r % x6
    r = r // x6
    i5 = r % x5
    r = r // x5
    i4 = r % x4
    r = r // x4
    i3 = r % x3
    r = r // x3
    i2 = r % x2
    r = r // x2
    i1 = r % x1
    i0 = r // x1
    addr = i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5 + i6 * s6 + i7 * s7
    tl.store(
        ptr + addr,
        tl.full([BLOCK], 0, ptr.dtype.element_ty),
        mask=offs < n,
    )


def _fill_flat(t, n):
    """Zero n contiguous logical elements of t with a single launch.

    Short fills use a 1024-element tile for parallelism, the 2 M element band a
    2048-element tile so a 1M element buffer still issues ~8 waves on 60 SMs,
    and larger buffers a 4096-element tile (four 128-bit stores per thread).
    """
    if n <= 131072:
        # short fill: smaller tiles spread the work over more SMs
        if n < _BIG and (n & 1023) == 0:
            _zeros_even[((n + 1023) >> 10,)](t, 1024)
        else:
            _zeros_masked[((n + 1023) >> 10,)](t, n, 1024)
    elif n <= 2097152:
        if n < _BIG and (n & 2047) == 0:
            _zeros_even[((n + 2047) >> 11,)](t, 2048)
        else:
            _zeros_masked[((n + 2047) >> 11,)](t, n, 2048)
    elif n < _BIG and (n & 4095) == 0:
        _zeros_even[((n + 4095) >> 12,)](t, 4096)
    else:
        _zeros_masked[((n + 4095) >> 12,)](t, n, 4096)


def _fill_wide(t, n):
    """4-byte buffers: 1024-element tile when short, 2048 (four 128-bit stores
    per thread) when long."""
    if n <= 131072:
        if n < _BIG and (n & 1023) == 0:
            _zeros_even[((n + 1023) >> 10,)](t, 1024)
        else:
            _zeros_masked[((n + 1023) >> 10,)](t, n, 1024)
    elif n < _BIG and (n & 2047) == 0:
        _zeros_even[((n + 2047) >> 11,)](t, 2048)
    else:
        _zeros_masked[((n + 2047) >> 11,)](t, n, 2048)


def _fill_contiguous(t):
    n = t.numel()
    if not n:
        return
    es = t.element_size()
    if es == 4:
        _fill_wide(t, n)
        return
    if es == 2:
        _fill_flat(t, n)
        return
    # 1-byte and 8/16-byte (int64/float64/complex) dtypes: a flat byte view keeps
    # the store a plain bit-zero write without needing a Triton element type.
    v = t.view(-1).view(torch.uint8)
    _fill_flat(v, v.numel())


def _fill_strided(t):
    """Zero the logical elements of a non-contiguous view through its strides."""
    n = t.numel()
    if not n:
        return
    sizes = [1, 1, 1, 1, 1, 1, 1, 1]
    strides = [0, 0, 0, 0, 0, 0, 0, 0]
    shape = t.shape
    stride = t.stride()
    off = 8 - len(shape)
    for i, dim in enumerate(shape):
        sizes[off + i] = dim
        strides[off + i] = stride[i]
    _zeros_strided[((n + 4095) >> 12,)](
        t,
        n,
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        sizes[4],
        sizes[5],
        sizes[6],
        sizes[7],
        strides[0],
        strides[1],
        strides[2],
        strides[3],
        strides[4],
        strides[5],
        strides[6],
        strides[7],
        4096,
    )


def _zero_irregular(result):
    """Fallback fills: non-contiguous views and sparse index storage."""
    layout = result.layout
    if layout is _STRIDED:
        _fill_strided(result)
    elif layout is _CSR:
        _fill_contiguous(result.crow_indices())
    elif layout is _CSC:
        _fill_contiguous(result.ccol_indices())
    return result


def _zero_host(result):
    """Zero a host buffer through its host-mapped pointer, then publish it."""
    layout = result.layout
    if layout is _STRIDED and result.is_contiguous():
        _fill_contiguous(result)
    else:
        _zero_irregular(result)
    torch.musa.synchronize()
    return result


def _sizes(size):
    """Coerce the requested extents the way the aten SymInt[] schema does."""
    kind = type(size)
    if kind is tuple or kind is list or kind is torch.Size:
        seq = size
    elif isinstance(size, torch.Tensor):
        if size.dim() == 0:
            return ()
        seq = size.tolist()
    else:
        raise TypeError(
            "new_zeros(): argument 'size' must be a sequence of ints, not %s"
            % kind.__name__
        )
    out = []
    for value in seq:
        if type(value) is int:
            out.append(value)
        else:
            try:
                out.append(int(operator.index(value)))
            except TypeError:
                raise TypeError(
                    "new_zeros(): argument 'size' must be a sequence of ints, "
                    "but found element of type %s" % type(value).__name__
                )
    return tuple(out)


def _pin(device, layout, pin_memory):
    if device is not None and (layout is None or layout is _STRIDED):
        dev = device if type(device) is torch.device else torch.device(device)
        if dev.type == "cpu":
            # a host buffer is writable by the memset kernel only when it is
            # host-mapped, i.e. pinned
            return True
    return bool(pin_memory)


def _alloc(self, size, dtype, layout, device, pin_memory):
    return self.new_empty(
        _sizes(size),
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=_pin(device, layout, pin_memory),
    )


def new_zeros(self=None, size=None, *args, **kwargs):
    logger.debug("GEMS_MTHREADS NEW_ZEROS")
    if kwargs:
        pure = False
        out = kwargs.pop("out", None)
        dtype = kwargs.pop("dtype", None)
        layout = kwargs.pop("layout", None)
        device = kwargs.pop("device", None)
        pin_memory = kwargs.pop("pin_memory", None)
        if kwargs:
            raise TypeError(
                "new_zeros() got an unexpected keyword argument '%s'"
                % next(iter(kwargs))
            )
    else:
        pure = True
        out = dtype = layout = device = pin_memory = None

    if args:
        if out is not None:
            raise TypeError("new_zeros() got multiple values for argument 'out'")
        out = args[0]

    if out is not None:
        return _new_zeros_out_impl(out, size, _fill_out)

    kind = type(size)
    if pure and (kind is list or kind is tuple or kind is torch.Size):
        # commonest form: no metadata overrides, extents already a sequence
        try:
            result = self.new_empty(size)
        except (TypeError, RuntimeError):
            result = _alloc(self, size, dtype, layout, device, pin_memory)
    else:
        result = _alloc(self, size, dtype, layout, device, pin_memory)

    if _is_fake_or_meta(result):
        return result

    if _MUSA and result.is_musa:
        if result.layout is _STRIDED and result.is_contiguous():
            n = result.numel()
            if n:
                es = result.element_size()
                if es == 4:
                    if n <= 131072:
                        if n < _BIG and (n & 1023) == 0:
                            _zeros_even[((n + 1023) >> 10,)](result, 1024)
                        else:
                            _zeros_masked[((n + 1023) >> 10,)](result, n, 1024)
                    elif n < _BIG and (n & 2047) == 0:
                        _zeros_even[((n + 2047) >> 11,)](result, 2048)
                    else:
                        _zeros_masked[((n + 2047) >> 11,)](result, n, 2048)
                elif es == 2:
                    if n <= 131072:
                        if n < _BIG and (n & 1023) == 0:
                            _zeros_even[((n + 1023) >> 10,)](result, 1024)
                        else:
                            _zeros_masked[((n + 1023) >> 10,)](result, n, 1024)
                    elif n <= 2097152:
                        if n < _BIG and (n & 2047) == 0:
                            _zeros_even[((n + 2047) >> 11,)](result, 2048)
                        else:
                            _zeros_masked[((n + 2047) >> 11,)](result, n, 2048)
                    elif n < _BIG and (n & 4095) == 0:
                        _zeros_even[((n + 4095) >> 12,)](result, 4096)
                    else:
                        _zeros_masked[((n + 4095) >> 12,)](result, n, 4096)
                else:
                    v = result.view(-1).view(torch.uint8)
                    _fill_flat(v, v.numel())
        else:
            _zero_irregular(result)
        return result

    # host-resident output: only host-mapped (pinned) storage is writable by the
    # memset kernel, so a pageable allocation is replaced by a pinned one
    if not result.is_pinned():
        result = self.new_empty(
            result.shape,
            dtype=result.dtype,
            layout=result.layout,
            pin_memory=True,
        )
    return _zero_host(result)


def _fill_out(out):
    if (
        _MUSA
        and out.is_musa
        and out.layout is _STRIDED
        and out.is_contiguous()
        and not (_is_fake_or_meta(out) or out.is_neg() or out.is_conj())
    ):
        with torch_device_fn.device(out.device):
            _fill_contiguous(out)
        return
    _zero_buffer(out)


def new_zeros_out(
    self, size, *, dtype=None, layout=None, device=None, pin_memory=None, out=None
):
    logger.debug("GEMS_MTHREADS NEW_ZEROS_OUT")
    if out is None:
        return new_zeros(
            self, size, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
        )
    return _new_zeros_out_impl(out, size, _fill_out)
