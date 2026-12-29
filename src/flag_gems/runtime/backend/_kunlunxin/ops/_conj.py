import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _conj_flat_kernel(fin, fout, n2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n2
    x = tl.load(fin + i, mask=m)
    out = tl.where((i % 2) == 1, -x, x)
    tl.store(fout + i, out, mask=m)


@triton.jit
def _conj_flat_copy_kernel(fin, fout, n2, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n2
    x = tl.load(fin + i, mask=m)
    tl.store(fout + i, x, mask=m)


def _flatten_storage(input: torch.Tensor) -> torch.Tensor:
    """Return a contiguous 1D view of the interleaved real/imag storage.

    ``view_as_real`` strips the complex dtype, so materializing a
    non-contiguous input goes through the vendor ``copy_`` for a *real* tensor
    (the complex ``copy_`` is rejected by the vendor on this stack).
    """
    rv = torch.view_as_real(input)
    if not rv.is_contiguous():
        rv = rv.contiguous()
    return rv.reshape(-1)


def _conj_block_size(n2: int) -> int:
    return 32768 if n2 >= 1 << 20 else 8192


def _conj_from_storage(input: torch.Tensor) -> torch.Tensor:
    """Materialize ``conj`` of a tensor whose storage is the physical value."""
    out = torch.empty_like(input, memory_format=torch.contiguous_format)
    fin = _flatten_storage(input)
    fout = torch.view_as_real(out).reshape(-1)
    n2 = fin.numel()

    BLOCK = _conj_block_size(n2)
    grid = (triton.cdiv(n2, BLOCK),)
    with torch_device_fn.device(input.device):
        _conj_flat_kernel[grid](fin, fout, n2, BLOCK=BLOCK, num_warps=8)

    return out


def _conj_materialize(input: torch.Tensor) -> torch.Tensor:
    """Physical copy of ``conj(input)`` (contiguous, no conjugate bit).

    Consumers that need the *values* rather than the lazy view (e.g.
    ``conj_physical``) must call this helper, never :func:`_conj`.
    """
    logger.debug("GEMS_KUNLUNXIN _CONJ_MATERIALIZE")
    if not input.is_complex():
        raise RuntimeError("_conj only supports complex tensors")

    if input.is_conj():
        out = torch.empty_like(input, memory_format=torch.contiguous_format)
        fin = _flatten_storage(input)
        fout = torch.view_as_real(out).reshape(-1)
        n2 = fin.numel()
        BLOCK = _conj_block_size(n2)
        grid = (triton.cdiv(n2, BLOCK),)
        with torch_device_fn.device(input.device):
            _conj_flat_copy_kernel[grid](fin, fout, n2, BLOCK=BLOCK, num_warps=8)
        return out

    return _conj_from_storage(input)


def _conj(input: torch.Tensor) -> torch.Tensor:
    """``aten::_conj`` as a zero-copy conjugate-bit view.

    Eager PyTorch keeps ``_conj`` a pure metadata op: it returns an alias of
    ``input`` sharing the same storage and toggles the lazy conjugate bit, so
    ``conj(conj(x))`` is ``x`` again and no element is touched. The generic
    FlagGems implementation materialises the conjugation with a streaming
    kernel, which can never beat the no-op baseline (measured on this
    backend: 0.009x for a 4096x4096 complex64 tensor) and also diverges from
    eager semantics (``is_conj()``, storage alias, involution). Reproduce the
    view with ``as_strided`` (metadata only) plus ``torch._C._set_conj``,
    the same approach already used by the MetaX / Hygon backends.
    """
    logger.debug("GEMS_KUNLUNXIN _CONJ")
    if not input.is_complex():
        raise RuntimeError("_conj only supports complex tensors")

    out = input.as_strided(input.size(), input.stride(), input.storage_offset())
    torch._C._set_conj(out, not input.is_conj())
    return out
