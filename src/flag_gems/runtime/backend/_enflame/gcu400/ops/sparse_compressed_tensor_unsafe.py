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

"""GCU400 specialization of ``aten::_sparse_compressed_tensor_unsafe``.

The unsafe compressed constructor assembles a CSR / CSC / BSR / BSC layout
tensor from already-materialised ``(compressed_indices, plain_indices,
values)`` components without validating the compressed indices.  There is no
data-parallel arithmetic in the operator itself; the only device-side work a
call can request is the dtype conversion of the payload, which the Triton
``_launch_cast`` below performs before the native assembly.

Compared with the portable module this copy drives the conversion with a
persistent grid capped at two programs per SPC, so the launch geometry is
independent of ``nnz`` and the per-program strided loop keeps every SPC busy on
large payloads.  Indices are passed through untouched: constructing the
compressed tensor needs the native assembly call, which only reads
shape/stride/pointer metadata and is therefore a metadata operation, not a
compute fallback.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.sparse_compressed_tensor_unsafe import (
    _DEVICE_KEYSET,
    _NATIVE_COMPRESSED_UNSAFE,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24
GRID_CAP = NUM_SIPS * 2
_SMALL_MAX = 65536


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _cast_kernel(
    src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr, IS_F64: tl.constexpr
):
    """Elementwise cast of the payload values into the requested dtype.

    ``IS_F64`` builds the float64 bit pattern from the fp32-normalized value
    and writes it through an int32 view of the destination storage: this
    target cannot legalize an fp64 arithmetic or store operation in a kernel.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (n_elements + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        offs = block_id * BLOCK + arange
        mask = offs < n_elements
        x = tl.load(src_ptr + offs, mask=mask)
        if IS_F64:
            bits = x.to(tl.float32).to(tl.int32, bitcast=True)
            sign = bits & -2147483648
            expo = (bits >> 23) & 255
            mant = bits & 8388607
            iszero = (bits & 2147483647) == 0
            high = sign | (((expo + 896) & 2047) << 20) | (mant >> 3)
            high = tl.where(iszero, sign, high)
            low = tl.where(iszero, 0, (mant & 7) << 29)
            tl.store(dst_ptr + offs * 2, low, mask=mask)
            tl.store(dst_ptr + offs * 2 + 1, high, mask=mask)
        else:
            tl.store(dst_ptr + offs, x.to(dst_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _cast_kernel_exact(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    """Exact-tile cast used when ``n_elements`` is a multiple of ``BLOCK``."""
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = n_elements // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        offs = block_id * BLOCK + arange
        x = tl.load(src_ptr + offs)
        tl.store(dst_ptr + offs, x.to(dst_ptr.dtype.element_ty))


def _launch_cast(src, dst, n_elements):
    if n_elements <= 0:
        return
    if n_elements <= _SMALL_MAX:
        tile = triton.next_power_of_2(triton.cdiv(n_elements, NUM_SIPS))
        block = max(1024, min(tile, 8192))
        grid = min(triton.cdiv(n_elements, block), GRID_CAP)
        with torch_device_fn.device(src.device):
            _cast_kernel[(grid,)](
                src, dst, n_elements, BLOCK=block, IS_F64=False, num_warps=2
            )
        return
    if src.element_size() <= 2:
        block, num_warps = 65536, 4
    else:
        block, num_warps = 32768, 2
    grid = min(triton.cdiv(n_elements, block), GRID_CAP)
    with torch_device_fn.device(src.device):
        if n_elements % block == 0:
            _cast_kernel_exact[(grid,)](
                src, dst, n_elements, BLOCK=block, num_warps=num_warps
            )
        else:
            _cast_kernel[(grid,)](
                src, dst, n_elements, BLOCK=block, IS_F64=False, num_warps=num_warps
            )


def _launch_cast_f64(src, dst32, n_elements):
    """Write the fp64 payload as a bit pattern into an int32 storage view."""
    if n_elements <= 0:
        return
    block = 1024
    grid = min(triton.cdiv(n_elements, block), GRID_CAP)
    with torch_device_fn.device(src.device):
        _cast_kernel[(grid,)](
            src, dst32, n_elements, BLOCK=block, IS_F64=True, num_warps=2
        )


def sparse_compressed_tensor_unsafe(
    compressed_indices,
    plain_indices,
    values,
    size,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    logger.debug(
        "GEMS_ENFLAME_GCU400 SPARSE_COMPRESSED_TENSOR_UNSAFE COMPRESSED TENSOR UNSAFE"
    )
    if layout is None:
        raise RuntimeError(
            "sparse_compressed_tensor_unsafe(): specified layout must be one of "
            "torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc"
        )

    out_values = values
    if dtype is not None and out_values.dtype != dtype:
        if dtype == torch.float64:
            # No fp64 arithmetic on this target: assemble the fp64 payload as
            # a bit pattern written through an int32 view of its storage.
            n = values.numel()
            buf32 = torch.empty(2 * n, dtype=torch.int32, device=values.device)
            out_values = torch.empty(
                values.shape, dtype=torch.float64, device=values.device
            )
            out_values.set_(
                buf32.untyped_storage(), 0, out_values.shape, out_values.stride()
            )
            _launch_cast_f64(values, buf32, n)
        else:
            out_values = torch.empty(values.shape, dtype=dtype, device=values.device)
            _launch_cast(values, out_values, values.numel())

    if device is not None and out_values.device != torch.device(device):
        out_values = out_values.to(device)

    kwargs = dict(
        dtype=out_values.dtype if dtype is None else dtype,
        layout=layout,
        device=out_values.device if device is None else device,
        pin_memory=pin_memory,
    )
    if _NATIVE_COMPRESSED_UNSAFE is None:
        raise RuntimeError(
            "sparse_compressed_tensor_unsafe requires torch.library.get_kernel"
        )
    # The captured native kernel is invoked directly, bypassing the dispatcher
    # so the FlagGems registration of this operator (and of the per-layout
    # unsafe constructors that assemble through it) cannot recurse into this
    # wrapper.  The native call only assembles metadata.
    return _NATIVE_COMPRESSED_UNSAFE.call_boxed(
        _DEVICE_KEYSET,
        compressed_indices,
        plain_indices,
        out_values,
        size,
        **kwargs,
    )
