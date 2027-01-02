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

"""XPU fast path for ``aten::_foreach_frac_`` (in-place frac over ``Tensor[]``).

The shared executor launches one masked kernel per ``(device, dtype)`` group and
reloads each tensor pointer from a metadata buffer.  For the common case -- a
homogeneous list of contiguous float tensors -- that indirection is the
dominant cost.  This override fuses up to 16 tensors into a single unmasked
2-D-grid launch whose tensor base pointer is selected from scalar kernel
arguments by ``tl.program_id(1)``.

The kernel body is the generation-166 candidate.  Everything it cannot express
-- fp64/other dtypes, non-contiguous or mismatched lists, more than 16 tensors,
zero-element tensors, element counts beyond int32 flat indexing -- falls back
to the shared ``apply_unary("frac", ...)`` executor, so ATen's dtype rejection,
overlap rejection and strided staging semantics are unchanged.  The fp64
exclusion follows the sibling direct-pointer overrides: fp64 device tensors
silently degrade to fp32 on this backend, so a fused fp64 write would not
preserve ATen's dtype contract.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils.foreach import check_tensor_list

from ._foreach_unary import apply_unary

logger = logging.getLogger(__name__)

_MAX_FUSED = 16

# The kernel indexes with Triton's default int32 program ids and element
# offsets, so a tensor that could push ``tile * BLOCK + arange`` past INT32_MAX
# goes back to the shared executor.  ``_pick_block`` never returns more than
# 16384, hence the margin.
_MAX_FLAT_ELEMS = 2**31 - 1 - 16384

# The sibling direct-pointer overrides (_foreach_direct / _foreach_floor_)
# restrict to these dtypes.  fp64 device tensors silently degrade to fp32 on
# this backend, so fusing an fp64 write would not preserve the ATen contract.
_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit
def _frac_flat16(
    P0,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    P8,
    P9,
    P10,
    P11,
    P12,
    P13,
    P14,
    P15,
    N,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
):
    tile = tl.program_id(0)
    t = tl.program_id(1)
    P = P15
    P = tl.where(t == 14, P14, P)
    P = tl.where(t == 13, P13, P)
    P = tl.where(t == 12, P12, P)
    P = tl.where(t == 11, P11, P)
    P = tl.where(t == 10, P10, P)
    P = tl.where(t == 9, P9, P)
    P = tl.where(t == 8, P8, P)
    P = tl.where(t == 7, P7, P)
    P = tl.where(t == 6, P6, P)
    P = tl.where(t == 5, P5, P)
    P = tl.where(t == 4, P4, P)
    P = tl.where(t == 3, P3, P)
    P = tl.where(t == 2, P2, P)
    P = tl.where(t == 1, P1, P)
    P = tl.where(t == 0, P0, P)
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        x = tl.load(P + offs)
    else:
        mask = offs < N
        x = tl.load(P + offs, mask=mask)
    # frac(x) = x - trunc(x); remf(x, 1.0) is exactly that in one op.
    y = x % 1.0
    if EVEN:
        tl.store(P + offs, y)
    else:
        tl.store(P + offs, y, mask=mask)


def _pick_block(n, dtype):
    if n > 65536:
        return 16384
    cap = 1024 if dtype is torch.float16 else 4096
    b = 128
    while b < n and b < cap:
        b <<= 1
    return b


def _pick_warps(block):
    if block >= 16384:
        return 8
    if block >= 1024:
        return 4
    if block >= 256:
        return 2
    return 1


def _launch_flat(lst, n):
    k = len(lst)
    block = _pick_block(n, lst[0].dtype)
    grid = (triton.cdiv(n, block), k)
    # The second grid dimension is ``k``, so the padded duplicate slots are
    # never dereferenced.
    args = lst if k == _MAX_FUSED else lst + [lst[0]] * (_MAX_FUSED - k)
    _frac_flat16[grid](
        *args, n, BLOCK=block, EVEN=(n % block == 0), num_warps=_pick_warps(block)
    )


def _fused_ok(tensors):
    """Whether ``tensors`` is the homogeneous contiguous float list to fuse."""
    if not 1 <= len(tensors) <= _MAX_FUSED:
        return False
    first = tensors[0]
    if first.dtype not in _FAST_DTYPES or not first.is_cuda:
        return False
    n = first.numel()
    if n == 0 or n > _MAX_FLAT_ELEMS:
        return False
    dtype = first.dtype
    device = first.device
    for t in tensors:
        if (
            t.dtype is not dtype
            or t.device != device
            or t.numel() != n
            or not t.is_contiguous()
        ):
            return False
    return True


def _foreach_frac_(self):
    logger.debug("GEMS_KUNLUNXIN _FOREACH_FRAC_")
    tensors = check_tensor_list(self)
    if _fused_ok(tensors):
        _launch_flat(tensors, tensors[0].numel())
        # In-place schemas return ``()``; returning the list would make the
        # dispatcher reject the kernel.
        return None
    return apply_unary("frac", tensors, inplace=True)
