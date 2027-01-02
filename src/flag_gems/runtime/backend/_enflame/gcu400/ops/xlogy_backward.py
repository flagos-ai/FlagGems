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

"""Backward kernel for ``xlogy``.

``torch.xlogy(self, other)`` is ``self * log(other)``, with ``0 * log(0) = 0``.
ATen's ``XlogyBackward0`` node produces

    grad_self  = xlogy(grad, other).masked_fill((self == 0) & (other <= 0), 0)
    grad_other = grad * self / other

each *reduced back to its own operand's shape* (``xlogy`` broadcasts) and each
returned in **its own operand's dtype**: a mixed fp16-self / fp32-other call
yields an fp16 ``grad_self`` and an fp32 ``grad_other``, because ATen's autograd
node casts each gradient to the corresponding input's dtype independently.
Computing one promoted dtype and returning both in it -- as an earlier revision
did -- is wrong for exactly that mixed case.

There is no ``aten::xlogy_backward`` schema, so nothing here is registered with
the dispatcher. The helper is reached from ``XlogyFunction.backward`` in
``flag_gems.ops.xlogy``, which is what the ``("xlogy.Tensor", ..., Autograd
fallthrough)`` entry in ``_FULL_CONFIG`` makes reachable from
``torch.xlogy(...)``.
"""

import logging
from typing import Tuple

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# A program owns ``LANES`` operand elements and streams the broadcast output in
# tiles of ``LEN`` reduced positions; the live block is ``LANES * LEN``.
_MAX_BLOCK = 4096
_MAX_LEN = 1024


@libentry()
@triton.jit
def _xlogy_bwd_kernel(
    g_ptr,
    s_ptr,
    o_ptr,
    out_ptr,
    n_out,
    ocount: tl.constexpr,  # operand shape (the reduction's output)
    ostep: tl.constexpr,  # out.stride() per operand dim
    gstep: tl.constexpr,  # gradient stride per output dim (0 where broadcast)
    sstep: tl.constexpr,  # self stride per output dim (0 where broadcast)
    pstep: tl.constexpr,  # other stride per output dim (0 where broadcast)
    fcount: tl.constexpr,  # multiplicity per output dim (1 = not reduced)
    ORDER: tl.constexpr,  # output dims, innermost contiguous gradient axis first
    fsize,  # int: product of fcount, i.e. the reduction length
    GRAD_SELF: tl.constexpr,  # select the operand to differentiate
    PDIM: tl.constexpr,
    ODIM: tl.constexpr,
    LEAD: tl.constexpr,
    ACC64: tl.constexpr,  # accumulate in fp64 (fp64 inputs only)
    LEN: tl.constexpr,
    LANES: tl.constexpr,
):
    """One partial of ``xlogy``, reduced to one operand's shape and dtype.

    Program ``pid`` owns ``LANES`` elements of the *reduced* output, laid out in
    the output's own strides. The flat tile index enumerates the axes that were
    broadcast (``fcount > 1``); the operand's kept axes come from the element
    index. Peel order is ``ORDER`` -- innermost contiguous gradient axis first --
    so the tile is a coalesced stream over the upstream gradient.

    ``ACC64`` selects an fp64 accumulator. It is on only for fp64 inputs: for
    fp32 and lower the fp32 accumulator already matches ATen's opmath, and for
    fp64 an fp32 accumulator would silently round every partial before the
    final sum. There is no dtype that silently narrows to fp32 in this kernel.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, LANES)
    oid = pid * LANES + lane
    valid = oid < n_out

    # Output storage offset plus the lane's contribution to the gradient,
    # ``self`` and ``other`` offsets. The lane coordinate is the *operand*
    # coordinate on every output axis, so all four offsets share one loop.
    rem = oid
    out_off = tl.zeros([LANES], dtype=tl.int64)
    lane_g = tl.zeros([LANES], dtype=tl.int64)
    lane_s = tl.zeros([LANES], dtype=tl.int64)
    lane_p = tl.zeros([LANES], dtype=tl.int64)
    for d in tl.static_range(PDIM):
        coord = rem % ocount[PDIM - 1 - d]
        rem = rem // ocount[PDIM - 1 - d]
        out_off += coord * ostep[PDIM - 1 - d]
        lane_g += coord * gstep[LEAD + PDIM - 1 - d]
        lane_s += coord * sstep[LEAD + PDIM - 1 - d]
        lane_p += coord * pstep[LEAD + PDIM - 1 - d]

    acc_dtype = tl.float64 if ACC64 else tl.float32
    acc = tl.zeros([LANES], dtype=acc_dtype)

    vec = tl.arange(0, LEN)
    for start in tl.range(0, fsize, LEN):
        fidx = start + vec
        fmask = fidx < fsize
        rem_f = fidx[None, :]

        g_off = tl.broadcast_to(lane_g[:, None], [LANES, LEN])
        s_off = tl.broadcast_to(lane_s[:, None], [LANES, LEN])
        p_off = tl.broadcast_to(lane_p[:, None], [LANES, LEN])
        for d in tl.static_range(ODIM):
            if fcount[ORDER[d]] > 1:
                fc = rem_f % fcount[ORDER[d]]
                rem_f = rem_f // fcount[ORDER[d]]
                g_off += fc * gstep[ORDER[d]]
                s_off += fc * sstep[ORDER[d]]
                p_off += fc * pstep[ORDER[d]]

        mask = valid[:, None] & fmask[None, :]
        g = tl.load(g_ptr + g_off, mask=mask, other=0.0).to(acc_dtype)
        # ``self`` and ``other`` are padded with neutral values so a masked lane
        # contributes exactly zero: 0 for self, 1 for other (log(1) = 0 and
        # 0 / 1 = 0, so both partials stay zero).
        s = tl.load(s_ptr + s_off, mask=mask, other=0.0).to(acc_dtype)
        o = tl.load(o_ptr + p_off, mask=mask, other=1.0).to(acc_dtype)
        if GRAD_SELF:
            # xlogy propagates NaN in other even when grad is zero.
            zero = (g == 0.0) | ((s == 0.0) & (o <= 0.0))
            val = tl.where(zero, 0.0, g * tl.log(o))
            val = tl.where(o != o, o, val)
        else:
            val = g * s / o
        acc += tl.sum(tl.where(mask, val, 0.0).to(acc_dtype), axis=1)

    tl.store(out_ptr + out_off, acc.to(out_ptr.dtype.element_ty), mask=valid)


def _aligned_stride(tshape, stride, index: int) -> int:
    """Stride of ``tshape`` along a right-aligned output axis; 0 if broadcast."""
    if index < 0 or index >= len(tshape) or tshape[index] == 1:
        return 0
    return stride[index]


def _reduce_plan(out_shape, tshape, gshape, gstride, sshape, sstride, pshape, pstride):
    """How the gradient, ``self`` and ``other`` line up with the output shape.

    ``fcount[i]`` is how many output elements collapse into one element of
    ``tshape`` along dim ``i``. The operative definition is that the operand has
    extent 1 there, or lacks the axis: that covers both broadcasting operands
    and the leading axes one operand may not have. Every tensor's strides are
    right-aligned against the *output* rank independently, so a call where the
    two operands broadcast in different places still gets the right offsets.
    """
    odim = len(out_shape)
    lead = odim - len(tshape)
    gpad = odim - len(gshape)
    spad = odim - len(sshape)
    ppad = odim - len(pshape)
    sstep, pstep, gstep, fcount = [], [], [], []
    for i in range(odim):
        j = i - lead
        tsize = 1 if j < 0 else tshape[j]
        gstep.append(_aligned_stride(gshape, gstride, i - gpad))
        sstep.append(_aligned_stride(sshape, sstride, i - spad))
        pstep.append(_aligned_stride(pshape, pstride, i - ppad))
        fcount.append(out_shape[i] if tsize == 1 and out_shape[i] != 1 else 1)
    order = sorted(range(odim), key=lambda i: (gstep[i], -i))
    return gstep, sstep, pstep, fcount, order, lead


def _operand_grad(grad_output, self_t, other, oshape, grad_self):
    """One partial of the ``xlogy`` gradient, reduced and in ``oshape``'s dtype."""
    dtype = self_t.dtype if grad_self else other.dtype
    n_out = 1
    for s in oshape:
        n_out *= s
    if n_out == 0:
        return torch.empty(oshape, dtype=dtype, device=grad_output.device)

    out_shape = tuple(grad_output.shape)
    gstep, sstep, pstep, fcount, order, lead = _reduce_plan(
        out_shape,
        oshape,
        out_shape,
        grad_output.stride(),
        tuple(self_t.shape),
        self_t.stride(),
        tuple(other.shape),
        other.stride(),
    )
    fsize = 1
    for c in fcount:
        fsize *= c
    out = torch.empty(oshape, dtype=dtype, device=grad_output.device)
    if fsize == 0:
        # Empty output where the operand is size 1: every element is an empty
        # sum, i.e. zero (``torch.empty`` above is not zeroed).
        return torch.zeros(oshape, dtype=dtype, device=grad_output.device)

    tile = min(triton.next_power_of_2(fsize), _MAX_LEN)
    lanes = max(min(_MAX_BLOCK // tile, triton.next_power_of_2(n_out)), 1)
    # Both partials use the widest input precision (at least fp32) through
    # reduction. Only the final store casts to the individual operand dtype.
    acc64 = torch.float64 in (grad_output.dtype, self_t.dtype, other.dtype)

    grid = (triton.cdiv(n_out, lanes),)
    with torch_device_fn.device(grad_output.device):
        _xlogy_bwd_kernel[grid](
            grad_output,
            self_t,
            other,
            out,
            n_out,
            oshape,
            tuple(out.stride()),
            tuple(gstep),
            tuple(sstep),
            tuple(pstep),
            tuple(fcount),
            tuple(order),
            fsize,
            GRAD_SELF=1 if grad_self else 0,
            PDIM=len(oshape),
            ODIM=len(out_shape),
            LEAD=lead,
            ACC64=acc64,
            LEN=tile,
            LANES=lanes,
            num_warps=4,
        )
    return out


def xlogy_backward(
    grad_output: torch.Tensor, self: torch.Tensor, other: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gradients of ``torch.xlogy(self, other)``.

    Args:
        grad_output: upstream gradient, of the broadcast output shape.
        self: the first operand.
        other: the second operand (the one inside ``log``).

    Returns:
        ``(grad_self, grad_other)``. Each is in its own operand's shape, and
        each in its own operand's dtype -- mixing dtypes is supported and is
        matched to ATen rather than promoted to one common type.
    """
    logger.debug("GEMS_ENFLAME_GCU400 XLOGY_BACKWARD")
    # ``xlogy``'s schema has no ``abc`` annotation on ``self``/``other``, so
    # autograd always supplies the upstream gradient at the *broadcast* shape;
    # anything else means the caller passed the wrong tensor.
    try:
        out_shape = tuple(
            torch.broadcast_shapes(
                tuple(grad_output.shape), tuple(self.shape), tuple(other.shape)
            )
        )
    except RuntimeError as exc:
        raise ValueError(
            f"xlogy_backward: shapes {tuple(self.shape)} and {tuple(other.shape)} "
            f"are not broadcastable: {exc}"
        ) from exc
    if out_shape != tuple(grad_output.shape):
        raise ValueError(
            f"xlogy_backward: the upstream gradient of shape "
            f"{tuple(grad_output.shape)} must already have the broadcast shape "
            f"{out_shape}"
        )

    grad_self = _operand_grad(
        grad_output, self, other, tuple(self.shape), grad_self=True
    )
    grad_other = _operand_grad(
        grad_output, self, other, tuple(other.shape), grad_self=False
    )
    return grad_self, grad_other
