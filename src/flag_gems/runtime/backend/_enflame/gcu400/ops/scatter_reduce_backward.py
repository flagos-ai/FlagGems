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
"""GCU400 override for the scatter_reduce backward VJP entry."""

import importlib
import logging

import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_generic = importlib.import_module("flag_gems.ops.scatter_reduce")


@triton.jit
def _gcu_reduce_small_rows(
    G,
    X,
    I,
    S,
    R,
    DX,
    DS,
    D: tl.constexpr,
    K: tl.constexpr,
    XS0: tl.constexpr,
    XS1: tl.constexpr,
    IS0: tl.constexpr,
    IS1: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    RS0: tl.constexpr,
    RS1: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE: tl.constexpr,
    BD: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BD)
    k = tl.arange(0, BK)
    idx = tl.load(I + row * IS0 + k * IS1, k < K, other=0).to(tl.int32)
    valid = (k < K) & (idx >= 0) & (idx < D)
    idx = tl.where(valid, idx, 0)
    count = tl.histogram(idx, BD, mask=valid)
    dtype: tl.constexpr = tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    g = tl.load(G + row * D + d, d < D, other=0).to(dtype)
    x = tl.load(X + row * XS0 + d * XS1, d < D, other=0).to(dtype)
    result = tl.load(R + row * RS0 + d * RS1, d < D, other=0).to(dtype)
    src = tl.load(S + row * SS0 + k * SS1, k < K, other=0).to(dtype)
    # gcu400 only lowers tl.gather for a single warp, so the destination
    # values at each source position are loaded directly instead.
    g_src = tl.load(G + row * D + idx, valid, other=0).to(dtype)
    x_src = tl.load(X + row * XS0 + idx * XS1, valid, other=0).to(dtype)
    result_src = tl.load(R + row * RS0 + idx * RS1, valid, other=0).to(dtype)
    same_dest = valid[None, :] & (idx[None, :] == idx[:, None])
    if REDUCE == "mean":
        distributed = (
            (g / tl.maximum(count + INCLUDE, 1)).to(X.dtype.element_ty).to(dtype)
        )
        dx = distributed
        count_src = tl.sum(same_dest.to(tl.int32), axis=1)
        ds = (
            (g_src / tl.maximum(count_src + INCLUDE, 1))
            .to(X.dtype.element_ty)
            .to(dtype)
        )
    else:
        winners = tl.histogram(idx, BD, mask=valid & (src == result_src))
        distributed = (
            (g / (winners + (x == result).to(tl.int32)))
            .to(X.dtype.element_ty)
            .to(dtype)
        )
        dx = ((x == result).to(dtype) * distributed).to(X.dtype.element_ty).to(dtype)
        winners_src = tl.sum(
            (same_dest & (src[None, :] == result_src[None, :])).to(tl.int32), axis=1
        )
        distributed_src = (
            (g_src / (winners_src + (x_src == result_src).to(tl.int32)))
            .to(X.dtype.element_ty)
            .to(dtype)
        )
        ds = (src == result_src).to(dtype) * distributed_src
    if not INCLUDE:
        dx = tl.where(count > 0, 0, dx)
    tl.store(DX + row * D + d, dx, d < D)
    tl.store(DS + row * K + k, tl.where(valid, ds, 0), k < K)


def scatter_reduce_backward(
    grad_output, self, dim, index, src, reduce, include_self, result
):
    logger.debug("GEMS_ENFLAME_GCU400 SCATTER_REDUCE_BACKWARD")
    if _generic.scalar_scatter_layout(grad_output, self, index, src):
        if index.ndim == 0 and src.ndim == 1:
            raise RuntimeError(
                "scatter backward requires compatible index and src shapes"
            )
        values = scatter_reduce_backward(
            *(_generic.scalar_to_vector(t) for t in (grad_output, self)),
            dim,
            _generic.scalar_to_vector(index),
            _generic.scalar_to_vector(src),
            reduce,
            include_self,
            _generic.scalar_to_vector(result),
        )
        return tuple(
            (
                _generic.restore_scalar_layout(t, ref)
                for (t, ref) in zip(values, (self, src))
            )
        )
    return _generic.scatter_reduction(
        grad_output, self, dim, index, src, reduce, include_self, result
    )


__all__ = ["scatter_reduce_backward"]
