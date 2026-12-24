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

from flag_gems.ops.renorm_ import renorm_ as default_renorm_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}

# runtime integer args excluded from divisibility/equal-to-1 specialization so
# that many shapes do not each produce a new compiled variant.
_NS = ["M", "R", "S_D", "T0", "T1", "T2", "T3", "S1", "S2", "S3"]

# mode encodings shared between host and kernel (kernel uses literals only)
_M_P1 = 0
_M_P2 = 1
_M_GEN = 2
_M_MAX = 3

_DTYPE_NAMES = {
    torch.int8: "Char",
    torch.uint8: "Byte",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.bool: "Bool",
}


@triton.jit
def _plane_off(jj, T0, T1, T2, T3, S1, S2, S3, NB: tl.constexpr):
    if NB == 1:
        o = jj * T0
    elif NB == 2:
        o = (jj // S1) * T0 + (jj % S1) * T1
    elif NB == 3:
        o = (jj // (S1 * S2)) * T0 + ((jj // S2) % S1) * T1 + (jj % S2) * T2
    else:
        o = (
            (jj // (S1 * S2 * S3)) * T0
            + ((jj // (S2 * S3)) % S1) * T1
            + ((jj // S3) % S2) * T2
            + (jj % S3) * T3
        )
    return o


@libentry()
@triton.jit(do_not_specialize=_NS)
def _renorm_kernel(
    x_ptr,
    M,
    R,
    S_D,
    MAXNORM,
    P,
    T0,
    T1,
    T2,
    T3,
    S1,
    S2,
    S3,
    MODE: tl.constexpr,
    NB: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    VEC_I: tl.constexpr,
    EXACT: tl.constexpr,
    F64: tl.constexpr,
):
    pid = tl.program_id(0)
    ii = tl.arange(0, BI)
    jj0 = tl.arange(0, BJ)

    i = pid * BI + ii
    di = i * S_D
    if EXACT:
        # literal unit stride plus a scalar program base keeps the last tile
        # axis provably contiguous, which is what enables vectorised access
        ibase = x_ptr + pid * BI
    else:
        ibase = x_ptr

    # output-vectorised orientation keeps the full tile and reduces it once,
    # the hyperplane-vectorised orientation folds each chunk immediately
    if F64:
        if VEC_I:
            acc = tl.zeros([BJ, BI], dtype=tl.float64)
        else:
            acc = tl.zeros([BI], dtype=tl.float64)
    else:
        if VEC_I:
            acc = tl.zeros([BJ, BI], dtype=tl.float32)
        else:
            acc = tl.zeros([BI], dtype=tl.float32)

    for jb in range(0, M, BJ):
        jj = jb + jj0
        off = _plane_off(jj, T0, T1, T2, T3, S1, S2, S3, NB)
        if VEC_I:
            if EXACT:
                ptrs = ibase + off[:, None] + ii[None, :]
                if F64:
                    xv = tl.load(ptrs).to(tl.float64)
                else:
                    xv = tl.load(ptrs).to(tl.float32)
            else:
                ptrs = x_ptr + off[:, None] + di[None, :]
                m = (jj < M)[:, None] & (i < R)[None, :]
                if F64:
                    xv = tl.load(ptrs, mask=m, other=0.0).to(tl.float64)
                else:
                    xv = tl.load(ptrs, mask=m, other=0.0).to(tl.float32)
        else:
            ptrs = x_ptr + di[:, None] + off[None, :]
            m = (i < R)[:, None] & (jj < M)[None, :]
            if F64:
                xv = tl.load(ptrs, mask=m, other=0.0).to(tl.float64)
            else:
                xv = tl.load(ptrs, mask=m, other=0.0).to(tl.float32)
        if MODE == 3 or MODE == 0:
            val = tl.abs(xv)
        elif MODE == 1:
            val = xv * xv
        else:
            val = tl.math.exp2(P * tl.math.log2(tl.abs(xv)))
        if VEC_I:
            if not EXACT:
                val = tl.where(m, val, 0.0)
            if MODE == 3:
                acc = tl.maximum(acc, val)
            else:
                acc += val
        else:
            val = tl.where(m, val, 0.0)
            if MODE == 3:
                acc = tl.maximum(acc, tl.max(val, axis=1))
            else:
                acc += tl.sum(val, axis=1)

    if VEC_I:
        n = tl.max(acc, axis=0) if MODE == 3 else tl.sum(acc, axis=0)
    else:
        n = acc
    if MODE == 1:
        n = tl.sqrt(n)
    elif MODE == 2:
        n = tl.math.exp2(tl.math.log2(n) / P)

    if EXACT:
        keep = n > MAXNORM
    else:
        keep = (n > MAXNORM) & (i < R)
    if tl.max(keep.to(tl.int32)) > 0:
        scale = tl.where(keep, MAXNORM / n, 1.0)
        for jb in range(0, M, BJ):
            jj = jb + jj0
            off = _plane_off(jj, T0, T1, T2, T3, S1, S2, S3, NB)
            if VEC_I:
                if EXACT:
                    ptrs = ibase + off[:, None] + ii[None, :]
                    xv = tl.load(ptrs)
                    sc = scale[None, :]
                else:
                    ptrs = x_ptr + off[:, None] + di[None, :]
                    mk = (jj < M)[:, None] & (i < R)[None, :]
                    xv = tl.load(ptrs, mask=mk, other=0.0)
                    sc = scale[None, :]
            else:
                ptrs = x_ptr + di[:, None] + off[None, :]
                mk = (i < R)[:, None] & (jj < M)[None, :]
                xv = tl.load(ptrs, mask=mk, other=0.0)
                sc = scale[:, None]
            if F64:
                y = xv.to(tl.float64) * sc
            else:
                y = xv.to(tl.float32) * sc
            if EXACT:
                tl.store(ptrs, y.to(x_ptr.dtype.element_ty))
            else:
                tl.store(ptrs, y.to(x_ptr.dtype.element_ty), mask=mk)


def _next_pow2(n):
    p = 1
    while p < n:
        p <<= 1
    return p


def _to_float(v):
    if isinstance(v, torch.Tensor):
        return float(v.item())
    return float(v)


def _specialized_renorm_(self, p, dim, maxnorm):
    try:
        pv = _to_float(p)
    except TypeError:
        raise RuntimeError("renorm: non-positive-norm not supported")
    if not (pv > 0.0):
        raise RuntimeError("renorm: non-positive-norm not supported")

    mn = _to_float(maxnorm)
    if not (mn >= 0.0):
        raise RuntimeError("renorm: expected maxnorm to be >= 0 but got {}".format(mn))

    ndim = self.dim()
    if ndim < 2:
        raise RuntimeError(
            "renorm: input needs at least 2 dimensions, got {} dimensions".format(ndim)
        )

    d = int(dim)
    if d < 0:
        d += ndim
    if d < 0 or d >= ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                -ndim, ndim - 1, dim
            )
        )

    if not self.is_floating_point():
        if self.is_complex():
            raise TypeError(
                "float() argument must be a string or a real number, not 'complex'"
            )
        raise RuntimeError(
            "linalg.vector_norm: Expected a floating point or complex tensor as "
            "input. Got {}".format(_DTYPE_NAMES.get(self.dtype, str(self.dtype)))
        )

    numel = self.numel()
    if numel == 0:
        return self

    if pv == float("inf"):
        mode = _M_MAX
        pexp = 1.0
    elif pv == 1.0:
        mode = _M_P1
        pexp = 1.0
    elif pv == 2.0:
        mode = _M_P2
        pexp = 2.0
    else:
        mode = _M_GEN
        pexp = pv

    sizes = self.shape
    strides = self.stride()
    R = sizes[d]
    M = numel // R
    s_d = strides[d]

    # collapse the non-reduced dimensions into dense uniform-stride blocks
    blocks = []
    for k in range(ndim):
        if k == d:
            continue
        s = sizes[k]
        t = strides[k]
        if blocks and blocks[-1][1] == s * t:
            # inner dim is contiguous with the outer one: keep the inner stride
            blocks[-1] = (blocks[-1][0] * s, t)
        else:
            blocks.append((s, t))
    nb = len(blocks)
    if nb > 4:
        return default_renorm_(self, p, dim, maxnorm)

    T = [b[1] for b in blocks] + [1, 1, 1, 1]
    S = [b[0] for b in blocks] + [1, 1, 1, 1]

    # vectorise whichever tile axis is more contiguous
    vec_i = s_d <= blocks[-1][1]
    if vec_i:
        # aim at ~256 programs so the widest shapes keep enough warps in
        # flight to cover memory latency; each row stays >= 32 B and aligned.
        bi = 16
        while bi < 128 and (R + bi - 1) // bi > 256:
            bi *= 2
        bj = _next_pow2(M)
        lim = max(16, 4096 // bi)
        if bj > lim:
            bj = lim
        exact = s_d == 1 and R % bi == 0 and M % bj == 0
    else:
        bj = min(_next_pow2(M), 256)
        bi = min(_next_pow2(R), max(1, 2048 // bj))
        exact = False

    nw = (bi * bj) // 256
    if nw < 1:
        nw = 1
    elif nw > 8:
        nw = 8

    _renorm_kernel[((R + bi - 1) // bi,)](
        self,
        M,
        R,
        s_d,
        mn,
        pexp,
        T[0],
        T[1],
        T[2],
        T[3],
        S[1],
        S[2],
        S[3],
        MODE=mode,
        NB=nb,
        BI=bi,
        BJ=bj,
        VEC_I=vec_i,
        EXACT=exact,
        F64=False,
        num_warps=nw,
    )
    return self


def renorm_(self, p, dim, maxnorm):
    logger.debug("GEMS_MTHREADS RENORM_")
    if (
        self.device.type != "musa"
        or self.dtype not in _SUPPORTED_DTYPES
        or self.numel() == 0
        or any(
            size > 1 and stride == 0 for size, stride in zip(self.shape, self.stride())
        )
    ):
        return default_renorm_(self, p, dim, maxnorm)
    with torch_device_fn.device(self.device):
        return _specialized_renorm_(self, p, dim, maxnorm)
