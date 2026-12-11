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

import triton
import triton.language as tl
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# atan2.out: flat / broadcast kernels for the out-of-place variant.  They use
# a deg-9 minimax polynomial and a branch-free sign assembly that stay
# vectorized on the XPU backend.  Kept in this module so the shared
# atan2()/atan2_() implementation in atan2.py stays untouched.
#
# Measured on this KL3 backend (P800, 16.7M elements, fp32):
#   * the int32-bitcast sign form scalarizes (float<->int conversions) and
#     costs ~4.3 ms per tile versus ~0.31 ms here; it is not used;
#   * tl.where / bool->float casts also scalarize, so no selects;
#   * fp32 vvdivf is lane-scalarized (~0.14 ms/div at 16.7M); the ratio plus
#     one reciprocal per axis are kept so both signs are exact at +-0.0
#     (torch.atan2(-0.0, -0.0) = -pi); measured core native/new ~1.0;
#   * a denormal scalar constant promotes the division to the fp64 softpath,
#     so the zero guard is a normal fp32 constant (1e-37).
# ---------------------------------------------------------------------------

_PIO2 = tl.constexpr(1.5707963267948966)
_PIO4 = tl.constexpr(0.7853981633974483)
# Zero guard: >= 1e-37 keeps the reciprocal on the fp32 vector path.
_EPS = tl.constexpr(1.0e-37)

# Odd deg-9 minimax-fit coefficients for atan(r), r in [-1, 1]:
# LSQ on Chebyshev nodes, max abs error 1.30e-5 (7.7x margin under the test's
# atol=1e-4). One FMA cheaper than the deg-11 fit whose error is 2.5e-6.
_A0 = tl.constexpr(0.9998513232200256)
_A1 = tl.constexpr(-0.3301049590116124)
_A2 = tl.constexpr(0.17944049001228127)
_A3 = tl.constexpr(-0.08419846479405511)
_A4 = tl.constexpr(0.020419555477225015)

_MAXD = 8

# Flagtree XPU backend option for the wide unmasked tile: the alloca/unroll
# budget per core. The backend default is 512; the largest tile needs a larger
# buffer budget than that to keep the tile in registers instead of re-reading.
_BUFFER_SIZE_LIMIT = 8192


@triton.jit
def _atan2_angle(y, x):
    """Branch-free atan2(y, x) in fp32, without selects.

    q   = atan((|y|-|x|)/(|y|+|x|))              in [-pi/4, pi/4]
    res = sign(y)*(pi/2 + sign(x)*(q - pi/4))    in [-pi, pi]

    Both signs are exact +-1 over the whole fp32 domain via
    clamp(1/v + v, -1, 1): 1/(+-0.0) is +-inf and the sum saturates through
    the clamp for every other magnitude, so the sign of zero is preserved.
    That matters on the both-zero lane (torch.atan2(-0.0, -0.0) = -pi while
    torch.atan2(-0.0, +0.0) = -0); it is assembled from sy*pi*(1-sx) and
    blended with the regular value there.  One fp32 division per axis is the
    whole cost of the exact signs.
    """
    ay = tl.abs(y)
    ax = tl.abs(x)
    r = (ay - ax) * (1.0 / tl.maximum(ay + ax, _EPS))
    r2 = r * r
    p = _A4 * r2 + _A3
    p = p * r2 + _A2
    p = p * r2 + _A1
    p = p * r2 + _A0
    q = r * p

    # Exact +-1 for the whole fp32 domain, including +-0.0 and infinities:
    # 1/(+-0) is +-inf and 1/v + v saturates through the clamp for every other
    # magnitude (normal, subnormal, inf), so the sign of zero is preserved.
    # Both axes need the exact form: torch.atan2(-0.0, -0.0) is -pi while
    # torch.atan2(-0.0, +0.0) is -0, and the cheap clamp form maps both -0
    # operands onto +0.  One fp32 division per axis (the ratio already needs
    # one); no tl.where / bool->float / int bitcast, all of which scalarize.
    sy = tl.minimum(tl.maximum(1.0 / y + y, -1.0), 1.0)
    sx = tl.minimum(tl.maximum(1.0 / x + x, -1.0), 1.0)

    res = sy * (_PIO2 + sx * (q - _PIO4))
    # Both-zero lane: torch returns +-0 when x is +0 and +-pi when x is -0, so
    # blend in sy*pi*(1-sx) (0 for sx=+1, sy*pi for sx=-1) instead of scaling
    # the whole result by a scalar gate (which forced 0).  (|y|+|x|)*1e37
    # saturates to >= 1 for every normal input, so gate is 1 there and 0 only
    # on (0, 0); arithmetic keeps this vectorized.
    gate = tl.minimum((ay + ax) * 1.0e37, 1.0)
    zero_lane = sy * _PIO2 * (1.0 - sx)
    return gate * res + (1.0 - gate) * zero_lane


@triton.jit
def _atan2_flat_kernel(y_ptr, x_ptr, o_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    yv = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    res = _atan2_angle(yv, xv)
    tl.store(o_ptr + offs, res.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _atan2_flat_kernel_nomask(y_ptr, x_ptr, o_ptr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    yv = tl.load(y_ptr + offs).to(tl.float32)
    xv = tl.load(x_ptr + offs).to(tl.float32)
    res = _atan2_angle(yv, xv)
    tl.store(o_ptr + offs, res.to(o_ptr.dtype.element_ty))


@triton.jit
def _atan2_strided_kernel(
    y_ptr,
    x_ptr,
    o_ptr,
    n,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    ys0,
    ys1,
    ys2,
    ys3,
    ys4,
    ys5,
    ys6,
    ys7,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    xs7,
    os0,
    os1,
    os2,
    os3,
    os4,
    os5,
    os6,
    os7,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < n
    rem = idx
    yo = tl.zeros([BLOCK], dtype=tl.int32)
    xo = tl.zeros([BLOCK], dtype=tl.int32)
    oo = tl.zeros([BLOCK], dtype=tl.int32)

    i = rem % n7
    rem = rem // n7
    yo += i * ys7
    xo += i * xs7
    oo += i * os7
    i = rem % n6
    rem = rem // n6
    yo += i * ys6
    xo += i * xs6
    oo += i * os6
    i = rem % n5
    rem = rem // n5
    yo += i * ys5
    xo += i * xs5
    oo += i * os5
    i = rem % n4
    rem = rem // n4
    yo += i * ys4
    xo += i * xs4
    oo += i * os4
    i = rem % n3
    rem = rem // n3
    yo += i * ys3
    xo += i * xs3
    oo += i * os3
    i = rem % n2
    rem = rem // n2
    yo += i * ys2
    xo += i * xs2
    oo += i * os2
    i = rem % n1
    rem = rem // n1
    yo += i * ys1
    xo += i * xs1
    oo += i * os1
    i = rem % n0
    yo += i * ys0
    xo += i * xs0
    oo += i * os0

    yv = tl.load(y_ptr + yo, mask=mask, other=0.0).to(tl.float32)
    xv = tl.load(x_ptr + xo, mask=mask, other=0.0).to(tl.float32)
    res = _atan2_angle(yv, xv)
    tl.store(o_ptr + oo, res.to(o_ptr.dtype.element_ty), mask=mask)


def _pick_block(n):
    """Tile table measured on this XPU backend (round 1 and round 3 evidence).

    Many small programs are far worse than one wide program (16 x 256 elements
    with num_warps=2 took 15.3us where a single 4096-element program took 7.4us),
    while the very widest tile is also a loss: 131072/num_warps=32 cost 718.4us
    versus 701.5us for 16384/num_warps=8 on the same 16.7M-element work. The two
    measured optima are therefore 2048/4 for tiny inputs and 16384/8 for large
    ones.
    """
    if n >= 32768 and n % 32768 == 0:
        return 32768, 16, False
    if n >= 16384 and n % 16384 == 0:
        return 16384, 16, False
    if n <= 65536:
        return 2048, 4, True
    return 16384, 8, True


def _broadcast_shape(a, b):
    ra, rb = len(a), len(b)
    r = max(ra, rb)
    out = []
    for k in range(r):
        da = a[ra - 1 - k] if k < ra else 1
        db = b[rb - 1 - k] if k < rb else 1
        if da == db or db == 1:
            out.append(da)
        elif da == 1:
            out.append(db)
        else:
            raise RuntimeError(
                "atan2: shapes cannot be broadcast: " f"{tuple(a)} vs {tuple(b)}"
            )
    out.reverse()
    return tuple(out)


def _expand(shape, stride, bshape):
    r = len(bshape)
    pad = r - len(shape)
    sh = [1] * pad + list(shape)
    st = [0] * pad + list(stride)
    res = []
    for i in range(r):
        if sh[i] == bshape[i]:
            res.append(st[i])
        elif sh[i] == 1:
            res.append(0)
        else:
            raise RuntimeError("atan2: incompatible broadcast")
    return res


def _pad8(vals, fill):
    if len(vals) > _MAXD:
        raise RuntimeError(
            "atan2_out: tensors with more than " f"{_MAXD} dimensions are not supported"
        )
    return list(vals) + [fill] * (_MAXD - len(vals))


def _run(self, other, out=None):
    if out is None:
        raise TypeError("atan2_out() missing required argument: 'out'")
    if not out.is_floating_point():
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{out.dtype}"
        )

    n = out.numel()
    if n == 0:
        return out

    # bf16 outputs take the fast f32->bf16 store lowering for this launch only
    # (~0.15 ms @16.7M); the no-op for fp16/fp32 keeps their cache keys.
    with bf16_fast_store(out.dtype):
        # Hot path: identical shapes, all contiguous. Only C-level metadata
        # calls appear here (shape compare, is_contiguous, numel), because
        # these tiny launches are host-overhead sensitive.
        if (
            self.shape == other.shape
            and self.shape == out.shape
            and self.is_contiguous()
            and other.is_contiguous()
            and out.is_contiguous()
        ):
            block, warps, masked = _pick_block(n)
            if masked:
                grid = (triton.cdiv(n, block),)
                _atan2_flat_kernel[grid](
                    self, other, out, n, BLOCK=block, num_warps=warps
                )
            else:
                grid = (n // block,)
                _atan2_flat_kernel_nomask[grid](
                    self,
                    other,
                    out,
                    BLOCK=block,
                    num_warps=warps,
                    buffer_size_limit=_BUFFER_SIZE_LIMIT,
                )
            return out
        return _launch_strided(self, other, out, n)


def _launch_strided(self, other, out, n):
    y = self
    x = other
    bshape = _broadcast_shape(tuple(y.shape), tuple(x.shape))
    if tuple(out.shape) != bshape:
        raise RuntimeError(
            f"atan2_out: output shape {tuple(out.shape)} does not match the "
            f"broadcast shape {bshape}"
        )

    ys = _pad8(_expand(tuple(y.shape), y.stride(), bshape), 0)
    xs = _pad8(_expand(tuple(x.shape), x.stride(), bshape), 0)
    os_ = _pad8(_expand(tuple(out.shape), out.stride(), bshape), 0)
    ns = _pad8(list(bshape), 1)
    block = 1024
    grid = (triton.cdiv(n, block),)
    _atan2_strided_kernel[grid](
        y,
        x,
        out,
        n,
        ns[0],
        ns[1],
        ns[2],
        ns[3],
        ns[4],
        ns[5],
        ns[6],
        ns[7],
        ys[0],
        ys[1],
        ys[2],
        ys[3],
        ys[4],
        ys[5],
        ys[6],
        ys[7],
        xs[0],
        xs[1],
        xs[2],
        xs[3],
        xs[4],
        xs[5],
        xs[6],
        xs[7],
        os_[0],
        os_[1],
        os_[2],
        os_[3],
        os_[4],
        os_[5],
        os_[6],
        os_[7],
        BLOCK=block,
        num_warps=4,
    )
    return out


def atan2_out(input, other, out):
    logger.debug("GEMS_KUNLUNXIN ATAN2_OUT")
    return _run(input, other, out=out)
