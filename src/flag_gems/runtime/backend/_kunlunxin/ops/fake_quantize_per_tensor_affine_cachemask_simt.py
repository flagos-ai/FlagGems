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

"""Kunlunxin (XPU) SIMT implementation of
``fake_quantize_per_tensor_affine_cachemask`` and its ``.out`` overload.

Numerics follow aten:

    inv  = float32(1.0 / float32(scale))     (fp32 reciprocal, as aten does)
    y    = float32(x) * inv
    q    = rint_half_to_even(y) + zero_point
    mask = (q >= quant_min) & (q <= quant_max)
    qc   = fmin(fmax(q, quant_min), quant_max)      # fmin/fmax ignore NaN
    out  = (qc - zero_point) * float32(scale)

Three deltas against the generic implementation:

* ``fmin``/``fmax`` ignore NaN, so a NaN ``q`` clamps to ``quant_min`` (its
  ``out`` is ``(quant_min - zero_point) * scale``) and +-inf clamp to
  ``quant_max``/``quant_min``. The generic kernel zeroes every non-finite
  output instead, which mismatches aten for +-inf and NaN.
* Non-finite values are classified from the fp32 bit pattern (``y != y`` /
  ``|y| == inf`` lower to unordered ``fcmp uno`` here, and each such vector
  compare costs ~300-400us per core).
* The clamp and the range test are evaluated in the **int32 domain**. This is
  not cosmetic: a ``tl.minimum``/``tl.maximum`` on fp32 feeding a 1-byte store
  makes the backend scalarize the whole loop body, measured at 0.25 ns/element
  against 0.078 for the integer form on 7.86M elements (1979us -> 616us). The
  integer clamp is exact because ``q`` is integral, and the two places where
  ``float->int32`` is undefined (NaN, +-inf) are repaired by explicit selects
  from the bit classifier. ``libdevice.rint`` is *slower* than the magic-number
  chain here (1437us vs 616us), so the chain stays.
* The mask output is handed to the kernel as a **uint8 view** of the bool
  tensor. A ``torch.bool`` argument is typed as ``i1`` by Triton and an i1
  store scalarizes the loop body: the identical launch costs 6296us with the
  bool tensor against 403us with ``out1.view(torch.uint8)`` on 4.19M fp16
  elements (15.6x).

Only the contiguous path is implemented here; strided inputs / strided ``out``
views are handed back to the generic strided kernel.

Large tensors are handed to the **SIMD payload** that the sibling
``_fake_quantize_per_tensor_affine_cachemask_tensor_qparams`` already ships
(``payload/obj/gems_quantize_{f32,f16,bf16}.o``, a hand-written xpu3 kernel).
That payload computes exactly this operator when ``fake_quant_enabled == 1``:
quantize + cachemask with packed byte mask stores. Measured bit-identical to
the kernel below on every dtype / shape / boundary value tested, and 6-9x
faster from 1M elements up (2048^2 fp16: 56us against 367us; 8192^2: 653us
against 5635us). Below ~128K elements its ~20us fixed launch cost loses to the
SIMT kernel, so small tensors stay on the kernel above.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.fake_quantize_per_tensor_affine_cachemask import (  # noqa: F401
    _QTYPE_NAMES,
    _SUPPORTED_DTYPES,
    _grid,
    _pick_block,
    _pick_warps,
    _resolve_out,
    _split_scale,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:  # the payload needs the `tle` raw dialect + the prebuilt objects in-tree
    import importlib

    _tq = importlib.import_module(
        "flag_gems.runtime.backend._kunlunxin.ops."
        "_fake_quantize_per_tensor_affine_cachemask_tensor_qparams"
    )
    _HAS_PAYLOAD = _tq._HAS_TLE_RAW
except Exception:  # pragma: no cover - payload channel not available
    _tq = None
    _HAS_PAYLOAD = False

logger = logging.getLogger(__name__)

_MAGIC_C = tl.constexpr(8388608.0)
_EXP_MASK = tl.constexpr(0x7F800000)
_MAN_MASK = tl.constexpr(0x007FFFFF)


class _GenericNeeded(Exception):
    pass


# The SIMD payload costs ~20us per launch whatever the size (12 programs x 32
# warps, whole tensor strided), so it only pays off above this many elements.
# Measured fp16 crossovers: 98304 elements 23.1us payload against 14.4us SIMT,
# 262144 23.7 against 31.0, 524288 24.1 against 54.5.
_PAYLOAD_MIN = 1 << 17
_PAYLOAD_PROGRAMS = 12
_PAYLOAD_WARPS = 32
_QPARAM_CACHE = {}


def _payload_programs(n):
    """Program count for the payload: cost is ~19us fixed + n/(NP*8 Gelem/s).

    The sweep on card 5 (fp16, ``/tmp/fq74.py``) gives the best NP as
    262144 -> 2 (21.5us against 24.4 at 12), 524288 -> 4 (22.2/24.5),
    1048576 -> 8 (23.6/25.1), >= 4M -> 12 (unchanged: 56.0 / 177.7).  Keep to
    powers of two so only four NP specialisations get compiled.
    """
    if n <= 1 << 18:
        return 2
    if n <= 1 << 19:
        return 4
    if n <= 1 << 20:
        return 8
    return _PAYLOAD_PROGRAMS


def _payload_qparams(scale_f, zp, device):
    """1-element device tensors the payload reads its qparams from."""
    key = (scale_f, zp, device.index)
    hit = _QPARAM_CACHE.get(key)
    if hit is None:
        if len(_QPARAM_CACHE) >= 32:  # bounded: scales are few in practice
            _QPARAM_CACHE.clear()
        with torch_device_fn.device(device):
            hit = (
                torch.tensor(scale_f, dtype=torch.float32, device=device),
                torch.tensor(int(zp), dtype=torch.int32, device=device),
                torch.tensor(1, dtype=torch.int32, device=device),
            )
        _QPARAM_CACHE[key] = hit
    return hit


def _payload_ok(x, o0, o1, n):
    if not _HAS_PAYLOAD or n < _PAYLOAD_MIN or o1.dtype != torch.bool:
        return False
    # The payload does packed (>=16B) vector accesses from a flat base pointer.
    return (x.data_ptr() | o0.data_ptr() | o1.data_ptr()) % 16 == 0


@libentry()
@triton.jit(do_not_specialize=["n", "gx", "zp", "qmin", "qmax", "qminf", "qmaxf"])
def _fq_cachemask_simt_kernel(
    x_ptr,
    y_ptr,
    m_ptr,
    n,
    gx,
    scale,
    inv_scale,
    zp,
    qmin,
    qmax,
    qminf,
    qmaxf,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0) + tl.program_id(1) * gx
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    act = offs < n
    sf = scale
    v = tl.load(x_ptr + offs, mask=act, other=0.0).to(tl.float32)
    y = v * inv_scale

    # Round half to even on |y| (the fused chain this backend emits is not
    # ties-to-even for negative operands), then restore the sign.
    ap = tl.abs(y)
    r = (ap + _MAGIC_C) - _MAGIC_C
    r = tl.where(y < 0.0, -r, r)
    q = r + zp

    # NaN / inf classification straight from the fp32 bits: integer compares
    # only, no unordered fp compare.
    bits = y.to(tl.int32, bitcast=True)
    exp_all = (bits & _EXP_MASK) == _EXP_MASK
    is_nan = exp_all & ((bits & _MAN_MASK) != 0)

    # Clamp and range test in int32 (see the module docstring: the fp32
    # min/max form scalarizes the loop body once a 1-byte store is involved).
    qi = q.to(tl.int32)
    qc_i = tl.minimum(tl.maximum(qi, qmin), qmax)
    inr = (qc_i == qi) & (exp_all == 0)

    # float->int32 is undefined for NaN/+-inf, so those lanes are repaired here:
    # +inf clamps to quant_max, -inf to quant_min, NaN to min(quant_min,
    # quant_max) == quant_min because quant_min <= quant_max.
    qc = tl.where(exp_all, tl.where(bits < 0, qminf, qmaxf), qc_i.to(tl.float32))
    qc = tl.where(is_nan, qminf, qc)

    o = (qc - zp) * sf
    tl.store(y_ptr + offs, o.to(y_ptr.dtype.element_ty), mask=act)
    tl.store(m_ptr + offs, inr.to(tl.uint8), mask=act)


def _generic(name):
    import importlib

    g = importlib.import_module(
        "flag_gems.ops.fake_quantize_per_tensor_affine_cachemask"
    )
    return getattr(g, name)


def _validate(x, qmin, qmax, zp):
    if qmin > qmax:
        raise RuntimeError("quant_min must be less than or equal to quant_max")
    if zp < qmin or zp > qmax:
        raise RuntimeError("zero_point must be between quant_min and quant_max")
    if x.dtype not in _SUPPORTED_DTYPES:
        raise NotImplementedError(
            '"fake_quantize_tensor_cachemask_kernel_type_handling" '
            "not implemented for '%s'" % _QTYPE_NAMES.get(x.dtype, x.dtype)
        )


def _run(x, scale, zero_point, quant_min, quant_max, out0=None, out1=None):
    qmin = int(quant_min)
    qmax = int(quant_max)
    zp = int(zero_point)
    _validate(x, qmin, qmax, zp)
    o0, o1 = _resolve_out(x, out0, out1)

    n = x.numel()
    if n == 0:
        return o0, o1
    if not (x.is_contiguous() and o0.is_contiguous() and o1.is_contiguous()):
        raise _GenericNeeded

    # The mask is stored as raw bytes: hand the kernel a uint8 view of the bool
    # output. Passing the torch.bool tensor itself makes Triton type the pointer
    # as i1, and an i1 store scalarizes the whole loop body (measured 6296us
    # against 403us for the identical launch at 4.19M fp16 elements).
    try:
        m_view = o1.view(torch.uint8) if o1.dtype == torch.bool else o1
    except RuntimeError:  # non-viewable layout
        raise _GenericNeeded

    scale_f, inv_scale = _split_scale(scale)

    if _payload_ok(x, o0, o1, n):
        s_t, z_t, e_t = _payload_qparams(scale_f, zp, x.device)
        dtype_id = (
            0 if x.dtype == torch.float32 else (1 if x.dtype == torch.float16 else 2)
        )
        np_ = _payload_programs(n)
        with torch_device_fn.device(x.device):
            _tq._simd_kernel[(np_, 1, 1)](
                x,
                s_t,
                z_t,
                e_t,
                o0,
                o1,
                n,
                QMIN=qmin,
                QMAX=qmax,
                NP=np_,
                DTYPE=dtype_id,
                num_warps=_PAYLOAD_WARPS,
                enable_fp_fusion=False,
            )
        return o0, o1

    # Tile width for the SIMT path. Measured (fp16, uint8 mask, n = elements,
    # time in us) -> best block: 16 -> 1024 (1 program, 5.9); 4096 -> 1024
    # (6.4, against 9.1 at 4096 where one program cannot fill the chip);
    # 32768 -> 4096 (9.3, against 15.7 at 1024 and 13.1 at 8192 -- the
    # per-program prologue costs ~0.3us, so 32 programs is far too many here);
    # 98304 -> 8192 (13.5, against 14.4 at 4096); 131072 -> 4096/8192 (18.8 /
    # 21.8). Large tensors take the payload instead (see _PAYLOAD_MIN).
    if n <= 8192:
        block = 1024
    elif n <= 65536:
        block = 4096
    else:
        block = min(16384, max(4096, triton.next_power_of_2(n) // 16))
    grid, gx, block = _grid(n, block)
    with torch_device_fn.device(x.device):
        _fq_cachemask_simt_kernel[grid](
            x,
            o0,
            m_view,
            n,
            gx,
            scale_f,
            inv_scale,
            zp,
            qmin,
            qmax,
            float(qmin),
            float(qmax),
            BLOCK=block,
            num_warps=_pick_warps(block, (n + block - 1) // block),
        )
    return o0, o1


def fake_quantize_per_tensor_affine_cachemask(
    input, scale, zero_point, quant_min, quant_max
):
    logger.debug("GEMS_KUNLUNXIN FAKE_QUANTIZE_PER_TENSOR_AFFINE_CACHEMASK")
    try:
        return _run(input, scale, zero_point, quant_min, quant_max)
    except _GenericNeeded:
        return _generic("fake_quantize_per_tensor_affine_cachemask")(
            input, scale, zero_point, quant_min, quant_max
        )


def fake_quantize_per_tensor_affine_cachemask_out(
    input,
    scale,
    zero_point,
    quant_min,
    quant_max,
    *,
    out0,
    out1,
):
    logger.debug("GEMS_KUNLUNXIN FAKE_QUANTIZE_PER_TENSOR_AFFINE_CACHEMASK_OUT")
    try:
        return _run(input, scale, zero_point, quant_min, quant_max, out0, out1)
    except _GenericNeeded:
        return _generic("fake_quantize_per_tensor_affine_cachemask_out")(
            input, scale, zero_point, quant_min, quant_max, out0=out0, out1=out1
        )
