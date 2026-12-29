"""Registration table for the multi-input ``aten::_foreach_*`` family.

Twelve operators with four overload shapes each share the multi-input executor
in :mod:`flag_gems.utils.foreach`.  As in :mod:`flag_gems.ops._foreach_unary`,
every operator is a table row rather than a copy of the wrapper; what differs
between rows is only the element-wise math and the accepted dtypes.

Two facts about this family, measured against the pinned PyTorch build rather
than inferred from the names:

* ``_foreach_add`` and friends have **no** ``default`` overload -- only
  ``Scalar`` / ``List`` / ``ScalarList`` / ``Tensor``.  Registering the bare
  name would never dispatch and would raise no error (CLAUDE.md 7.1 class B),
  so each overload is registered under its full name.
* The ``.Tensor`` overload broadcasts *one* tensor across the whole list, while
  ``.List`` pairs the two lists position by position.  They are different
  operations and get different wrappers.

The ``.out`` overloads are deliberately absent: for this family they decompose
to the functional form, so registering them would add keys that are never
consulted.  Verified by calling ``torch.ops.aten._foreach_sqrt.out`` and
observing the functional kernel's debug record.
"""

import functools
import importlib.util
import logging
from typing import Any, Callable, Dict, Optional, Sequence

import torch
import triton
import triton.language as tl
from torch.autograd.graph import increment_version

from flag_gems.runtime import device as _runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.code_cache import code_cache_dir
from flag_gems.utils.code_utils import write_atomic
from flag_gems.utils.foreach import (
    _FAST_MATH,
    _promote_dtypes,
    _register_binary_block_limit,
    foreach_binary_list,
    foreach_binary_scalar,
    foreach_ternary,
)
from flag_gems.utils.pow_special import pow_special

# The same device function ``ops/pow.py`` uses; ``tl.math.pow`` does not exist
# in this Triton version.
_pow = tl_extra_shim.pow

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# element-wise math
# ---------------------------------------------------------------------------
#
# These are written here rather than borrowed from the single-tensor operators
# because those carry extra machinery the executor cannot use: ``add_func``
# takes an ``alpha`` argument bound by ``pointwise_dynamic``, and several of
# them cast to ``float32`` internally, which would silently change the result
# dtype of an integer foreach call.  Each function below is the bare two- or
# three-argument form the executor's ``tl.constexpr`` slot expects.


@triton.jit
def _add_fn(a, b):
    # The paired kernel hands over the raw int1 operand, and arithmetic on int1
    # in this Triton backend behaves like ``and`` (``True + True`` is False).
    # ATen defines bool addition as logical or, so the operand is combined
    # explicitly instead.
    if a.dtype == tl.int1:
        return a | b
    return a + b


@triton.jit
def _sub_fn(a, b):
    return a - b


@triton.jit
def _mul_fn(a, b):
    # Multiplication on int1 already coincides with logical and, but the operand
    # is combined explicitly so the bool path does not depend on that.
    if a.dtype == tl.int1:
        return a & b
    return a * b


@triton.jit
def _div_fn(a, b):
    return a / b


@triton.jit
def _maximum_fn(a, b):
    return tl.maximum(a, b)


@triton.jit
def _minimum_fn(a, b):
    return tl.minimum(a, b)


@triton.jit
def _apply_pow_special(base, exponent, result):
    # Use the original values, before the fp32 arithmetic cast rounds a
    # nearby fp64 base to one or a tiny exponent to zero.
    identity = (base == 1) | (exponent == 0)
    if base.dtype.is_floating() and exponent.dtype.is_floating():
        if base.dtype == tl.float64 or exponent.dtype == tl.float64:
            x = base.to(tl.float64)
            y = exponent.to(tl.float64)
        else:
            x = base.to(tl.float32)
            y = exponent.to(tl.float32)
        ax = tl.abs(x)
        inf = float("inf")
        y_inf = tl.abs(y) == inf
        y_int = y == tl.floor(y)
        yh2 = y * 0.5
        y_odd = y_int & (tl.floor(yh2) != yh2)
        # The backend's power primitive need not implement the C99
        # non-finite/zero and negative-base domain contracts. Reuse the same
        # established special-value policy as the standalone Ascend pow.
        special = (
            (ax == 0.0)
            | (ax == inf)
            | y_inf
            | (x != x)
            | (y != y)
            | ((x < 0.0) & ~y_int)
        )
        result = tl.where(special, pow_special(x, y, ax, y_int | y_inf, y_odd), result)
        # A negative unit base has exact magnitude one. In particular, an
        # odd fp64 integer beyond the fp32 integer range must retain its sign.
        result = tl.where(
            (x == -1.0) & y_int & ~y_inf, tl.where(y_odd, -1.0, 1.0), result
        )
        identity = identity | ((base == -1) & y_inf)
    return tl.where(identity, 1.0, result)


_POW_ZERO_BITS = tl.constexpr(_runtime_device.vendor_name in ("ascend", "nvidia"))
_MTHREADS_FORWARD_POW_ZERO_BITS = tl.constexpr(
    _runtime_device.vendor_name == "mthreads"
)


@triton.jit
def _pow_restore_negative_zero(base, result, odd):
    # Keep the sign bit after storage-dtype rounding. A floating negation or
    # select can canonicalize -0 on Ascend and NVIDIA even though the ordinary
    # values are correct. Only change a zero for a negative base and finite odd
    # integer exponent; leave every other raw result unchanged.
    if base.dtype == tl.float16 or base.dtype == tl.bfloat16:
        raw_dtype: tl.constexpr = tl.int16
        sign_mask: tl.constexpr = -32768
    elif base.dtype == tl.float32:
        raw_dtype: tl.constexpr = tl.int32
        sign_mask: tl.constexpr = -2147483648
    elif base.dtype == tl.float64:
        raw_dtype: tl.constexpr = tl.int64
        sign_mask: tl.constexpr = -9223372036854775808
    else:
        return result.to(base.dtype)
    raw = result.to(base.dtype).to(raw_dtype, bitcast=True)
    negative = base.to(raw_dtype, bitcast=True) < 0
    zero = (raw == 0) | (raw == sign_mask)
    return (
        tl.where(zero & negative & odd, sign_mask, raw)
        .to(raw_dtype)
        .to(base.dtype, bitcast=True)
    )


@triton.jit
def _pow_preserve_negative_zero(base, exponent, result):
    if exponent.dtype == tl.float64:
        y = exponent
    else:
        y = exponent.to(tl.float32)
    half = y * 0.5
    odd = (tl.abs(y) < float("inf")) & (y == tl.floor(y)) & (half != tl.floor(half))
    return _pow_restore_negative_zero(base, result, odd)


@triton.jit
def _pow_slow(base, exponent):
    result = _pow(base.to(tl.float32), exponent.to(tl.float32))
    return _apply_pow_special(base, exponent, result)


@triton.jit
def _pow_fn(a, b):
    # The shim's ``pow`` needs floating point operands; integral foreach pow is
    # promoted by the executor before the call, so the cast here only affects
    # the intermediate and not the stored dtype.  A bool base takes the same
    # path: ATen computes ``bool ** float`` in floating point (``False ** -1``
    # is ``inf``), which the plain power already gives once the operand is
    # promoted.
    # MUSA forward pow can lose a negative zero even when both input and
    # output transfers preserve its bits. Reuse the storage-dtype fixup for
    # supported floating output types; the reverse-pow policy is unchanged.
    preserve_zero: tl.constexpr = _POW_ZERO_BITS or (
        _MTHREADS_FORWARD_POW_ZERO_BITS
        and (a.dtype == tl.float16 or a.dtype == tl.bfloat16 or a.dtype == tl.float32)
    )
    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    if _FAST_MATH and (a.dtype == tl.float16 or a.dtype == tl.bfloat16):
        # 16-bit output: ``powf`` is about half the kernel time, and the
        # fixups a negative base needs are exactly what a *block-wide* guard
        # would avoid -- but on data with mixed signs that guard never fires
        # (one negative base rejects the whole block), so the full ``powf``
        # runs on every element.  Pay for the closed form per element
        # instead, cheap enough that the guard is not worth keeping:
        #
        #   |a| ** b = exp2(fast_log2f(|a|) * b)
        #
        # and supply the sign separately: a negative base is ``(-1)**b`` for
        # an integral ``b`` and NaN otherwise.  The 16-bit output tolerance
        # (fp16 rtol 1e-3, bf16 0.016) absorbs the ~2**-22 relative error of
        # ``lg2.approx``; fp32/fp64 keep the exact path below bit for bit, so
        # their ltol 1.3e-6 result is unchanged.
        s = tl.abs(af)
        if a.dtype == tl.bfloat16:
            # A bf16 subnormal *is* an fp32 subnormal, and ``lg2.approx``
            # flushes those to zero (``pow(2**-133, -0.5)`` would come back
            # inf).  Scale them into the normal range first; the scale is a
            # power of two, so the multiply is exact and the logarithm only
            # shifts by a constant.  fp16 subnormals are normal in fp32 and
            # skip this.
            sub = s < 1.1754943508222875e-38
            lg = tl_extra_shim.fast_log2f(tl.where(sub, s * 16777216.0, s)) - tl.where(
                sub, 24.0, 0.0
            )
        else:
            lg = tl_extra_shim.fast_log2f(s)
        # ``|a| == 1`` is pinned to 1: the magnitude is 1 for every exponent,
        # while ``exp2(0 * inf)`` is NaN and ``pow(±1, ±inf)`` is 1.
        r = tl.where(s == 1.0, 1.0, tl.exp2(lg * bf))
        # Negative base: ``(-1)**b`` when ``b`` is integral, NaN otherwise.
        # Parity is tested through ``b/2`` because ``bi % 2`` is exact only for
        # ``|b| < 2**24``; ``b == 2**24`` is even and ``2**24 - 1`` is odd, and
        # ``floor`` keeps both halves of the test on representable values.
        bi = tl.floor(bf)
        odd = (bi * 0.5) != tl.floor(bi * 0.5)
        # ``signbit`` rather than ``af < 0`` so that ``-0.0`` counts as
        # negative: ``pow(-0.0, -1)`` is ``-inf``, not ``+inf``.
        neg = tl_extra_shim.signbit(af) != 0
        r = tl.where(
            neg,
            tl.where(
                bf == bi,
                tl.where(odd, -r, r),
                # A zero or infinite magnitude is never NaN however fractional
                # ``b`` is: ATen gives ``pow(-0.0, 0.5) == -0.0`` and
                # ``pow(-inf, 0.5) == inf``, and ``exp2`` of ``-inf * b`` /
                # ``inf * b`` already produces the right 0 or inf.
                tl.where((s == 0.0) | (s == float("inf")), r, float("nan")),
            ),
            r,
        )
        # ``b == 0`` is pinned to 1 because ``exp2(-inf * 0)`` is NaN while
        # ``pow(0, 0)`` and ``pow(nan, 0)`` are 1.
        r = tl.where(bf == 0.0, 1.0, r)
        if preserve_zero:
            # Reuse the existing parity computation on NVIDIA's fast half
            # path; the magnitude and nonzero sign formula stay unchanged.
            r = _pow_restore_negative_zero(
                a, r, (bf == bi) & odd & (tl.abs(bf) < float("inf"))
            )
    elif a.dtype.is_floating():
        # ``powf`` dominates the kernel time and is itself ``exp2(y * log2 x)``
        # plus the fixups a negative base needs.  On a block of normal, positive
        # bases those fixups are dead code, so evaluate the cheap form instead.
        # The guard is a block-wide ``tl.min`` (one reduction per program); a
        # per-element ``tl.where`` executes both branches and measured 35-60%
        # slower than the plain power.  The bound is the smallest normal fp32:
        # a subnormal base stays > 0 but ``log2`` flushes it to zero, and
        # ``pow(2**-149, -0.5)`` came back as ``2.7e22`` instead of ``1.3e19``
        # (rel 2.0e3) when the fast path was allowed to see it.
        # ``a == 1`` is pinned to 1 because ``exp2(log2(1) * inf)`` is NaN while
        # ``pow(1, inf)`` is 1; ``b == 0`` is pinned for the same reason on an
        # infinite base (``exp2(inf * 0)`` is NaN, ``pow(inf, 0)`` is 1).
        if tl.min(af) >= 1.1754943508222875e-38:
            r = tl.where((af == 1.0) | (bf == 0.0), 1.0, tl.exp2(tl.log2(af) * bf))
            if a.dtype == tl.float64:
                r = _apply_pow_special(a, b, r)
            if preserve_zero:
                # Match the slow arm's storage dtype across the dynamic guard.
                r = r.to(a.dtype)
        else:
            r = _pow_slow(a, b)
            if preserve_zero:
                r = _pow_preserve_negative_zero(a, b, r)
    else:
        # Keep the existing integral conversion and final truncation;
        # only exact mathematical identities are handled separately.
        r = _pow_slow(a, b)
    return r


@triton.jit
def _rpow_fn(a, b):
    # ``pow.ScalarAndTensor``: the scalar is the base, so the power is reversed
    # relative to ``_pow_fn`` (``a`` is the exponent, ``b`` the base).  Kept at
    # module scope like every other kernel: defining it inside the wrapper
    # rebuilt the ``JITFunction`` and its caches on every call.
    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    # Same positive-base fast path as ``_pow_fn``.  The base is the scalar
    # here, so the guard is the scalar condition itself -- ``tl.min`` rejects
    # a 0-d operand in this Triton.  The smallest-normal bound and the
    # ``exponent == 0`` pin carry over unchanged.
    if b.dtype.is_floating():
        if bf >= 1.1754943508222875e-38:
            r = tl.where((bf == 1.0) | (af == 0.0), 1.0, tl.exp2(tl.log2(bf) * af))
            if b.dtype == tl.float64:
                r = _apply_pow_special(b, a, r)
            if _POW_ZERO_BITS:
                r = r.to(b.dtype)
        else:
            r = _pow_slow(b, a)
            if _POW_ZERO_BITS:
                r = _pow_preserve_negative_zero(b, a, r)
    else:
        r = _pow_slow(b, a)
    return r


if _runtime_device.vendor_name == "ascend":
    # The mixed packed/narrow floating pow specialization exceeded the 910B3
    # UB at the shared executor's 1024-element tile (~2.999M vs 1.573M bits).
    # Use a 256-element resource cap with grid-stride coverage, keeping the
    # same arithmetic, alignment selection and asynchronous launch contract.
    _register_binary_block_limit(_pow_fn, 256)
    _register_binary_block_limit(_rpow_fn, 256)


@triton.jit
def _copy_fn(a, b):
    # ``_foreach_copy`` overwrites self with src; the first operand is read and
    # discarded so the executor's paired addressing still applies.
    return b


@triton.jit
def _lerp_tensor_weight_fn(a, b, w, _unused):
    # ``lerp.List``: the weight is the third tensor operand.
    return a + w * (b - a)


@triton.jit
def _lerp_scalar_weight_fn(a, b, _c, w):
    # ``lerp.Scalar`` / ``.ScalarList``: the weight arrives as the scalar; the
    # third tensor slot is a copy of ``b`` and is ignored.
    return a + w * (b - a)


@triton.jit
def _addcmul_fn(a, b, c, v):
    return a + v * b * c


@triton.jit
def _addcdiv_fn(a, b, c, v):
    return a + v * (b / c)


# ---------------------------------------------------------------------------
# dtype sets, as measured
# ---------------------------------------------------------------------------

_FLOAT = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_INT = (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)

# Arithmetic accepts bool as well; the comparison-style clamps do not reject it
# either.  Complex is excluded here because the paired kernels have no
# interleaved-component path (the unary executor's complex support does not
# generalise to two operands).
ARITH = frozenset(_FLOAT + _INT + (torch.bool,))
# ``lerp`` / ``addcdiv`` are floating point only: an integral lerp would need to
# round the interpolation, and ATen refuses instead.
FLOAT_ONLY = frozenset(_FLOAT)

# bool support is per *operator*, not per family, and two of the exceptions
# depend on the overload of the second operand: ATen defines bool addition as
# logical or but refuses ``bool - bool`` outright, and the clamp family accepts
# a bool tensor operand yet rejects a bool scalar one.
NO_BOOL = frozenset(_FLOAT + _INT)
# ``pow`` has no bool kernel in the .List form but the .Scalar / .ScalarList
# forms do accept it.  ATen reports it as NotImplementedError, not a dtype error.
_POW_BOOL_ERROR = "\"pow\" not implemented for 'Bool'"


def _float_result(dtype: torch.dtype) -> torch.dtype:
    """Promote an integral result to the default float type.

    ``_foreach_div`` on integers returns float, matching ``torch.div``'s true
    division; the executor asks for this through ``out_dtype_fn``.
    """
    if dtype.is_floating_point or dtype.is_complex:
        return dtype
    return torch.float32


class BinaryOp:
    """One row of the multi-input foreach table."""

    __slots__ = (
        "name",
        "fn",
        "allowed",
        "allowed_scalar",
        "dtype_error",
        "dtype_error_type",
        "out_dtype_fn",
        "arity",
    )

    def __init__(
        self,
        name: str,
        fn: Callable,
        allowed: Optional[frozenset] = ARITH,
        out_dtype_fn: Optional[Callable] = None,
        arity: int = 2,
        allowed_scalar: Optional[frozenset] = None,
        dtype_error: Optional[str] = None,
        dtype_error_type: type = RuntimeError,
    ) -> None:
        self.name = name
        self.fn = fn
        self.allowed = allowed
        # The .Scalar / .ScalarList overloads sometimes accept a narrower set
        # than .List; ``None`` means "same as ``allowed``".
        self.allowed_scalar = allowed_scalar
        # Replaces the generic dtype text when ATen words the refusal
        # differently for this operator.
        self.dtype_error = dtype_error
        self.dtype_error_type = dtype_error_type
        self.out_dtype_fn = out_dtype_fn
        self.arity = arity


# ATen's own wording for the one operator that refuses bool with a dedicated
# message rather than the generic "not implemented" text.
_SUB_BOOL_ERROR = (
    "Subtraction, the `-` operator, with two bool tensors is not supported. "
    "Use the `^` or `logical_xor()` operator instead."
)


BINARY_OPS: Dict[str, BinaryOp] = {
    op.name: op
    for op in (
        BinaryOp("add", _add_fn),
        # ATen refuses ``bool - bool`` rather than defining it.
        BinaryOp("sub", _sub_fn, NO_BOOL, dtype_error=_SUB_BOOL_ERROR),
        BinaryOp("mul", _mul_fn),
        BinaryOp("div", _div_fn, ARITH, _float_result),
        BinaryOp("clamp_max", _minimum_fn, allowed_scalar=NO_BOOL),
        BinaryOp("clamp_min", _maximum_fn, allowed_scalar=NO_BOOL),
        BinaryOp("maximum", _maximum_fn, allowed_scalar=NO_BOOL),
        BinaryOp("minimum", _minimum_fn, allowed_scalar=NO_BOOL),
        # ``pow`` rejects a bool tensor operand but accepts a bool scalar; the
        # refusal is NotImplementedError in ATen rather than a dtype error.
        # Its result dtype is plain ``result_type(base, exponent)``, so unlike
        # ``div`` it needs no output-dtype callback.
        BinaryOp(
            "pow",
            _pow_fn,
            NO_BOOL,
            allowed_scalar=ARITH,
            dtype_error=_POW_BOOL_ERROR,
            dtype_error_type=NotImplementedError,
        ),
        # ``copy`` casts the operand into the destination dtype, so every dtype
        # is accepted; no promotion happens.
        BinaryOp("copy", _copy_fn, None),
        BinaryOp("lerp", _lerp_tensor_weight_fn, FLOAT_ONLY, None, 3),
        BinaryOp("addcmul", _addcmul_fn, ARITH, None, 4),
        BinaryOp("addcdiv", _addcdiv_fn, FLOAT_ONLY, None, 4),
    )
}


def _log(name: str, overload: str, inplace: bool) -> None:
    logger.debug("GEMS _FOREACH_%s%s", name.upper(), "_" if inplace else "")
    del overload


def _check_alpha(alpha, dtype: torch.dtype) -> None:
    """ATen refuses a fractional ``alpha`` for integral and bool operands."""
    if dtype in _INT + (torch.bool,) and float(alpha) != int(alpha):
        raise RuntimeError(
            "For integral input tensors, argument alpha must not be "
            "a floating point number."
        )


def _apply_list(name: str, self, other, inplace: bool, alpha=1):
    """The ``.List`` overload: pair the two lists position by position."""
    op = BINARY_OPS[name]
    _log(name, "List", inplace)
    if alpha != 1:
        for t in self:
            _check_alpha(alpha, t.dtype)
    res = foreach_binary_list(
        self,
        other,
        op.fn,
        inplace=inplace,
        alpha=alpha,
        allowed_dtypes=op.allowed,
        dtype_error=op.dtype_error,
        dtype_error_type=op.dtype_error_type,
        out_dtype_fn=op.out_dtype_fn,
    )
    return None if inplace else res


def _apply_scalar(name: str, self, scalars, inplace: bool, alpha=1):
    """The ``.Scalar`` and ``.ScalarList`` overloads."""
    op = BINARY_OPS[name]
    _log(name, "Scalar", inplace)
    if alpha != 1:
        for t in self:
            _check_alpha(alpha, t.dtype)
    allowed = op.allowed_scalar if op.allowed_scalar is not None else op.allowed
    res = foreach_binary_scalar(
        self,
        scalars,
        op.fn,
        inplace=inplace,
        alpha=alpha,
        allowed_dtypes=allowed,
        dtype_error=op.dtype_error,
        dtype_error_type=op.dtype_error_type,
        out_dtype_fn=op.out_dtype_fn,
    )
    return None if inplace else res


def _apply_tensor(name: str, self, other: torch.Tensor, inplace: bool, alpha=1):
    """The ``.Tensor`` overload: one tensor broadcast across the whole list.

    ATen accepts any shape here that broadcasts against each element of the list.
    A zero-dimensional tensor is the common case -- it is what optimizers pass --
    and it is routed through the paired kernel with the operand read once per
    program rather than expanded into a full-size staging copy (or read back
    with ``.item()``).

    Reading the value out would be simpler, but ``.item()`` synchronises the
    device: with sixteen kernels already queued it measured 2.11ms per call
    against PyTorch's 0.039ms, because every call drains the pipeline. Expanding
    instead keeps the scalar on the device and the launch asynchronous.
    """
    if not isinstance(other, torch.Tensor):
        raise TypeError("argument 'other' must be a Tensor")
    op = BINARY_OPS[name]
    _log(name, "Tensor", inplace)
    self_list = list(self)
    if alpha != 1:
        for t in self_list:
            _check_alpha(alpha, t.dtype)
    if other.numel() == 1:
        # A single-element operand needs no copy at all: the kernel reads it
        # once per program as a uniform load, so the same tensor is handed to
        # every position and materialising it would only add a full-size copy.
        operands = [other] * len(self_list)
        scalar_operand = True
    else:
        operands = [
            other if other.shape == t.shape else other.expand_as(t) for t in self_list
        ]
        scalar_operand = False
    # Promotion is resolved against the *original* operand, not the expanded
    # view: ATen treats a zero-dimensional tensor as a scalar here, so an fp16
    # list times an fp32 scalar tensor stays fp16, while a genuine fp32 tensor
    # list would promote. Expanding first and asking ``result_type`` afterwards
    # would silently widen the result.
    #
    # ``_promote_dtypes`` keys on (dtype, is-zero-dimensional) for each side, so
    # a list whose entries all share that pair resolves with one lookup rather
    # than sixteen.  A mixed list falls back to the per-tensor form, which is
    # the same function and therefore yields the same dtypes.
    n = len(self_list)
    homogeneous = False
    if n:
        first = self_list[0]
        first_dtype = first.dtype
        first_zero_dim = first.dim() == 0
        homogeneous = True
        for t in self_list:
            if t.dtype is not first_dtype or (t.dim() == 0) != first_zero_dim:
                homogeneous = False
                break
    if homogeneous:
        promoted = _promote_dtypes(first, other)
        if op.out_dtype_fn is not None:
            promoted = op.out_dtype_fn(promoted)
        out_dtypes = [promoted] * n
    else:
        out_dtypes = [_promote_dtypes(t, other) for t in self_list]
        if op.out_dtype_fn is not None:
            out_dtypes = [op.out_dtype_fn(dt) for dt in out_dtypes]
    res = foreach_binary_list(
        self_list,
        operands,
        op.fn,
        inplace=inplace,
        alpha=alpha,
        allowed_dtypes=op.allowed,
        dtype_error=op.dtype_error,
        dtype_error_type=op.dtype_error_type,
        out_dtypes=out_dtypes,
        scalar_operand=scalar_operand,
    )
    return None if inplace else res


def _apply_ternary(name: str, self, tensor1, tensor2, scalars, inplace: bool):
    """``addcmul`` / ``addcdiv``: three tensor lists and a value."""
    op = BINARY_OPS[name]
    _log(name, "Ternary", inplace)
    res = foreach_ternary(
        self,
        tensor1,
        tensor2,
        scalars,
        op.fn,
        inplace=inplace,
        allowed_dtypes=op.allowed,
    )
    return None if inplace else res


# ---------------------------------------------------------------------------
# wrappers, one per registered ATen overload
# ---------------------------------------------------------------------------
#
# The bodies are uniform, so they are generated rather than typed sixty times;
# the module-level names below are what ``_FULL_CONFIG`` and the tests import,
# and each one is a distinct function object so a caplog probe can tell them
# apart.


def _make_list(name, inplace, with_alpha):
    if with_alpha:

        def wrapper(self, other, *, alpha=1):
            return _apply_list(name, self, other, inplace, alpha)

    else:

        def wrapper(self, other):
            return _apply_list(name, self, other, inplace)

    return wrapper


def _make_scalar(name, inplace, with_alpha):
    if with_alpha:

        def wrapper(self, scalar, *, alpha=1):
            return _apply_scalar(name, self, scalar, inplace, alpha)

    else:

        def wrapper(self, scalar):
            return _apply_scalar(name, self, scalar, inplace)

    return wrapper


def _make_tensor(name, inplace, with_alpha):
    if with_alpha:

        def wrapper(self, other, *, alpha=1):
            return _apply_tensor(name, self, other, inplace, alpha)

    else:

        def wrapper(self, other):
            return _apply_tensor(name, self, other, inplace)

    return wrapper


def _make_ternary(name, inplace):
    def wrapper(self, tensor1, tensor2, value=1):
        return _apply_ternary(name, self, tensor1, tensor2, value, inplace)

    return wrapper


# ``alpha`` exists on the .List overload of add/sub and on add's .Tensor form
# only; the other overloads reject it, so handing them the argument would accept
# calls ATen refuses.  Keyed by (operator, overload).
_WITH_ALPHA = {("add", "List"), ("add", "Tensor"), ("sub", "List")}

# Which overloads each operator actually has, from a live schema audit.  Writing
# this table by hand from the ATen names would risk registering a key that does
# not exist (silently dead) or missing one that does.
_OVERLOADS = {
    "add": ("List", "Scalar", "ScalarList", "Tensor"),
    "sub": ("List", "Scalar", "ScalarList"),
    "mul": ("List", "Scalar", "ScalarList", "Tensor"),
    "div": ("List", "Scalar", "ScalarList", "Tensor"),
    "clamp_max": ("List", "Scalar", "ScalarList"),
    "clamp_min": ("List", "Scalar", "ScalarList"),
    "maximum": ("List", "Scalar", "ScalarList"),
    "minimum": ("List", "Scalar", "ScalarList"),
    "pow": ("List", "Scalar", "ScalarList"),
}

# ``lerp`` is ternary in *every* overload -- ``(self, tensors1, weight)`` where
# only the weight varies between List / Scalar / ScalarList -- so it cannot use
# the two-operand wrappers above and gets its own below.
_LERP_OVERLOADS = ("List", "Scalar", "ScalarList")

_globals = globals()

for _name, _ovs in _OVERLOADS.items():
    for _inplace in (False, True):
        _suffix = "_" if _inplace else ""
        for _ov in _ovs:
            _alpha = (_name, _ov) in _WITH_ALPHA
            if _ov == "List":
                _fn = _make_list(_name, _inplace, _alpha)
            elif _ov == "Tensor":
                _fn = _make_tensor(_name, _inplace, _alpha)
            else:
                _fn = _make_scalar(_name, _inplace, _alpha)
            _attr = f"_foreach_{_name}{_suffix}_{_ov}"
            _fn.__name__ = _attr
            _fn.__qualname__ = _attr
            _globals[_attr] = _fn

for _name in ("addcmul", "addcdiv"):
    for _inplace in (False, True):
        _suffix = "_" if _inplace else ""
        for _ov in ("Scalar", "ScalarList", "Tensor"):
            _fn = _make_ternary(_name, _inplace)
            _attr = f"_foreach_{_name}{_suffix}_{_ov}"
            _fn.__name__ = _attr
            _fn.__qualname__ = _attr
            _globals[_attr] = _fn


def _apply_lerp(self, tensors1, weight, inplace: bool):
    """``self + weight * (tensors1 - self)``, weight per-list or per-tensor.

    The ``List`` overload's weight is itself a TensorList, which the ternary
    executor already handles by treating it as the third tensor operand; the
    scalar forms broadcast their weight the same way ``addcmul``'s value does.
    """
    op = BINARY_OPS["lerp"]
    _log("lerp", "lerp", inplace)
    if (
        isinstance(weight, (list, tuple))
        and weight
        and isinstance(weight[0], torch.Tensor)
    ):
        # weights are tensors: fn(self, tensors1, weights, unused_scalar)
        res = foreach_ternary(
            self,
            tensors1,
            weight,
            0.0,
            _lerp_tensor_weight_fn,
            inplace=inplace,
            allowed_dtypes=op.allowed,
            lerp=True,
        )
    else:
        res = foreach_ternary(
            self,
            tensors1,
            tensors1,
            weight,
            _lerp_scalar_weight_fn,
            inplace=inplace,
            allowed_dtypes=op.allowed,
            lerp=True,
        )
    return None if inplace else res


def _make_lerp(inplace):
    def wrapper(self, tensors1, weight):
        return _apply_lerp(self, tensors1, weight, inplace)

    return wrapper


for _inplace in (False, True):
    _suffix = "_" if _inplace else ""
    for _ov in _LERP_OVERLOADS:
        _fn = _make_lerp(_inplace)
        _attr = f"_foreach_lerp{_suffix}_{_ov}"
        _fn.__name__ = _attr
        _fn.__qualname__ = _attr
        _globals[_attr] = _fn


def _foreach_copy(self, src, non_blocking=False):
    del non_blocking
    _log("copy", "copy", False)
    return foreach_binary_list(
        self,
        src,
        _copy_fn,
        inplace=False,
        allowed_dtypes=BINARY_OPS["copy"].allowed,
        copy_semantics=True,
    )


_SLOTS = 16
_BLOCK = 1024
_MAX_BLOCKS = 65535
_FLAT_DTYPES = frozenset(
    (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    )
)


@triton.jit
def _foreach_copy_body(
    dsts, srcs, sizes, tiles, PAIRS: tl.constexpr, BLOCK: tl.constexpr
):
    first = tl.program_id(0).to(tl.int64)
    step = tl.num_programs(0).to(tl.int64)
    for tile in range(first, tiles, step):
        dst = dsts[0]
        src = srcs[0]
        n = sizes[0]
        local_tile = tile
        end = tl.cdiv(n, BLOCK)
        for pair in tl.static_range(1, PAIRS):
            use_pair = tile >= end
            dst = tl.where(use_pair, dsts[pair], dst)
            src = tl.where(use_pair, srcs[pair], src)
            n = tl.where(use_pair, sizes[pair], n)
            local_tile = tl.where(use_pair, tile - end, local_tile)
            end += tl.cdiv(sizes[pair], BLOCK)

        offsets = local_tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < n
        value = tl.load(src + offsets, mask=mask, other=0)
        target = dst.dtype.element_ty
        if target == tl.int1:
            value = value != 0
        elif target == tl.int8 or target == tl.uint8 or target == tl.int16:
            if value.dtype.is_floating():
                # Match copy_: truncate at int32 width before narrowing.
                value = value.to(tl.int32)
        elif target == tl.float16 or target == tl.bfloat16:
            if value.dtype == tl.float64:
                value = value.to(tl.float32)
        tl.store(dst + offsets, value, mask=mask)


@functools.lru_cache(maxsize=_SLOTS.bit_length())
def _group_kernel(pairs):
    """Generate a fixed ABI for each power-of-two capacity."""
    if not 1 <= pairs <= _SLOTS or pairs & (pairs - 1):
        raise ValueError("invalid foreach copy group size")
    names = [f"n{i}" for i in range(pairs)]
    signature = ", ".join(f"dst{i}, src{i}, n{i}: tl.int64" for i in range(pairs))
    dsts = ", ".join(f"dst{i}" for i in range(pairs)) + ","
    srcs = ", ".join(f"src{i}" for i in range(pairs)) + ","
    sizes = ", ".join(names) + ","
    source = (
        "import triton\nimport triton.language as tl\n"
        "from flag_gems.ops._foreach_binary import _foreach_copy_body\n"
        f"@triton.jit(do_not_specialize={names + ['tiles']!r})\n"
        f"def kernel({signature}, tiles: tl.int64, BLOCK: tl.constexpr):\n"
        f"    _foreach_copy_body(({dsts}), ({srcs}), ({sizes}), tiles, {pairs}, BLOCK)\n"
    )
    path = code_cache_dir() / f"foreach_copy_balanced_{pairs}.py"
    if not path.is_file() or path.read_text() != source:
        write_atomic(path, source)
    spec = importlib.util.spec_from_file_location(
        f"foreach_copy_balanced_{pairs}", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.kernel


def _same_view(dst, src):
    return (
        torch._C._is_alias_of(dst, src)
        and dst.dtype == src.dtype
        and dst.device == src.device
        and dst.size() == src.size()
        and dst.stride() == src.stride()
        and dst.storage_offset() == src.storage_offset()
        and dst.is_conj() == src.is_conj()
        and dst.is_neg() == src.is_neg()
    )


def _has_partial_contiguous_overlap(dst, src):
    if not src.is_contiguous() or not torch._C._is_alias_of(dst, src):
        return False
    dst_size = dst.element_size()
    src_size = src.element_size()
    dst_start = dst.storage_offset() * dst_size
    src_start = src.storage_offset() * src_size
    dst_end = dst_start + dst.numel() * dst_size
    src_end = src_start + src.numel() * src_size
    if dst_start == src_start and dst_end == src_end:
        return False
    return max(dst_start, src_start) < min(dst_end, src_end)


def _validate_pairs(dsts, srcs):
    """Validate every pair's metadata before any destination is changed."""
    if not isinstance(dsts, (list, tuple)) or not isinstance(srcs, (list, tuple)):
        raise TypeError("_foreach_copy_: expected two tensor lists")
    if len(dsts) != len(srcs):
        raise RuntimeError("Tensor lists must have the same number of tensors")
    if not dsts:
        raise RuntimeError("Tensor list must have at least one tensor")
    pairs = list(zip(dsts, srcs))
    for dst, src in pairs:
        if not isinstance(dst, torch.Tensor) or not isinstance(src, torch.Tensor):
            raise TypeError("_foreach_copy_: expected tensors in both lists")
        if dst.layout != torch.strided or src.layout != torch.strided:
            continue  # Existing copy_ owns layout-specific validation.
        if dst.shape != src.shape:
            shape = torch.broadcast_shapes(dst.shape, src.shape)
            if shape != dst.shape:
                raise RuntimeError(
                    f"output shape {tuple(dst.shape)} does not match broadcast shape {shape}"
                )
        if dst._is_zerotensor():
            raise RuntimeError("ZeroTensors are immutable. Call clone() before copy_.")
        if dst.is_contiguous():
            if _has_partial_contiguous_overlap(dst, src):
                raise RuntimeError("_foreach_copy_: source and destination overlap")
        elif torch._debug_has_internal_overlap(dst) == 1 and not _same_view(dst, src):
            raise RuntimeError("_foreach_copy_: destination has internal overlap")
    return pairs


def _has_inter_pair_alias(pairs):
    """Conservatively keep list order when storage is shared across pairs."""
    reads, writes = set(), set()
    for dst, src in pairs:
        if dst.layout != torch.strided or src.layout != torch.strided:
            return True
        dst_storage = _get_storage_id(dst)
        src_storage = _get_storage_id(src)
        if dst_storage in reads or dst_storage in writes or src_storage in writes:
            return True
        reads.add(src_storage)
        writes.add(dst_storage)
    return False


def _supports_grouped_copy(device):
    # Ascend's current TTIR verifier rejects the captured scalar state in the
    # generated grid-stride copy body. Reuse its established single-copy
    # provider while leaving grouped launches on the other devices unchanged.
    return device.type not in ("cpu", "meta", "npu")


def _flat_eligible(dst, src):
    return (
        dst.layout == torch.strided
        and src.layout == torch.strided
        and dst.device == src.device
        and _supports_grouped_copy(dst.device)
        and dst.dtype in _FLAT_DTYPES
        and src.dtype in _FLAT_DTYPES
        and dst.shape == src.shape
        and dst.is_contiguous()
        and src.is_contiguous()
        and not dst.is_conj()
        and not src.is_conj()
        and not dst.is_neg()
        and not src.is_neg()
        and not dst._is_zerotensor()
        and not src._is_zerotensor()
        and not torch._C._is_alias_of(dst, src)
    )


def _launch_group(pairs, block_for_size=None):
    first_dst, first_src, _ = pairs[0]
    device = first_dst.device
    with torch_device_fn.device(device):
        for offset in range(0, len(pairs), _SLOTS):
            chunk = pairs[offset : offset + _SLOTS]
            active = len(chunk)
            capacity = 1 << (active - 1).bit_length()
            block = _BLOCK
            if block_for_size is not None:
                block = block_for_size(max(n for _, _, n in chunk))
            args = []
            tiles = 0
            for dst, src, n in chunk:
                args.extend((dst, src, n))
                tiles += (n + block - 1) // block
            grid = (min(tiles, _MAX_BLOCKS), 1, 1)
            args.extend((first_dst, first_src, 0) * (capacity - active))
            args.append(tiles)
            # The existing foreach launcher cache is specialized to a device
            # metadata pointer ABI. This metadata-free copy kernel uses the
            # normal Triton dispatcher so hooks, streams and context ownership
            # remain Triton's responsibility.
            _group_kernel(capacity)[grid](*args, BLOCK=block)
            increment_version([dst for dst, _, _ in chunk])


def _storage_id(tensor):
    return tensor.untyped_storage()._cdata


_get_storage_id = getattr(torch._C, "_storage_id", _storage_id)


def _try_dense_copy(dsts, srcs, block_for_size=None):
    if not isinstance(dsts, (list, tuple)) or not isinstance(srcs, (list, tuple)):
        return False
    count = len(dsts)
    if count == 0 or count != len(srcs):
        return False
    if not isinstance(dsts[0], torch.Tensor) or not isinstance(srcs[0], torch.Tensor):
        return False
    device = dsts[0].device
    src_dtype = srcs[0].dtype
    dst_dtype = dsts[0].dtype
    if (
        not _supports_grouped_copy(device)
        or src_dtype not in _FLAT_DTYPES
        or dst_dtype not in _FLAT_DTYPES
    ):
        return False

    pairs = []
    empty = []
    reads, writes = set(), set()
    for dst, src in zip(dsts, srcs):
        if not isinstance(dst, torch.Tensor) or not isinstance(src, torch.Tensor):
            return False
        if (
            dst.device != device
            or src.device != device
            or dst.dtype != dst_dtype
            or src.dtype != src_dtype
            or dst.layout != torch.strided
            or src.layout != torch.strided
            or not dst.is_contiguous()
            or not src.is_contiguous()
            or dst.shape != src.shape
            or dst.is_neg()
            or src.is_neg()
            or dst._is_zerotensor()
            or src._is_zerotensor()
        ):
            return False
        n = dst.numel()
        if n == 0:
            empty.append(dst)
            continue
        dst_storage = _get_storage_id(dst)
        src_storage = _get_storage_id(src)
        if (
            dst_storage == src_storage
            or dst_storage in reads
            or dst_storage in writes
            or src_storage in writes
        ):
            return False
        reads.add(src_storage)
        writes.add(dst_storage)
        pairs.append((dst, src, n))
    if pairs:
        _launch_group(pairs, block_for_size)
    if empty:
        increment_version(empty)
    return True


def foreach_copy_(dsts, srcs, non_blocking=False):
    """Copy eager lists while preserving their alias-dependent order.

    Eligible dense pairs are completely checked before the grouped launch.
    The general path validates strided metadata for all pairs before writing,
    unlike ATen's earlier pair writes on late shape errors. Layout-specific
    validation is owned by the single-tensor copy. This executor retains the
    existing autograd/inference behavior of the operator, including the
    pre-existing difference from ATen's leaf and inference-tensor checks.
    """
    if _try_dense_copy(dsts, srcs):
        return None
    return _copy_validated_pairs(_validate_pairs(dsts, srcs), non_blocking)


def _copy_validated_pairs(pairs, non_blocking):
    from flag_gems.ops.copy import copy_

    def copy_one(dst, src):
        provider = copy_
        if dst.device.type == "npu":
            # Use the selected Ascend copy implementation for its flat and
            # strided paths; it already owns the device-specific ABI.
            from flag_gems import copy_ as provider

        if dst.is_inference():
            provider(dst, src, non_blocking=non_blocking)
        else:
            version = dst._version
            provider(dst, src, non_blocking=non_blocking)
            if dst._version == version:
                increment_version(dst)

    if _has_inter_pair_alias(pairs):
        for dst, src in pairs:
            copy_one(dst, src)
        return None

    groups = {}
    for dst, src in pairs:
        if dst.layout == torch.strided and src.layout == torch.strided:
            if _same_view(dst, src) or dst.numel() == 0:
                increment_version(dst)
                continue
        if _flat_eligible(dst, src):
            group = groups.setdefault((dst.device, dst.dtype, src.dtype), [])
            group.append((dst, src, dst.numel()))
        else:
            # Broadcasting, independent strides, aliases and device transfers use
            # the existing FlagGems single-tensor contract, including non_blocking.
            copy_one(dst, src)
    for group in groups.values():
        _launch_group(group)
    return None


def _foreach_copy_(self, src, non_blocking=False):
    _log("copy", "copy", True)
    return foreach_copy_(self, src, non_blocking=non_blocking)


def _foreach_pow_ScalarAndTensor(self, exponent):
    """``pow.ScalarAndTensor``: the *base* is the scalar, the list is the exponent.

    The argument order is reversed relative to every other overload in this
    family, which is why it cannot share the generated wrappers.
    """
    _log("pow", "ScalarAndTensor", False)
    op = BINARY_OPS["pow"]
    for t in exponent:
        # The exponent list carries the tensors here, and ``pow`` has no bool
        # kernel for a bool tensor operand.
        if t.dtype == torch.bool:
            raise NotImplementedError(_POW_BOOL_ERROR)

    return foreach_binary_scalar(
        exponent,
        self,
        _rpow_fn,
        allowed_dtypes=op.allowed,
        dtype_error=op.dtype_error,
        dtype_error_type=op.dtype_error_type,
        out_dtype_fn=_float_result,
    )


def _clear_loop_vars() -> None:
    """Drop the loop variables so they are not exported as module attributes."""
    for _v in (
        "_name",
        "_ovs",
        "_ov",
        "_inplace",
        "_suffix",
        "_fn",
        "_attr",
        "_alpha",
    ):
        _globals.pop(_v, None)


_clear_loop_vars()


def registered_wrappers() -> Dict[str, Any]:
    """Map ATen overload key -> wrapper, used by ``_FULL_CONFIG`` and tests.

    Building the registration list from the same table that generated the
    wrappers keeps the two from drifting: a wrapper with no key, or a key with
    no wrapper, cannot happen by construction.
    """
    out: Dict[str, Any] = {}
    for name, ovs in _OVERLOADS.items():
        for inplace in (False, True):
            suffix = "_" if inplace else ""
            for ov in ovs:
                out[f"_foreach_{name}{suffix}.{ov}"] = _globals[
                    f"_foreach_{name}{suffix}_{ov}"
                ]
    for name in ("addcmul", "addcdiv"):
        for inplace in (False, True):
            suffix = "_" if inplace else ""
            for ov in ("Scalar", "ScalarList", "Tensor"):
                out[f"_foreach_{name}{suffix}.{ov}"] = _globals[
                    f"_foreach_{name}{suffix}_{ov}"
                ]
    for inplace in (False, True):
        suffix = "_" if inplace else ""
        for ov in _LERP_OVERLOADS:
            out[f"_foreach_lerp{suffix}.{ov}"] = _globals[f"_foreach_lerp{suffix}_{ov}"]
    out["_foreach_copy"] = _foreach_copy
    out["_foreach_copy_"] = _foreach_copy_
    out["_foreach_pow.ScalarAndTensor"] = _foreach_pow_ScalarAndTensor
    return out


def _sequence_guard(x: Sequence[torch.Tensor]) -> Sequence[torch.Tensor]:
    return x
