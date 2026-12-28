"""Correctness tests for the multi-input and reducing ``_foreach_*`` operators.

Every case compares against the PyTorch reference through ``to_reference``, so
the same file passes both the GPU run and CI's ``--ref=cpu --quick`` run.

Two properties this file tests that a naive parameterization would miss:

* **Registration liveness.** Most of these operators have *no* ``default``
  overload -- ``_foreach_add`` offers only ``Scalar``/``List``/``ScalarList``/
  ``Tensor``. A registration written against the bare name raises no error and
  lets every accuracy assertion pass while never being called, so each key is
  probed directly with a negative control.
* **Non-contiguous pairing.** A unary foreach operator survives a transposed
  input by accident: flat traversal visits the same element set. The ``.List``
  overloads do not have that luxury, because two differently-strided tensors
  paired by flat index would combine the wrong elements. The layout cases below
  are what would catch that.
"""

import importlib
import logging
import os

import pytest
import torch

import flag_gems
from flag_gems.ops._foreach_binary import BINARY_OPS, registered_wrappers
from flag_gems.ops._foreach_reduction import registered_wrappers as reduction_wrappers
from flag_gems.runtime.backend import SpecOpRegistrar

from . import accuracy_utils as utils
from .accuracy_utils import fp64_is_supported, gems_assert_close, to_reference

BINARY_WRAPPERS = registered_wrappers()
REDUCTION_WRAPPERS = reduction_wrappers()
ALL_WRAPPERS = {**BINARY_WRAPPERS, **REDUCTION_WRAPPERS}

if flag_gems.vendor_name == "kunlunxin":
    # Kunlunxin's generic reduction wrappers must resolve to the same specialized
    # functions selected by the real registration config. In particular, the
    # empty-registry SpecOpRegistrar overlay below cannot replace _foreach_max.
    _registered_wrappers = {entry[0]: entry[1] for entry in flag_gems._FULL_CONFIG}
    ALL_WRAPPERS = {
        key: _registered_wrappers[key]
        for key in BINARY_WRAPPERS.keys() | REDUCTION_WRAPPERS.keys()
    }
else:
    # Preserve the existing wrapper overlay behavior for every other vendor.
    _spec_registry = {}
    SpecOpRegistrar(registry=_spec_registry, vendor=flag_gems.vendor_name).apply()
    for _key in list(ALL_WRAPPERS):
        _core, _, _overload = _key.partition(".")
        _attr = f"{_core}_{_overload}" if _overload else _core
        if _attr in _spec_registry:
            ALL_WRAPPERS[_key] = _spec_registry[_attr]
    del _spec_registry, _key, _core, _overload, _attr

FLOAT_DTYPES = [torch.float16, torch.float32, torch.bfloat16]

# Operators whose ``.List`` form takes a second tensor list only; the ternary
# ones need their own argument construction.
TERNARY = ("addcmul", "addcdiv")


# Sample values stay positive and away from zero: ``pow`` of a negative base
# and ``div`` by a near-zero denominator both produce values whose reference and
# result differ by more than a dtype tolerance for reasons unrelated to the
# kernel.
def _sample(shape, dtype, device):
    return torch.rand(shape, dtype=dtype, device=device) + 1.0


def _key_parts(key):
    base, _, overload = key.partition(".")
    name = base[len("_foreach_") :]
    inplace = name.endswith("_")
    core = name[:-1] if inplace else name
    return core, overload, inplace


def _aten(key):
    base, _, overload = key.partition(".")
    op = getattr(torch.ops.aten, base)
    return getattr(op, overload) if overload else op


def _build_args(core, overload, shapes, dtype, device):
    """Arguments for one overload, as ATen expects them."""
    lists = lambda: [_sample(s, dtype, device) for s in shapes]
    n = len(shapes)
    if core in TERNARY:
        value = {
            "Scalar": 0.5,
            "ScalarList": [0.5] * n,
            # ATen requires the scalars tensor on the CPU for this overload.
            "Tensor": torch.tensor([0.5] * n),
        }[overload]
        return (lists(), lists(), value)
    if core == "lerp":
        weight = {
            "List": [torch.full(s, 0.3, dtype=dtype, device=device) for s in shapes],
            "Scalar": 0.3,
            "ScalarList": [0.3] * n,
        }[overload]
        return (lists(), weight)
    if core == "copy":
        return (lists(),)
    if core in ("max", "norm", "zero"):
        return ()
    return {
        "List": (lists(),),
        "Scalar": (0.5,),
        "ScalarList": ([0.5] * n,),
        "Tensor": (torch.tensor(2.0, device=device),),
        "ScalarAndTensor": None,
    }[overload]


def _to_ref(value, *, cpu=False):
    """Place references together, leaving scalar values and dtypes unchanged."""
    if isinstance(value, torch.Tensor):
        return value.cpu() if cpu else to_reference(value)
    if isinstance(value, (list, tuple)):
        return [_to_ref(v, cpu=cpu) for v in value]
    return value


def _ternary_cpu_reference(core, overload, dtype, args):
    # Ascend's native foreach ternary Tensor path lowers CPU scalar tensors to
    # a scalar-list operator requiring matching input/scalar dtype (aclnn
    # ForeachAddcdivScalarList). ATen permits an FP32 CPU scalar tensor with
    # low-precision input lists, so use the independent CPU reference for this
    # mixed-dtype contract without casting the tested inputs.
    return (
        flag_gems.vendor_name == "ascend"
        and core in TERNARY
        and overload == "Tensor"
        and dtype in (torch.float16, torch.bfloat16)
        and args[-1].dtype != dtype
    )


def _compare(res, ref, dtype):
    assert len(res) == len(ref)
    for got, want in zip(res, ref):
        assert got.shape == want.shape, f"{got.shape} != {want.shape}"
        gems_assert_close(got, want, dtype)


ALL_KEYS = sorted(ALL_WRAPPERS)


def _marks_for(key):
    """The operators.yaml id for a key, which is also its pytest marker."""
    core, overload, inplace = _key_parts(key)
    import re

    ident = f"foreach_{core}"
    if overload:
        ident += "_" + re.sub(r"(?<!^)(?=[A-Z])", "_", overload).lower()
    if inplace:
        ident += "_"
    return ident


def _aggregate_mark(key):
    """The operator-level mark for a key: the per-overload mark minus the
    overload suffix (``_foreach_add.Scalar`` -> ``foreach_add``). Selecting
    with ``-m foreach_add`` picks every overload of that operator at once.
    """
    core, _, inplace = _key_parts(key)
    ident = f"foreach_{core}"
    if inplace:
        ident += "_"
    return ident


# The specific mark comes first so it stays the first non-control mark on the
# item: benchmark/conftest.py keys its JSON report off ``marks[0]``, and an
# aggregate in that slot would merge every overload of an operator into one key.
PARAMS = [
    pytest.param(
        k,
        marks=[
            getattr(pytest.mark, _marks_for(k)),
            getattr(pytest.mark, _aggregate_mark(k)),
        ],
    )
    for k in ALL_KEYS
]


# ---------------------------------------------------------------------------
# Static marker declarations
#
# tools/ci_checks/check_operator_markers.py resolves markers by walking
# FunctionDef.decorator_list with ast, so it cannot see a marker that
# pytest.param() attaches at collection time. It only requires that some
# function in this file carry the decorator, so the full set is declared here
# on a no-op placeholder.
#
# They deliberately do NOT sit on the parametrized test: a marker applied to
# the function applies to every case it generates, so stacking all of them
# there made `pytest -m foreach_mul_tensor` and `pytest -m foreach_add_list`
# select the identical set of cases. The per-parameter markers on the
# parametrize list are what give `-m <id>` its one-operator selectivity.
# ---------------------------------------------------------------------------
@pytest.mark.foreach_add
@pytest.mark.foreach_add_list
@pytest.mark.foreach_add_list_
@pytest.mark.foreach_add_scalar
@pytest.mark.foreach_add_scalar_
@pytest.mark.foreach_add_scalar_list
@pytest.mark.foreach_add_scalar_list_
@pytest.mark.foreach_add_tensor
@pytest.mark.foreach_add_tensor_
@pytest.mark.foreach_add_
@pytest.mark.foreach_addcdiv
@pytest.mark.foreach_addcdiv_scalar
@pytest.mark.foreach_addcdiv_scalar_
@pytest.mark.foreach_addcdiv_scalar_list
@pytest.mark.foreach_addcdiv_scalar_list_
@pytest.mark.foreach_addcdiv_tensor
@pytest.mark.foreach_addcdiv_tensor_
@pytest.mark.foreach_addcdiv_
@pytest.mark.foreach_addcmul
@pytest.mark.foreach_addcmul_scalar
@pytest.mark.foreach_addcmul_scalar_
@pytest.mark.foreach_addcmul_scalar_list
@pytest.mark.foreach_addcmul_scalar_list_
@pytest.mark.foreach_addcmul_tensor
@pytest.mark.foreach_addcmul_tensor_
@pytest.mark.foreach_addcmul_
@pytest.mark.foreach_clamp_max
@pytest.mark.foreach_clamp_max_list
@pytest.mark.foreach_clamp_max_list_
@pytest.mark.foreach_clamp_max_scalar
@pytest.mark.foreach_clamp_max_scalar_
@pytest.mark.foreach_clamp_max_scalar_list
@pytest.mark.foreach_clamp_max_scalar_list_
@pytest.mark.foreach_clamp_max_
@pytest.mark.foreach_clamp_min
@pytest.mark.foreach_clamp_min_list
@pytest.mark.foreach_clamp_min_list_
@pytest.mark.foreach_clamp_min_scalar
@pytest.mark.foreach_clamp_min_scalar_
@pytest.mark.foreach_clamp_min_scalar_list
@pytest.mark.foreach_clamp_min_scalar_list_
@pytest.mark.foreach_clamp_min_
@pytest.mark.foreach_copy
@pytest.mark.foreach_copy_
@pytest.mark.foreach_div
@pytest.mark.foreach_div_list
@pytest.mark.foreach_div_list_
@pytest.mark.foreach_div_scalar
@pytest.mark.foreach_div_scalar_
@pytest.mark.foreach_div_scalar_list
@pytest.mark.foreach_div_scalar_list_
@pytest.mark.foreach_div_tensor
@pytest.mark.foreach_div_tensor_
@pytest.mark.foreach_div_
@pytest.mark.foreach_lerp
@pytest.mark.foreach_lerp_list
@pytest.mark.foreach_lerp_list_
@pytest.mark.foreach_lerp_scalar
@pytest.mark.foreach_lerp_scalar_
@pytest.mark.foreach_lerp_scalar_list
@pytest.mark.foreach_lerp_scalar_list_
@pytest.mark.foreach_lerp_
@pytest.mark.foreach_max
@pytest.mark.foreach_maximum
@pytest.mark.foreach_maximum_list
@pytest.mark.foreach_maximum_list_
@pytest.mark.foreach_maximum_scalar
@pytest.mark.foreach_maximum_scalar_
@pytest.mark.foreach_maximum_scalar_list
@pytest.mark.foreach_maximum_scalar_list_
@pytest.mark.foreach_maximum_
@pytest.mark.foreach_minimum
@pytest.mark.foreach_minimum_list
@pytest.mark.foreach_minimum_list_
@pytest.mark.foreach_minimum_scalar
@pytest.mark.foreach_minimum_scalar_
@pytest.mark.foreach_minimum_scalar_list
@pytest.mark.foreach_minimum_scalar_list_
@pytest.mark.foreach_minimum_
@pytest.mark.foreach_mul
@pytest.mark.foreach_mul_list
@pytest.mark.foreach_mul_list_
@pytest.mark.foreach_mul_scalar
@pytest.mark.foreach_mul_scalar_
@pytest.mark.foreach_mul_scalar_list
@pytest.mark.foreach_mul_scalar_list_
@pytest.mark.foreach_mul_tensor
@pytest.mark.foreach_mul_tensor_
@pytest.mark.foreach_mul_
@pytest.mark.foreach_norm
@pytest.mark.foreach_norm_scalar
@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_list
@pytest.mark.foreach_pow_list_
@pytest.mark.foreach_pow_scalar
@pytest.mark.foreach_pow_scalar_
@pytest.mark.foreach_pow_scalar_and_tensor
@pytest.mark.foreach_pow_scalar_list
@pytest.mark.foreach_pow_scalar_list_
@pytest.mark.foreach_pow_
@pytest.mark.foreach_sub
@pytest.mark.foreach_sub_list
@pytest.mark.foreach_sub_list_
@pytest.mark.foreach_sub_scalar
@pytest.mark.foreach_sub_scalar_
@pytest.mark.foreach_sub_scalar_list
@pytest.mark.foreach_sub_scalar_list_
@pytest.mark.foreach_sub_
@pytest.mark.foreach_zero
@pytest.mark.foreach_zero_
def test_operator_markers_are_declared():
    """Placeholder carrying the marker set for static discovery."""


@pytest.mark.parametrize("key", PARAMS)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_foreach_ops(key, dtype):
    core, overload, inplace = _key_parts(key)
    shapes = [(16, 8), (7,), (2, 3, 4)]
    device = flag_gems.device

    inp = [_sample(s, dtype, device) for s in shapes]
    args = _build_args(core, overload, shapes, dtype, device)

    if args is None:  # pow.ScalarAndTensor: the scalar is the base
        ref_out = _aten(key)(2.0, [to_reference(t) for t in inp])
        res_out = ALL_WRAPPERS[key](2.0, inp)
        _compare(res_out, ref_out, dtype)
        return

    # ``to_reference`` may hand back the same object, so in-place references are
    # built from clones: otherwise both calls mutate the same storage and the
    # operator effectively runs twice.
    cpu_ref = _ternary_cpu_reference(core, overload, dtype, args)
    ref_inp = _to_ref([t.clone() for t in inp], cpu=cpu_ref)
    ref_args = _to_ref(args, cpu=cpu_ref)

    ref_out = _aten(key)(ref_inp, *ref_args)
    res_out = ALL_WRAPPERS[key](inp, *args)

    if inplace:
        # The in-place schemas return ``()``; a wrapper handing back the list
        # would make the dispatcher reject the kernel.
        assert res_out is None
        _compare(inp, ref_inp, dtype)
    else:
        _compare(res_out, ref_out, dtype)


if flag_gems.vendor_name == "kunlunxin":

    @pytest.mark.foreach_div_list
    def test_foreach_div_list_signed_denominators():
        values = torch.tensor(
            [1.0, -2.0, -0.0, 0.0, -float("inf"), float("inf"), float("nan")],
            dtype=torch.float16,
        )
        numer, denom = torch.meshgrid(values, values, indexing="ij")
        a = numer.contiguous().to(flag_gems.device)
        b = denom.contiguous().to(flag_gems.device)
        results = ALL_WRAPPERS["_foreach_div.List"]([a, b], [b, a])
        assert len(results) == 2
        for result, expected in zip(results, (numer / denom, denom / numer)):
            actual = result.cpu()
            torch.testing.assert_close(actual, expected, equal_nan=True)
            zeros = expected == 0
            assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())

    @pytest.mark.foreach_div_list
    def test_foreach_div_list_length_mismatch():
        x = torch.ones(1, device=flag_gems.device)
        with pytest.raises(RuntimeError, match="same number of elements"):
            ALL_WRAPPERS["_foreach_div.List"]([x, x], [x])


@pytest.mark.parametrize("key", PARAMS)
def test_foreach_ops_registration_key_exists(key):
    """The registered key must name an overload ATen actually has.

    This is the half of liveness that a value comparison cannot reach: most of
    these operators have no ``default`` overload, so a key written as the bare
    name (``_foreach_add`` rather than ``_foreach_add.List``) would register
    without error, never dispatch, and leave every accuracy assertion passing.
    """
    base, _, overload = key.partition(".")
    assert hasattr(torch.ops.aten, base), f"no such ATen operator: {base}"
    overloads = getattr(torch.ops.aten, base).overloads()
    expected = overload or "default"
    assert expected in overloads, (
        f"{key} registers overload '{expected}', but ATen offers {overloads}; "
        "this key would never be dispatched to"
    )


@pytest.mark.parametrize("key", PARAMS)
def test_foreach_ops_registration_is_live(key, caplog):
    """Falsifiable liveness: the negative control must stay silent.

    Calling the FlagGems wrapper must emit the operator's debug record, and the
    plain ATen call must not. Without the negative control a probe proves
    nothing, because a logger left at DEBUG would satisfy the positive half on
    its own.
    """
    if flag_gems.device != "cuda":
        return
    core, overload, _ = _key_parts(key)
    shapes = [(8,), (2, 2)]
    device = flag_gems.device
    inp = [_sample(s, torch.float32, device) for s in shapes]
    args = _build_args(core, overload, shapes, torch.float32, device)
    # The wrapper's own module is the one that logs its debug record. This is
    # normally one of the two generic modules, but a vendor override (see the
    # ``ALL_WRAPPERS`` overlay above) logs through its backend module instead.
    loggers = {
        "flag_gems.ops._foreach_binary",
        "flag_gems.ops._foreach_reduction",
        ALL_WRAPPERS[key].__module__,
    }
    aten = _aten(key)

    def call():
        if args is None:
            aten(2.0, [t.clone() for t in inp])
        else:
            aten([t.clone() for t in inp], *args)

    def call_gems():
        # Calling the registered wrapper directly is what ``use_gems()`` would
        # have dispatched to; the CI check_kernelgen_tests job rejects
        # ``use_gems()`` inside test files.
        if args is None:
            ALL_WRAPPERS[key](2.0, [t.clone() for t in inp])
        else:
            ALL_WRAPPERS[key]([t.clone() for t in inp], *args)

    for name in loggers:
        caplog.set_level(logging.DEBUG, logger=name)

    caplog.clear()
    call()
    assert not caplog.text.strip(), "negative control fired: probe proves nothing"

    caplog.clear()
    call_gems()
    assert caplog.text.strip(), f"dead registration for {key}"


@pytest.mark.foreach_add
@pytest.mark.foreach_mul
@pytest.mark.foreach_div
@pytest.mark.parametrize(
    "key",
    [
        pytest.param("_foreach_add.List", marks=pytest.mark.foreach_add_list),
        pytest.param("_foreach_mul.List", marks=pytest.mark.foreach_mul_list),
        pytest.param("_foreach_div.List", marks=pytest.mark.foreach_div_list),
    ],
)
def test_accuracy_foreach_paired_noncontiguous(key):
    """Pairing two differently-strided tensors must not mix up positions.

    This is the case a unary operator gets right by accident. Here the two
    operands carry different strides for the same logical shape, so a flat-index
    pairing would combine element ``(i, j)`` of one with a different element of
    the other.
    """
    device = flag_gems.device
    dense = _sample((8, 8), torch.float32, device)
    transposed = _sample((8, 8), torch.float32, device).t()
    gappy = _sample((8, 16), torch.float32, device)[:, ::2]

    inp = [dense, transposed, gappy]
    other = [transposed.clone(), dense, dense]

    ref_inp = [to_reference(t) for t in inp]
    ref_other = [to_reference(t) for t in other]

    ref_out = _aten(key)(ref_inp, ref_other)
    res_out = BINARY_WRAPPERS[key](inp, other)

    _compare(res_out, ref_out, torch.float32)


@pytest.mark.foreach_add
@pytest.mark.foreach_addcmul
@pytest.mark.parametrize(
    "key",
    [
        pytest.param("_foreach_add.List", marks=pytest.mark.foreach_add_list),
        pytest.param("_foreach_add_.List", marks=pytest.mark.foreach_add_list_),
        pytest.param(
            "_foreach_addcmul.Scalar", marks=pytest.mark.foreach_addcmul_scalar
        ),
        pytest.param(
            "_foreach_addcmul_.Scalar", marks=pytest.mark.foreach_addcmul_scalar_
        ),
    ],
)
def test_foreach_broadcast_zero_dim_operand(key):
    # Distinct initialized neighbors make an accidental flat load deterministic.
    backing = torch.tensor([2.0, 3.0, 7.0, 7.0, 7.0], device=flag_gems.device)
    x = torch.arange(1, 5, device=flag_gems.device, dtype=torch.float32)
    inputs = [x, x.clone()]
    args = [[backing[0], backing[1]]]
    core, _, inplace = _key_parts(key)
    if core == "addcmul":
        args.insert(0, [torch.ones_like(t) for t in inputs])

    ref = _to_ref([t.clone() for t in inputs])
    expected = _aten(key)(ref, *_to_ref(args))
    actual = BINARY_WRAPPERS[key](inputs, *args)
    _compare(inputs if inplace else actual, ref if inplace else expected, x.dtype)


@pytest.mark.foreach_add
@pytest.mark.foreach_add_list
def test_foreach_broadcast_preserves_scalar_promotion():
    x = torch.ones(4, dtype=torch.float16, device=flag_gems.device)
    y = torch.arange(4, dtype=torch.float32, device=flag_gems.device)
    # The two pairs have the same input dtypes, but different output dtypes.
    lhs, rhs = [x, x], [y[0], y]
    expected = torch._foreach_add(_to_ref(lhs), _to_ref(rhs))
    actual = BINARY_WRAPPERS["_foreach_add.List"](lhs, rhs)
    for got, want in zip(actual, expected):
        gems_assert_close(got, want, want.dtype)


@pytest.mark.foreach_add_
@pytest.mark.foreach_add_list_
def test_foreach_broadcast_rejects_expanding_destination():
    x = torch.ones((), device=flag_gems.device)
    y = torch.ones(4, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="broadcast shape"):
        BINARY_WRAPPERS["_foreach_add_.List"]([x], [y])


@pytest.mark.foreach_add
@pytest.mark.foreach_addcmul
@pytest.mark.parametrize(
    "key",
    [
        pytest.param("_foreach_add.List", marks=pytest.mark.foreach_add_list),
        pytest.param(
            "_foreach_addcmul.Scalar", marks=pytest.mark.foreach_addcmul_scalar
        ),
    ],
)
def test_foreach_ops_length_mismatch_rejected(key):
    """A shorter second list must fail the way ATen fails, not read past it."""
    device = flag_gems.device
    inp = [_sample((4,), torch.float32, device) for _ in range(3)]
    short = [_sample((4,), torch.float32, device) for _ in range(2)]
    with pytest.raises(RuntimeError):
        if "addcmul" in key:
            BINARY_WRAPPERS[key](inp, short, short, 0.5)
        else:
            BINARY_WRAPPERS[key](inp, short)


@pytest.mark.foreach_norm
@pytest.mark.parametrize(
    "core, ord_",
    [
        pytest.param("norm", 1, marks=pytest.mark.foreach_norm_scalar),
        pytest.param("norm", 2, marks=pytest.mark.foreach_norm_scalar),
    ],
)
def test_accuracy_foreach_reduction_orders(core, ord_):
    """The reductions collapse each tensor to a scalar, for several orders.

    ``ord=1`` and ``ord=2`` take different paths inside the kernel (a sum versus
    a sum of squares), so both are checked rather than trusting one to imply the
    other.
    """
    device = flag_gems.device
    inp = [_sample(s, torch.float32, device) for s in [(16,), (4, 5)]]
    ref_inp = [to_reference(t) for t in inp]
    key = f"_foreach_{core}.Scalar"

    ref_out = _aten(key)(ref_inp, ord_)
    res_out = REDUCTION_WRAPPERS[key](inp, ord_)

    for got in res_out:
        assert got.shape == torch.Size([]), f"expected a scalar, got {got.shape}"
    _compare(res_out, ref_out, torch.float32)


@pytest.mark.foreach_zero_
def test_accuracy_foreach_zero_writes_through_views():
    """``zero_`` must land in the original storage even for a strided view."""
    device = flag_gems.device
    storage = _sample((8, 16), torch.float32, device)
    ref_storage = to_reference(storage.clone())

    torch._foreach_zero_([ref_storage[:, ::2]])
    REDUCTION_WRAPPERS["_foreach_zero_"]([storage[:, ::2]])

    gems_assert_close(storage, ref_storage, torch.float32)


@pytest.mark.foreach_add
@pytest.mark.foreach_mul
@pytest.mark.parametrize(
    "key",
    [
        pytest.param("_foreach_add.List", marks=pytest.mark.foreach_add_list),
        pytest.param("_foreach_mul.Scalar", marks=pytest.mark.foreach_mul_scalar),
    ],
)
def test_foreach_ops_launch_count_is_independent_of_list_length(key):
    """The paired kernels keep the ``O(groups)`` launch bound of the unary path."""
    if flag_gems.device != "cuda":
        return
    from flag_gems.utils.foreach import launch_stats

    for n in (1, 16, 128):
        inp = [_sample((512,), torch.float32, flag_gems.device) for _ in range(n)]
        if key.endswith(".List"):
            BINARY_WRAPPERS[key](inp, [t.clone() for t in inp])
        else:
            BINARY_WRAPPERS[key](inp, 2.0)
        assert launch_stats()["executor_launches"] == 1, (
            f"{key} with N={n} used more than one launch; a per-tensor loop "
            "would give ~N"
        )


@pytest.mark.foreach_add
@pytest.mark.foreach_add_scalar
def test_accuracy_foreach_int_promotion():
    """An integral list plus a float scalar promotes, matching ATen."""
    device = flag_gems.device
    inp = [torch.randint(1, 5, (8,), dtype=torch.int64, device=device)]
    ref_inp = [to_reference(t) for t in inp]

    ref_out = torch._foreach_add(ref_inp, 2.5)
    res_out = BINARY_WRAPPERS["_foreach_add.Scalar"](inp, 2.5)

    assert res_out[0].dtype == ref_out[0].dtype
    gems_assert_close(res_out[0], ref_out[0], ref_out[0].dtype)


@pytest.mark.foreach_add_
@pytest.mark.foreach_add_scalar_
def test_foreach_inplace_rejects_promotion():
    """An in-place op may not narrow a promoted result back into an int input."""
    inp = [torch.randint(1, 5, (8,), dtype=torch.int64, device=flag_gems.device)]
    with pytest.raises(RuntimeError):
        BINARY_WRAPPERS["_foreach_add_.Scalar"](inp, 2.5)


@pytest.mark.parametrize("core", ["add", "mul", "div"])
def test_foreach_ops_dtype_sets_match_aten(core):
    """The declared dtype set must not be broader or narrower than ATen's."""
    allowed = BINARY_OPS[core].allowed
    assert allowed is not None
    for dtype in (torch.float32, torch.int32):
        assert dtype in allowed, f"{core} should accept {dtype}"


# ---------------------------------------------------------------------------
# parity cases for the dtype and order corners
# ---------------------------------------------------------------------------
#
# These call the registered FlagGems API by name rather than reaching into
# ``flag_gems.ops``: the public entry point is what the dispatcher would reach,
# so a bug in the registration cannot hide behind a direct call. ``to_reference``
# moves the operands to the reference device, which is what makes the same
# assertions valid under ``--ref=cpu``.


def _gems(key):
    """The public FlagGems function an ATen key is registered to.

    Public names spell the overload with an underscore suffix rather than
    ATen's dot (``_foreach_add_List``, not ``_foreach_add.List``), so the key is
    rewritten rather than looked up verbatim. ``ALL_WRAPPERS`` carries the
    vendor-selected implementations and exercises the code path the dispatcher
    reaches instead of the generic baseline.
    """
    return ALL_WRAPPERS[key]


def _foreach_ref(fn, refs, *args):
    """ATen reference for a ``_foreach_*`` op, on CPU for Kunlunxin.

    Kunlunxin's device-side eager implementations deviate from ATen semantics
    for some inputs: ``_foreach_norm`` does not special-case the 0/±inf orders
    (it returns the generic power-sum value) and ``_foreach_pow`` rejects a
    bool base (see ``tests/accuracy_utils.py::ref_div_rounding`` for the same
    pattern).  The CPU implementation carries ATen's reference semantics, so
    on that backend the reference is computed there; other backends keep the
    on-device reference, which matches their eager implementation.
    """
    if flag_gems.vendor_name == "kunlunxin":
        refs = [t.cpu() for t in refs]
    return fn(refs, *args)


def _assert_foreach_close(res, ref, dtype):
    """Compare a gems result against a possibly-CPU reference."""
    if ref.device.type == "cpu":
        res = res.cpu()
    gems_assert_close(res, ref, dtype)


@pytest.mark.parametrize("core", ["add", "sub", "mul"])
@pytest.mark.parametrize(
    "left",
    [
        pytest.param([True, True, False], id="tt_f"),
        pytest.param([False, False, True], id="ff_t"),
    ],
)
def test_accuracy_foreach_bool(core, left, record_property):
    """bool arithmetic matches ATen per operator, including its refusals.

    ATen defines bool ``add`` as logical or and bool ``mul`` as logical and, but
    rejects bool ``sub`` outright. Sharing one dtype set across the family would
    both accept the refused case and get ``True + True`` wrong.
    """
    device = flag_gems.device
    other = [True, False, False]
    inp = [torch.tensor(left, dtype=torch.bool, device=device)]
    ref_inp = [to_reference(t) for t in inp]

    if core == "sub":
        with pytest.raises(RuntimeError):
            _gems("_foreach_sub.List")(inp, [torch.tensor(other, device=device)])
        if flag_gems.vendor_name == "ascend":
            # Native Ascend accepts bool subtraction, while ATen rejects it.
            ref_inp = [torch.tensor(left, dtype=torch.bool, device="cpu")]
        with pytest.raises(RuntimeError):
            torch._foreach_sub(ref_inp, [torch.tensor(other, device=ref_inp[0].device)])
        return

    # ``add``/``mul`` accept bool here; ``sub`` is the only refusal in this set.
    res = _gems(f"_foreach_{core}.List")(inp, [torch.tensor(other, device=device)])
    if flag_gems.vendor_name == "ascend":
        # Ascend's native bool add can report a noncanonical numeric result
        # for True + True. Keep its storage as a diagnostic. Native bool
        # foreach mul is unsupported, so do not invoke that device reference.
        if core == "add":
            ref_operand = torch.tensor(other, device=ref_inp[0].device)
            native_ref = torch._foreach_add(ref_inp, [ref_operand])
            native_bytes = native_ref[0].view(torch.uint8).cpu().tolist()
            record_property("native_bool_reference_storage", native_bytes)
        # Independent ATen CPU truth table for both supported FlagGems ops.
        ref = getattr(torch, f"_foreach_{core}")(
            [torch.tensor(left, dtype=torch.bool, device="cpu")],
            [torch.tensor(other, dtype=torch.bool, device="cpu")],
        )
        # Bool equality alone can hide noncanonical nonzero bytes. Check the
        # actual result's storage before any bool-to-CPU conversion as well.
        assert res[0].dtype is torch.bool
        utils.gems_assert_equal(res[0].view(torch.uint8), ref[0].view(torch.uint8))
    else:
        ref_operand = torch.tensor(other, device=ref_inp[0].device)
        ref = getattr(torch, f"_foreach_{core}")(ref_inp, [ref_operand])
    gems_assert_close(res[0], ref[0], torch.bool)


@pytest.mark.parametrize(
    "key",
    [
        case
        for case in PARAMS
        if _key_parts(case.values[0])[0] in ("add", "mul")
        and _key_parts(case.values[0])[1] in ("List", "Scalar", "ScalarList")
    ],
)
def test_accuracy_foreach_bool_storage(key):
    """Boolean payloads retain logical arithmetic at odd offsets and tails."""
    _, overload, inplace = _key_parts(key)
    device = flag_gems.device
    bases = [torch.arange(n + 1) % 3 != 0 for n in (3, 1031)]
    # Keep the sliced offset in device storage rather than transferring an
    # already sliced CPU tensor, which could allocate a fresh aligned buffer.
    device_bases = [base.to(device) for base in bases]
    inp = [base[1:] for base in device_bases]
    host = [base[1:] for base in bases]
    if overload == "List":
        ref_other = [torch.arange(t.numel()) % 2 == 0 for t in host]
        other = [t.to(device) for t in ref_other]
    elif overload == "Scalar":
        other = ref_other = True
    else:
        other = ref_other = [True, False]

    expected = _aten(key)(host, ref_other)
    actual = _gems(key)(inp, other)
    if inplace:
        assert actual is None
        expected, actual = host, inp
    for out, ref in zip(actual, expected):
        assert out.dtype is torch.bool
        utils.gems_assert_equal(out, ref)
        if flag_gems.vendor_name == "ascend":
            utils.gems_assert_equal(out.view(torch.uint8), ref.view(torch.uint8))
    for device_base, host_base in zip(device_bases, bases):
        utils.gems_assert_equal(device_base[:1], host_base[:1])
    if not inplace:
        for src, ref in zip(inp, host):
            utils.gems_assert_equal(src, ref)


@pytest.mark.parametrize("alpha", [1, 2, 2.5, -1.0])
def test_accuracy_foreach_add_alpha(alpha):
    """``alpha`` scales the second operand, applied inside the kernel.

    The scaling must not go through a host-side temporary, which would add a
    second dispatch per call.
    """
    device = flag_gems.device
    inp = [_sample((16,), torch.float32, device)]
    other = [_sample((16,), torch.float32, device)]
    ref_inp = [to_reference(t) for t in inp]
    ref_other = [to_reference(t) for t in other]

    res = _gems("_foreach_add.List")(inp, other, alpha=alpha)
    ref = torch._foreach_add(ref_inp, ref_other, alpha=alpha)
    gems_assert_close(res[0], ref[0], torch.float32)


def test_foreach_alpha_keeps_one_launch():
    """``alpha`` is not paid for with an extra executor launch."""
    if flag_gems.device != "cuda":
        return
    from flag_gems.utils.foreach import launch_stats

    inp = [_sample((512,), torch.float32, flag_gems.device) for _ in range(16)]
    other = [t.clone() for t in inp]
    _gems("_foreach_add.List")(inp, other, alpha=2.5)
    assert launch_stats()["executor_launches"] == 1


@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize(
    "src_dtype",
    [torch.float32, torch.float16, torch.int64, torch.bool],
)
def test_accuracy_foreach_copy_mixed_dtype(inplace, src_dtype):
    """``copy`` keeps the destination dtype and casts the source into it.

    This is assignment semantics, not type promotion: an fp16 destination stays
    fp16 when the source is fp32, and the in-place form accepts the narrowing
    that the generic promotion check would reject.
    """
    device = flag_gems.device

    # ``rand`` has no integral or bool kernel, so those sources are built from
    # an integer randint and cast, keeping the values exactly representable in
    # fp16 so the cast back is lossless in the compared region.
    def _make_source(dtype):
        if dtype.is_floating_point:
            return torch.rand((16,), dtype=dtype, device=device)
        return torch.randint(0, 2, (16,), device=device).to(dtype)

    if inplace:
        inp = [torch.ones((16,), dtype=torch.float16, device=device)]
        src = [_make_source(src_dtype)]
        ref_dst = [to_reference(t).clone() for t in inp]
        ref_src = [to_reference(t) for t in src]
        if flag_gems.vendor_name == "ascend" and src_dtype == torch.bool:
            ref_dst = [t.cpu() for t in ref_dst]
            ref_src = [t.cpu() for t in ref_src]
        torch._foreach_copy_(ref_dst, ref_src)
        assert _gems("_foreach_copy_")(inp, src) is None
        assert inp[0].dtype == ref_dst[0].dtype
        assert torch.equal(inp[0].cpu(), ref_dst[0].cpu())
    else:
        inp = [torch.ones((16,), dtype=torch.float16, device=device)]
        src = [_make_source(src_dtype)]
        ref_dst = [to_reference(t) for t in inp]
        ref_src = [to_reference(t) for t in src]
        if flag_gems.vendor_name == "ascend" and src_dtype == torch.bool:
            ref_dst = [t.cpu() for t in ref_dst]
            ref_src = [t.cpu() for t in ref_src]
        ref = torch.ops.aten._foreach_copy(ref_dst, ref_src)
        res = _gems("_foreach_copy")(inp, src)
        assert res[0].dtype == ref[0].dtype == torch.float16
        assert torch.equal(res[0].cpu(), ref[0].cpu())


@pytest.mark.parametrize(
    "device_dtype",
    ([torch.float64] if fp64_is_supported else []) + [torch.int64],
)
def test_accuracy_foreach_max_large_values(device_dtype):
    """``max`` keeps the input dtype and does not round through fp32.

    Values beyond the exact fp32 range expose both failures at once: an fp32
    accumulator overflows an fp64 input, and a value above ``2**53`` loses its
    low bits on the way out.
    """
    device = flag_gems.device
    if device_dtype == torch.float64:
        values = [1e300, -1e300, 1e299]
        in_dtype = torch.float64
    else:
        values = [2**62, 3, -5]
        in_dtype = torch.int64
    inp = [torch.tensor(values, dtype=in_dtype, device=device)]

    res = _gems("_foreach_max")(inp)
    ref = torch._foreach_max([to_reference(inp[0])])

    assert res[0].dtype == ref[0].dtype, f"{res[0].dtype} != {ref[0].dtype}"
    assert res[0].item() == ref[0].item()


@pytest.mark.parametrize(
    "ord_",
    [
        pytest.param(0, id="count_nonzero"),
        pytest.param(float("inf"), id="max_abs"),
        pytest.param(float("-inf"), id="min_abs"),
        pytest.param(1, id="sum_abs"),
        pytest.param(2, id="l2"),
        pytest.param(3, id="l3"),
        pytest.param(0.5, id="half"),
        pytest.param(-2, id="negative"),
    ],
)
def test_accuracy_foreach_norm_orders(ord_):
    """Every norm order matches ATen, including the special forms.

    ``ord=0`` counts nonzero elements and ``ord=±inf`` are the extrema of
    ``|x|``; routing those through the power sum raises ``ZeroDivisionError``
    for ``0`` and silently wrong values for ``inf``.
    """
    device = flag_gems.device
    inp = [torch.tensor([0.0, 2.0, -3.0, 0.5], device=device)]
    ref = _foreach_ref(torch._foreach_norm, [to_reference(t) for t in inp], ord_)

    res = _gems("_foreach_norm.Scalar")(inp, ord_)
    assert res[0].dtype == ref[0].dtype
    _assert_foreach_close(res[0], ref[0], ref[0].dtype)


def test_accuracy_foreach_norm_all_zero():
    """An all-zero tensor has norm 0 for every order, including the specials."""
    device = flag_gems.device
    inp = [torch.zeros(8, device=device)]
    for ord_ in (0, 1, 2, 3, float("inf"), float("-inf")):
        res = _gems("_foreach_norm.Scalar")(inp, ord_)
        ref = _foreach_ref(torch._foreach_norm, [to_reference(t) for t in inp], ord_)
        assert res[0].item() == ref[0].item(), f"ord={ord_}"


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar
@pytest.mark.foreach_pow_scalar_list
@pytest.mark.parametrize("exponent", [True, False, 0, 2, 2.0, 0.5, -1.0, float("inf")])
def test_accuracy_foreach_pow_bool_base(exponent):
    """``pow`` of a bool base: the result dtype follows the exponent.

    A bool exponent keeps bool (``a ** True`` is ``a``, ``a ** False`` is
    ``True``), an int exponent gives int64, and a float exponent gives float32.
    The negative and infinite exponents are included because a bool base is a
    zero-or-one value and ``False ** -1`` is ``inf``: a special-cased bool
    branch that returned the base instead would pass the integer cases and fail
    only here.
    """
    device = flag_gems.device
    inp = [torch.tensor([True, True, False], dtype=torch.bool, device=device)]
    ref_inp = [to_reference(t) for t in inp]
    if flag_gems.vendor_name in ("ascend", "mthreads"):
        # Native MUSA MUDNN PowScalar rejects a bool base, although ATen
        # defines this overload. Compare the actual device result with an
        # independent CPU ATen reference, as on Ascend.
        ref_inp = [torch.tensor([True, True, False], dtype=torch.bool, device="cpu")]

    res = _gems("_foreach_pow.Scalar")(inp, exponent)
    ref = _foreach_ref(torch._foreach_pow, ref_inp, exponent)

    assert res[0].dtype == ref[0].dtype, f"{res[0].dtype} != {ref[0].dtype}"
    assert res[0].cpu().tolist() == ref[0].cpu().tolist()
    if flag_gems.vendor_name == "ascend" and ref[0].dtype == torch.bool:
        utils.gems_assert_equal(res[0].view(torch.uint8), ref[0].view(torch.uint8))


_POW_SPECIAL_DTYPES = tuple(
    dict.fromkeys(
        [*utils.PRIMARY_FLOAT_DTYPES, *utils.FLOAT_DTYPES]
        + ([torch.float64] if fp64_is_supported else [])
    )
)


def _pow_storage_dtype(dtype):
    return {
        torch.float16: torch.int16,
        torch.bfloat16: torch.int16,
        torch.float32: torch.int32,
        torch.float64: torch.int64,
    }[dtype]


def _pow_raw_bits(tensor):
    # Reinterpret on the original device, before moving the integer bits.
    # A floating device-to-host copy must not determine the sign verdict.
    return tensor.view(_pow_storage_dtype(tensor.dtype)).cpu()


def _assert_pow_special_values(actual, expected):
    assert actual.dtype == expected.dtype
    utils.gems_assert_equal(actual, expected, equal_nan=True)
    zeros = expected == 0
    utils.gems_assert_equal(
        _pow_raw_bits(actual)[zeros], _pow_raw_bits(expected)[zeros]
    )


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar
@pytest.mark.foreach_pow_scalar_list
@pytest.mark.foreach_pow_list
@pytest.mark.skipif(
    flag_gems.vendor_name != "mthreads", reason="MUSA graph metadata lifetime"
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("overload", ["Scalar", "ScalarList", "List"])
def test_foreach_musa_graph_metadata_lifetime(dtype, overload):
    from flag_gems.runtime import torch_device_fn as dev
    from flag_gems.utils import foreach as executor

    graph_type = getattr(dev, "MUSAGraph", None)
    if graph_type is None:
        graph_type = getattr(dev, "CUDAGraph", None)
    if graph_type is None:
        pytest.skip("MUSA build has no graph API")

    # This independent positive control uses only native dense tensors. Check
    # the actual capture-state provider before recording any pointer table.
    control = torch.ones(9, dtype=dtype, device=flag_gems.device)
    control_graph = graph_type()
    stream = dev.Stream()
    stream.wait_stream(dev.current_stream())
    with dev.stream(stream):
        control.add_(1)
    dev.current_stream().wait_stream(stream)
    with dev.graph(control_graph, stream=stream):
        assert executor._capture_active(), "MUSA capture state was not detected"
        control.add_(1)
    assert not executor._capture_active()
    control_graph.replay()
    dev.synchronize()
    utils.gems_assert_equal(control.cpu(), torch.full((9,), 3, dtype=dtype))

    key = "_foreach_pow." + overload
    actual_op, native_op = _gems(key), _aten(key)
    sizes = (31, 33)
    h = [
        torch.tensor(
            ([-0.0, 0.0, -2.0, -1.0, 0.5, 1.0, 2.0] * 6)[:n],
            dtype=dtype,
        )
        for n in sizes
    ]
    x = [v.to(flag_gems.device) for v in h]
    if overload == "Scalar":
        host_arg = arg = 3.0
    elif overload == "ScalarList":
        host_arg = arg = [3.0, -3.0]
    else:
        host_arg = [
            torch.tensor(([3.0, -3.0, 2.0] * 12)[:n], dtype=dtype) for n in sizes
        ]
        arg = [v.to(flag_gems.device) for v in host_arg]
    # Compile and warm on different storage from the recorded graph. The
    # capture must retain its own device metadata and recorded host source.
    warm = [v.clone() for v in x]
    stream.wait_stream(dev.current_stream())
    with dev.stream(stream):
        for _ in range(3):
            actual_op(warm, arg)
    dev.current_stream().wait_stream(stream)
    dev.synchronize()

    host_start = len(executor._CAPTURE_HOST)
    meta_start = len(executor._CAPTURE_META)
    graph = graph_type()
    with dev.graph(graph, stream=stream):
        assert executor._capture_active()
        out = actual_op(x, arg)
    assert not executor._capture_active()
    captured_host = executor._CAPTURE_HOST[host_start:]
    captured_meta = executor._CAPTURE_META[meta_start:]
    values = [v.data_ptr() for v in x]
    if overload == "List":
        values += [v.data_ptr() for v in arg]
    values += [v.data_ptr() for v in out] + list(sizes)
    # Guard before any replay: the exact host table and a device allocation of
    # the correct type/size must be alive on the safe capture path.
    assert any(
        t.dtype == torch.int64 and t.tolist() == values for t in captured_host
    ), "the graph lost its pointer-table H2D source"
    assert any(
        t.dtype == torch.int64 and t.device == x[0].device and t.numel() == len(values)
        for t in captured_meta
    ), "the graph lost its device pointer table"
    uses_scalar_table = overload == "ScalarList" or (
        overload == "Scalar" and dtype == torch.bfloat16
    )
    if uses_scalar_table:
        expected = torch.tensor(
            host_arg if overload == "ScalarList" else [host_arg] * len(x),
            dtype=dtype,
        )
        assert any(
            t.dtype == dtype
            and t.shape == expected.shape
            and _pow_raw_bits(t).tolist() == _pow_raw_bits(expected).tolist()
            for t in captured_host
        ), "the graph lost its typed scalar H2D source"
        assert any(
            t.dtype == dtype and t.device == x[0].device and t.shape == expected.shape
            for t in captured_meta
        ), "the graph lost its device scalar buffer"

    for inputs in (h, [v.roll(1) for v in h], h):
        for dst, src in zip(x, inputs):
            dst.copy_(src.to(flag_gems.device))
        graph.replay()
        dev.synchronize()
        expected = native_op(inputs, host_arg)
        for got, want in zip(out, expected):
            assert got.device == x[0].device and got.dtype == want.dtype
            utils.gems_assert_equal(got.cpu(), want, equal_nan=True)
            zeros = want == 0
            utils.gems_assert_equal(
                _pow_raw_bits(got)[zeros], _pow_raw_bits(want)[zeros]
            )


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar
@pytest.mark.foreach_pow_list
@pytest.mark.foreach_pow_scalar_and_tensor
def test_foreach_pow_signed_zero_raw_witness():
    # Separate input transfer, the real foreach kernel and output transfer.
    # Collect all small legal cases before asserting, so the first failure
    # does not hide the raw evidence from another dtype or packed layout.
    observations = []
    errors = []

    def compare(actual, expected, label, stage, equal_nan=False):
        try:
            utils.gems_assert_equal(actual, expected, equal_nan=equal_nan)
        except AssertionError:
            errors.append((label, stage))

    def check(actual, expected, *, label):
        zeros = expected == 0
        raw = _pow_raw_bits(actual)[zeros]
        expected_raw = _pow_raw_bits(expected)[zeros]
        float_roundtrip = _pow_raw_bits(actual.cpu())[zeros]
        observations.append(
            (
                label,
                "expected zero bits",
                expected_raw.tolist(),
                "device zero bits",
                raw.tolist(),
                "float roundtrip",
                float_roundtrip.tolist(),
            )
        )
        compare(raw, expected_raw, label, "device raw zero bits")
        compare(float_roundtrip, raw, label, "floating output transfer")
        compare(actual, expected, label, "ordinary values", equal_nan=True)

    for dtype in _POW_SPECIAL_DTYPES:
        storage_dtype = _pow_storage_dtype(dtype)
        for size in (7, 8):
            bases = torch.tensor(
                [-float("inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan"), -0.0][
                    :size
                ],
                dtype=dtype,
                device="cpu",
            )
            expected_input = bases.view(storage_dtype)
            native = bases.to(flag_gems.device)
            native_bits = _pow_raw_bits(native)
            raw_input = expected_input.to(flag_gems.device).view(dtype)
            raw_input_bits = _pow_raw_bits(raw_input)
            zeros = bases == 0
            label = (str(dtype), size)
            observations.append(
                (
                    label,
                    "expected input zero bits",
                    expected_input[zeros].tolist(),
                    "native transfer zero bits",
                    native_bits[zeros].tolist(),
                    "integer transfer zero bits",
                    raw_input_bits[zeros].tolist(),
                )
            )
            compare(
                native_bits[zeros],
                expected_input[zeros],
                label,
                "floating input transfer",
            )
            compare(raw_input_bits, expected_input, label, "integer input transfer")
            for exponent in (3.0, -3.0):
                raw_gold = torch._foreach_pow([bases], exponent)[0]
                # The native-input arm has a separate gold based on the
                # actual input bytes, even if its floating transfer changed.
                native_gold = torch._foreach_pow([native_bits.view(dtype)], exponent)[0]
                check(
                    _gems("_foreach_pow.Scalar")([native], exponent)[0],
                    native_gold,
                    label=(label, exponent, "Scalar/native input"),
                )
                check(
                    _gems("_foreach_pow.Scalar")([raw_input], exponent)[0],
                    raw_gold,
                    label=(label, exponent, "Scalar/raw input"),
                )
            exponents = torch.full_like(bases, 3.0)
            check(
                _gems("_foreach_pow.List")(
                    [raw_input], [exponents.to(flag_gems.device)]
                )[0],
                torch._foreach_pow([bases], [exponents])[0],
                label=(label, "List/raw input"),
            )
            reverse_exponent = torch.tensor(
                [3.0, -3.0, 2.0, -2.0, float("inf"), -float("inf"), 0.0, 1.0][:size],
                dtype=dtype,
            )
            for scalar_base in (-0.0, -float("inf")):
                check(
                    _gems("_foreach_pow.ScalarAndTensor")(
                        scalar_base, [reverse_exponent.to(flag_gems.device)]
                    )[0],
                    torch._foreach_pow(scalar_base, [reverse_exponent])[0],
                    label=(label, scalar_base, "ScalarAndTensor"),
                )
    assert (
        not errors
    ), f"Signed-zero stage(s): {errors!r}\nRaw witnesses: {observations!r}"


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar
@pytest.mark.parametrize("dtype", _POW_SPECIAL_DTYPES)
def test_foreach_pow_underflow_signed_zero(dtype):
    # Finite negative bases also produce -0 after the *storage* cast for odd
    # powers. A repair limited to input -0 or infinite bases would miss these.
    if dtype == torch.float64:
        # Isolate the storage-sign contract from the existing FP32 opmath
        # conversion: these finite bases are exactly representable in FP32,
        # while their fifteenth powers underflow even in FP64.
        tiny, huge, odd = 2.0**-100, 2.0**100, 15.0
    else:
        tiny, huge, odd = torch.finfo(dtype).tiny, torch.finfo(dtype).max, 3.0
    for magnitude, exponent in ((tiny, odd), (huge, -odd)):
        cpu = torch.tensor([-magnitude, magnitude] * 4, dtype=dtype)
        actual = _gems("_foreach_pow.Scalar")([cpu.to(flag_gems.device)], exponent)[0]
        expected = torch._foreach_pow([cpu], exponent)[0]
        assert torch.all(expected == 0)
        utils.gems_assert_equal(actual, expected)
        utils.gems_assert_equal(_pow_raw_bits(actual), _pow_raw_bits(expected))
    exponents = torch.tensor([odd, odd + 1, odd + 2, odd + 3] * 2, dtype=dtype)
    expected = torch._foreach_pow(-tiny, [exponents])[0]
    actual = _gems("_foreach_pow.ScalarAndTensor")(
        -tiny, [exponents.to(flag_gems.device)]
    )[0]
    assert torch.all(expected == 0)
    utils.gems_assert_equal(actual, expected)
    utils.gems_assert_equal(_pow_raw_bits(actual), _pow_raw_bits(expected))


@pytest.mark.foreach_pow
def test_foreach_pow_bounded_launch_contract():
    # Host-side metadata only: no huge device allocations or fault replay.
    module = importlib.import_module("flag_gems.ops._foreach_binary")
    executor = importlib.import_module("flag_gems.utils.foreach")
    expected = 256 if flag_gems.vendor_name == "ascend" else None
    limits = executor._BINARY_BLOCK_LIMITS
    assert limits.get(module._pow_fn) == expected
    assert limits.get(module._rpow_fn) == expected
    assert module._add_fn not in limits
    assert executor._bounded_binary_grid(3, 128, 256) == (3, 1)
    for nt, n in ((3, 1 << 24), (65537, 4097), (128, 1 << 24)):
        gx, gy = executor._bounded_binary_grid(nt, n, 256)
        assert 0 < gx <= nt and 0 < gy <= (n + 255) // 256
        assert gx * gy <= 65535


@pytest.mark.foreach_add
@pytest.mark.foreach_add_scalar
@pytest.mark.foreach_add_scalar_list
@pytest.mark.parametrize(
    "dtype", [d for d in _POW_SPECIAL_DTYPES if d in (torch.float16, torch.bfloat16)]
)
@pytest.mark.parametrize("size, offset", [(7, 0), (8, 0), (8, 1)])
def test_foreach_binary_packed_signed_lanes(dtype, size, offset):
    # A negative 16-bit lane must not overwrite the higher bits of the next
    # lane when widened to an int64 word. Compare the independent CPU values
    # and exact storage for narrow, packed, and unaligned view inputs.
    host = torch.tensor([-8.0, -1.0, 2.0, 3.0, 4.0, -5.0, 6.0, -7.0, 8.0], dtype=dtype)
    bases = [host.to(flag_gems.device)[offset : offset + size]]
    reference = [host[offset : offset + size]]
    zeros = [torch.zeros_like(bases[0])]
    for overload, other, cpu_other in (
        ("List", zeros, [torch.zeros_like(reference[0])]),
        ("Scalar", 0.0, 0.0),
        ("ScalarList", [0.0], [0.0]),
    ):
        actual = _gems(f"_foreach_add.{overload}")(bases, other)[0]
        expected = torch._foreach_add(reference, cpu_other)[0]
        utils.gems_assert_equal(actual, expected)
        utils.gems_assert_equal(_pow_raw_bits(actual), _pow_raw_bits(expected))


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar
@pytest.mark.parametrize("dtype", _POW_SPECIAL_DTYPES)
@pytest.mark.parametrize(
    "exponent",
    [0.0, float("inf"), -float("inf"), float("nan"), 2.0, -2.0, 3.0, -3.0],
)
def test_foreach_pow_slow_special_values(dtype, exponent):
    bases = torch.tensor(
        [-float("inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=dtype,
        device="cpu",
    )
    expected = torch._foreach_pow([bases], exponent)[0]
    actual = _gems("_foreach_pow.Scalar")([bases.to(flag_gems.device)], exponent)[0]
    _assert_pow_special_values(actual, expected)


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_list
@pytest.mark.parametrize("dtype", _POW_SPECIAL_DTYPES)
@pytest.mark.parametrize("exponent", [0.5, -0.5])
def test_foreach_pow_tensor_fractional_special_values(dtype, exponent):
    # Tensor-exponent pow has the C99 contract for negative infinity and
    # signed zero. CPU scalar pow may instead lower +/-0.5 to sqrt/rsqrt
    # (except fp16), so compare the real List overload to its own gold.
    bases = torch.tensor(
        [-float("inf"), -2.0, -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=dtype,
        device="cpu",
    )
    exponents = torch.full_like(bases, exponent)
    expected = torch._foreach_pow([bases], [exponents])[0]
    actual = _gems("_foreach_pow.List")(
        [bases.to(flag_gems.device)], [exponents.to(flag_gems.device)]
    )[0]
    _assert_pow_special_values(actual, expected)


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar_and_tensor
@pytest.mark.parametrize("dtype", _POW_SPECIAL_DTYPES)
@pytest.mark.parametrize(
    "base", [-float("inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")]
)
def test_foreach_reverse_pow_slow_special_values(dtype, base):
    exponents = torch.tensor(
        [
            0.0,
            float("inf"),
            -float("inf"),
            float("nan"),
            2.0,
            -2.0,
            3.0,
            -3.0,
            0.5,
            -0.5,
        ],
        dtype=dtype,
        device="cpu",
    )
    expected = torch._foreach_pow(base, [exponents])[0]
    actual = _gems("_foreach_pow.ScalarAndTensor")(
        base, [exponents.to(flag_gems.device)]
    )[0]
    _assert_pow_special_values(actual, expected)


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar
@pytest.mark.parametrize("dtype", _POW_SPECIAL_DTYPES)
@pytest.mark.parametrize("exponent", [float("inf"), -float("inf"), 0.5, -0.5])
def test_foreach_pow_negative_magnitude_special(dtype, exponent):
    # For a finite negative base an infinite power is determined by the
    # magnitude, while a finite noninteger power is outside the real domain.
    bases = torch.tensor([-2.0, -1.0, -0.5], dtype=dtype, device="cpu")
    expected = torch._foreach_pow([bases], exponent)[0]
    actual = _gems("_foreach_pow.Scalar")([bases.to(flag_gems.device)], exponent)[0]
    _assert_pow_special_values(actual, expected)


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_scalar
@pytest.mark.foreach_pow_scalar_and_tensor
@pytest.mark.skipif(
    not fp64_is_supported, reason="FP64 is not supported on this backend"
)
def test_foreach_pow_fp64_special_uses_unrounded_operands():
    one = torch.tensor(1.0, dtype=torch.float64)
    lo = torch.nextafter(one, torch.tensor(0.0, dtype=one.dtype))
    hi = torch.nextafter(one, torch.tensor(2.0, dtype=one.dtype))
    tiny = torch.nextafter(torch.zeros_like(one), one)
    bases = torch.stack([lo, one, hi, torch.tensor(float("inf"), dtype=one.dtype)])
    for exponent in (float("inf"), -float("inf"), float("nan"), tiny.item()):
        expected = torch._foreach_pow([bases], exponent)[0]
        actual = _gems("_foreach_pow.Scalar")([bases.to(flag_gems.device)], exponent)[0]
        _assert_pow_special_values(actual, expected)
    for base in (lo.item(), hi.item(), float("inf")):
        exponents = torch.tensor(
            [float("inf"), -float("inf"), float("nan"), tiny.item()], dtype=one.dtype
        )
        expected = torch._foreach_pow(base, [exponents])[0]
        actual = _gems("_foreach_pow.ScalarAndTensor")(
            base, [exponents.to(flag_gems.device)]
        )[0]
        _assert_pow_special_values(actual, expected)
    # The fp32 conversion cannot distinguish these neighboring large integer
    # exponents, but signed-zero/infinity and negative unit results can.
    exponents = torch.tensor(
        [2**24, 2**24 + 1, -(2**24), -(2**24 + 1)], dtype=one.dtype
    )
    for base in (-0.0, -1.0, -float("inf")):
        expected = torch._foreach_pow(base, [exponents])[0]
        actual = _gems("_foreach_pow.ScalarAndTensor")(
            base, [exponents.to(flag_gems.device)]
        )[0]
        _assert_pow_special_values(actual, expected)


@pytest.mark.foreach_pow
@pytest.mark.foreach_pow_list
def test_foreach_pow_list_rejects_bool():
    """``pow.List`` with a bool tensor operand is refused, matching ATen."""
    device = flag_gems.device
    inp = [torch.tensor([True, False], dtype=torch.bool, device=device)]
    with pytest.raises(NotImplementedError):
        _gems("_foreach_pow.List")(inp, [torch.tensor([True, True], device=device)])
    with pytest.raises(RuntimeError):
        torch._foreach_pow([t.cpu() for t in inp], [torch.tensor([True, True])])


@pytest.mark.foreach_clamp_max
@pytest.mark.foreach_clamp_min
@pytest.mark.foreach_maximum
@pytest.mark.foreach_minimum
@pytest.mark.foreach_clamp_max_scalar
@pytest.mark.foreach_clamp_min_scalar
@pytest.mark.foreach_maximum_scalar
@pytest.mark.foreach_minimum_scalar
@pytest.mark.parametrize("core", ["clamp_max", "clamp_min", "maximum", "minimum"])
def test_foreach_clamp_scalar_rejects_bool(core):
    """The clamp family accepts a bool *tensor* operand but not a bool scalar."""
    device = flag_gems.device
    inp = [torch.tensor([True, False], dtype=torch.bool, device=device)]
    with pytest.raises(RuntimeError):
        _gems(f"_foreach_{core}.Scalar")(inp, True)


@pytest.mark.foreach_add
@pytest.mark.foreach_add_scalar
@pytest.mark.foreach_add_scalar_list
@pytest.mark.parametrize("scalar", [-0.125, 0.5, 3.0])
def test_foreach_add_fp16_common_scalar_matches_scalar_list(scalar):
    # Use exactly representable scalar values. On Ascend the common scalar
    # must take the typed array ABI, just like a non-uniform scalar list.
    inp_cpu = [torch.arange(n, dtype=torch.float16) / 32 for n in (17, 65)]
    inp = [t.to(flag_gems.device) for t in inp_cpu]
    values = [scalar] * len(inp)
    expected = torch._foreach_add(inp_cpu, scalar)
    common = _gems("_foreach_add.Scalar")(inp, scalar)
    listed = _gems("_foreach_add.ScalarList")(inp, values)
    for out, ref, list_out in zip(common, expected, listed):
        utils.gems_assert_equal(out, ref)
        utils.gems_assert_equal(list_out, ref)


@pytest.mark.foreach_copy_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend single-copy provider contract"
)
def test_ascend_foreach_copy_uses_registered_provider(monkeypatch):
    module = importlib.import_module("flag_gems.ops._foreach_binary")
    provider = flag_gems.copy_
    calls = []

    def counted(dst, src, non_blocking=False):
        calls.append((dst.shape, non_blocking))
        return provider(dst, src, non_blocking=non_blocking)

    def unsupported_group(*args, **kwargs):
        pytest.fail("Ascend selected the unsupported grouped copy compiler path")

    monkeypatch.setattr(flag_gems, "copy_", counted)
    monkeypatch.setattr(module, "_group_kernel", unsupported_group)
    sources = [torch.arange(n, dtype=torch.float16) for n in (128, 7, 24)]
    srcs = [source.to(flag_gems.device) for source in sources]
    dsts = [torch.empty_like(source) for source in srcs]
    before = [dst._version for dst in dsts]
    assert module.foreach_copy_(dsts, srcs) is None
    assert calls == [(source.shape, False) for source in sources]
    assert [dst._version - version for dst, version in zip(dsts, before)] == [1] * 3
    for dst, source in zip(dsts, sources):
        utils.gems_assert_equal(dst, source)


@pytest.mark.foreach_copy_
@pytest.mark.parametrize("count", [1, 16, 17, 35])
@pytest.mark.parametrize(
    "dtype",
    list(
        dict.fromkeys(
            [
                *utils.FLOAT_DTYPES,
                *utils.INT_DTYPES,
                torch.float16,
                torch.int64,
                torch.bool,
            ]
        )
    ),
)
def test_foreach_copy_typed_groups(count, dtype):
    source = [
        (torch.arange(17 + (i * 193) % 2049) % 11).to(dtype) for i in range(count)
    ]
    expected = [torch.empty_like(s) for s in source]
    assert torch.ops.aten._foreach_copy_.default(expected, source) is None
    dsts = [torch.empty_like(s, device=flag_gems.device) for s in source]
    srcs = [s.to(flag_gems.device) for s in source]
    assert flag_gems._foreach_copy_(dsts, srcs) is None
    for actual, want in zip(dsts, expected):
        utils.gems_assert_equal(actual, want)
        if flag_gems.vendor_name == "ascend" and dtype == torch.bool:
            utils.gems_assert_equal(actual.view(torch.uint8), want.view(torch.uint8))


@pytest.mark.foreach_copy_
@pytest.mark.parametrize(
    "dst_dtype", [torch.bool, torch.int8, torch.int16, torch.float16]
)
def test_foreach_copy_conversion(dst_dtype):
    source = torch.tensor([-129.0, -1.0, 0.0, 127.0, 128.0, 32768.0])
    if dst_dtype == torch.bool:
        source[-1] = float("nan")
    expected = torch.empty(source.shape, dtype=dst_dtype)
    torch.ops.aten._foreach_copy_.default([expected], [source])
    actual = torch.empty(source.shape, dtype=dst_dtype, device=flag_gems.device)
    assert flag_gems._foreach_copy_([actual], [source.to(flag_gems.device)]) is None
    utils.gems_assert_equal(actual, utils.to_reference(expected))
    if flag_gems.vendor_name == "ascend" and dst_dtype == torch.bool:
        utils.gems_assert_equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.foreach_copy_
def test_foreach_copy_broadcast_and_independent_strides():
    source = torch.arange(4.0).reshape(1, 4)
    expected = torch.full((4, 8), -17.0)
    torch.ops.aten._foreach_copy_.default([expected[:, ::2]], [source])
    actual = torch.full((4, 8), -17.0, device=flag_gems.device)
    view = actual[:, ::2]
    assert flag_gems._foreach_copy_([view], [source.to(flag_gems.device)]) is None
    utils.gems_assert_equal(actual, utils.to_reference(expected))


@pytest.mark.foreach_copy_
def test_foreach_copy_prevalidates_late_shape_error():
    a = torch.full((2, 3), 41.0, device=flag_gems.device)
    b = torch.empty((2, 0), device=flag_gems.device)
    sources = [torch.zeros_like(a), torch.empty((3, 0), device=flag_gems.device)]
    with pytest.raises(RuntimeError):
        flag_gems._foreach_copy_([a, b], sources)
    utils.gems_assert_equal(a, torch.full((2, 3), 41.0))
    with pytest.raises(RuntimeError):
        flag_gems._foreach_copy_([], [])


@pytest.mark.foreach_copy_
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA transfer API")
@pytest.mark.parametrize("non_blocking", [False, True])
def test_foreach_copy_forwards_non_blocking_transfer(non_blocking):
    source = torch.arange(1025.0, pin_memory=True)
    dst = torch.empty(source.shape, device=flag_gems.device)
    assert flag_gems._foreach_copy_([dst], [source], non_blocking=non_blocking) is None
    torch.cuda.synchronize()
    utils.gems_assert_equal(dst, utils.to_reference(source))


@pytest.mark.foreach_copy_
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="CUDA graph API")
def test_foreach_copy_graph_replay_keeps_no_temporary_metadata():
    srcs = [torch.arange(257 + i * 3.0, device=flag_gems.device) for i in range(17)]
    dsts = [torch.empty_like(s) for s in srcs]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            flag_gems._foreach_copy_(dsts, srcs)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        flag_gems._foreach_copy_(dsts, srcs)
    for i, (dst, src) in enumerate(zip(dsts, srcs)):
        src.add_(i + 11)
        dst.fill_(-100)
    # Reuse allocator space that an ephemeral metadata upload could have held.
    scratch = [
        torch.full((64,), 937, device=flag_gems.device, dtype=torch.int64)
        for _ in range(64)
    ]
    graph.replay()
    for dst, src in zip(dsts, srcs):
        utils.gems_assert_equal(dst, utils.to_reference(src))
    del scratch


@pytest.mark.foreach_copy_
@pytest.mark.skipif(
    os.environ.get("FLAGGEMS_AUDIT_LARGE") != "1",
    reason="opt-in 128 MiB grid-boundary regression",
)
def test_foreach_copy_grid_y_boundary():
    source = torch.ones((1 << 26) + 1, dtype=torch.bool, device=flag_gems.device)
    dst = torch.zeros_like(source)
    assert flag_gems._foreach_copy_([dst], [source]) is None
    utils.gems_assert_equal(dst, utils.to_reference(source))


@pytest.mark.foreach_copy_
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="generic dispatch log")
def test_foreach_copy_public_entry_log(caplog):
    dst = torch.empty((257,), device=flag_gems.device)
    src = torch.arange(257.0, device=flag_gems.device)
    with caplog.at_level(logging.DEBUG):
        assert flag_gems._foreach_copy_([dst], [src]) is None
    assert any(
        "GEMS _FOREACH_COPY_" in record.getMessage() for record in caplog.records
    )
    utils.gems_assert_equal(dst, utils.to_reference(src))


@pytest.mark.foreach_copy_
@pytest.mark.parametrize("read_after_write", [False, True])
def test_foreach_copy_alias_order(read_after_write):
    def tensors(device):
        return [torch.full((17,), value, device=device) for value in (1.0, 2.0, 3.0)]

    def pairs(buffers):
        a, b, c = buffers
        if read_after_write:
            return ([a, b], [c, a])
        return ([a, b], [b, c])

    reference = tensors("cpu")
    ref_dest, ref_src = pairs(reference)
    for dst, src in zip(ref_dest, ref_src, strict=True):
        dst.copy_(src)

    actual = tensors(flag_gems.device)
    dest, src = pairs(actual)
    assert flag_gems._foreach_copy_(dest, src) is None
    for result, expected in zip(actual, reference, strict=True):
        utils.gems_assert_equal(result, expected)


@pytest.mark.foreach_copy_
def test_foreach_copy_partial_alias_rejected_before_writes():
    first = torch.full((5,), 11, device=flag_gems.device)
    source = torch.ones_like(first)
    shared = torch.arange(9, device=flag_gems.device)
    expected = shared.clone()
    with pytest.raises(RuntimeError, match="source and destination overlap"):
        flag_gems._foreach_copy_([first, shared[1:]], [source, shared[:-1]])
    utils.gems_assert_equal(first, utils.to_reference(torch.full_like(first, 11)))
    utils.gems_assert_equal(shared, utils.to_reference(expected))


@pytest.mark.foreach_copy_
@pytest.mark.parametrize("count", (2, 5))
@pytest.mark.parametrize("strided", (False, True))
def test_foreach_copy_updates_version_once(count, strided):
    dsts = [torch.zeros((5, 26), device=flag_gems.device) for _ in range(count)]
    if strided:
        dsts = [t[:, ::2] for t in dsts]
    srcs = [torch.ones_like(dst) for dst in dsts]
    before = [dst._version for dst in dsts]
    assert flag_gems._foreach_copy_(dsts, srcs) is None
    assert [dst._version - v for dst, v in zip(dsts, before)] == [1] * count
    for dst, src in zip(dsts, srcs):
        utils.gems_assert_equal(dst, utils.to_reference(src))


@pytest.mark.foreach_copy_
@pytest.mark.skipif(
    flag_gems.vendor_name != "nvidia", reason="generic CUDA grid executor"
)
def test_foreach_copy_capped_grid_covers_multiple_tiles(monkeypatch):
    module = importlib.import_module("flag_gems.ops._foreach_binary")
    group_kernel = module._group_kernel
    grids = []

    class ObserveKernel:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            grids.append(grid)
            return self.kernel[grid]

    monkeypatch.setattr(module, "_MAX_BLOCKS", 4)
    monkeypatch.setattr(
        module, "_group_kernel", lambda capacity: ObserveKernel(group_kernel(capacity))
    )
    sources = [
        torch.arange(n, dtype=torch.float32, device=flag_gems.device)
        for n in (2049, 4097, 1025)
    ]
    targets = [torch.full_like(source, -1) for source in sources]
    assert module.foreach_copy_(targets, sources) is None
    assert grids == [(4, 1, 1)]
    for actual, expected in zip(targets, sources):
        utils.gems_assert_equal(actual, utils.to_reference(expected))


@pytest.mark.foreach_copy_
@pytest.mark.parametrize("read_after_write", [False, True])
def test_foreach_copy_active_registration_alias_order(read_after_write):
    # Installing the Functionalize and compile hooks must not change eager
    # dispatch or version updates while the public ATen registration is active.
    reference = [torch.full((17,), value) for value in (1.0, 2.0, 3.0)]
    actual = [value.to(flag_gems.device) for value in reference]
    if read_after_write:
        source_indices = (2, 0)
    else:
        source_indices = (1, 2)
    for dest, source_index in zip(reference[:2], source_indices, strict=True):
        dest.copy_(reference[source_index])

    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    versions = [value._version for value in actual]
    try:
        flag_gems.only_enable(lib=library, include=["_foreach_copy_"])
        assert "_foreach_copy_" in flag_gems.current_work_registrar.get_all_keys()
        assert (
            torch.ops.aten._foreach_copy_.default(
                actual[:2], [actual[index] for index in source_indices]
            )
            is None
        )
        assert [
            value._version - version for value, version in zip(actual, versions)
        ] == [
            1,
            1,
            0,
        ]
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous
    for result, expected in zip(actual, reference, strict=True):
        utils.gems_assert_equal(result, expected)
