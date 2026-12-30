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

"""Coverage for the Ascend TensorView availability gate.

``_ascend/tensorview.py`` decides whether six operators take a block-DMA fast
path or their generic kernel. Nothing else tested that decision, so a stale
``_REQUIRED_TLE`` entry or a fallback that swallowed a real bug would have gone
unnoticed until a test host with a different flagtree hit it. The cases here are
about the gate itself, not about any operator's numerics.

The module import is deferred into a fixture: ``flag_gems.runtime.backend``
puts the vendor directory on the import path while loading, so reaching
``_ascend`` at module scope would turn a skip on another vendor into a
collection error.
"""

import importlib
import inspect
import pathlib
import re

import pytest

from flag_gems.runtime import device as runtime_device

_MODULE = "flag_gems.runtime.backend._ascend.tensorview"
_OPS_DIR = (
    pathlib.Path(__file__).resolve().parents[1]
    / "src"
    / "flag_gems"
    / "runtime"
    / "backend"
    / "_ascend"
    / "ops"
)


@pytest.fixture(scope="module")
def tv():
    if runtime_device.vendor_name != "ascend":
        pytest.skip("Ascend backend required")
    return importlib.import_module(_MODULE)


@pytest.fixture
def clean_state(tv):
    """Run with the memoized decision cleared, and restore it afterwards."""
    saved = tv._state
    tv._reset_state_for_testing()
    yield tv
    tv._state = saved


def _fake_triton_error(name="CompilationError"):
    """A stand-in for Triton's own error classes.

    ``_is_compile_error`` matches on module and name rather than importing the
    types, because the MLIR-specific ones exist only on the Ascend compiler
    line. So a test double has to be shaped the same way.
    """
    cls = type(name, (Exception,), {})
    cls.__module__ = "triton.compiler.errors"
    return cls


# --------------------------------------------------------------------------
# static stage: what the probe accepts and rejects
# --------------------------------------------------------------------------


def test_required_tle_covers_every_primitive_the_ops_call(tv):
    """The keyword map must not fall behind the kernels it is guarding.

    This is the failure the keyword check exists to prevent, one level up: a
    flagtree that lacks a primitive no longer named in ``_REQUIRED_TLE`` passes
    the static stage, and the kernel then fails while being traced. Reading the
    ops is the only way to notice, so read them.
    """
    called = set()
    pattern = re.compile(r"\b(?:tle_exp|tle)\.(make_\w*view|tile_load|tile_store)\s*\(")
    for path in sorted(_OPS_DIR.glob("*.py")):
        text = path.read_text()
        if "tensorview import" not in text:
            continue  # ops on the older tle.dsa surface, not guarded by this map
        called.update(pattern.findall(text))

    assert called, "no TensorView call sites found -- has the layout changed?"
    missing = sorted(called - set(tv._REQUIRED_TLE))
    assert not missing, "_REQUIRED_TLE does not mention: %s" % ", ".join(missing)


def test_required_tle_keywords_exist_in_this_build(tv):
    """Every keyword the map demands is one this flagtree really accepts.

    The complement of the test above: that one catches a map that is too small,
    this one a map that names a keyword which no longer exists, which would
    turn the fast path off everywhere and look like a performance regression
    rather than a bug.
    """
    if not tv.HAS_TENSORVIEW:
        pytest.skip("no usable TensorView surface: %s" % tv._unavailable_reason)
    for name, required in tv._REQUIRED_TLE.items():
        entry = getattr(tv.tle, name, None)
        assert entry is not None, "%s disappeared from tle" % name
        assert tv._missing_keywords(entry, required) == ()


def test_missing_keywords_reports_only_absent_names(tv):
    def fn(shape, strides, tile):
        pass

    assert tv._missing_keywords(fn, ("shape", "tile")) == ()
    assert tv._missing_keywords(fn, ("shape", "sparse_dim")) == ("sparse_dim",)


def test_missing_keywords_accepts_var_keyword(tv):
    """A ``**kwargs`` signature cannot be checked, so it must not be rejected."""

    def fn(shape, **kwargs):
        pass

    assert tv._missing_keywords(fn, ("strides", "tile", "bounds_check")) == ()


def test_missing_keywords_unreadable_signature_defers(tv, monkeypatch):
    """An unreadable signature is left to the compile-time stage, not failed.

    Which callables ``inspect.signature`` refuses is a CPython detail that
    moves between versions, so the refusal is injected rather than borrowed
    from a builtin that happens to lack one today.
    """

    def unreadable(_target):
        raise ValueError("no signature found for builtin")

    monkeypatch.setattr(tv.inspect, "signature", unreadable)
    assert tv._missing_keywords(len, ("shape",)) == ()


def test_missing_keywords_unwraps_triton_builtins(tv):
    """``tl`` builtins wrap the real function in ``.fn``; look through it."""

    class Builtin:
        @staticmethod
        def fn(value, index, src_space):
            pass

    assert tv._missing_keywords(Builtin, ("value", "src_space")) == ()
    assert tv._missing_keywords(Builtin, ("dst_space",)) == ("dst_space",)


def test_probe_honours_the_environment_opt_out(tv, monkeypatch):
    monkeypatch.setenv("FLAGGEMS_ASCEND_TENSORVIEW", "0")
    module, reason = tv._probe_tensorview()
    assert module is None
    assert "FLAGGEMS_ASCEND_TENSORVIEW" in reason


@pytest.mark.parametrize("value", ["0", "off", "FALSE", " no ", "disabled"])
def test_env_disabled_spellings(tv, monkeypatch, value):
    monkeypatch.setenv("FLAGGEMS_ASCEND_TENSORVIEW", value)
    assert tv._env_disabled() is True


@pytest.mark.parametrize("value", ["1", "on", "", "yes"])
def test_env_not_disabled_by_other_values(tv, monkeypatch, value):
    monkeypatch.setenv("FLAGGEMS_ASCEND_TENSORVIEW", value)
    assert tv._env_disabled() is False


def test_probe_reports_a_reason_when_unavailable(tv):
    """Exactly one of (module, reason) is set, so callers can log the reason."""
    assert (tv.tle is None) == (tv._unavailable_reason is not None)
    assert tv.HAS_TENSORVIEW is (tv.tle is not None)


def test_probe_handles_runtime_error_from_tle_getattr(tv, monkeypatch):
    """flagtree's ``tle.__getattr__`` raises RuntimeError for missing primitives.

    ``getattr(module, name, None)`` only catches AttributeError, so a
    RuntimeError from ``triton.backends.__getattr__`` must still degrade
    ``_probe_tensorview`` cleanly instead of breaking ``import flag_gems``.
    """
    import sys
    import types

    import triton

    class FakeTLE(types.ModuleType):
        def __getattr__(self, name):
            raise RuntimeError(
                f"tl.ext.{name} is not provided by an installed Triton backend"
            )

    fake_tle = FakeTLE("triton.experimental.tle")
    fake_tle.__path__ = []
    fake_tle.tile_load = lambda index, dst_space: None
    fake_tle.tile_store = lambda value, index, src_space: None
    fake_exp = types.ModuleType("triton.experimental")
    fake_exp.__path__ = []
    fake_exp.tle = fake_tle

    fake_lang = types.ModuleType("triton.experimental.tle.language")
    fake_lang.__path__ = []
    fake_dsa = types.ModuleType("triton.experimental.tle.language.dsa")
    fake_dsa.__path__ = []
    fake_ascend = types.ModuleType("triton.experimental.tle.language.dsa.ascend")
    fake_ascend.UB = object()

    fake_tle.language = fake_lang
    fake_lang.dsa = fake_dsa
    fake_dsa.ascend = fake_ascend

    monkeypatch.delenv("FLAGGEMS_ASCEND_TENSORVIEW", raising=False)
    monkeypatch.setattr(triton, "experimental", fake_exp, raising=False)
    for mod_name, mod_obj in (
        ("triton.experimental", fake_exp),
        ("triton.experimental.tle", fake_tle),
        ("triton.experimental.tle.language", fake_lang),
        ("triton.experimental.tle.language.dsa", fake_dsa),
        ("triton.experimental.tle.language.dsa.ascend", fake_ascend),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)

    module, reason = tv._probe_tensorview()
    assert module is None
    assert "make_partition_view" in reason


# --------------------------------------------------------------------------
# dynamic stage: what tensorview_call absorbs and what it lets through
# --------------------------------------------------------------------------


def test_compile_error_is_recognised_by_module_and_name(tv):
    assert tv._is_compile_error(_fake_triton_error("CompilationError")()) is True
    assert tv._is_compile_error(_fake_triton_error("MLIRCompilationError")()) is True


def test_unrelated_errors_are_not_compile_errors(tv):
    same_name_wrong_module = type("CompilationError", (Exception,), {})
    same_name_wrong_module.__module__ = "mylib.errors"
    assert tv._is_compile_error(same_name_wrong_module()) is False
    assert tv._is_compile_error(ValueError("boom")) is False


def test_compile_error_recognised_through_a_subclass(tv):
    """Matching walks the MRO, so a subclass of Triton's error still counts."""
    subclass = type("Specific", (_fake_triton_error(),), {})
    subclass.__module__ = "somewhere.else"
    assert tv._is_compile_error(subclass()) is True


def test_raised_inside_triton_distinguishes_the_deepest_frame(tv):
    """A TypeError from Triton means "cannot build"; ours means a real bug."""
    triton_frame = inspect.getmodule(importlib.import_module("triton"))
    namespace = {}
    exec(  # noqa: S102 - needs a frame whose __name__ is a triton module
        "def raise_from_triton():\n    raise TypeError('unexpected keyword')\n",
        {"__name__": triton_frame.__name__},
        namespace,
    )
    try:
        namespace["raise_from_triton"]()
    except TypeError as exc:
        assert tv._raised_inside_triton(exc) is True

    try:
        raise TypeError("our own bug")
    except TypeError as exc:
        assert tv._raised_inside_triton(exc) is False


def test_raised_inside_triton_ignores_unrelated_exception_types(tv):
    """Only the trace-time rejection shapes qualify, not any exception."""
    try:
        raise RuntimeError("device side assert")
    except RuntimeError as exc:
        assert tv._raised_inside_triton(exc) is False


def test_call_degrades_on_compile_error_and_memoizes(clean_state):
    tv = clean_state
    if not tv.HAS_TENSORVIEW:
        pytest.skip("no usable TensorView surface")
    error = _fake_triton_error()
    calls = []

    def fast(*args):
        calls.append("fast")
        raise error("bishengir-compile refused this")

    def generic(*args):
        calls.append("generic")
        return "generic result"

    assert tv.tensorview_call("probe", fast, generic, 1) == "generic result"
    assert calls == ["fast", "generic"]
    assert tv.tensorview_available() is False

    # The point of memoizing: the second call must not compile again.
    assert tv.tensorview_call("probe", fast, generic, 1) == "generic result"
    assert calls == ["fast", "generic", "generic"]


def test_call_propagates_a_real_bug(clean_state):
    """A numerical or shape bug must not be masked by the generic path."""
    tv = clean_state
    if not tv.HAS_TENSORVIEW:
        pytest.skip("no usable TensorView surface")

    def fast(*args):
        raise ValueError("wrong shape")

    def generic(*args):
        pytest.fail("the generic path must not be reached")

    with pytest.raises(ValueError, match="wrong shape"):
        tv.tensorview_call("probe", fast, generic, 1)
    assert tv.tensorview_available() is True


def test_strict_mode_raises_instead_of_degrading(clean_state, monkeypatch):
    tv = clean_state
    if not tv.HAS_TENSORVIEW:
        pytest.skip("no usable TensorView surface")
    monkeypatch.setattr(tv, "_STRICT", True)
    error = _fake_triton_error()

    def fast(*args):
        raise error("refused")

    def generic(*args):
        pytest.fail("strict mode must not fall back")

    with pytest.raises(error):
        tv.tensorview_call("probe", fast, generic)


def test_call_passes_arguments_through_and_returns_the_fast_result(clean_state):
    tv = clean_state
    if not tv.HAS_TENSORVIEW:
        pytest.skip("no usable TensorView surface")

    def fast(a, b, scale=1):
        return (a + b) * scale

    def generic(a, b, scale=1):
        pytest.fail("the fast path should have been used")

    assert tv.tensorview_call("probe", fast, generic, 2, 3, scale=4) == 20


# --------------------------------------------------------------------------
# UB budget helpers
# --------------------------------------------------------------------------


@pytest.mark.parametrize("row_bytes", [32, 256, 2048, 4096, 1 << 16, 1 << 20])
@pytest.mark.parametrize("live_tiles", [1, 2, 3])
def test_tile_helpers_agree_with_each_other(tv, row_bytes, live_tiles):
    """``tile_fits_ub`` must be true exactly when the launch value is usable.

    They are separate functions because ``tile_rows_for_ub`` floors its answer
    at 1 and so cannot tell "one row fits" from "not even one row fits".
    Launching either overflows UB, which is a compile error that degrades the
    whole process, so the two must not drift apart.
    """
    rows = tv.tile_rows_for_ub(row_bytes, live_tiles, 1024)
    fits = tv.tile_fits_ub(row_bytes, live_tiles)
    assert fits is (rows >= tv.MIN_TILE_ROWS)
    if fits:
        assert rows * row_bytes * live_tiles <= tv.UB_BYTES // 2


def test_tile_rows_is_a_power_of_two_within_bounds(tv):
    for max_rows in (2, 8, 64, 1024):
        rows = tv.tile_rows_for_ub(128, 1, max_rows)
        assert 1 <= rows <= max_rows
        assert rows & (rows - 1) == 0


def test_tile_rows_never_returns_zero_for_an_overwide_row(tv):
    """A row too wide for UB still returns 1; the gate rejects it, not this."""
    assert tv.tile_rows_for_ub(1 << 24, 4, 1024) == 1
    assert tv.tile_fits_ub(1 << 24, 4) is False


def test_tile_rows_shrinks_as_live_tiles_grow(tv):
    one = tv.tile_rows_for_ub(1024, 1, 1024)
    two = tv.tile_rows_for_ub(1024, 2, 1024)
    assert two <= one


def test_next_pow2_matches_triton_above_zero(tv):
    import triton

    for n in (1, 2, 3, 5, 96, 127, 128, 129, 1000, 4096):
        assert tv.next_pow2(n) == triton.next_power_of_2(n)


def test_next_pow2_documented_difference_at_zero(tv):
    """Triton returns 0 here; this returns 1, and the docstring says so."""
    assert tv.next_pow2(0) == 1
    assert tv.next_pow2(-5) == 1


def test_has_no_duplicates(tv):
    import torch

    if not torch.npu.is_available():
        pytest.skip("NPU required")
    device = runtime_device.name
    unique = torch.tensor([3, 0, 7, 2], dtype=torch.int64, device=device)
    repeated = torch.tensor([3, 0, 3, 2], dtype=torch.int64, device=device)
    assert tv.has_no_duplicates(unique, 8) is True
    assert tv.has_no_duplicates(repeated, 8) is False


def test_has_no_duplicates_on_an_empty_index(tv):
    import torch

    if not torch.npu.is_available():
        pytest.skip("NPU required")
    empty = torch.empty(0, dtype=torch.int64, device=runtime_device.name)
    assert tv.has_no_duplicates(empty, 8) is True
