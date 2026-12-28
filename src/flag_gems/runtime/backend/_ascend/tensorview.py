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

"""Availability gate for the Ascend TensorView (``tle.make_*_view``) fast paths.

The TensorView constructors lower to block DMAs through HIVM and need a matching
flagtree build *and* CANN toolkit. Neither requirement can be fully checked by
inspecting the Python namespace: a toolkit whose ``bishengir-opt`` disagrees with
the locally built ``triton-mlir-opt`` about bytecode passes every ``hasattr``
check and then fails at compile time with a diagnostic such as

    error: expected mlir::hivm::TCoreTypeAttr, but got: {}

So availability is decided in two stages. ``HAS_TENSORVIEW`` answers the static
question (is the API even importable) and keeps the ``@triton.jit`` kernels from
being defined at all when it is not. ``tensorview_call`` answers the dynamic one
by running the fast path once and permanently degrading to the generic
implementation if it fails to compile.
"""

import inspect
import logging
import os

import torch

from flag_gems.runtime import device as runtime_device

logger = logging.getLogger(__name__)

IS_ASCEND = runtime_device.vendor_name == "ascend"

# Keyword arguments the Ascend TV kernels in this package pass. A flagtree that
# predates one of them still passes `hasattr` and then fails while the kernel is
# traced -- as a plain TypeError, not a CompilationError -- so the static stage
# has to check keywords, not just names. Keep in sync with _ascend/ops/.
_REQUIRED_TLE = {
    "make_partition_view": ("shape", "strides", "tile"),
    "make_gather_scatter_view": (
        "shape",
        "strides",
        "tile",
        "sparse_dim",
        "bounds_check",
    ),
    "tile_load": ("index", "dst_space"),
    "tile_store": ("value", "index", "src_space"),
}

_DISABLE_VALUES = {"0", "off", "false", "no", "disable", "disabled"}


def _env_disabled() -> bool:
    """Let an environment opt out of TV without editing the ops.

    For a test host whose flagtree carries the API but is not the build these
    kernels were tuned against, and for A/B timing of the two paths.
    """
    value = os.environ.get("FLAGGEMS_ASCEND_TENSORVIEW")
    return value is not None and value.strip().lower() in _DISABLE_VALUES


def _missing_keywords(fn, required) -> tuple:
    """Which of `required` this build's `fn` does not accept.

    Empty when the signature cannot be read: an unverifiable signature is left
    to the compile-time stage rather than counted as missing.
    """
    target = getattr(fn, "fn", fn)  # tl builtins wrap the real function
    try:
        parameters = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return ()
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return ()
    return tuple(name for name in required if name not in parameters)


def _probe_tensorview():
    """Return (tle module, reason it is unusable). Exactly one is None.

    Ascend leaves the vendor-wide TLE flag off, so
    flag_gems.utils.triton_version_utils.HAS_TLE is False here even when TLE is
    importable. Probe the specific primitives instead, the same way
    ops/glu.py does for its DSA helper.
    """
    if not IS_ASCEND:
        return None, "vendor is %s, not ascend" % runtime_device.vendor_name
    if _env_disabled():
        return None, "disabled by FLAGGEMS_ASCEND_TENSORVIEW"
    try:
        import triton.experimental.tle as module
        import triton.experimental.tle.language  # noqa: F401

        # tile_load/tile_store live in tle.language.tile and are re-exported
        # from tle itself, next to the view constructors -- not under
        # tle.language.dsa, which exports the lower level tile_alloc/tile_copy
        # family. The address space enum is the one thing that does come from
        # dsa.ascend.
        from triton.experimental.tle import tile_load, tile_store  # noqa: F401
        from triton.experimental.tle.language.dsa.ascend import UB  # noqa: F401
    # Not just ImportError: a present TLE can fail to load for other reasons
    # (triton_version_utils documents flagtree's flagcx wrapper raising OSError
    # on a mismatched CUDA runtime). This probe decides whether a fast path is
    # reachable, so any failure has to mean "no" instead of breaking
    # `import flag_gems`.
    except Exception as exc:  # noqa: BLE001
        return None, "triton.experimental.tle is unusable (%r)" % (exc,)

    missing = []
    for name, required in _REQUIRED_TLE.items():
        try:
            entry = getattr(module, name, None)
        except Exception:  # noqa: BLE001
            # flagtree's tle.__getattr__ forwards missing primitives to
            # triton.backends.__getattr__, which raises RuntimeError rather
            # than AttributeError, bypassing getattr's default.
            missing.append(name)
            continue
        if entry is None:
            missing.append(name)
            continue
        absent = _missing_keywords(entry, required)
        if absent:
            missing.append("%s(%s)" % (name, ", ".join(absent)))
    if missing:
        return None, "this flagtree lacks: %s" % ", ".join(missing)
    return module, None


tle, _unavailable_reason = _probe_tensorview()
HAS_TENSORVIEW = tle is not None

if not HAS_TENSORVIEW and IS_ASCEND:
    logger.info(
        "GEMS_ASCEND TensorView fast paths are off: %s. Using generic kernels.",
        _unavailable_reason,
    )

# Tri-state, process wide. The fast path is compiled at most once before being
# ruled out, so a toolkit that cannot lower TensorView costs one failed compile
# per process rather than one per call.
_UNKNOWN, _GOOD, _BAD = 0, 1, 2
_state = _UNKNOWN

# Re-raise instead of degrading, so a broken TV kernel fails loudly rather than
# being silently measured as its own fallback.
_STRICT = os.environ.get("FLAGGEMS_ASCEND_TENSORVIEW_STRICT", "").strip().lower() in {
    "1",
    "on",
    "true",
    "yes",
}


def _is_compile_error(exc: BaseException) -> bool:
    """Is this Triton failing to compile, as opposed to a genuine bug?

    Matches on the name/module instead of importing the exception types: the
    MLIR-specific ones only exist on the Ascend compiler line, and
    ``flag_gems`` must import on backends that do not have them. Mirrors the
    check in ``_ascend/ops/mul.py``.
    """
    for cls in type(exc).__mro__:
        if not getattr(cls, "__module__", "").startswith("triton."):
            continue
        if cls.__name__ in ("MLIRCompilationError", "CompilationError"):
            return True
    return False


def _raised_inside_triton(exc: BaseException) -> bool:
    """Did this exception come out of Triton itself rather than our own code?

    A flagtree that is close to but not the expected build rejects a kernel
    while tracing it, and not every such rejection is a CompilationError: a
    renamed keyword surfaces as TypeError, a moved attribute as AttributeError.
    Those mean "this toolchain cannot build our kernel", the same outcome as a
    compile error. The test is where the deepest frame lives, so a failure in
    the op's own host code still propagates.
    """
    if not isinstance(exc, (TypeError, AttributeError, KeyError, NotImplementedError)):
        return False
    frame = exc.__traceback__
    deepest = None
    while frame is not None:
        deepest = frame.tb_frame
        frame = frame.tb_next
    if deepest is None:
        return False
    module_name = deepest.f_globals.get("__name__", "")
    return module_name.startswith("triton.") or module_name == "triton"


def tensorview_available() -> bool:
    """True unless the fast path has already been ruled out in this process."""
    return HAS_TENSORVIEW and _state is not _BAD


def tensorview_call(op_name, fast_fn, generic_fn, *args, **kwargs):
    """Run ``fast_fn``, falling back to ``generic_fn`` if the toolchain refuses it.

    Only compile failures and Triton's own rejections of the kernel are
    absorbed. Anything else propagates, so a numerical or shape bug in a
    TensorView kernel still surfaces as a test failure instead of being quietly
    masked by the generic implementation.
    """
    global _state

    if not tensorview_available():
        return generic_fn(*args, **kwargs)

    try:
        result = fast_fn(*args, **kwargs)
    except Exception as exc:
        compile_error = _is_compile_error(exc)
        if not compile_error and not _raised_inside_triton(exc):
            raise
        if _STRICT:
            raise
        _state = _BAD
        logger.warning(
            "GEMS_ASCEND %s: the TensorView path %s against this flagtree/CANN "
            "combination (%r); using the generic implementation for the rest of "
            "this process. Set FLAGGEMS_ASCEND_TENSORVIEW_STRICT=1 to raise "
            "instead.",
            op_name,
            "does not compile" if compile_error else "was rejected by Triton",
            exc,
            exc_info=not compile_error,
        )
        return generic_fn(*args, **kwargs)

    _state = _GOOD
    return result


# Unified Buffer size on the supported parts. Tiles are staged here, so the
# per-program footprint has to fit; exceeding it fails at compile time with an
# "ub overflow" diagnostic rather than degrading.
UB_BYTES = 192 * 1024

# Stay at half of UB: the compiler also needs room for double buffering and for
# the intermediates a kernel materializes beyond the tiles counted here.
_UB_BUDGET = UB_BYTES // 2

# A tile whose leading extent is 1 does not lower: the multi-dimensional views
# need at least two rows to form a block DMA.
#
# Callers keep the two questions apart, because clamping the answer to the first
# one would hide the second. ``tile_rows_for_ub`` reports what UB can hold, and
# the eligibility check rejects the shape when that is below MIN_TILE_ROWS; only
# the launch value is then raised to this floor. Clamping inside the helper
# instead would turn "one row fits" into "two rows", and launching those two
# overflows UB at compile time.
MIN_TILE_ROWS = 2


def next_pow2(n):
    """Host-side ``next_power_of_2``.

    ``triton.next_power_of_2`` and ``triton.cdiv`` are decorated with
    ``@triton.runtime.jit.constexpr_function``, so each one is a
    ``ConstexprFunction`` object rather than a plain function. Calling one from
    host code therefore goes through Triton's constexpr machinery -- which
    unwraps every argument and re-imports ``triton.language.core`` on each call
    -- instead of just doing the arithmetic. On flagtree 3.5.1 that was measured
    at 3.0 us for ``next_power_of_2`` and 3.4 us for ``cdiv``, against 0.2 us
    here.

    That matters because the cost is paid per dispatch, not per compile: every
    TensorView op below calls one of these in its eligibility gate and two or
    three more while computing the launch, so a host dispatch can spend more on
    constexpr bookkeeping than the block-DMA kernel it is launching takes to
    run. In FlagGems-vllm the same overhead is what put the TensorView unpack
    path 0.017 ms per call behind its generic implementation.

    Use this in host code, and ``-(-a // b)`` in place of ``triton.cdiv``.
    Inside a ``@triton.jit`` kernel the Triton versions are the right ones:
    there the call is traced at compile time and costs nothing at runtime.

    One input differs from Triton's: ``next_power_of_2(0)`` returns 0, this
    returns 1. Every caller here derives its argument from a row width or an
    embedding dim behind a ``numel() > 0`` gate, so 0 does not reach it, and a
    0-wide tile would not be a meaningful thing to launch anyway.
    """
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def tile_rows_for_ub(row_bytes, live_tiles, max_rows):
    """Largest power-of-two row count per tile whose staged tiles fit in UB.

    ``row_bytes`` is one row of the payload and ``live_tiles`` is how many
    tiles of that shape are simultaneously live in the kernel. Wide rows get
    fewer rows per tile instead of failing to compile; the result is never
    below 1, so a single row that cannot fit is left to the caller's
    eligibility check -- see ``tile_fits_ub``.
    """
    denom = max(live_tiles, 1) * max(row_bytes, 1)
    budget = _UB_BUDGET // denom
    if budget < 1:
        return 1
    block = 1 << (budget.bit_length() - 1)
    return max(min(max_rows, block), 1)


def tile_fits_ub(row_bytes, live_tiles):
    """Can a tile of MIN_TILE_ROWS rows be staged in UB?

    The eligibility counterpart to ``tile_rows_for_ub``, which floors its
    answer at 1 and so cannot distinguish "one row fits" from "not even one
    row fits". Both of those launch a tile that overflows UB, and UB overflow
    is a compile error: the kernel reports

        [NOTE] Due to Ub overflow, automatically set enable-code-motion to
        false, set enable-auto-multi-buffer to false; compilation still failed.
        error: Failed to run BiShengHIR pipeline

    which ``tensorview_call`` then absorbs, degrading the whole process to the
    generic path for one over-wide shape. Call this with the same
    ``row_bytes`` and ``live_tiles`` the launch passes to
    ``tile_rows_for_ub``, so the two cannot drift apart.
    """
    denom = max(live_tiles, 1) * max(row_bytes, 1)
    return _UB_BUDGET // denom >= MIN_TILE_ROWS


def has_no_duplicates(index, num_rows):
    """Does ``index`` name each row at most once?

    Callers whose kernel does a read-modify-write per tile need this: two tiles
    holding the same row read it before either writes back, so a repeat drops an
    update. ``torch.unique`` answers the same question but sorts, which on NPU
    costs ~0.3 ms and dwarfs the block-DMA kernel it is guarding (~0.012 ms).
    A scatter of ones touches each named row once, so the marks sum to the index
    length exactly when there are no repeats.
    """
    seen = torch.zeros(num_rows, dtype=torch.int32, device=index.device)
    marks = torch.ones(index.numel(), dtype=torch.int32, device=index.device)
    seen.scatter_(0, index.long(), marks)
    return bool(seen.sum().item() == index.numel())


def _reset_state_for_testing():
    """Clear the memoized decision. For tests that exercise both paths."""
    global _state
    _state = _UNKNOWN


__all__ = [
    "HAS_TENSORVIEW",
    "MIN_TILE_ROWS",
    "UB_BYTES",
    "has_no_duplicates",
    "next_pow2",
    "tile_fits_ub",
    "tile_rows_for_ub",
    "tensorview_available",
    "tensorview_call",
    "tle",
]
