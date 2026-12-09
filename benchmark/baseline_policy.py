# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Explicit provenance for eager Torch references used by benchmarks."""

TORCH_REFERENCE_REASON = (
    "Torch reference implementation is not a native performance baseline; "
    "use --base-data for the NVIDIA baseline comparison"
)


def torch_reference(fn=None, *, enabled=True, when=None):
    """Keep a reference callable, but exclude its timing from performance ratios.

    Apply only to composed/emulated references, not signature adapters around a
    native operator. ``enabled`` supports vendor-specific reference fallbacks;
    ``when`` selects composed cases in a callable with mixed native/ref paths.
    The callable is unchanged so reference-only runs and candidate dispatch can
    still execute it.
    """
    if fn is None:
        return lambda function: torch_reference(function, enabled=enabled, when=when)
    if enabled:
        fn._flaggems_torch_reference = when if when is not None else True
    return fn


def is_torch_reference(fn, *args, **kwargs):
    policy = getattr(fn, "_flaggems_torch_reference", False)
    if callable(policy):
        return bool(policy(*args, **kwargs)) if (args or kwargs) else False
    return bool(policy)
