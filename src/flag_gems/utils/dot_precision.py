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

"""Backend-aware selection of ``tl.dot`` input precision.

Several vendors' Triton forks only implement a subset of the ``input_precision``
values that upstream Triton accepts.  Hygon's FlagTree build, for instance,
accepts only ``"ieee"``; a kernel that asks for ``"tf32x3"`` or ``"tf32"``
fails to compile with ``input_precision must be one of ('ieee',)``.  The
operator is not numerically wrong -- the requested precision is simply not
implemented on that backend.

The allowed set is published by the active Triton backend
(``parse_options({}).allowed_dot_input_precisions``), so query it instead of
hard-coding a vendor list.  Falling back to ``"ieee"`` never loosens accuracy
(tf32x3 was chosen precisely because it tracks ieee), so no tolerance changes
are needed when the fallback fires.
"""

import logging

import triton

logger = logging.getLogger(__name__)

_ALLOWED_CACHE = {}


def allowed_dot_input_precisions():
    """Return the active backend's ``tl.dot`` input precisions, or ``None``.

    ``None`` means the capability could not be queried; callers then keep the
    requested precision rather than silently changing behaviour.
    """
    try:
        target = triton.runtime.driver.active.get_current_target()
    except Exception:  # no active driver (e.g. host-side introspection)
        return None
    key = str(target)
    if key not in _ALLOWED_CACHE:
        try:
            try:
                from triton.compiler import make_backend
            except ImportError:  # older Triton layout
                from triton.compiler.compiler import make_backend

            backend = make_backend(target)
            _ALLOWED_CACHE[key] = tuple(
                backend.parse_options({}).allowed_dot_input_precisions
            )
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("Could not query allowed dot input precisions: %s", exc)
            _ALLOWED_CACHE[key] = None
    return _ALLOWED_CACHE[key]


def dot_input_precision(preferred):
    """Return ``preferred`` when the backend supports it, else an equivalent.

    Prefers ``"ieee"`` when ``preferred`` is unavailable: it is the exact-fp32
    path every backend implements and is at least as accurate as the tf32
    variants it replaces.  If even ``"ieee"`` is not listed (unknown backend
    layout), return the backend's first advertised precision.
    """
    allowed = allowed_dot_input_precisions()
    if allowed is None or preferred in allowed:
        return preferred
    if "ieee" in allowed:
        return "ieee"
    if allowed:
        return allowed[0]
    return preferred
