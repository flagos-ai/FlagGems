# Copyright 2026, The FlagOS Contributors.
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

"""Kunlunxin registration wrapper for the generated ``_neg_view_copy`` candidate.

The candidate module is copied from the frozen generation artifact (original
sha256 6ecb17477a9a2f03e4dbde29de5f743c80ef40eb8c943c778f7a253ed2148c28) and
normalized with the repository's pinned black; this wrapper only exposes the
two public entry points that the generic registrar resolves for
``_neg_view_copy`` and ``_neg_view_copy.out``.
"""

from ._neg_view_copy_candidate import run as _run


def _neg_view_copy(self, *, out=None):
    """``aten::_neg_view_copy`` / ``.out`` entry point for the candidate."""
    return _run(self, out=out)


def _neg_view_copy_out(self, *, out):
    """``aten::_neg_view_copy.out`` entry point for the candidate."""
    return _run(self, out=out)
