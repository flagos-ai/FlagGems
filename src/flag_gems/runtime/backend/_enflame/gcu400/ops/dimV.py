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

logger = logging.getLogger(__name__)


def _dimV(self: torch.Tensor) -> int:
    """Return the number of dense dimensions of a sparse COO tensor ``self``.

    Mirrors ``aten::_dimV(Tensor self) -> int``. This is a pure layout-metadata
    query: the result never depends on stored element data, so it is computed
    from TensorImpl properties without re-dispatching ``_dimV`` (re-entering
    the dispatcher from inside a registered Sparse kernel would recurse here).

    Semantics by layout:
    - ``torch.sparse_coo``: ``_dimV`` equals ``self.dense_dim()`` (plain COO
      gives 0; hybrid COO with trailing dense dims gives ``dim() - 1``;
      zero-nnz and uncoalesced COO behave identically, since metadata is
      independent of coalescing state).
    - Every other layout: native ATen registers ``aten::_dimV`` only for the
      Sparse (COO) backends, so strided / CSR / CSC (and BSR / BSC) raise
      ``NotImplementedError`` here to mirror that contract.

    Enflame GCU400 has no sparse-COO TensorImpl, so this is a pure host-side
    Python query; ``Tensor.is_sparse`` is a single TensorImpl property read
    (cheaper than comparing the ``layout`` enum) and still restricts the
    result to the COO layouts that ``aten::_dimV`` supports.
    """
    if self.is_sparse:
        return self.dense_dim()
    raise NotImplementedError(
        f"Could not run 'aten::_dimV' with arguments from the '{self.layout}' layout; "
        "aten::_dimV is only registered for the Sparse (COO) backends"
    )
