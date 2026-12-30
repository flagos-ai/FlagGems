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

"""GCU400 specialization of ``aten::_sparse_compressed_tensor_with_dims``.

The operator allocates an empty compressed (CSR / CSC / BSR / BSC) tensor
shell directly from the layout geometry: it creates the compressed/plain index
buffers and the payload buffer and leaves them uninitialised for the caller to
fill. There is no device-side arithmetic, only the native buffer allocation and
descriptor assembly, which the portable module already captures once at import
time. This specialization reuses that captured native assembly so the
allocation semantics stay bit-identical while the operator is registered on the
GCU backend.
"""

import logging

from flag_gems import runtime
from flag_gems.ops.sparse_compressed_tensor_with_dims import (
    _DEVICE_KEYSET,
    _NATIVE_WITH_DIMS,
)

logger = logging.getLogger(__name__)


def sparse_compressed_tensor_with_dims(
    nnz,
    dense_dim,
    size,
    blocksize,
    index_dtype,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    logger.debug(
        "GEMS_ENFLAME_GCU400 SPARSE_COMPRESSED_TENSOR_WITH_DIMS COMPRESSED TENSOR WITH DIMS"
    )

    if _NATIVE_WITH_DIMS is None:
        raise RuntimeError(
            "sparse_compressed_tensor_with_dims requires torch.library.get_kernel"
        )
    # torch_gcu aliases "cuda" to the GCU device but the raw aten assembler still
    # resolves "cuda" to the absent CUDA backend, so canonicalise it first.
    if device is not None:
        token = str(device).split(":")[0] if isinstance(device, str) else str(device)
        if token == "cuda":
            device = runtime.device.name
    return _NATIVE_WITH_DIMS.call_boxed(
        _DEVICE_KEYSET,
        nnz,
        dense_dim,
        size,
        blocksize,
        index_dtype,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
    )
