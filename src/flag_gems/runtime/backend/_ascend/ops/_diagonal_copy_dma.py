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

"""A2 strided DMA used by the diagonal copy Triton kernel."""

import hashlib
import logging
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import triton
import triton.language as tl
from triton.runtime.cache import get_cache_manager

try:
    import triton.language.extra.cann.extension as al
except ImportError:
    al = None

tle = None

logger = logging.getLogger(__name__)

# The MTE2 instruction accepts the source gap at runtime. Each burst copies
# one storage word into a 32-byte UB slot, and the Triton kernel packs it.
_DMA_SOURCE = r"""
#include <cce_aicore_intrinsics.h>
#include <stdint.h>

template <typename Ptr, int Rank> struct MemRef {
    Ptr allocated;
    Ptr aligned;
    int64_t offset;
    int64_t shape[Rank];
    int64_t stride[Rank];
};

extern "C" __aicore__ __attribute__((always_inline))
void _mlir_ciface_flag_gems_diagonal_dma_b16(
    MemRef<__gm__ uint16_t*, 1>* src, int64_t step, int64_t count, int64_t pitch, int64_t rows,
    MemRef<__ubuf__ uint16_t*, 2>* dst) {
    for (int i = 0; i < rows; ++i) {
        copy_gm_to_ubuf_align_b16(
            dst->aligned + dst->offset + i * count * (32 / sizeof(*dst->aligned)),
            src->aligned + src->offset + i * pitch, 0,
            uint16_t(count), 2, 0, 0, uint32_t((step - 1) * 2), 0);
    }
}

extern "C" __aicore__ __attribute__((always_inline))
void _mlir_ciface_flag_gems_diagonal_dma_b32(
    MemRef<__gm__ float*, 1>* src, int64_t step, int64_t count, int64_t pitch, int64_t rows,
    MemRef<__ubuf__ float*, 2>* dst) {
    for (int i = 0; i < rows; ++i) {
        copy_gm_to_ubuf_align_b32(
            dst->aligned + dst->offset + i * count * (32 / sizeof(*dst->aligned)),
            src->aligned + src->offset + i * pitch, 0,
            uint16_t(count), 4, 0, 0, uint32_t((step - 1) * 4), 0);
    }
}
"""

_DMA_FLAGS = (
    "-O2",
    "-x",
    "cce",
    "--cce-auto-sync=off",
    "--cce-aicore-only",
    "--cce-generic-addrspace=off",
    "-mllvm",
    "-disable-llvm-optzns",
    "--cce-aicore-arch=dav-c220-vec",
    "-std=c++17",
    "-emit-llvm",
    "-c",
)


if al is not None:

    @al.register_custom_op
    class flag_gems_diagonal_copy_strided_dma:
        core = al.CORE.VECTOR
        pipe = al.PIPE.PIPE_MTE2
        mode = al.MODE.SIMD
        bitcode = None

        def __init__(self, src, step, count, pitch, rows, out=None):
            bits = out.dtype.primitive_bitwidth
            self.symbol = f"flag_gems_diagonal_dma_b{bits}"


@lru_cache(maxsize=1)
def prepare_dma():
    """Build the CCE primitive once per toolchain in the Triton cache."""
    global tle

    compiler = shutil.which("ccec")
    if al is None or compiler is None:
        logger.debug("GEMS_ASCEND DIAGONAL_COPY using the Triton load path")
        return None

    try:
        from triton.experimental import tle as extension

        if not hasattr(extension.dsa.ascend, "raw"):
            return None
        tle = extension
    except (ImportError, AttributeError):
        logger.debug("GEMS_ASCEND DIAGONAL_COPY using the Triton load path")
        return None

    try:
        version = subprocess.check_output([compiler, "--version"])
        arguments = "\0".join([str(Path(compiler).resolve()), *_DMA_FLAGS])
        key = hashlib.sha256(_DMA_SOURCE.encode() + arguments.encode() + version)
        fingerprint = key.hexdigest()
        cache = get_cache_manager(fingerprint)
        filename = "diagonal_copy_dma.bc"
        bitcode = cache.get_file(filename)
        if bitcode is None:
            with TemporaryDirectory(prefix="flaggems-diagonal-dma-") as directory:
                source = Path(directory) / "copy.cpp"
                output = source.with_suffix(".bc")
                source.write_text(_DMA_SOURCE, encoding="utf-8")
                subprocess.run(
                    [compiler, *_DMA_FLAGS, str(source), "-o", str(output)],
                    check=True,
                    capture_output=True,
                )
                bitcode = cache.put(output.read_bytes(), filename)
        flag_gems_diagonal_copy_strided_dma.bitcode = bitcode
        return fingerprint
    except (OSError, subprocess.CalledProcessError) as exc:
        message = getattr(exc, "stderr", b"") or str(exc).encode()
        logger.warning(
            "DIAGONAL_COPY DMA unavailable: %s", message.decode(errors="replace")[:512]
        )
        return None


@triton.jit(
    do_not_specialize=[
        "rows",
        "length",
        "row_stride",
        "diagonal_stride",
        "start",
        "group",
    ],
    do_not_specialize_on_alignment=[
        "src",
        "rows",
        "length",
        "row_stride",
        "diagonal_stride",
        "start",
        "group",
    ],
)
def diagonal_copy_dma_kernel(
    src,
    dst,
    rows,
    length,
    row_stride,
    diagonal_stride,
    start,
    group,
    WIDE_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
    SPLIT: tl.constexpr,
    FINGERPRINT: tl.constexpr,
):
    WORDS_PER_BURST: tl.constexpr = 256 // src.dtype.element_ty.primitive_bitwidth
    lane = tl.arange(0, BLOCK)
    # A group fits in one UB tile. Long diagonals use a group of one
    # and distribute the column tiles over the second grid dimension.
    first = tl.program_id(0) * group
    if WIDE_INDEX:
        first = first.to(tl.int64)
        rows = rows.to(tl.int64)
        length = length.to(tl.int64)
    for row in range(first, rows, tl.num_programs(0) * group):
        n = tl.minimum(rows - row, group)
        source = src + start + row * row_stride
        dest = dst + row * length
        begin = tl.program_id(1) * BLOCK if SPLIT else 0
        end = length if SPLIT else 1
        for col in range(begin, end, tl.num_programs(1) * BLOCK):
            count = tl.minimum(length - col, BLOCK) if SPLIT else length
            column = col.to(tl.int64) if WIDE_INDEX else col
            burst = tle.dsa.alloc(
                (BLOCK, WORDS_PER_BURST), src.dtype.element_ty, tle.dsa.ascend.UB
            )
            padded = tle.dsa.ascend.raw(
                "flag_gems_diagonal_copy_strided_dma",
                source + column * diagonal_stride,
                diagonal_stride.to(tl.int64),
                count.to(tl.int64),
                row_stride.to(tl.int64),
                n.to(tl.int64),
                out=tle.dsa.to_tensor(burst),
            )
            # Only the first word in a burst is data. Padded lanes stay
            # within the allocated UB and never reach global memory.
            copied = tl.gather(
                tl.reshape(padded, (BLOCK * WORDS_PER_BURST,)),
                lane * WORDS_PER_BURST,
                0,
            )
            tl.store(dest + column + lane, copied, lane < n * count)
