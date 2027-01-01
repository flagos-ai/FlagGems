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

# Kunlunxin (XPU) override of `aten::_fused_dropout`.
#
# The generic `flag_gems.ops._fused_dropout` kernel builds a 2-D
# `(BLOCK, 4)` broadcast tile (`component = arange(0, 4)[None, :]`,
# `r0[:, None]`, ...) and writes both outputs with masked 2-D stores.  On
# XPU3 this hits the known 2-D masked-store legalization defect
# (KERNEL_OPT_EXPERIENCE.md §2.2 #16 / pattern-xpu3-2d-tile-silent-miscompile):
# the kernel compiles and runs but silently produces different random bits on
# every launch, so generator replay / determinism tests fail on all non-trivial
# shapes.  The Philox stream itself is deterministic.
#
# This override keeps the exact same contract (ATen schema, dtype checks,
# generator reservation via the shared RNG bridge, stride/layout semantics,
# `p == 0` NaN and `p == 1` identity behaviour) but evaluates the kernel on a
# strict 1-D flat tile (`BLOCK * 4` lanes).  Element `i` uses word `i % 4` of
# the Philox draw for counter `(offset >> 2) + (i // 4)`, identical to the
# generic kernel, so splitting a reservation at any 4-word boundary preserves
# the stream (generator counter-carry contract).
import logging

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import uint_to_uniform_float

logger = logging.getLogger(__name__)


def _rng_bridge():
    # Reuse the generic operator's C++/Python Generator reservation helper so
    # that the native mutex bridge and the tests that monkeypatch it behave
    # identically for the backend implementation.
    import importlib

    generic = importlib.import_module("flag_gems.ops._fused_dropout")
    return generic._get_rng_bridge()


@triton.jit(do_not_specialize=["seed", "offset"])
def _fused_dropout_kernel_1d(
    X,
    Y,
    M,
    N,
    seed,
    offset,
    P: tl.constexpr,
    SHAPE: tl.constexpr,
    X_STRIDES: tl.constexpr,
    Y_STRIDES: tl.constexpr,
    FLAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0).to(tl.int64) * (BLOCK * 4) + tl.arange(0, BLOCK * 4)
    # Generator offsets count uint32 words, whereas a Philox counter produces
    # four words. Add in 64 bits before splitting, including across 2**32.
    group = index >> 2
    counter = (offset.to(tl.uint64) >> 2) + group.to(tl.uint64)
    c0 = counter.to(tl.uint32)
    c1 = (counter >> 32).to(tl.uint32)
    zero = tl.zeros((BLOCK * 4,), dtype=tl.uint32)
    r0, r1, r2, r3 = tl.philox(seed.to(tl.uint64), c0, c1, zero, zero)
    component = index & 3
    bits = tl.where(
        component == 0,
        r0,
        tl.where(component == 1, r1, tl.where(component == 2, r2, r3)),
    )
    random = uint_to_uniform_float(bits)
    valid = index < N
    if FLAT:
        x_index = index
        y_index = index
    else:
        remaining = index
        x_index = tl.zeros((BLOCK * 4,), dtype=tl.int64)
        y_index = tl.zeros((BLOCK * 4,), dtype=tl.int64)
        for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
            coordinate = remaining % SHAPE[axis]
            remaining = remaining // SHAPE[axis]
            x_index += coordinate * X_STRIDES[axis]
            y_index += coordinate * Y_STRIDES[axis]
    compute_type: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    probability = tl.full((), P, compute_type)
    keep = random.to(compute_type) < probability
    scale = 1.0 / probability
    x = tl.load(X + x_index, valid, other=0).to(compute_type)
    # Multiplication (rather than where) preserves NaN/Inf and p=0 semantics.
    y = x * keep.to(compute_type) * scale
    tl.store(Y + y_index, y, valid)
    tl.store(M + y_index, keep.to(tl.uint8), valid)


@torch.compiler.disable
def _fused_dropout(self, p, generator=None):
    """Dropout with keep probability and a Generator-backed Philox stream.

    Dropout contract is identical to the generic operator: eager replay uses
    the backend Generator, explicit generators require caller-managed state
    restoration, and graph capture is rejected.  The kernel is a strict 1-D
    flat tile so XPU3's 2-D masked-store miscompile cannot trigger.
    """
    logger.debug("GEMS_KUNLUNXIN _FUSED_DROPOUT")
    if self.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise RuntimeError("_fused_dropout supports floating-point inputs only")
    if self.dtype == torch.float64 and flag_gems.vendor_name in (
        "ascend",
        "iluvatar",
        "mthreads",
    ):
        raise RuntimeError("_fused_dropout float64 is unsupported on this backend")
    if generator is not None:
        if not isinstance(generator, torch.Generator):
            raise TypeError("_fused_dropout generator must be a torch.Generator")
        if generator.device != self.device:
            raise RuntimeError(
                "_fused_dropout generator device does not match input device"
            )
    output = torch.empty_like(self)
    mask = torch.empty_like(self, dtype=torch.uint8)
    n = self.numel()
    if n == 0:
        return self.clone(), mask
    with torch_device_fn.device(self.device):
        capturing = getattr(torch_device_fn, "is_current_stream_capturing", None)
        if capturing is not None and capturing():
            raise RuntimeError("_fused_dropout does not support graph capture")
        if generator is None:
            generator = torch_device_fn.default_generators[self.device.index]
        seed, offset = _rng_bridge().reserve(generator, self.device, n)
        flat = self.stride() == output.stride()
        _fused_dropout_kernel_1d[(triton.cdiv(n, 1024),)](
            self,
            output,
            mask,
            n,
            seed,
            offset,
            p,
            () if flat else tuple(self.shape),
            () if flat else self.stride(),
            () if flat else output.stride(),
            flat,
            BLOCK=256,
            enable_fp_fusion=False,
        )
    return output, mask
