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

import hashlib
from functools import lru_cache
from pathlib import Path

import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.language.extra.cann import extension as al

_RAW_LAUNCH = dict(
    num_warps=4,
    num_stages=1,
    multibuffer=False,
    # Avoid the CANN 9.0.0 custom-op operand segment mismatch on bytecode read.
    use_bytecode=False,
)


@triton.jit
def _raw_conv2d(XP, WP, YT, K_TILES: tl.constexpr, OP: tl.constexpr):
    # Pass scalar addresses. The single custom op owns the GM writes to YT.
    tle.dsa.ascend.raw(
        OP,
        tl.cast(XP, tl.uint64),
        tl.cast(WP, tl.uint64),
        tl.cast(YT, tl.uint64),
        tl.program_id(0),
        tl.num_programs(0),
        K_TILES,
    )


class _RawConv2dLauncher:
    def __init__(self, op_name):
        self.op_name = op_name

    def warmup(self, blocks, xp, wp, yt, count):
        compiled = _raw_conv2d.warmup(
            xp, wp, yt, count, self.op_name, grid=(blocks,), **_RAW_LAUNCH
        )
        metadata = compiled.metadata
        if metadata.mix_mode == "aiv":
            if getattr(metadata, "bs_task_type", None) != 20:
                raise RuntimeError("The Conv2D Raw binary must be an AIC task")
            if compiled.module is not None and compiled.metadata.mix_mode == "aiv":
                raise RuntimeError(
                    "The Conv2D Raw binary was already registered as AIV"
                )
            # FlagTree registers the binary using mix_mode. Trust the compiler's
            # AIC task type for this Cube-only kernel before lazy registration.
            compiled.metadata = metadata._replace(mix_mode="aic")
        return compiled

    def __call__(self, blocks, stream, xp, wp, yt, count, _status):
        compiled = self.warmup(blocks, xp, wp, yt, count)
        compiled[(blocks, 1, 1)](xp, wp, yt, count, self.op_name, stream=stream)


@lru_cache(maxsize=10)
def load_raw_launcher(raw_dir, case, dtype):
    ascend = getattr(getattr(tle, "dsa", None), "ascend", None)
    if not callable(getattr(ascend, "raw", None)):
        return None

    target = f"flaggems_conv2d_core{case}_{dtype}"
    symbol = f"{target}_raw"
    artifact = Path(raw_dir).resolve() / f"{target}.bc"
    if not artifact.is_file():
        raise FileNotFoundError(f"Build the Conv2D TLE Raw bitcode first: {artifact}")
    # A changed bitcode must also change the Triton specialization cache key.
    fingerprint = hashlib.sha256(
        str(artifact).encode() + b"\0" + artifact.read_bytes()
    ).hexdigest()[:16]
    op_name = f"{symbol}_{fingerprint}"
    return _register(op_name, symbol, str(artifact))


@lru_cache(maxsize=None)
def _register(op_name, entry_symbol, artifact):
    @al.register_custom_op
    class Conv2dCube:
        name = op_name
        core = al.CORE.CUBE
        pipe = al.PIPE.PIPE_ALL
        mode = al.MODE.SIMD
        symbol = entry_symbol
        bitcode = artifact

    return _RawConv2dLauncher(op_name)
