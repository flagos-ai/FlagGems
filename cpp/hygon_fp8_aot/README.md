# Ahead-of-time FP8 GEMM on Hygon gfx938

The optional HCU build embeds one device image in `liboperators.so`. It uses
the same built-in selection rules as the Python operator. Small-M schedules
that unroll rows retain static specializations. Prefill assembly shares
templates across M while preserving the tile and tail checks.

## Build

Use a checkout containing both `cpp/` and `src/` and the usual HCU native
build environment. Install HCU PyTorch, DTK, FlagTree with HCU TLE and
10/12-wave scalar assembly support (`enable_scalar_asm_workgroup`), PyYAML,
msgpack and pyelftools in the build environment. The generator runs
with devices hidden. The tested toolchain used Torch 2.11, DTK 26.04.1 and
FlagTree 0.8.0+hcu with Triton 3.6.

From the repository root in a build checkout, build and install both wheels
together. The vendor helper updates the package name in `cpp/pyproject.toml`.

```sh
bash tools/set_cpp_vendor.sh hcu
export FLAGTREE_BACKEND=hcu FLAGTREE_COMMON_IR=0
export CMAKE_ARGS="-DFLAGGEMS_BACKEND=HCU -DENABLE_HYGON_FP8_AOT=ON -DFLAGGEMS_BUILD_CTESTS=OFF"
python -m pip wheel --no-build-isolation --no-deps . ./cpp -w dist-hcu
python -m pip install --no-deps dist-hcu/*.whl
```

Generation enumerates all 7,168 plans, compiles each distinct kernel once
and checks the linked instructions, descriptors, metadata and argument ABI.
Rebuild the wheel after changing the policy, kernels or toolchain. The
device image and dispatch table ship together inside the native library.

## Initialize each inference worker

Select a single gfx938 device per process. Set the mode before importing
FlagGems and call `prepare_aot()` after device selection and before graph
capture. Repeated calls on the same device reuse the bound functions.

```sh
export USE_C_EXTENSION=1 USE_FLAGTUNE=0 FLAGGEMS_HYGON_FP8_DISPATCH=heuristic
unset FLAGGEMS_HYGON_FP8_PROFILE
```

```python
from flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8 import prepare_aot

bound = prepare_aot()
if not bound:
    raise RuntimeError("This worker requires the optional HCU FP8 AOT build")
```

The current image binds 141 functions, including reduction kernels.
The public GEMM entry points use these handles on the current stream for
eligible E4M3 inputs with per-row and per-column FP32 scales, BF16 output
and M from 1 through 1024. Covered (N, K) pairs are (1792, 5120),
(4096, 1280), (4608, 5120), (5120, 2304), (5120, 8192), (25600, 6144)
and (32768, 1280).

AOT is off by default. Without the native feature, `prepare_aot()` returns
zero. Workers that skip preparation keep the original dispatch. Ineligible
calls, external profiles and instrumentation use the existing path and may
trigger JIT compilation. An incompatible device or mode during preparation
raises an error. Launch failures propagate without retrying submitted work.
