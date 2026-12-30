# Preloading gfx938 FP8 GEMM with TritonJITFunction

The HCU extension uses the built-in Python policy to generate a C++ dispatch
table and a standalone Triton source file at build time. Static small-M
schedules retain their row counts. Prefill assembly templates share runtime
M and keep their tail checks. Rebuild both packages together after changing
the policy, emitter, or kernel signatures.

## Public operator contract

The HCU build declares both functions in `flag_gems/operators.h` and exports
them through `flag_gems.c_operators` and `torch.ops.flag_gems`. Python callers
can use the corresponding `flag_gems` functions with or without the extension.
These dense prequantized GEMMs leave the separate ATen `_scaled_mm` mapping
unchanged.

```python
mm_w8a8_fp8(input, mat2, scale_a, scale_b, bias=None, scale_result=None,
            out_dtype=None, use_fast_accum=False)
mm_w8a8_fp8_out(input, mat2, scale_a, scale_b, bias=None, scale_result=None,
                out_dtype=None, use_fast_accum=False, *, out)
```

- Inputs are FP8 E4M3FN or E5M2, with shapes `[M,K]` and `[K,N]`. All tensors
  are on the same HCU. Quantization belongs to the caller.
- Each FP32 scale may be a scalar of shape `()`, `(1,)` or `(1,1)`.
  Per-row A scales have shape `[M]` or `[M,1]`. Per-column B scales have
  shape `[N]` or `[1,N]`. Check orientation before flattening. Callers storing
  one scale per row of a transposed weight should pass `scale_b.reshape(-1)`.
- Accumulate in FP32 for both values of `use_fast_accum`. Apply the two
  scales after reduction. Non-null `bias` or `scale_result` raises an error.
- The allocating variant returns independent storage and defaults to BF16 on
  HCU. Supported outputs include BF16, FP16, FP32, E4M3FN and E5M2.
  The out variant writes a contiguous `[M,N]` tensor and returns the same
  object. It may resize an empty tensor. A nonempty shape mismatch or a
  conflicting explicit dtype raises before writing. Zero K gives zero output.
- The Python facade also accepts `out=` on `mm_w8a8_fp8` and supports the
  previous HCU fifth positional dtype. Native callers use the explicit out
  variant. Its dispatcher schema marks the mutation and the return alias
  with `Tensor(a!)`.

The public native functions attempt prepared execution, then dispatch
unhandled inputs to the HCU Python backend's existing FlagTune implementation.
This fallback requires importing FlagGems with the HCU extension enabled.
It calls the original kernel selection routine directly to avoid recursion.
The private helper contains preparation and test controls only.

## Build and install the wheel pair

Ordinary Python GEMM calls work without the C++ extension. For the HCU
GEMM C++ entry points (pybind and Torch dispatcher) and worker preload,
install **both** `flag-gems` and `flag-gems-cpp-hcu` wheels from the same
build. Give each build a distinct version. The first native use checks
the installed distribution versions and verifies the loaded files against
their wheel records. Editable Python installs, source trees on `PYTHONPATH`
and manually copied libraries can shadow these files and fail validation.
No vLLM extension is needed for this operator.

Use a checkout containing both `cpp/` and `src/`. Install PyYAML in the
build environment. The HCU runtime needs Torch, DTK and FlagTree with HCU TLE
and 10/12-wave scalar assembly support. Use the HCU LibTritonJIT revision
pinned in CMake or an equivalent build with `prepare` and `ScopedFreeze`.

```sh
wheel_dir=$(mktemp -d)
bash tools/set_cpp_vendor.sh hcu
export FLAGTREE_BACKEND=hcu FLAGTREE_COMMON_IR=0
export CMAKE_ARGS="-DFLAGGEMS_BACKEND=HCU -DFLAGGEMS_BUILD_CTESTS=OFF"
python -m pip wheel --no-build-isolation --no-deps . ./cpp -w "$wheel_dir"
python -m pip install --no-deps --force-reinstall "$wheel_dir"/*.whl
```

The native wheel installs `triton_src/hygon_fp8_kernels.py` beside
`liboperators.so`. Device binaries are produced at worker startup. Keep the
compiler available, even when reusing a populated Triton disk cache.

## Initialize each worker

Select one gfx938 device per process and use the built-in inference policy.

```sh
export USE_C_EXTENSION=1 USE_FLAGTUNE=0 FLAGGEMS_HYGON_FP8_DISPATCH=heuristic
export FLAGGEMS_HYGON_FP8_WS_WIDE=1
unset FLAGGEMS_HYGON_FP8_PROFILE FLAGTREE_LITE_DIST
```

After selecting the worker device, run this once before graph capture or
accepting requests. Workers that already call `prepare_aot()` can keep that
call as an alias for the same JIT preparation.

```python
from flag_gems.runtime.backend._hygon.ops.mm_w8a8_fp8 import prepare_jit

signature_count = prepare_jit()
```

Both preload names raise an error for a missing, disabled or mismatched
extension. The returned count covers unique function signatures and
compiler options.
Preparation compiles disk misses and loads kernels into the current process.
Repeated calls on the same device reuse the prepared table. Preparation
errors propagate before publishing a new table.

The prepared domain covers M from 1 through 1024 for all seven projections
in `_gfx938_rules()`, with row-major E4M3FN A, column-major E4M3FN B,
contiguous per-row and per-column FP32 scales and row-major BF16 output.
All tensors must be on the selected device, aligned to 16 bytes and backed
by storage no larger than INT32_MAX bytes. Other inputs, unprepared workers,
external profiles, tuning and instrumentation retain the Python fallback
and may compile on demand. A submitted launch is never retried.

Run `pytest tests/test_mm_w8a8_fp8.py -k hygon_jit_graph` to check all
7,168 plans under LibTritonJIT's process-wide freeze guard, numerical
samples and graph replay. The guard is scoped to the test.
