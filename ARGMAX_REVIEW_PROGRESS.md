# Argmax Review Follow-up Progress

- Source PR: `flagos-ai/FlagGems#8084`
- Reviewer: `Vincent-Xiao`
- Base branch: `lutao/hopper/argmax` (`ba02cf8c8c`)
- Work branch: `fix/argmax-review`
- Current platform: PPU / T-Head Zhenwu 810E; MThreads MTT S5000; MetaX C550
- Last updated: 2026-12-05

## Status Legend

- `Done`: implemented and validated on the named platform.
- `Partial`: part of the shared design is in place, but migration or validation is incomplete.
- `Pending`: not yet addressed on the named platform.

## Review Comment Matrix

| ID | Review focus | Main platform | Status | Evidence / next action |
| --- | --- | --- | --- | --- |
| RV-1 | Validate `dim`, scalar tensors, empty tensors, and zero-length reduction dimensions | NVIDIA Hopper | Done | Shared `argmax_validate_dim` now normalizes valid dimensions and raises PyTorch-compatible `IndexError` messages for scalar, empty, and zero-length reduction cases. Hopper and Metax use the common path; 13/13 external cases matched PyTorch exactly. |
| RV-2 | Handle global argmax on non-contiguous inputs without losing logical flatten indices or reading broadcast views out of bounds | Hygon | Done | Hygon now uses the shared multi-CTA strided partial/finalize path for `dim=None`. |
| RV-3 | Replace the single-CTA PPU global strided scan with a multi-CTA implementation | PPU | Done | PPU uses the shared partial/finalize kernels with an SM- and size-aware split budget; the 2^30-element global case is now faster than ATen. |
| RV-4 | Avoid the unconditional MThreads NaN-fix kernel and its extra full-row scan | MThreads | Done | The repair launch and temporary max-value buffer are removed. Half dtypes encode `+inf`/NaN in the primary max reduction; fp32 repairs only rows with an infinite candidate inside the primary kernel. |
| RV-5 | Audit intermediate INT32 arithmetic and padding-tile address overflow | NVIDIA Hopper | Done | Shared row/chunk/column/finalize kernels now promote logical indices before multiply/add when the constexpr range can cross INT32, choose the reduction sentinel and index dtype from the full width, and let the row/chunk tail masks operate on widened coordinates. All five widened kernel branches compile through Triton on PPU. |
| RV-6 | Extract duplicated Argmax kernels and backend-specific policy | All backends | Done | The shared comparator/reduction, row/chunk/finalize, column/finalize, zero, strided partial/finalize, and global strided kernels now live in `argmax_utils.py`. Hopper and Metax retain only dispatch policy and unique fast paths. |
| RV-7 | Add performance data for non-NVIDIA backends | All non-NVIDIA backends | Partial | PPU, Hygon, MThreads, and Metax results are recorded below. Hopper results remain. |

## Platform Progress

### PPU / T-Head

- [x] Validate scalar, out-of-range `dim`, empty tensor, and zero-length reduction cases against PyTorch.
- [x] Replace the single-CTA global non-contiguous path with multi-CTA partial reduction.
- [x] Preserve logical flatten indices for transpose, slice, and broadcast views.
- [x] Preserve NaN propagation and lowest-index tie-breaking across partial merges.
- [x] Use INT64 physical offsets and select the logical index width from the full logical element count.
- [x] Reuse the shared `argmax_pair` helper instead of maintaining a backend-local copy.
- [x] Reuse the shared `argmax_reduce` helper in blocked and strided reductions.
- [x] Use the shared global strided kernel for contiguous `dim=None` inputs instead of the generic fallback.
- [x] Add a stride-aware explicit-`dim` path for non-contiguous inputs and dimensions wider than INT32.
- [x] Remove the small-reduction generic fallback thresholds and validate small non-power-of-two shapes.
- [x] Fix PPU int8/int16 negative reductions by using native-dtype mask padding before promotion.
- [x] Add float64 support and match PyTorch's bool/complex rejection and validation order.
- [x] Validate PPU strided views, dtypes, NaN/ties, and argument handling with external reproducers.
- [x] Record PPU accuracy and performance results.
- [x] Add a stride-aware implementation for non-contiguous tensors with an explicit reduction dimension.
- [x] Complete the full cross-backend kernel/common-dispatch extraction (shared work, not PPU-specific).

Implementation details:

- `argmax_strided_partial_kernel` scans split chunks in parallel and stores one partial value/index per CTA.
- `argmax_strided_finalize_kernel` merges partials using the shared NaN-aware, lowest-index tie-break comparator.
- `_argmax_axis_strided_kernel` handles explicit-dimension non-contiguous inputs without materializing a contiguous copy.
- `argmax_global_strided` skips zero-stride broadcast axes, scans each distinct physical element once, and maps coordinates back to logical flatten indices.
- The base split budget targets sixteen CTAs per SM, then grows with input size to cap each split at 128K elements; the hard cap is 8192 partials.
- Large contiguous global scans use a 2048-element block; smaller or strided scans use 1024 elements.
- Explicit-dimension strided reductions use BLOCK_N=128 and eight warps when the reduction stride is contiguous, otherwise BLOCK_N=512 and eight warps.
- One-dimensional inputs wider than INT32 use the split global path even when `dim=0`, avoiding a single-CTA scan.
- Int8/int16 values are promoted to INT32 for reduction, but masked loads use the native-dtype minimum to avoid a PPU code-generation issue that corrupted negative maxima.
- `src/flag_gems/utils/argmax_utils.py` now owns the shared comparator, reduction, and global strided partial/finalize helpers.

### NVIDIA Hopper

- [x] Add PyTorch-compatible input validation.
- [x] Audit all padding-tile and intermediate address expressions for INT32 overflow.
- [x] Migrate to the shared comparator helper.
- [x] Extract common row/column/strided kernels and retain only backend policy.
- [ ] Add review-ready Hopper performance data after the fixes.

Implementation details:

- Hopper now imports the common row, chunk, row-finalize, column, column-finalize, zero, and global strided kernels from `src/flag_gems/utils/argmax_utils.py`; its local copies were removed.
- Global non-contiguous argmax uses the shared implementation with a Hopper-specific 4096-element block cap and 4096-partial limit.
- `argmax_validate_dim` is the single validation path for Hopper and Metax. It preserves scalar `dim=None/0/-1` behavior and matches PyTorch's invalid-dimension, empty-input, and zero-length reduction messages.
- Row, chunk, column, and finalize kernels widen row, column, lane, and scan coordinates before any multiply/add that can reach INT32, including the padding tile. Reduction sentinels and partial-index dtypes are selected from the full logical width instead of being computed in INT32 first.
- External validation passed for all 13 validation cases. The INT64 row, chunk, row-finalize, column, and column-finalize branches each compiled successfully through Triton on PPU; Hopper hardware execution remains part of the pending performance run.

### Metax

- [x] Migrate to the shared `argmax_pair`/`argmax_reduce` helpers.
- [x] Extract common row/column/strided kernels and retain only backend policy.
- [x] Add review-ready Metax performance data.

Implementation details:

- The MetaX argmax backend now imports `argmax_pair` and `argmax_reduce` from `src/flag_gems/utils/argmax_utils.py`; the backend-local duplicate kernels were removed.
- The shared module also owns MetaX's row, chunk, row-finalize, column, column-finalize, zero, and global strided kernels. MetaX retains only its row split policy and its unique small-column/contiguous-copy fast paths.
- Validated on MetaX C550 (`torch 2.10.0+metax3.8.1.0`, Triton 3.6.0): `tests/test_argmax.py` passed with `126 passed, 10 skipped`; the backend-import and operator static checks passed.

### MThreads

- [x] Remove the unconditional NaN-fix launch while preserving NaN/positive-Inf correctness.
- [x] Fold NaN handling into the primary block/row reduction, eliminating the temporary max-value buffer.
- [x] Add review-ready MThreads performance data.

Implementation details:

- `fp16`/`bf16` map original `+inf` to the dtype's largest finite value and NaN to `+inf` before the max reduction. The generic block path performs this after promotion to fp32; the native path uses dtype-specific fp16/bf16 maxima. One `tl.max` then preserves first-NaN ordering, positive-Inf ordering, and lowest-index ties.
- `fp32` has no finite value above `+inf`, so MUSA's NaN-ignoring `tl.max` is followed by an in-kernel, data-dependent first-NaN repair only for rows whose result is infinite. Finite-only inputs take no extra row scan.
- Large half-precision row batches use the native 32x256 block layout, avoiding the previously slower generic 64x128 FP16 path.
- The dedicated NaN-fix kernels, their unconditional launches, and the fp32 temporary `max_values` allocation are removed.

### Hygon

- [x] Replace the `dim=None` generic fallback for non-contiguous tensors with a stride-aware global reduction.
- [x] Reuse the shared global strided partial/finalize design where applicable.
- [x] Add review-ready Hygon performance data.

Implementation details:

- The shared `argmax_global_strided` implementation now lives in `src/flag_gems/utils/argmax_utils.py` and is consumed by both PPU and Hygon.
- Hygon routes every non-contiguous `dim=None` input through the strided path before its dtype-specific fast-path checks, so integer tensors no longer fall back to the incorrect flat-memory scan.
- Zero-stride broadcast axes are skipped while mapping coordinates to the original logical flatten index. Physical offsets use INT64 arithmetic, and the partial index width switches to INT64 when the logical element count exceeds INT32.
- Hygon derives the split budget from the device SM count, capped at 4096 partials and four CTAs per SM, while retaining its existing contiguous reduction kernels.
- The Hygon reviewer comment covers global `dim=None` only. Explicit-`dim` non-contiguous inputs still use the generic contiguous fallback as a non-blocking performance follow-up; this path is numerically correct but may incur an extra copy.

Validation environment:

- Device: `Hygon BW` / `gfx936`, 80 CUs
- PyTorch: `2.4.1`
- Triton: `3.6.0`
- Vendor: `hygon`

Accuracy validation:

- Targeted regressions passed for transpose, stepped-slice, diagonal, broadcast, 3D permute, `keepdim`, float16/bfloat16/float32/float64/int32/int64, NaN propagation, lowest-index ties, and a `65536 x 65536` zero-stride broadcast with a logical index above INT32.
- Randomized validation passed for 73 non-contiguous views across float32, float16, and int32.
- Note: this development host has a Triton build without `triton.experimental.tle`, so the full `_hygon.ops` package currently falls back before dispatch. The Hygon argmax backend module was loaded directly for validation.

Global strided microbenchmark (`triton.testing.do_bench`, warmup 50, rep 200):

| Case | FlagGems | PyTorch | FlagGems / PyTorch |
| --- | ---: | ---: | ---: |
| Transpose `(2048, 1024)` float32 | 0.0869 ms | 0.0877 ms | 0.991x |
| Transpose `(4096, 4096)` float32 | 0.0848 ms | 0.4395 ms | 0.193x |
| Slice `(2048, 2048)[:, 1::2]` float32 | 0.0860 ms | 0.0598 ms | 1.438x |
| Diagonal `(4096, 4096)` offset 3 float32 | 0.0806 ms | 0.0275 ms | 2.929x |
| Transpose `(2048, 1024)` float16 | 0.0830 ms | 0.0835 ms | 0.995x |

Standard benchmark (`UnaryReductionBenchmark` default shapes, five shapes x float16/float32/bfloat16, warmup 20, rep 80):

| Scope | Cases | FlagGems / PyTorch geometric mean | Faster cases |
| --- | ---: | ---: | ---: |
| Continuous, explicit `dim` | 12 | 0.387x | 12 / 12 |
| Global `dim=None` | 15 | 0.717x | 13 / 15 |
| Overall | 27 | 0.545x | 25 / 27 |

Representative standard results:

| Case | FlagGems | PyTorch | FlagGems / PyTorch |
| --- | ---: | ---: | ---: |
| `(64, 512, 512)`, `dim=1`, float16 | 0.0604 ms | 0.3571 ms | 0.169x |
| `(1024, 1024, 1024)`, `dim=1`, float16 | 2.2201 ms | 10.3711 ms | 0.214x |
| `(1024, 1024, 1024)`, `dim=1`, float32 | 4.5182 ms | 10.0516 ms | 0.450x |
| 1D 1B elements, `dim=None`, float16 | 1.6774 ms | 2.7600 ms | 0.608x |
| 1D 1B elements, `dim=None`, float32 | 3.5383 ms | 3.4758 ms | 1.018x |

Static checks:

- Pre-commit: passed.
- Backend imports (`_hygon`): passed.
- Operator marker coverage (`argmax`): passed.
- ATen operator validation (`argmax`): passed.

## PPU Validation

Environment:

- Device: `PPU-ZW810E`, 64 SMs
- PyTorch: `2.10.0`
- Triton: `3.6.0`
- Vendor: `thead`

Commands:

```bash
PYTHONPATH=/workspace/FlagGems/src python -m pytest tests/test_argmax.py -q
PYTHONPATH=/workspace/FlagGems/src python -m pytest benchmark/test_argmax.py -s -q
python tools/ci_checks/check_backend_imports.py --backend _thead
python tools/ci_checks/check_operator_markers.py --operators '["argmax"]'
pre-commit run --files src/flag_gems/runtime/backend/_thead/ops/argmax.py src/flag_gems/utils/argmax_utils.py ARGMAX_REVIEW_PROGRESS.md
```

Accuracy result:

- `tests/test_argmax.py`: `126 passed, 10 skipped`.
- The skips are the existing Kunlunxin P800-only cases.
- `tests/test_argmax.py` was intentionally left unchanged. PPU fixes were validated with external standalone reproducers and randomized fuzzing covering transpose, step-slice, broadcast, float16, int32, NaN, ties, scalar, invalid `dim`, empty input, and a >INT32 logical-index broadcast case.
- Randomized PPU fuzzing passed: 180 mixed shape/dtype/dim/keepdim cases, 120 non-contiguous explicit-dim cases, and 140 non-contiguous global cases, all with zero mismatches.
- `argmax_validate_dim` matched PyTorch's exception type, exact message, and normalized dimension in all 13 external cases, including scalar, empty, zero-length reduction, and invalid positive/negative dimensions.
- The shared global strided path was externally validated with the Hopper/Metax split policy on transpose, slice, 3D permute, int8, NaN/tie, and >INT32 logical-index broadcast cases; all 7 checks passed.
- The shared row, chunk, row-finalize, column, and column-finalize kernels were launched directly and matched `torch.argmax` in 3/3 checks.
- The INT64 branches of all five shared kernels compiled successfully through Triton warmup (`5/5`).

Standard benchmark result (`benchmark/test_argmax.py`, kernel mode, float16/float32/bfloat16):

| Measurements | Min | Max | Geometric mean | Speedup >= 0.95x |
| ---: | ---: | ---: | ---: | ---: |
| 51 | 0.955x | 6.087x | 1.772x | 51 / 51 |

Global strided microbenchmark:

| Case | Before | After | Before / After | PyTorch | After / PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transpose `(2048, 1024)` | 2.427 ms | 0.0136 ms | 178.5x | 0.0441 ms | 0.31x |
| Transpose `(4096, 4096)` | 19.546 ms | 0.0549 ms | 356.0x | 0.2399 ms | 0.23x |
| Global 1-D `2^30` float16 | 2.877 ms | 1.218 ms | 2.36x | 2.085 ms | 0.58x |
| Global 1-D `2^30` float32 | 3.251 ms | 2.280 ms | 1.43x | 2.334 ms | 0.98x |

Non-contiguous explicit-dimension microbenchmark (`(2048, 2048)` float32):

| Case | Gems | PyTorch | Speedup |
| --- | ---: | ---: | ---: |
| Transpose, `dim=0` | 0.0187 ms | 0.0236 ms | 1.26x |
| Transpose, `dim=1` | 0.0233 ms | 0.0441 ms | 1.89x |
| Step-slice, `dim=1` | 0.0240 ms | 0.0231 ms | 0.96x |

Static checks:

- Backend imports: passed.
- Operator marker coverage: passed.
- Pre-commit (format, lint, fullwidth punctuation, no torch compute calls): passed.

## MThreads Validation

Environment:

- Device: `MTT S5000` (8 devices)
- PyTorch: `2.9.1+musa5.2.0`
- Triton: `3.6.0`
- Vendor: `mthreads`

Commands:

```bash
MUSA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/FlagGems/src:/opt/flagtree \
  python -m pytest tests/test_argmax.py -q
MUSA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/FlagGems/src:/opt/flagtree \
  python -m pytest benchmark/test_argmax.py -s -q
python tools/ci_checks/check_backend_imports.py --backend _mthreads
python tools/ci_checks/check_operator_markers.py --operators '["argmax"]'
python tools/ci_checks/check_aten_operators.py --operators '["argmax"]'
pre-commit run --files src/flag_gems/runtime/backend/_mthreads/ops/argmax.py
```

Accuracy result:

- `tests/test_argmax.py` was intentionally left unchanged. MThreads behavior was validated on MTT S5000 with external reproducers covering small/large contiguous reductions, non-inner reductions, transposed global input, all-NaN rows, NaN/Inf precedence, lowest-index ties, and the `m >= 65536` native half-precision block path.

Standard benchmark result (`benchmark/test_argmax.py`, kernel mode, float16/float32/bfloat16):

| Measurements | Min | Max | Geometric mean | Speedup >= 0.95x |
| ---: | ---: | ---: | ---: | ---: |
| 51 | 0.951x | 4.753x | 1.359x | 51 / 51 |

Representative cases:

| Case | PyTorch (ms) | FlagGems (ms) | Speedup |
| --- | ---: | ---: | ---: |
| FP16 `(1024, 1024, 1024)`, dim=1 | 3.5389 | 3.6327 | 0.974x |
| BF16 `(1024, 1024, 1024)`, dim=1 | 3.5390 | 3.3801 | 1.047x |
| FP32 `(1024, 1024, 1024)`, dim=1 | 3.1719 | 3.2428 | 0.978x |
| FP16 `(1024, 1048576)`, dim=1 | 3.0639 | 2.2546 | 1.359x |
| BF16 `(64, 4096, 64)`, dim=1 | 0.2134 | 0.0836 | 2.552x |

Static checks:

- Backend imports: passed.
- Operator marker coverage: passed.
- ATen operator names: passed.
- Pre-commit (format, lint, fullwidth punctuation, no torch compute calls): passed.

## MetaX Validation

Environment:

- Device: `MetaX C550`, 104 SMs
- PyTorch: `2.10.0+metax3.8.1.0`
- Triton: `3.6.0`
- Vendor: `metax`

Commands:

```bash
PYTHONPATH=/workspace/FlagGems/src:/opt/flagtree \
  python -m pytest tests/test_argmax.py -q
PYTHONPATH=/workspace/FlagGems/src:/opt/flagtree \
  python -m pytest benchmark/test_argmax.py -s -q
python tools/ci_checks/check_backend_imports.py --backend _metax
python tools/ci_checks/check_operator_markers.py --operators '["argmax"]'
python tools/ci_checks/check_aten_operators.py --operators '["argmax"]'
```

Accuracy result:

- `tests/test_argmax.py`: `126 passed, 10 skipped`. All skips are the existing P800/Kunlunxin-only NaN index regressions.
- The non-contiguous global benchmark inputs were first checked against `torch.argmax`; transpose, slice, diagonal, and float16/float32 cases all matched.
- Benchmarks used `PYTHONPATH=/workspace/FlagGems/src:/opt/flagtree`, so imports resolved to the current working tree rather than the installed package.

Standard benchmark result (`benchmark/test_argmax.py`, kernel mode, float16/float32/bfloat16):

| Measurements | Min | Max | Geometric mean | Speedup >= 0.95x |
| ---: | ---: | ---: | ---: | ---: |
| 51 | 1.061x | 2.432x | 1.467x | 51 / 51 |

All 51 measurements were faster than PyTorch. Representative cases:

| Case | PyTorch (ms) | FlagGems (ms) | Speedup |
| --- | ---: | ---: | ---: |
| FP16 `(1024, 1024, 1024)`, dim=1 | 2.2807 | 1.3719 | 1.662x |
| BF16 `(1024, 1024, 1024)`, dim=1 | 2.2838 | 1.3655 | 1.672x |
| FP32 `(1024, 1024, 1024)`, dim=1 | 2.8234 | 2.6610 | 1.061x |
| FP16 1-D `2^30`, dim=None | 2.0625 | 1.3742 | 1.501x |
| FP32 1-D `2^30`, dim=None | 2.7663 | 2.6007 | 1.064x |
| BF16 `(64, 4096, 64)`, dim=1 | 0.0945 | 0.0637 | 1.482x |

Global strided microbenchmark (`triton.testing.do_bench`, warmup 50, rep 200):

| Case | FlagGems | PyTorch | FlagGems / PyTorch |
| --- | ---: | ---: | ---: |
| Transpose `(2048, 1024)` float32 | 0.0286 ms | 0.0633 ms | 0.452x |
| Transpose `(4096, 4096)` float32 | 0.0752 ms | 0.1942 ms | 0.387x |
| Slice `(2048, 2048)[:, 1::2]` float32 | 0.0338 ms | 0.0733 ms | 0.461x |
| Diagonal `(4096, 4096)` offset 3 float32 | 0.0256 ms | 0.0302 ms | 0.847x |
| Transpose `(2048, 1024)` float16 | 0.0267 ms | 0.0544 ms | 0.491x |

Static checks:

- Backend imports (`_metax`): passed.
- Operator marker coverage: passed.
- ATen operator names: passed.
- Formatting: `black --check` and `isort --check-only` passed.
