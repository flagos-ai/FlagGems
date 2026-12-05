# Argmax Review Follow-up Progress

- Source PR: `flagos-ai/FlagGems#8084`
- Reviewer: `Vincent-Xiao`
- Base branch: `lutao/hopper/argmax` (`ba02cf8c8c`)
- Work branch: `fix/argmax-review`
- Current platform: PPU / T-Head Zhenwu 810E
- Last updated: 2026-12-05

## Status Legend

- `Done`: implemented and validated on the named platform.
- `Partial`: part of the shared design is in place, but migration or validation is incomplete.
- `Pending`: not yet addressed on the named platform.

## Review Comment Matrix

| ID | Review focus | Main platform | Status | Evidence / next action |
| --- | --- | --- | --- | --- |
| RV-1 | Validate `dim`, scalar tensors, empty tensors, and zero-length reduction dimensions | NVIDIA Hopper | Pending | PPU, Metax, MThreads, and Hygon already contain checks. Hopper still needs the common validation path. |
| RV-2 | Handle global argmax on non-contiguous inputs without losing logical flatten indices or reading broadcast views out of bounds | Hygon | Done | Hygon now uses the shared multi-CTA strided partial/finalize path for `dim=None`. |
| RV-3 | Replace the single-CTA PPU global strided scan with a multi-CTA implementation | PPU | Done | PPU now uses partial/finalize kernels with an SM-aware split budget. |
| RV-4 | Avoid the unconditional MThreads NaN-fix kernel and its extra full-row scan | MThreads | Pending | Keep the correctness constraint while folding NaN repair into the main reduction. |
| RV-5 | Audit intermediate INT32 arithmetic and padding-tile address overflow | NVIDIA Hopper | Pending | Hopper still needs a full expression-range audit. The new PPU strided path uses INT64 physical offsets and width-aware logical indices. |
| RV-6 | Extract duplicated Argmax kernels and backend-specific policy | All backends | Partial | Shared `argmax_pair`, `argmax_reduce`, `argmax_maximum_nan`, and strided partial/finalize kernels are in place; PPU and Hygon consume them. Full common kernels and dispatch-policy extraction remain. |
| RV-7 | Add performance data for non-NVIDIA backends | All non-NVIDIA backends | Partial | PPU and Hygon results are recorded below. Hopper, Metax, and MThreads results remain. |

## Platform Progress

### PPU / T-Head

- [x] Validate scalar, out-of-range `dim`, empty tensor, and zero-length reduction cases against PyTorch.
- [x] Replace the single-CTA global non-contiguous path with multi-CTA partial reduction.
- [x] Preserve logical flatten indices for transpose, slice, and broadcast views.
- [x] Preserve NaN propagation and lowest-index tie-breaking across partial merges.
- [x] Use INT64 physical offsets and select the logical index width from the full logical element count.
- [x] Reuse the shared `argmax_pair` helper instead of maintaining a backend-local copy.
- [x] Add PPU correctness regressions for strided views, dtypes, NaN/ties, and argument validation.
- [x] Record PPU accuracy and performance results.
- [ ] Add a stride-aware implementation for non-contiguous tensors with an explicit reduction dimension; this path still falls back to the generic implementation.
- [ ] Complete the full cross-backend kernel/common-dispatch extraction.

Implementation details:

- `argmax_strided_partial_kernel` scans split chunks in parallel and stores one partial value/index per CTA.
- `argmax_strided_finalize_kernel` merges partials using the shared NaN-aware, lowest-index tie-break comparator.
- `argmax_global_strided` skips zero-stride broadcast axes, scans each distinct physical element once, and maps coordinates back to logical flatten indices.
- The split budget targets four CTAs per SM, caps at 4096 partials, and uses a 1024-element scan block.
- `src/flag_gems/utils/argmax_utils.py` now owns the shared comparator/reduction helpers.

### NVIDIA Hopper

- [ ] Add PyTorch-compatible input validation.
- [ ] Audit all padding-tile and intermediate address expressions for INT32 overflow.
- [ ] Migrate to the shared comparator helper.
- [ ] Extract common row/column/strided kernels and retain only backend policy.
- [ ] Add review-ready Hopper performance data after the fixes.

### Metax

- [ ] Migrate to the shared comparator helper.
- [ ] Extract common row/column/strided kernels and retain only backend policy.
- [ ] Add review-ready Metax performance data.

### MThreads

- [ ] Remove the unconditional NaN-fix launch while preserving NaN/positive-Inf correctness.
- [ ] Evaluate folding the fix-up into the primary block/row reduction.
- [ ] Add review-ready MThreads performance data.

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
pre-commit run --files src/flag_gems/runtime/backend/_thead/ops/argmax.py src/flag_gems/utils/argmax_utils.py tests/test_argmax.py
```

Accuracy result:

- `tests/test_argmax.py`: `132 passed, 10 skipped`.
- The skips are the existing Kunlunxin P800-only cases.
- Added PPU coverage for transpose, step-slice, broadcast, float16, int32, NaN, ties, scalar, invalid `dim`, empty input, and a >INT32 logical-index broadcast case.

Standard benchmark result (`benchmark/test_argmax.py`, kernel mode, float16/float32/bfloat16):

| Measurements | Min | Max | Geometric mean | Speedup >= 0.95x |
| ---: | ---: | ---: | ---: | ---: |
| 51 | 0.971x | 5.986x | 1.771x | 51 / 51 |

Global strided microbenchmark:

| Case | Before | After | Before / After | PyTorch | After / PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transpose `(2048, 1024)` | 2.427 ms | 0.023 ms | 105.0x | 0.051 ms | 0.46x |
| Transpose `(4096, 4096)` | 19.546 ms | 0.135 ms | 144.4x | 0.302 ms | 0.45x |

Static checks:

- Backend imports: passed.
- Operator marker coverage: passed.
- Pre-commit (format, lint, fullwidth punctuation, no torch compute calls): passed.
