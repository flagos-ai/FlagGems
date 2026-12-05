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
| RV-2 | Handle global argmax on non-contiguous inputs without losing logical flatten indices or reading broadcast views out of bounds | Hygon | Pending | Reuse the global strided implementation after PPU and Hopper/Metax converge. |
| RV-3 | Replace the single-CTA PPU global strided scan with a multi-CTA implementation | PPU | Done | PPU now uses partial/finalize kernels with an SM-aware split budget. |
| RV-4 | Avoid the unconditional MThreads NaN-fix kernel and its extra full-row scan | MThreads | Pending | Keep the correctness constraint while folding NaN repair into the main reduction. |
| RV-5 | Audit intermediate INT32 arithmetic and padding-tile address overflow | NVIDIA Hopper | Pending | Hopper still needs a full expression-range audit. The new PPU strided path uses INT64 physical offsets and width-aware logical indices. |
| RV-6 | Extract duplicated Argmax kernels and backend-specific policy | All backends | Partial | Shared `argmax_pair`, `argmax_reduce`, and `argmax_maximum_nan` helpers were added; PPU consumes the shared pair helper. Full common kernels and dispatch-policy extraction remain. |
| RV-7 | Add performance data for non-NVIDIA backends | All non-NVIDIA backends | Partial | PPU results are recorded below. Hopper, Metax, MThreads, and Hygon results remain. |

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

- `_argmax_strided_partial_kernel` scans split chunks in parallel and stores one partial value/index per CTA.
- `_argmax_strided_finalize_kernel` merges partials using the shared NaN-aware, lowest-index tie-break comparator.
- `_argmax_global_strided` skips zero-stride broadcast axes, scans each distinct physical element once, and maps coordinates back to logical flatten indices.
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

- [ ] Replace the `dim=None` generic fallback for non-contiguous tensors with a stride-aware global reduction.
- [ ] Reuse the shared global strided partial/finalize design where applicable.
- [ ] Add review-ready Hygon performance data.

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
