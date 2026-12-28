# FlagGems PR Review Checklist (Agent Reference)

Companion reference for `$flaggems-pr-review`, aligned with FlagGems CI (`rule-check.yaml`, `unittest.yaml`) and historical PR review findings.

## 1. GitHub PR Inspection Commands

`gh pr view --comments` omits inline review comments. Fetch complete context with:

```bash
# PR metadata, base/head SHAs, body, labels, and CI status
gh pr view <PR> -R flagos-ai/FlagGems --json number,title,state,baseRefName,baseRefOid,headRefName,headRefOid,body,labels,reviewDecision,statusCheckRollup

# Issue-level comments, formal reviews, and inline review comments
gh api --paginate repos/flagos-ai/FlagGems/issues/<PR>/comments
gh api --paginate repos/flagos-ai/FlagGems/pulls/<PR>/reviews
gh api --paginate repos/flagos-ai/FlagGems/pulls/<PR>/comments
```

## 2. CI Gating Rules & Coverage Boundary (`rule-check / rule-check-required`)

### CI Gating Exceptions
- **`rule-check / rule-check-required`**: Strictly required; PR **cannot merge** if it fails.
- **`backend-tests / enflame-tops1929 / test`**: Completely ignore failures.
- **`backend-tests / ascend-cann900 / test` & `unittest-required`**: Ignore failures when the PR does **not** have the `vendor/ascend` label (still verify other relevant jobs like `triton-test` or the target vendor's test job).

When `rule-check-required` is green, **skip** the left column and focus on the right column:

| Covered by green CI (skip unless CI failed / local diff) | CI blind spot — agent MUST inspect |
| --- | --- |
| `pre-commit` (`black`, `isort`, `flake8`, `clang-format`, fullwidth punctuation) | Dead code, unused new parameters/helpers, unrequested edits to `.github/workflows/` or `tools/ci_checks/`. |
| `check_init_exports`, `check_exported_symbols`, `check_operators_yaml`, `check_aten_operators` | Exact ATen overload & API compatibility (signature, defaults, return/exception parity, BC breaks), specialized dispatch keys (e.g., quantized keys for quantized `out=`). |
| `check_no_torch_fallback` (direct `torch.*` / `F.*` / `aten.*` on added lines) | Every `# allow-torch-compute` opt-out; tensor compute methods (`.sum()`, `.softmax()`); helper-wrapped PyTorch compute; placeholder identity kernels. |
| `check_api_logs` (presence of `logger.debug`) | Correct prefix (`GEMS` vs `GEMS_<VENDOR>` vs `GEMS_<VENDOR>_<MODEL>`) and unit-test dispatch verification via `caplog` + `utils.gems_log_logger` / `utils.gems_log_prefix`. |
| `check_backend_imports` (symbol existence in `utils/`, `runtime/`, `ops/`) | Subtle signature or behavioral changes in shared helpers that silently break vendor backends whose CI did not run. |
| `check_direct_ops_imports`, `check_kernelgen_tests`, `check_operator_markers`, `pytest_required_tests` | Every `# noqa: flag_gems_dispatch` opt-out; stale entries in `direct_imports_allowlist.txt`; dynamic markers breaking `--collect-marks`; **branch reachability** of new fast paths/thresholds. |

## 3. High-Frequency FlagGems Defect Patterns (CI Blind Spots)

### Autograd & ATen Semantics
- **Vendor override dropping `grad_fn`**: Fast-path override launches Triton kernels directly without routing `requires_grad` inputs through an `autograd.Function`, breaking backward, `create_graph`, or saved-tensor version checks (including on empty-input early returns).
- **Precision degradation**: Accidental FP32 cast/scale destroying FP64 accuracy; BF16/FP16 intermediate rounding or tie-breaking mismatch in broadcast gradient reductions; runtime scalar not rounded to tensor dtype.
- **Special values & error parity**: Lost `NaN` propagation, `-0.0` sign lost via `x < 0.0`, integer division-by-zero poisoning `tl.where`, `ignore_index` denominator bugs, missing invalid-dtype/shape rejections, or new `NotImplementedError`s rejecting shapes previously supported by ATen.
- **Layout, aliasing & `out=`**: Ignoring channels-last / input memory format, silently accepting overlapping stride-0 views on in-place ops where ATen raises, or aliasing/shape/dtype mismatches on `out=`.

### Triton Kernel & Backend Safety
- **Masked-lane garbage**: Masked `tl.load` without a safe `other=` leaking undefined values into reduction totals, tie counts, or NaN counts; missing `NeedMask` / tail masks causing OOB writes.
- **Zero-sized inputs**: `N == 0` or `B == 0` causing host division by zero or launching zero-sized grids.
- **Non-contiguous views in flat kernels**: Feeding transposed, sliced, or broadcast views into 1-D flat kernels that assume contiguous storage.
- **32-bit index overflow**: Widening only the final offset to `int64` while intermediate products/divisors (e.g., `C * H * W`) still overflow in `int32`. Widen **before** multiplying.
- **Hardware limits & resource budgets**: Unbounded tile/SRAM/UB/shared-memory/warp growth (e.g., power-of-two padding blowing past local memory); hardcoded core counts or UB sizes instead of dynamic platform/SoC queries; exceeding hardware grid limits (such as Ascend's 65535 `coreDim` cap) without grid-stride loops.
- **Host/device anti-patterns**: O(batch) Python loops launching serialized per-element kernels; unbounded module-global scratch caches retaining device memory across calls/streams; bare `except Exception: pass` swallowing errors; leftover debug `print` or probe code; duplicate-index atomic races or unsupported FP atomics.

### Tests, Benchmarks & Portability
- **Unreachable fast paths**: Newly added kernel branches or size thresholds (e.g., `n > 256`, `numel >= 8M`, `BLOCK` multiples) never triggered by any test or benchmark shape.
- **Assertion & skip hygiene**: Raw `torch.testing.assert_close` instead of `utils.gems_assert_close` / `utils.gems_assert_equal`; conditionally weakening assertions on a vendor backend; broad skips hiding failures; profiler launch-count checks failing on backends without `torch.profiler` device events.
- **Benchmark configuration traps**: Vendor `core_shapes.yaml` replaces the generic file rather than merging—omitting the op key silently falls back to default/oversized shapes; overriding `Benchmark._measure_input` breaks `--reference-only`.
- **Portability & scope**: Vendor-specific workarounds leaked into generic `src/flag_gems/ops/`; duplicate/conflicting overrides registered for the same op on one backend; custom `extern_libs={"libdevice": ...}` shadowing Triton's real `libdevice`; new vLLM-specific fused ops submitted here instead of `FlagGems-vllm`.

## 4. Inline Comment Style Examples (for Approved GitHub Posting)

Good (concise, English, actionable):
> **Blocking** — `INDEX64` widens `total`, but the divisor products still overflow in `int32` (for `C=32768, H=W=256`, offset `2**31` yields batch `-1`). Widen to `tl.int64` before multiplying in both bilinear and bicubic paths, and add a large-index test case.

Avoid:
- Multi-paragraph essays narrating what the PR does before getting to the point.
- Hedged guesses ("Not sure if this can happen, maybe double-check...").
- Repeating lint/sorting issues already caught by `rule-check`.
