---
name: flaggems-pr-review
description: Review a FlagGems pull request, branch, commit range, or working-tree diff. Use for FlagGems code review and follow-up review, including ATen behavior, Triton kernels, backend dispatch, and operator validation evidence.
---

# FlagGems PR review (Agent Protocol)

Read `AGENTS.md`, the [FlagGems review checklist](references/review-checklist.md), and (for team workflow context) the [PR review guide](../../../docs/content/en/code-review/_index.md).

## 0. Role & human-in-the-loop gate

- You are a **review assistant**, not an autonomous approver. Return your review draft **in the conversation first** so the human reviewer can verify and edit it.
- **Never** post comments to GitHub, submit a formal review, or trigger CI commands (`/test`, `/fix-sort`) unless the user explicitly approves and requests that action.

## 1. Identify changes, CI status, and context

- **GitHub PR**. Fetch PR metadata, base/head SHAs, diff, `statusCheckRollup`, formal reviews, issue comments, and **inline review comments**. Note that `gh pr view --comments` omits inline comments—always use `gh api --paginate` on `pulls/<pr>/comments` and `pulls/<pr>/reviews` (see [references/review-checklist.md](references/review-checklist.md)). Default repo is `flagos-ai/FlagGems` for a bare PR number. Read surrounding files at the reviewed head. If the PR advances mid-review, refresh diff and evidence together or state the exact head SHA reviewed.
- **Local branch or commits**. Use `git diff <base>...<head>` with the explicit or identifiable target base; state any inferred base.
- **Working tree**. Use `git status --short` and `git diff HEAD` (or `git diff --cached` if requested) plus relevant untracked files. Do not alter local changes.
- **Maintainer feedback**. Note any unaddressed review comments from maintainers or `CODEOWNERS` (excluding optional nits unless they identify a correctness bug).

## 2. CI-first triage (gating rules & skip what CI already guarantees)

Inspect `rule-check / rule-check-required` and `unit-test` checks first:

- **CI gating rules**:
  - `rule-check / rule-check-required` **must pass**—a failure is always **Blocking** and prevents merge.
  - **Completely ignore** failures in `backend-tests / enflame-tops1929 / test` (never report them as blockers or gaps).
  - If the PR does **not** carry the `vendor/ascend` label, **ignore** failures in `backend-tests / ascend-cann900 / test` and `unittest-required` (still inspect the other jobs relevant to the diff, such as `triton-test` or the target vendor's test job).
- **When `rule-check-required` is green**, do **not** spend findings on rules CI already enforces: formatting/lint (`black`, `isort`, `flake8`, `clang-format`, fullwidth punctuation), `__all__`/`_FULL_CONFIG` sorting, `operators.yaml` schema/stage version, `check_exported_symbols`, `check_aten_operators`, `check_operator_markers`, `check_backend_imports`, `check_direct_ops_imports`, `check_kernelgen_tests`, `check_api_logs`, or obvious direct `torch.<op>()` calls on added lines.
- **Only flag CI-covered rules when**:
  1. CI failed, skipped, or has not run yet (e.g., local diff review); or
  2. The PR uses an **opt-out** (`# allow-torch-compute`, `# noqa: flag_gems_dispatch`, allowlist entries) or **evades AST checks** (tensor compute methods like `.sum()`/`.softmax()`, helper-wrapped PyTorch compute, placeholder identity kernels).

## 3. Deep review on CI blind spots

1. **Trace end-to-end**. Follow each changed path from its normal entry point: ATen overload or public wrapper → host wrapper & logging → backend dispatch → Triton kernel → tests & benchmarks.
2. **Audit high-frequency FlagGems defects**. Use [references/review-checklist.md](references/review-checklist.md) to check CI blind spots:
   - ATen semantics, autograd/`grad_fn`/`create_graph`/empty-input preservation, precision (FP64/BF16/FP16), special values, layout/`out=`/aliasing, and BC breaks.
   - Host-isolation bypasses, syncs (`.item()`, `.cpu()`), O(batch) serialized launch loops, bare `except Exception`, unbounded global caches, and behavioral changes to shared helpers used by other vendors.
   - Triton masked-lane garbage (`other=`), tail masks, zero-sized inputs, non-contiguous views in flat kernels, `int64` widening before multiplying, hardware tile/SRAM/UB/grid caps, atomics, and vendor workarounds leaking into generic `src/flag_gems/ops/`.
   - **Test branch reachability** (every new fast path, threshold, and fallback exercised), `caplog` dispatch verification, `utils.gems_assert_close`/`gems_assert_equal`, static markers (`--collect-marks`), and vendor `core_shapes.yaml` / `--reference-only` traps.
   - **Dead code & unused parameters**: confirm every newly added argument, config field, or helper has a real runtime use path.
3. **Verify validation evidence**. For operator changes:
   - Enforce the **accuracy-before-benchmark gate**: do not treat performance numbers as valid if accuracy failed or is missing on the reviewed head.
   - Check that results match the reviewed head SHA, target backend, and relevant cases; distinguish **source-checked** vs **device-verified** and reproduced vs author/CI-supplied results.
   - Never accept "stale Triton cache" as an explanation for an accuracy failure without clean-cache verification.
   - If running local checks, isolate the assigned device on shared nodes.

## 4. Consolidate and fact-check

1. **Deduplicate**. Merge candidate findings that share the same root cause, same fix, or same `file:line`.
2. **Fact-check every candidate**. Re-read exact lines in the reviewed head and compare against the base branch. Confirm accepted inputs, guards (an upstream guard only counts if it validates the exact same variable or provably equivalent value), and fallbacks.
3. **Drop invalidated candidates—never hedge**. If deeper inspection disproves a candidate, drop it completely instead of posting speculative "please double-check" comments.
4. **Hard execution rules**. Verified violations of mandatory repository rules (host-side PyTorch compute, placeholder identity kernels, dispatch bypass in tests) are always **Blocking**.

## 5. Follow-up review convergence

On a follow-up review:
1. Resolve prior findings first (`fixed`, `still open`, or `addressed in discussion`).
2. Focus scrutiny on the interdiff (`<last_reviewed_sha>..HEAD`) and newly impacted paths.
3. Do not move goalposts on unchanged, already-covered code unless a concrete bug, crash, or compatibility/security regression is found.

## 6. Output format & GitHub commenting etiquette

### Local draft (default — in conversation)
- Use the **user's language**.
- Report **only actionable findings** (no filler, no praise, omit empty sections), ordered by severity: **Blocking**, **Needs verification**, **Suggestion**.
- For each finding give: changed `path:line`, triggering case, observable impact, code/test evidence, and concrete fix or verification step.
- End with a concise summary: reviewed base/head SHAs, verified CI/local checks, unaddressed maintainer comments (if any), material coverage gaps with exact commands or `/test <operator>:<runner>`, and recommendation (**Request changes** / **Wait for evidence or CI** / **Recommend merge**).

### Posting to GitHub (only after explicit human approval)
- **Language**: Write all GitHub inline comments and review bodies in **English** (unless the user explicitly asks for another language).
- **Conciseness**: Keep every inline comment short and direct—**2–4 sentences** (or brief bullets) stating the trigger, impact, and fix. Do not paste verbose AI dumps, narrate the diff, or add filler/praise.
- **Placement**: Anchor each defect as an **inline comment** on the exact changed `path:line` (one root cause per thread). Put cross-file issues, missing evidence without a line, and overall recommendation in the top-level review body.
- **Code suggestions**: Use GitHub ` ```suggestion ` blocks **only** for simple, safe single-line replacements; use normal fenced code blocks for multi-line or structural changes.
