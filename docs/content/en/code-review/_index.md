---
title: PR Review
weight: 62
---

<!--
 Copyright 2026 FlagOS Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->

# FlagGems PR Review

This guide defines the human PR review workflow for FlagGems, how human review complements CI, and how reviewers operate the `flaggems-pr-review` agent skill. Agent-specific execution rules and defect checklists live in the [review skill](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/SKILL.md).

## 1. Author preparation (before requesting review)

- Open a **draft PR** and fill in the [PR template](https://github.com/flagos-ai/FlagGems/blob/master/.github/PULL_REQUEST_TEMPLATE.md) (especially **PR Category**, **Type of Change**, **Affected Backends**, **Summary**, **Verification**, and **Performance**). Link the issue or supporting maintainer, note any BC break and migration path, and record AI assistance and human verification under **Agent details**.
- Keep the PR focused on one concern. Avoid unrequested edits to `.github/workflows/` or `tools/ci_checks/`, and keep vendor-specific workarounds out of shared `src/flag_gems/ops/`. Submit new vLLM-specific fused operators to [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm). If adapting external code, record the source URL/path, revision, and license.
- Run `pre-commit run --all-files` and the relevant accuracy/benchmark suites before marking **Ready for review**. Attach exact commands, raw pass/fail summaries, tested commit SHAs, and hardware/software versions, and disclose any uncovered hardware or cases.

## 2. Human review workflow

```mermaid
flowchart LR
    A["1. Check CI & Triage"] --> B["2. Run flaggems-pr-review"]
    B --> C["3. Human Verification"]
    C --> D["4. Post Concise English Comments"]
    D --> E["5. Follow-up & Converge"]
    E --> F["6. Approve & Merge"]
```

1. **Check CI and triage scope**. Verify that `rule-check / rule-check-required` passed on the current head commit—it is **strictly required** and a PR cannot be merged if it fails. For unit tests, check the jobs relevant to the diff (`triton-test` for generic ops, relevant `vendor/*` jobs for backend overrides, `cpp-op` for C++):
   - Always ignore failures in `backend-tests / enflame-tops1929 / test`.
   - When the PR does **not** have the `vendor/ascend` label, failures in `backend-tests / ascend-cann900 / test` and `unittest-required` can be ignored (still check the other relevant test jobs such as `triton-test` or the target vendor's job).
   If static rules fail, ask the author to fix CI first (maintainers can comment `/fix-sort` for export/YAML sorting or `/test <operator>:<runner>` for on-demand device runs). Route shared `src/flag_gems/`, `cpp/`, `tools/`, or public API changes to the relevant [.github/CODEOWNERS](https://github.com/flagos-ai/FlagGems/blob/master/.github/CODEOWNERS).
2. **Run `flaggems-pr-review` for initial triage (optional, recommended)**. Invoke the skill locally from your coding agent with a PR number/URL, branch, or working-tree diff to trace entry points, check CI blind spots, and draft verified candidate findings.
3. **Verify as a human reviewer**. Treat agent output as a draft, never an automatic verdict. Inspect the cited `path:line` and surrounding code yourself, confirm that each blocker is real and non-redundant, and decide the final severity (**Blocking**, **Needs verification**, or **Suggestion**).
4. **Post actionable feedback on GitHub**. Only after human confirmation, post concise **English** inline comments anchored to the relevant lines (2–4 sentences: trigger, impact, and concrete fix), and place cross-file or evidence gaps in the top-level review summary.
5. **Converge on follow-up reviews**. Verify prior blockers first, focus on the interdiff since the last reviewed commit, and check for unaddressed maintainer comments. Do not move goalposts on unchanged, already-covered code unless a concrete defect is found.
6. **Approve and merge**. Recommend merge once all blockers are resolved, required accuracy and performance evidence matches the current head, `rule-check / rule-check-required` passes, and all applicable test checks pass (applying the CI exceptions in step 1). FlagGems requires approval from at least one project member before merge. [Contribution overview](../contribution/overview.md), [Governance](https://github.com/flagos-ai/FlagGems/blob/master/GOVERNANCE.md)

## 3. CI coverage vs. human review focus

Do not spend review effort duplicating checks that `rule-check` and `unittest` already enforce when CI is green. Focus human and agent review on **what CI cannot verify**:

| Area | Guaranteed by CI (skip when green) | Focus of human & agent review (CI blind spots) |
| --- | --- | --- |
| Style, exports & metadata | `pre-commit` (`black`, `isort`, `flake8`, `clang-format`, fullwidth punctuation), sorted `__all__` & `_FULL_CONFIG`, `operators.yaml` schema/stage version, `check_exported_symbols`, `check_aten_operators`, `check_operator_markers`, PR body template check. | Exact ATen overload & API compatibility (signature, defaults, return/exception parity, intentional BC breaks & migration path), specialized dispatch keys (e.g., quantized keys), and dead code or unused new arguments. |
| Host isolation & logging | Direct `torch.<op>()`, `torch.nn.functional.*`, and `torch.ops.aten.*` calls on added lines (`check_no_torch_fallback`); `logger.debug` presence (`check_api_logs`); shared-symbol import existence (`check_backend_imports`). | Every `# allow-torch-compute` opt-out; indirect PyTorch compute (tensor methods, helper wrappers, placeholder identity kernels); unexpected host-device sync (`.item()`, `.cpu()`); O(batch) Python launch loops; bare `except Exception`; unbounded global scratch caches; behavioral breaks in shared helpers used by other vendors. |
| ATen semantics, autograd & Triton kernels | Generic A100 upstream-Triton execution on changed ops (`triton-test`) and triggered `vendor/*` jobs when labeled. | **Autograd/`grad_fn`** preservation (especially vendor fast paths, `create_graph`, empty-input early returns); FP64 precision & BF16/FP16 rounding/tie behavior; special values (`NaN`, `±inf`, `-0.0`, integer div-by-0, `ignore_index`); layout/aliasing/`out=`/stride-0 in-place views; masked-lane garbage (`other=`), tail masks, `int64` widening before multiplying, hardware tile/SRAM/UB/grid caps (e.g., Ascend 65535 `coreDim`), atomics, and vendor workarounds leaking into generic `src/flag_gems/ops/`. |
| Tests, benchmarks & evidence | No `use_gems()` in tests (`check_kernelgen_tests`), no direct `flag_gems.ops.*` imports (`check_direct_ops_imports`), >= 1 selected accuracy test per derived op (`pytest_required_tests`), benchmark file existence warning. | Every `# noqa: flag_gems_dispatch` opt-out; **branch reachability** (do tests actually hit new fast paths, thresholds, and fallbacks?); `caplog` dispatch checks & `utils.gems_assert_close`/`gems_assert_equal` (no weakened tolerances or broad skips); static markers (`--collect-marks`); vendor `core_shapes.yaml` replacement & `--reference-only` compatibility; accuracy-before-benchmark gate, commit-SHA match, and unverified hardware/skip gaps. |

## 4. Evidence required for operator changes

- **Accuracy (gate before benchmarking)**. Compare against native ATen or CPU (`--ref cpu`) on the same inputs across affected dtypes, shapes, layouts, boundaries, special values, and gradients. Record exact command, raw pass/fail summary, commit SHA, device, tolerance, and skips. Do not accept benchmark numbers if accuracy failed or is missing on the reviewed head, and do not blame a "stale Triton cache" without clean-cache verification. [Operator testing](../testing/unittest.md)
- **Performance**. Run the repository benchmark harness on comparable hardware/software for both baseline and head commits. Record exact command, baseline/head SHAs, device, PyTorch/Triton versions, warmup/timing scope, and raw before/after metrics with units (reporting regressions alongside gains). [Benchmark workloads](../testing/benchmark-cases.md)
- **Hardware and CI**. Isolate assigned devices on shared nodes. A skipped, pending, or stale CI run leaves coverage unverified—state the exact command or `/test <operator>:<runner>` job needed to close the gap. [Device visibility](../contribution/device-visibility.md), [PR checks](../cicd/pull-request.md)

```bash
python -m pytest tests/test_softmax.py::test_softmax
python tools/repro_dispatch.py tests/test_softmax.py --output-dir /tmp/flag-gems-softmax
python -m pytest benchmark/test_softmax.py::test_softmax -s
```

## 5. Finding severity

| Label | Meaning |
| --- | --- |
| **Blocking** | Substantiated correctness, memory, autograd, compatibility, portability, or CI defect; reproducible material performance regression; or verified violation of a mandatory repo rule (e.g., host-side PyTorch compute, dispatch bypass). Must be resolved before merge. |
| **Needs verification** | Missing or stale evidence (untested hardware, skipped critical cases, unverified benchmark/accuracy). Name the exact command, log, or CI job needed to settle it; blocks merge if required for the change. |
| **Suggestion** | Optional readability or maintainability improvement with no material behavioral impact. |

## 6. Operating the `flaggems-pr-review` skill

The review skill lives in `.agents/skills/flaggems-pr-review/` and is symlinked from `.claude/skills -> ../.agents/skills` for Claude Code compatibility, enabling automatic discovery across major agent tools:

| Agent tool | Discovery path | How to invoke |
| --- | --- | --- |
| **Codex** | `.agents/skills/` | `$flaggems-pr-review 12832` |
| **Claude Code** | `.claude/skills/` (symlink to `.agents/skills/`) | `/flaggems-pr-review 12832` or mention `flaggems-pr-review` in natural language |
| **Antigravity (`agy`)** | `.agents/skills/` (workspace auto-discovery) | Ask in chat, e.g., "Use `flaggems-pr-review` to review PR #12832" (loaded on demand) |
| **Other agents (Cursor, Copilot, Windsurf, etc.)** | `.agents/skills/` or explicit file read | Instruct the agent to read `.agents/skills/flaggems-pr-review/SKILL.md` before reviewing |

- **What to pass**:
  - GitHub PR: PR number or URL (e.g., review PR `#12832`).
  - Local branch or range: branch name and intended base when known (e.g., `HEAD` against `origin/master`).
  - Working tree: ask to review staged or unstaged local changes before opening a PR.
  - Follow-up round: point to the same PR after new commits so the agent checks prior blockers and the interdiff.
- **Human-in-the-loop rule**:
  - By default, the skill returns findings **only in the local conversation** (in your language) and never writes to GitHub.
  - Review each finding yourself, verify the cited code, and remove anything inaccurate or unnecessary.
  - Only after your confirmation, ask the agent to post approved inline comments (in concise English) or submit a formal GitHub review.

For the agent's full execution protocol and FlagGems defect checklist, see [SKILL.md](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/SKILL.md) and [review-checklist.md](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/references/review-checklist.md).

## References

- [PyTorch PR review skill](https://github.com/pytorch/pytorch/blob/010e007f61122d407d7b65a91e5018bde694ec51/.agents/skills/pr-review/SKILL.md) — CI-blind-spot focus, fact-checking, re-review convergence, and BC checks.
- [vLLM PR template](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/.github/PULL_REQUEST_TEMPLATE.md), [vLLM reviewers](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/docs/community/reviewers.md) — reproducible raw evidence, inline comment inspection, and area routing.
- [SGLang contribution guide](https://github.com/sgl-project/sglang/blob/1f138f779b6aaa44f5508876a24ecd9ee6d6752b/docs/docs/developer_guide/contribution_guide.mdx) — focused regression tests and multi-backend hot-path hygiene.
- [Triton Ascend contribution guide](https://github.com/triton-lang/triton-ascend/blob/b892435710f38aff3a44fd652299ab15fea8a0f7/docs/en/community/CONTRIBUTING.md) — target-backend validation and CI failure triage.
- [TensorRT-LLM contribution rules](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/CONTRIBUTING.md), [TensorRT-LLM PR template](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/.github/pull_request_template.md) — single-concern PRs and public API scrutiny.
- [Megatron-LM PR template](https://github.com/NVIDIA/Megatron-LM/blob/3f2cc46bde016836de7562f61361f938cb493420/.github/pull_request_template.md) — commit-bound evidence, dropping invalidated findings without hedging, and determinism checks.
- [CANNBot DSL code reviewer](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/cannbot-dsl-code-reviewer/SKILL.md), [Triton operator verifier](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/triton-op-verifier/SKILL.md) — hard execution rules, accuracy-before-benchmark gating, and evidence-cited verification.
