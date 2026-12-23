Please open this PR as a **draft** and mark it **ready for review** once the description, tests, and code are ready.

Before submitting, please run the relevant checks:
- [ ] Passes local formatting & rule checks (`pre-commit run --all-files`)
- [ ] Added/updated accuracy unit tests (`tests/test_<op>.py`)
- [ ] Added/updated benchmark results (`benchmark/test_<op>.py`, if impacting performance)
- [ ] Updated `conf/operators.yaml` and exports (`python tools/ci_checks/sort_exports.py`) if adding/modifying an operator
- [ ] If this is a vLLM-specific fused operator, submit it to [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm) instead

---
<!-- Delete this line and everything above it once you've gone through the checklist. -->

### PR Category
<!-- Keep the applicable option(s) and delete the rest: -->
<!-- Operator | OP Test | Model Test | Benchmark | CI/CD | Backend | User Experience | Documentation | Other -->

### Type of Change
<!-- Keep the applicable option(s) and delete the rest: -->
<!-- Bug Fix | New Feature | Performance Optimization | Refactor | Documentation Update | Other -->

### Affected Backends
<!-- e.g., Generic (Triton/NVIDIA), Ascend, Kunlunxin, MetaX, MThreads, Hygon, Enflame, Iluvatar, etc. -->

### Linked Issue or Supporting Maintainer
<!-- Keep the one line that applies and delete the others. -->
Fixes #<!-- Issue number -->
Part of #<!-- Issue number -->
Supported by @<!-- Maintainer handle who agreed to this change -->

### BC-breaking?
<!-- If this change breaks backward compatibility, describe the impact and migration path. Otherwise, write "No". -->

### Summary
<!-- Briefly describe the changes, root cause, and motivation in 1 short paragraph. Avoid pasting verbose AI-generated dumps; put agent workflow details under "Agent details". -->

### Verification (Accuracy & Tests)
<!-- List the exact test commands run and key results (e.g., device, dtype, tolerance, pass/fail). -->

### Performance
<!-- For operator/perf PRs, include benchmark command and before/after results (latency or speedup). Otherwise, write "N/A". -->

### Agent details (if applicable)
<!-- If AI/coding agents (e.g., KernelGen, Copilot, Codex) were used, summarize the agent/workflow and human verification performed. -->
