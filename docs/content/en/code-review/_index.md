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

## Prepare the PR

- Open a draft and fill in the PR template. Describe the motivation or root cause, affected operators and backends, and any change to backward compatibility and the migration path. Link the issue or name the supporting maintainer as the template specifies. For a cross-backend design or a public API change, link the design discussion when available. Mark the PR ready for review when the description, code and tests are ready. [PR template](https://github.com/flagos-ai/FlagGems/blob/master/.github/PULL_REQUEST_TEMPLATE.md)
- Keep the diff focused. For a bug fix, identify the smallest supported case that demonstrates the failure and ensure the regression test exercises that case. If adapting external code, record the source path and revision and preserve the applicable license and attribution.
- Run `pre-commit run --all-files` and the relevant tests. Every operator change needs both numerical accuracy verification and performance benchmarking. Attach commands, results, tested commits and environment details, and disclose gaps in hardware or case coverage. If an agent helped prepare the PR, use the template's **Agent details** field to record the assistance and what a person verified.

## Review the affected paths

Read the PR description, linked design or issue, review threads and diff. Record the base and head under review. Follow the changed code through the normal entry point, caller, registration, backend selection and tests as applicable. Check guards and fallbacks before reporting a candidate. Ask the relevant owners to review cross-cutting changes, especially shared backend, C++ and public API changes. [.github/CODEOWNERS](https://github.com/flagos-ai/FlagGems/blob/master/.github/CODEOWNERS)

| Area | What to verify |
| --- | --- |
| ATen semantics and API compatibility | Check the exact overload and supported arguments, dtype promotion and accumulation, output shape/dtype/device, strides and layout, mutation, aliasing and `out=` semantics. Check autograd, backward, error handling and determinism when the affected contract includes them. Verify public behavior against native ATen, including any intentional incompatibility and its documented migration path. |
| Host wrapper and dispatch | Follow the affected Python and C++ entry points. Host wrappers launch device kernels and may query metadata, allocate or initialize tensors with PyTorch, and call other FlagGems ops. PyTorch compute is prohibited, including through helpers. Check for unexpected device transfers or synchronization and recursion through ATen dispatch. For registration changes, verify the exports, sorted `__all__`, `_FULL_CONFIG` for ATen registrations, the entry in `conf/operators.yaml` (or `conf/deprecated_operators.yaml` for a deprecated operator), and matching test markers. |
| Triton kernel | Trace grid, tiles, offsets and masks through every load and store. Check zero-sized inputs, tail tiles, strides, large-index arithmetic, reduction identities and accumulator casts wherever the operator admits them. Follow ownership of writes, atomics and synchronization across programs or launches. In autotuned paths, check specialization keys and restoration or initialization of mutated buffers where required. |
| Backend portability | Shared baseline kernels must work on NVIDIA Ampere with official upstream Triton, for example on A100. Keep vendor-specific implementations under `src/flag_gems/runtime/backend/_<vendor>/`. Check which backends select the changed path and whether the generic and vendor implementations were exercised where applicable. Submit new vLLM-specific fused operators to FlagGems-vllm. [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm) |
| Tests, benchmarks and CI | Confirm that tests and benchmarks for dispatchable operators reach the intended implementation through `flag_gems.<op>` or the applicable public entry point, and that a native reference bypasses Gems dispatch. Check that the selected test nodes, markers and CI jobs cover the relevant configurations. For workflow changes, review permissions and how fork code, credentials and artifacts are handled. |
| Docs and packaging | Check commands, links and claims against the implementation. For paired documentation, check both languages. For dependency, build or packaging changes, check supported configurations and the relevant build or install results. |

## Evidence for operator changes

- **Accuracy**. Compare with native ATen or a suitable CPU reference using the same inputs. Cover the affected dtypes, shapes and layouts, including a boundary that exercises the changed branch. Check applicable special values, gradients or mutation. Use the repository's test helpers and justify any tolerance change with the expected numerical behavior and observed error. Record the test node or command, reference, device, dtype, case, tolerance and result. Prefer an existing meaningful test when it already covers the case. [Operator testing](../testing/unittest.md)
- **Performance**. Use the repository benchmark harness for the operator and identify the baseline revision or implementation. Use comparable hardware, software versions, shapes, dtypes and settings for both runs. Record the benchmark command, device, PyTorch and compiler versions, warmup and timing scope, and before/after latency or throughput with units. Cover representative workloads and sensitive boundaries. Account for asynchronous execution, exclude one-time compilation and tuning from steady-state timings, and reset mutable inputs where needed. Include meaningful regressions alongside improvements. [Benchmark workloads](../testing/benchmark-cases.md)
- **Hardware and CI**. Isolate assigned devices on shared nodes. Verify that the check ran on the reviewed head and inspect the jobs, cases and skips that matter to the diff. A skipped, pending or unavailable run leaves its coverage unverified. When a result predates a relevant code change, ask for a rerun on the current head. Record the command or CI job that would close each material gap. [Device visibility](../contribution/device-visibility.md), [PR checks](../cicd/pull-request.md)

For example, run the Softmax accuracy test and benchmark with the following commands in a configured device environment. For a before/after comparison, run the same benchmark on the base and head with matching settings.

```bash
python -m pytest tests/test_softmax.py::test_softmax
python -m pytest benchmark/test_softmax.py::test_softmax -s
```

## Findings and review outcome

| Label | Use when |
| --- | --- |
| **Blocking** | The reviewed change introduces a substantiated correctness, memory, compatibility, portability or CI issue, or a reproducible material performance regression. A demonstrated violation of a required repository rule also blocks. |
| **Needs verification** | The conclusion depends on missing evidence. Name the affected case and the test, benchmark or log that would settle it. If the missing evidence is required for merge, keep the PR pending until it is available. |
| **Suggestion** | An optional readability or maintainability improvement with no material impact on the change's behavior or validation. |

Lead with the highest-impact findings. For each finding, give a changed `path:line` when available, the triggering input or configuration, the observable impact, the supporting code or test result and a way to fix or verify it. Combine findings with the same root cause. Put missing evidence without a specific line in the review summary. Use a brief verification statement when there are no actionable findings and identify any material coverage gaps.

This example shows a blocking finding for a hypothetical kernel.

> **Blocking** `src/flag_gems/ops/example.py:47` — The last program stores a full tile when the supported input length is `BLOCK + 1`, writing past the output. The grid rounds up and this store has no tail mask. Mask the store with `offsets < n_elements` and add the `BLOCK + 1` case through the ATen entry point.

Request changes for substantiated blockers. Ask the author to respond to findings and recheck the affected code and evidence after updates. Before recommending merge, verify that blockers are resolved, the required accuracy and performance evidence is available for operator changes, and the required CI checks pass. FlagGems requires approval from at least one project member before merge. [Contribution overview](../contribution/overview.md), [Governance](https://github.com/flagos-ai/FlagGems/blob/master/GOVERNANCE.md)

## Review skill

Use `$flaggems-pr-review` in a FlagGems checkout with a PR number or URL, a local branch or commit range, or a working-tree diff. Include the intended base when known. The skill produces findings and a recommendation for the reviewer. [Skill](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/SKILL.md)

## References

- PyTorch's review skill informed line-level findings, caller tracing and backward compatibility checks. [PyTorch PR review skill](https://github.com/pytorch/pytorch/blob/010e007f61122d407d7b65a91e5018bde694ec51/.agents/skills/pr-review/SKILL.md)
- vLLM informed reproducible PR evidence and review routing by area. [vLLM PR template](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/.github/PULL_REQUEST_TEMPLATE.md), [vLLM reviewers](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/docs/community/reviewers.md)
- SGLang informed focused regression coverage and workload-specific performance validation. [SGLang contribution guide](https://github.com/sgl-project/sglang/blob/1f138f779b6aaa44f5508876a24ecd9ee6d6752b/docs/docs/developer_guide/contribution_guide.mdx)
- Triton Ascend informed target-backend validation and review of compilation and CI failures. [Triton Ascend contribution guide](https://github.com/triton-lang/triton-ascend/blob/b892435710f38aff3a44fd652299ab15fea8a0f7/docs/en/community/CONTRIBUTING.md)
- TensorRT-LLM informed scrutiny of public API changes and tests for new paths. [TensorRT-LLM contribution rules](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/CONTRIBUTING.md), [TensorRT-LLM PR template](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/.github/pull_request_template.md)
- Megatron-LM informed commit-specific validation, code provenance and verification of determinism where promised. [Megatron-LM PR template](https://github.com/NVIDIA/Megatron-LM/blob/3f2cc46bde016836de7562f61361f938cb493420/.github/pull_request_template.md)
- CANNBot informed tracing host and kernel execution, confirming candidate findings and recording accuracy and performance evidence. [DSL code reviewer](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/cannbot-dsl-code-reviewer/SKILL.md), [Triton operator verifier](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/triton-op-verifier/SKILL.md)
