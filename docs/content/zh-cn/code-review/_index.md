---
title: PR 审查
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

# FlagGems PR 审查规范

本文面向**贡献者与人工评审者**，说明 FlagGems 的 PR 审查工作流、人工审查与 CI 的分工边界，以及如何操作和把关 `flaggems-pr-review` 审查 skill。面向 Agent 的详细执行规范与高频缺陷清单见 [审查 skill](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/SKILL.md)。

## 1. 作者提交前准备

- 先开**草稿 PR**（Draft）并填写 [PR 模板](https://github.com/flagos-ai/FlagGems/blob/master/.github/PULL_REQUEST_TEMPLATE.md)（重点填写 **PR Category**、**Type of Change**、**Affected Backends**、**Summary**、**Verification**、**Performance**）。按模板关联 issue 或支持该变更的维护者，说明向后兼容性变化与迁移路径，并在 **Agent details** 中记录 AI 参与情况与人工验证范围。
- 保持 PR 聚焦单一目标。避免未经要求修改 `.github/workflows/` 或 `tools/ci_checks/`，不要将厂商特定规避逻辑写入共享的 `src/flag_gems/ops/`。新增 vLLM 专用融合算子请提交至 [FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm)。若改编外部代码，注明来源链接/路径、版本及许可证。
- 标记 **Ready for review** 前，本地运行 `pre-commit run --all-files` 及相关精度/性能测试，附上完整命令、原始结果摘要、测试所用提交 SHA 及软硬件环境，并如实说明未覆盖的硬件或用例。

## 2. 人工审查工作流

```mermaid
flowchart LR
    A["1. 查看 CI 与分诊"] --> B["2. 运行 flaggems-pr-review"]
    B --> C["3. 人工核验与决策"]
    C --> D["4. 发布精炼英文行内评论"]
    D --> E["5. 复查与收敛"]
    E --> F["6. 批准合入"]
```

1. **查看 CI 与分诊范围**。先确认 `rule-check / rule-check-required` 已在当前 head commit 通过——该项为**强制合入门禁**，不通过无法合入。单元测试方面，核对与 diff 相关的任务（公版改动看 `triton-test`，厂商重载看对应 `vendor/*`，C++ 看 `cpp-op`），并按以下例外规则判断：
   - **完全忽略** `backend-tests / enflame-tops1929 / test` 的测试失败。
   - 若 PR **没有 `vendor/ascend` 标签**，可忽略 `backend-tests / ascend-cann900 / test` 与 `unittest-required` 的测试失败（仍需关注 `triton-test` 或目标厂商对应任务的结果）。
   若静态检查失败，先请作者修复 CI（维护者可在 PR 评论 `/fix-sort` 自动修复导出/YAML 排序，或用 `/test <operator>:<runner>` 按需触发设备测试）。涉及共享 `src/flag_gems/`、`cpp/`、`tools/` 或公共 API 的改动，请对应 [.github/CODEOWNERS](https://github.com/flagos-ai/FlagGems/blob/master/.github/CODEOWNERS) 参与审查。
2. **使用 `flaggems-pr-review` skill 初审（可选，推荐）**。在本地工作区通过所用的编码 Agent 调用 `flaggems-pr-review` 并传入 PR 编号/链接、分支或工作区 diff，由 skill 追踪调用链、排查 CI 盲区并生成经核实的候选意见草稿。
3. **人工核验与把关**。将 Agent 输出视为**审查草稿**而非最终裁决。评审者应亲自对照引用的 `路径:行号` 及上下文核实问题是否成立、去除冗余项，并敲定最终分级（**阻塞**、**待验证**或**建议**）。
4. **在 GitHub 发布精炼的英文行内评论**。仅在人工确认后，再向 GitHub 提交评论：行内评论使用**精炼英文**锚定到具体代码行（2–4 句话说明触发条件、影响和修复方向，避免冗长），跨文件问题或证据缺口汇总在顶层 review summary 中。
5. **复查与收敛**。作者更新后，先逐条确认此前阻塞项是否解决，重点看增量 diff 与未回应的维护者意见；除非发现具体缺陷，否则不对未改动且已审查过的代码临时抬高门槛。
6. **批准合入**。确认所有阻塞项已解决、算子变更在当前提交上具备精度与性能证据、`rule-check / rule-check-required` 通过，且适用的测试检查通过（结合第 1 步的 CI 例外规则）后批准合入。FlagGems PR 合入前需获得至少一位项目成员审批。[贡献概述](../contribution/overview.md)、[项目治理](https://github.com/flagos-ai/FlagGems/blob/master/GOVERNANCE_cn.md)

## 3. CI 保障边界与人工审查重点

当 CI 为绿色时，**不要重复检查 CI 已经兜底的规则**，将人工与 Agent 精力集中在 **CI 无法覆盖的盲区**：

| 维度 | CI 已保障（绿灯时无需重复关注） | 人工与 Agent 审查重点（CI 盲区） |
| --- | --- | --- |
| 代码风格、导出与元数据 | `pre-commit`（`black`、`isort`、`flake8`、`clang-format`、全角标点）、`__all__` 与 `_FULL_CONFIG` 排序、`operators.yaml` 结构与 stage 版本、`check_exported_symbols`、`check_aten_operators`、`check_operator_markers`、PR 模板必填项检查。 | 精确 ATen overload 与 API 兼容性（签名、默认值、返回值/异常一致性、有意 BC 破坏及迁移路径）、专用分发键（如 quantized keys）、死代码或未使用的参数。 |
| Host 隔离与日志 | 新增代码行上直接调用 `torch.<op>()`、`torch.nn.functional.*`、`torch.ops.aten.*`（`check_no_torch_fallback`）；`logger.debug` 日志规范（`check_api_logs`）；共享符号导入存在性（`check_backend_imports`）。 | 每一处 `# allow-torch-compute` 豁免的合理性；间接调用 PyTorch 计算（张量计算方法、辅助函数封装、占位恒等 kernel）；意外的设备同步（`.item()`、`.cpu()`）；按 batch 串行的 Python launch 循环；裸 `except Exception`；无界全局临时缓存；共享辅助函数行为变化对其他厂商后端的隐性影响。 |
| ATen 语义、Autograd 与 Triton Kernel | 公版改动在 NVIDIA A100 上游 Triton 的测试（`triton-test`）以及带标签触发的 `vendor/*` 测试任务。 | **自动求导/`grad_fn`**（尤其厂商快路径、`create_graph`、空输入提前返回）；FP64 精度与 BF16/FP16 舍入/tie 行为；特殊值（`NaN`、`±inf`、`-0.0`、整数除零、`ignore_index`）；布局/别名/`out=`/stride-0 重叠原地视图；masked-lane 垃圾值（`other=`）、尾块 mask、索引乘法前提升 `int64`、硬件 tile/SRAM/UB/grid 上限（如昇腾 65535 `coreDim`）、原子竞争，以及厂商规避代码泄漏进公版 `src/flag_gems/ops/`。 |
| 测试、基准与验证证据 | 测试中禁用 `use_gems()`（`check_kernelgen_tests`）、禁止直接导入 `flag_gems.ops.*`（`check_direct_ops_imports`）、每个改动算子至少命中 1 个精度测试（`pytest_required_tests`）、基准文件存在性告警。 | 每一处 `# noqa: flag_gems_dispatch` 豁免；**分支可达性**（测试是否真正覆盖新增快路径、尺寸阈值与回退分支）；`caplog` 派发断言与 `utils.gems_assert_close`/`gems_assert_equal`（防止弱化容差或宽泛 skip）；静态 marker（兼容 `--collect-marks`）；厂商 `core_shapes.yaml` 整体替换与 `--reference-only` 兼容；精度先于性能门禁、提交 SHA 一致性以及未覆盖硬件/跳过项缺口。 |

## 4. 算子变更的验证证据

- **精度（性能基准的前置门禁）**。使用同一输入对照原生 ATen 或 CPU（`--ref cpu`）验证受影响的 dtype、形状、布局、边界、特殊值和梯度，记录完整命令、原始通过/失败摘要、提交 SHA、设备、容差及跳过项。当前提交未通过精度验证前不接受性能数据；未经干净缓存对比不得归咎于 Triton 缓存过期。[算子测试](../testing/unittest.md)
- **性能**。在可比软硬件环境下使用仓库基准框架分别测量基线与当前提交，记录完整命令、基线/当前 SHA、设备、PyTorch/Triton 版本、预热与计时范围以及带单位的前后原始指标（收益与回退均须如实报告）。[基准工作负载](../testing/benchmark-cases.md)
- **硬件与 CI**。共享节点需隔离已分配设备。跳过、运行中或过期的 CI 任务均属未验证，需明确写出补齐证据所需的命令或 `/test <operator>:<runner>` 任务。[设备可见性](../contribution/device-visibility.md)、[PR 检查](../cicd/pull-request.md)

```bash
python -m pytest tests/test_softmax.py::test_softmax
python tools/repro_dispatch.py tests/test_softmax.py --output-dir /tmp/flag-gems-softmax
python -m pytest benchmark/test_softmax.py::test_softmax -s
```

## 5. 审查意见分级

| 分级 | 含义 |
| --- | --- |
| **阻塞（Blocking）** | 已证实的正确性、内存、自动求导、兼容性、可移植性或 CI 缺陷；可复现的显著性能回退；或已证实违反仓库强制规则（如 Host 端调用 PyTorch 计算、绕过派发）。合入前必须解决。 |
| **待验证（Needs verification）** | 证据缺失或已过期（未测目标硬件、关键用例被跳过、精度/性能结果与当前提交不匹配）。需写明可确认问题的具体命令、日志或 CI 任务；若为合入必需证据则暂缓合入。 |
| **建议（Suggestion）** | 对行为与验证无实质影响的可选可读性或可维护性改进。 |

## 6. 操作 `flaggems-pr-review` Skill 的要点

仓库中的审查 skill 存放在 `.agents/skills/flaggems-pr-review/`，并通过 `.claude/skills -> ../.agents/skills` 软链接兼容 Claude Code，从而支持主流 Agent 工具自动发现：

| Agent 工具 | 发现路径 | 调用方式示例 |
| --- | --- | --- |
| **Codex** | `.agents/skills/` | `$flaggems-pr-review 12832` |
| **Claude Code** | `.claude/skills/`（软链至 `.agents/skills/`） | `/flaggems-pr-review 12832` 或自然语言提及 `flaggems-pr-review` |
| **Antigravity（agy）** | `.agents/skills/`（工作区自动发现） | 直接在对话中说"用 `flaggems-pr-review` 审查 PR #12832"（Agent 按需加载 `SKILL.md`） |
| **其他 Agent 工具（Cursor / Copilot / Windsurf 等）** | `.agents/skills/` 或显式读取文件 | 提示 Agent 先读取 `.agents/skills/flaggems-pr-review/SKILL.md` 再执行审查 |

- **输入方式**：
  - GitHub PR：传入 PR 编号或 URL（如审查 PR `#12832`）。
  - 本地分支或提交范围：说明分支与目标基线（如 `HEAD` 对比 `origin/master`）。
  - 工作区改动：提交 PR 前对暂存或未暂存改动做自检。
  - 复查轮次：作者推送新提交后再次传入同一 PR，由 skill 核对旧阻塞项与增量 diff。
- **人机协同把关原则**：
  - Skill 默认**仅在本地对话中输出审查草稿**（使用你的对话语言），不会自动向 GitHub 发评论、提交评审或触发 CI。
  - 请先人工复核每一条意见的依据与严重度，剔除误报或非必要项。
  - 仅在经你审核确认后，再明确指示 Agent 将通过审核的意见以**精炼英文**发布为 GitHub 行内评论或正式 Review。

Agent 侧完整执行协议与高频缺陷检查表见 [SKILL.md](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/SKILL.md) 与 [review-checklist.md](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/references/review-checklist.md)。

## 参考资料

- [PyTorch PR 审查 skill](https://github.com/pytorch/pytorch/blob/010e007f61122d407d7b65a91e5018bde694ec51/.agents/skills/pr-review/SKILL.md) — 聚焦 CI 盲区、独立核实、复查收敛与向后兼容性检查。
- [vLLM PR 模板](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/.github/PULL_REQUEST_TEMPLATE.md)、[vLLM 评审者](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/docs/community/reviewers.md) — 可复现原始证据、行内评论拉取与领域分诊。
- [SGLang 贡献指南](https://github.com/sgl-project/sglang/blob/1f138f779b6aaa44f5508876a24ecd9ee6d6752b/docs/docs/developer_guide/contribution_guide.mdx) — 聚焦回归测试与多后端热路径规范。
- [Triton Ascend 贡献指南](https://github.com/triton-lang/triton-ascend/blob/b892435710f38aff3a44fd652299ab15fea8a0f7/docs/en/community/CONTRIBUTING.md) — 目标后端验证与 CI 失败分诊。
- [TensorRT-LLM 贡献规则](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/CONTRIBUTING.md)、[TensorRT-LLM PR 模板](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/.github/pull_request_template.md) — 单一关注点 PR 与公共 API 审查。
- [Megatron-LM PR 模板](https://github.com/NVIDIA/Megatron-LM/blob/3f2cc46bde016836de7562f61361f938cb493420/.github/pull_request_template.md) — 绑定提交的验证证据、不成立候选直接丢弃与确定性检查。
- [CANNBot DSL 代码检视](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/cannbot-dsl-code-reviewer/SKILL.md)、[Triton 算子验证](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/triton-op-verifier/SKILL.md) — 强制执行规则、精度优先于性能门禁与带证据引用的核实方法。
