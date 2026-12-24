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

## 提交前准备

- 先开草稿 PR，并填写 PR 模板。说明动机或问题根因、受影响的算子和后端，以及向后兼容性变化和迁移方式。按模板关联 issue，或注明支持该变更的维护者。涉及跨后端设计或公共 API 时，如已有设计讨论，请附上链接。描述、代码和测试齐备后，将 PR 标为 Ready for review。[PR 模板](https://github.com/flagos-ai/FlagGems/blob/master/.github/PULL_REQUEST_TEMPLATE.md)
- 聚焦本次改动。修复缺陷时，找出能够复现问题的最小受支持用例，确认回归测试覆盖该用例。若改编外部代码，记录来源文件和版本，并保留适用的许可证和署名。
- 运行 `pre-commit run --all-files` 和相关测试。每个算子变更都需要精度验证和性能基准测试。附上命令、结果、测试所用提交和环境，说明尚未覆盖的硬件和用例。如果使用了编码 agent，在模板的 **Agent details** 字段说明其参与内容和人工验证情况。

## 检查受影响的路径

阅读 PR 描述、关联的设计或 issue、审查讨论及 diff，并记录本次审查的基线和提交。按需沿实际入口追踪调用方、注册、后端选择和测试。核实上游校验和回退路径后再报告候选问题。涉及共享后端、C++ 或公共 API 等跨模块改动时，请相关代码负责人参与审查。[.github/CODEOWNERS](https://github.com/flagos-ai/FlagGems/blob/master/.github/CODEOWNERS)

| 范围 | 检查要点 |
| --- | --- |
| ATen 语义和 API 兼容性 | 核对具体 overload 和受支持的参数、类型提升和累加精度、输出的形状、dtype 和设备、步长和布局，以及原地修改、别名和 `out=` 语义。按算子契约检查自动求导、反向计算、错误处理和确定性。对照原生 ATen 核实公开行为，并检查有意引入的不兼容变更及其迁移说明。 |
| Host 封装和分发 | 追踪改动涉及的 Python 和 C++ 入口。Host 封装启动设备 kernel，可以查询元数据、通过 PyTorch 分配或初始化张量，以及调用其他 FlagGems 算子。禁止直接或经辅助函数调用 PyTorch 计算。检查意外的设备传输或同步，以及 ATen 分发递归。注册变更要核对导出、`__all__` 排序、ATen 注册所用的 `_FULL_CONFIG`、`conf/operators.yaml` 中的条目（已弃用算子对应 `conf/deprecated_operators.yaml`）和匹配的测试 marker。 |
| Triton kernel | 沿每次加载和写回推导 grid、分块、偏移和 mask。按算子支持范围检查空输入、尾块、步长、大索引运算、归约单位元和累加类型转换。确认各 program 或多次 launch 之间的写入归属、原子操作和同步关系。涉及 autotune 时，检查特化键以及需要重置或初始化的可变缓冲区。 |
| 后端可移植性 | 公版 kernel 必须在 NVIDIA Ampere（如 A100）上使用上游官方 Triton 运行。厂商特化实现放在 `src/flag_gems/runtime/backend/_<vendor>/`。确认哪些后端会选中变更路径，并检查适用的公版和厂商实现是否实际执行。新增 vLLM 专用融合算子提交至 FlagGems-vllm。[FlagGems-vllm](https://github.com/flagos-ai/FlagGems-vllm) |
| 测试、基准与 CI | 对可分发算子，确认测试和基准通过 `flag_gems.<op>` 或适用的公开入口调用预期实现，原生参考路径绕开 Gems 分发。确认选中的测试节点、marker 和 CI 任务覆盖相关配置。涉及工作流时，检查权限以及 fork 代码、凭据和制品的处理方式。 |
| 文档与打包 | 对照实现核查命令、链接和功能描述。对成对维护的文档检查两个语言版本。涉及依赖、构建或打包的变更，核对受支持的配置和对应的构建或安装结果。 |

## 算子变更的验证证据

- **精度**。使用同一输入与原生 ATen 或适用的 CPU 参考实现比较。覆盖受影响的 dtype、形状和布局，至少包含能触发改动分支的边界用例。按需检查特殊值、梯度或原地修改。使用仓库测试辅助函数，调整容差时说明预期数值行为和实测误差。记录测试节点或命令、参考实现、设备、dtype、用例、容差和结果。已有测试覆盖该场景时，优先复用。[算子测试](../testing/unittest.md)
- **性能**。使用仓库的算子基准框架，注明基线版本或实现。前后两次测量使用可比的硬件、软件版本、形状、dtype 和配置。记录命令、设备、PyTorch 和编译器版本、预热与计时范围，以及带单位的前后时延或吞吐量。覆盖典型负载和性能敏感的边界。考虑异步执行，将首次编译和调优开销排除在稳态计时之外，并按需重置可变输入。收益和显著回退都应如实记录。[基准工作负载](../testing/benchmark-cases.md)
- **硬件和 CI**。在共享节点隔离已分配的设备。确认检查对应本次审查的 head commit，并查看与 diff 相关的任务、用例和跳过项。跳过、仍在运行或无法执行的检查均属待验证。如果相关代码在验证后又有变更，要求基于当前提交重跑。对每项实质性缺口给出可补齐证据的命令或 CI 任务。[设备可见性](../contribution/device-visibility.md)、[PR 检查](../cicd/pull-request.md)

以 Softmax 为例，在配置好的设备环境中运行以下精度测试和基准。比较变更前后的性能时，在基线和当前提交上以相同设置运行同一基准。

```bash
python -m pytest tests/test_softmax.py::test_softmax
python -m pytest benchmark/test_softmax.py::test_softmax -s
```

## 审查意见与结论

| 分级 | 适用情形 |
| --- | --- |
| **阻塞** | 本次变更引入已证实的正确性、内存、兼容性、可移植性或 CI 问题，或出现可复现的显著性能回退。已证实违反仓库强制要求时也应阻塞。 |
| **待验证** | 证据不足以得出结论。写明受影响的场景和能够确认问题的测试、基准或日志。缺少合入所需的验证时，待证据补齐后再给出合入建议。 |
| **建议** | 对变更行为或验证无实质影响的可选可读性或可维护性改进。 |

按影响从高到低列出问题。每条意见尽量指向改动中的 `路径:行号`，说明触发输入或配置、可观察的影响、代码或测试证据，以及修复或验证方法。同一根因合并为一条。没有具体代码行的证据缺口写入总结。未发现可操作问题时，简要说明已核验的范围和仍存在的重要缺口。

以下是以假设的 kernel 为例的阻塞意见。

> **阻塞** `src/flag_gems/ops/example.py:47`。输入长度为受支持的 `BLOCK + 1` 时，最后一个 program 会写入整块并越过输出边界。Grid 向上取整，且这次 store 缺少尾块 mask。请使用 `offsets < n_elements` 限制写回，并从 ATen 入口增加 `BLOCK + 1` 用例。

存在已证实的阻塞项时要求修改。请作者回应审查意见，并在更新后复查受影响的代码和证据。建议合入前，确认阻塞项均已解决、算子变更具备所需的精度和性能证据，且必需的 CI 检查已通过。FlagGems PR 合入前需获得至少一位项目成员审批。[贡献概述](../contribution/overview.md)、[项目治理](https://github.com/flagos-ai/FlagGems/blob/master/GOVERNANCE_cn.md)

## 审查 skill

在 FlagGems 工作区用 `$flaggems-pr-review` 审查 PR 编号或链接、本地分支或提交范围，也可以审查工作区 diff。若已知目标基线，请一并给出。Skill 会生成审查意见和供评审者参考的结论。[Skill](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-pr-review/SKILL.md)

## 参考资料

- PyTorch 的审查 skill 提供了行级意见、调用链追踪和向后兼容性的检查方法。[PyTorch PR 审查 skill](https://github.com/pytorch/pytorch/blob/010e007f61122d407d7b65a91e5018bde694ec51/.agents/skills/pr-review/SKILL.md)
- vLLM 的模板和评审者职责提供了提交可复现证据和按领域分配审查的做法。[vLLM PR 模板](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/.github/PULL_REQUEST_TEMPLATE.md)、[vLLM 评审者](https://github.com/vllm-project/vllm/blob/cbf4ad9817a80865de8816768009316e54c03d10/docs/community/reviewers.md)
- SGLang 的贡献指南提供了聚焦的回归测试和针对具体负载的性能验证方法。[SGLang 贡献指南](https://github.com/sgl-project/sglang/blob/1f138f779b6aaa44f5508876a24ecd9ee6d6752b/docs/docs/developer_guide/contribution_guide.mdx)
- Triton Ascend 提供了面向目标后端验证和排查编译及 CI 失败的做法。[Triton Ascend 贡献指南](https://github.com/triton-lang/triton-ascend/blob/b892435710f38aff3a44fd652299ab15fea8a0f7/docs/en/community/CONTRIBUTING.md)
- TensorRT-LLM 提供了审查公共 API 变更和测试新增代码路径的做法。[TensorRT-LLM 贡献规则](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/CONTRIBUTING.md)、[TensorRT-LLM PR 模板](https://github.com/NVIDIA/TensorRT-LLM/blob/f3359bed21e162a2e7d76f14645aed9d7b45017a/.github/pull_request_template.md)
- Megatron-LM 提供了按提交核对验证证据、记录代码来源和验证已承诺的确定性行为的做法。[Megatron-LM PR 模板](https://github.com/NVIDIA/Megatron-LM/blob/3f2cc46bde016836de7562f61361f938cb493420/.github/pull_request_template.md)
- CANNBot 提供了追踪 host 与 kernel 执行、核实候选问题并记录精度与性能证据的方法。[DSL 代码检视](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/cannbot-dsl-code-reviewer/SKILL.md)、[Triton 算子验证](https://gitcode.com/cann/cannbot-skills/blob/58329f820d7e00561e4bed8a29d0bc138d0b4e04/ops/triton-op-verifier/SKILL.md)
