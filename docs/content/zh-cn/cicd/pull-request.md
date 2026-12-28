---
title: 拉取请求检查
weight: 10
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

# 拉取请求检查

以下工作流均位于 `.github/workflows/` 目录下。除特别说明外，
均针对目标分支为 `master` 的拉取请求触发。

## 1. `triage-collect.yaml` + `triage.yaml` — PR 打标签

**触发条件：** `triage-collect.yaml` 由 `pull_request` 事件（类型为 `opened`、
`synchronize`、`reopened`、`ready_for_review`）触发，仅具备只读权限；
`triage.yaml` 由 `workflow_run` 事件触发，在 `triage-collect` 完成后执行。

这种双工作流模式是 `pull_request_target` 的安全替代方案：不受信任的 PR 上下文
（可能执行来自 fork 的攻击者控制代码）仅以只读权限运行，只收集 PR 元数据，
然后移交给具有写权限的受信任 `workflow_run` 上下文来应用标签。

**`triage-collect.yaml`**（`pull_request` 上下文）：
- 将 PR 编号和标题保存为 artifact。
- 在不受信任的 PR 代码上运行，仅具备 `contents: read` 权限。

**`triage.yaml`**（`workflow_run` 上下文，在 `triage-collect` 完成后触发）：
- 从 artifact 下载 PR 元数据。
- 使用 `actions/labeler` 结合 `.github/labeler.yml` 配置，根据改动路径打上标签
  （例如 `vendor/NVIDIA`、`tests`、`ops/cpp`、`documentation`、`examples`、
  `ops/alpha` —— 其他工作流会依据这些标签决定是否运行）。
- 根据 diff 大小打上尺寸标签（`size/XSmall` … `size/XLarge`）。
- 当 PR 标题匹配特定活动时，添加 `competition` 或 `KernelGen` 标签。

`unittest.yaml` 从 PR 基线分支的配置本地计算路径标签，并与 PR 当前标签合并，
无需等待异步的 triage 工作流完成。

## 2. `rule-check.yaml` — 静态规则检查

目标分支为 `master` 的 PR 在 `opened`、`reopened`、`synchronize` 和
`edited` 事件上触发此工作流。向 `master` 推送和该分支的 `merge_group`
事件也会触发。

`rule-check-required` 作业运行在 GitHub 托管的 `ubuntu-latest` runner 上，
超时为 15 分钟。检出时使用 `fetch-depth: 0`，保留 `base...head` 差异比较
所需的提交历史。通过 `blob:none` 按检出和检查的需要下载文件内容。

PR 和推送都会在 CPU 上运行 CI 工具及规则的测试。PR 上的 `pre-commit` 通过
`--from-ref` 和 `--to-ref` 检查变更文件。推送到 `master` 时检查整个代码树。

对于 PR，`derive_changed_operators.py` 将变更文件映射到
`conf/operators.yaml` 和 `conf/deprecated_operators.yaml` 中的算子 ID。
检测到算子或算子清单元数据发生变更时，工作流运行对应的算子检查。

| 步骤 | 运行时机 | 检查内容 |
|---|---|---|
| `check-operators-yaml` | 有算子变更 | 必填字段、ID 唯一性、排序及新增算子的阶段版本 |
| `check-init-exports` | 每个 PR | 检查 `__all__` 和 `_FULL_CONFIG` 的排序及重复项 |
| `check-exported-symbols` | 每个 PR | 算子导出已在清单中声明，正式算子 ID 有完全同名的导出 |
| `check-backend-imports` | 每个 PR | 厂商后端从共享 FlagGems 代码导入的名称可以解析 |
| `check-direct-ops-imports` | 每个 PR | 测试和基准对可分发算子使用顶层 `flag_gems.<name>` API |
| `check-kernelgen-tests` | 有算子变更 | 变更的测试代码遵循对 `use_gems()` 调用的限制 |
| `check-operator-markers` | 有算子变更 | 每个受检算子都有带预期 pytest marker 的测试 |
| `check-aten-operators` | 有算子变更 | `for` 字段中的 ATen 名称符合命名规则 |
| `check-no-torch-fallback` | 每个 PR | 算子代码新增行遵循对 PyTorch 计算调用的限制 |
| `check-api-logs` | 有算子变更 | 按注册 ID 找到的变更算子函数使用规定的日志前缀和算子名 |
| `check-benchmark-coverage` | 有算子变更 | 缺少基准覆盖时发出警告 |

表中的阻塞检查使用 `continue-on-error`，让作业可以一次报告多项失败。
任一阻塞检查失败时，最后的 `Verify required checks passed` 步骤会让作业失败。
作业还会依据模板检查 PR 描述。

`check-exported-symbols` 将 `conf/operators.yaml` 中的 `id` 与
`src/flag_gems` 下算子包的 `__all__` 条目逐字匹配，前导下划线也须一致。
`for` 字段用于声明 ATen schema。
`conf/operators_without_exports.yaml` 记录尚无同名导出的存量 ID。
清单外的缺项会使检查失败。清单中的算子在修改元数据或实现后仍无同名导出，
或者正式算子 ID 失去最后一个同名导出时，检查也会失败。ID 获得同名导出或
从 `conf/operators.yaml` 移除后，应将其从缺项清单中删除。

在仓库根目录运行 `python tools/ci_checks/check_exported_symbols.py` 可全量核对，
结果包括清单中已有的缺项。

`check-no-torch-fallback` 只检查 PR 在 `ops/`、`fused/`、
`experimental_ops/` 及厂商后端 `ops/`、`fused/`、`fla/` 目录下新增的行。
它检查 `torch.<op>()`、`torch.nn.functional.*` 和 `torch.ops.aten.*` 调用，
允许使用 `torch.empty`、`torch.zeros`、`torch.cuda.*` 等内存分配和元数据接口。
可使用 `# allow-torch-compute` 注释豁免单行。本地 pre-commit 钩子将工作区与
`HEAD` 比较，CI 步骤则比较 PR 的提交版本。

合并队列中，工作流跳过检查步骤，并报告同一个
`rule-check / rule-check-required` 状态。分支保护可直接要求该作业通过。

`ci-report-feishu.yaml` 监听 `rule-check` 的完成事件（`workflow_run`），
将检查结果汇总到飞书多维表格，包括来自 fork 的 PR。

## 3. `unittest.yaml` — 算子与后端测试

**触发条件：** `pull_request` 事件，类型为 `opened`、`synchronize`、
`reopened`、`labeled`、`unlabeled`；此外推送到 `master` 分支和手动触发
（`workflow_dispatch`）也会执行。

这是主要的测试入口。`preprocess` 计算变更文件、运行标识和标签。
`backend-test-matrix.yaml` 根据 `.github/backends.json` 中已启用且匹配
`vendor/*` 标签的条目选择后端、展开矩阵。其他作业保留各自的执行条件：

| 作业 | 触发所需标签 | 功能说明 |
|---|---|---|
| `build-doc` | `documentation`（且 PR 已合并） | 通过 `sync-docs.yaml` 同步文档 |
| `cpp-op` | `ops/cpp` | 构建并运行 C++ 扩展测试套件（`cpp-op-test.yaml`） |
| `triton-test` | `tests` | 运行在 NVIDIA A100-40G 服务器上（安装官方 upstream Triton 编译器而非 FlagTree），对变更算子运行 `tools/test-op.sh` 进行单元测试，作业定义在共享的 `triton-test.yaml` 中 |
| `examples` | `examples` | 在 `nvidia-a100-0` runner 上，与 `triton-test` 相同的容器镜像内，先执行 `pip install -e ".[test]"`，再运行 `tools/test-examples.sh`（端到端模型测试） |
| `backend-tests` | 任意 `vendor/*` 标签 | 调用 `backend-test-matrix.yaml`，每个选中的后端执行一次 `backend-test.yaml` |
| `alpha-ops` | `ops/alpha` | 在 NVIDIA 上运行实验性算子的测试脚本 |

#### `triton-test` 运行环境与编译器选型

`triton-test` 是验证公版算子正确性与兼容性的核心门禁作业：
- **硬件基础设施**：该作业运行在自托管 Runner `nvidia-a100-0` 上，它是一个 Kubernetes Pod，配有一张 **NVIDIA A100-40G** GPU。作业在 `nvcr.m.daocloud.io/nvidia/pytorch:26.03-py3` 容器内运行，方式与下文容器化厂商作业相同。Runner 标签、镜像和 `docker run` 选项来自 `.github/backends.json` 中的 `nvidia-a100` 条目。该条目设置了 `"enabled": false`，因此不是 `backend-tests` 的测试目标，只用来保存容器配置；
- **共享作业**：作业只在可复用工作流 `triton-test.yaml` 中定义一次，`unittest.yaml`（PR CI，带 `--kernel-check`）和 `daily.yaml`（全量、分片）都会调用它。`resolve` 作业先读取 `nvidia-a100` 条目，随后测试作业检出代码、运行 `tools/gpu_check_nvidia.sh`、执行 `pip install -e ".[test]"`，再调用 `tools/test-op.sh`。基础依赖和 `[test]` 额外依赖都没有固定 PyTorch 和 Triton，所以直接使用镜像自带的版本；
- **编译器选型**：在 `triton-test` 测试环境中，**默认安装并使用的是官方上游原生 Triton 编译器，而非 FlagTree 编译器**。这一策略用于严格检验所有公版算子实现（位于 `src/flag_gems/ops`、`src/flag_gems/deprecated` 以及 `src/flag_gems/experimental_ops`）与官方社区 Triton 语义及 NVIDIA Ampere 架构的基线兼容性，防止依赖特定编译器衍生分支的代码合入公版目录。

`backend-test-matrix.yaml` 统一从 `.github/backends.json` 解析 runner、编译器、
GPU 检查脚本和容器配置。`backend-test.yaml` 只执行一个后端/分片，负责重试检出、
准备依赖、检查设备、执行测试和按需上传覆盖率。
原生 runner 使用 `setup-project`；厂商容器使用
`.github/scripts/backend-setup.sh` 保留镜像管理的编译器并核对依赖版本。
容器的设备选项和卷挂载同样来自后端配置，每个矩阵项内部不再声明所有厂商的条件作业。

`alpha-ops` 通过相同调用链使用 `test_mode: experimental`；`backend-tests`
使用 `test_mode: changed` 并传入变更文件。`unittest-required` 继续汇总测试结果，
作为分支保护检查。请求格式和模式详见[共享后端测试](backend-testing.md)。

## 4. 按需触发与评论触发的工作流

以下工作流响应 PR 下的 `issue_comment` 事件，任何具有写权限的用户都可以
通过评论触发：

- **`command.yaml`**（`/test <算子名>:<runner>`） —— 检出 PR 代码（包括来自
  fork 的 PR，通过 `github/command` 设置 `allow_forks: true` 实现），在指定
  runner 上运行指定算子的测试，并将结果（对于已有算子，还包括改动前后的
  对比）以 PR 评论的形式发布。
- **`fix-sort.yaml`**（`/fix-sort`） —— 使用来自可信 `master` 分支的
  `tools/ci_checks/sort_exports.py --fix` 脚本对 PR 分支执行修复，
  如有变更则自动提交并推送，同时评论说明处理结果。

`command.yaml` 保留命令权限校验（`write` 或 `admin`，支持 fork PR），
校验算子名和 runner 别名，并记录 PR 的 head/base 提交 SHA。
随后以 `test_mode: ondemand` 向同一个 `backend-test-matrix.yaml`
提交单目标请求，不再复制厂商执行作业。

公共执行层检出指定 head，执行精度和性能测试，并将已有算子与记录下来的 PR base
提交进行对比。是否为已有算子由 base 版本中的 pytest marker 判断。
切换到基线后会通过 `pip install --no-deps .` 重新安装代码，确保非 editable 安装
也加载正确的基线版本。`flagos-ai/FlagOps` 的 `run-ondemand-test` 动作负责上传结果
并发布 PR 评论。只有这个入口提供评论写权限，普通 PR CI 和 daily 保持只读。

## 设置 Required 状态检查

在为 `master` 配置分支保护规则或仓库 Ruleset 时，对于存在条件判断
（`if:`）或按标签门控作业的工作流，应优先选择汇总（gate）作业，而不是
单独的子作业：

- `rule-check / rule-check-required`
- `unit-test / unittest-required`

如果将某个在部分 PR 上会被 GitHub Actions 合理跳过的作业设为 required，
该检查会永久停留在"Expected"状态，从而无限期阻塞 auto-merge —— 因为在
required-check 的判定逻辑中，"跳过（skipped）"并不等同于"通过（passed）"。
