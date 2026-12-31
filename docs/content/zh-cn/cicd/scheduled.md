---
title: 定时与按需测试
weight: 20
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

# 定时与按需测试

除了针对每个 PR 的检查外，FlagGems 还会按计划运行更大范围的测试，
以捕获那些只在全量算子测试或某个 PR 未涉及的厂商后端上才会暴露的回归问题。

## `daily.yaml` — NVIDIA 与 Ascend 平台全量回归测试

**触发条件：** `workflow_dispatch`。当前文件没有声明原生 `schedule`
触发器；周期运行需要由外部调度器发起。

运行完整的算子测试套件（而非仅测试变更的算子）：

- `cpp-op` —— 完整的 C++ 扩展测试套件。
- `triton-test` —— 以 `CHANGED_FILES=__ALL__` 运行 `tools/test-op.sh`，从
  `tests/` 发现测试文件，排除 `tests/deprecated/` 并应用下文的黑名单。
  它以 8 个矩阵分片，通过共享的 `triton-test.yaml`
  工作流运行在 `nvidia-a100-0` runner 上（一个配有一张 **NVIDIA A100-40G** GPU 的
  Pod，运行镜像 `nvcr.m.daocloud.io/nvidia/pytorch:26.03-py3`，由
  `.github/backends.json` 中的 `nvidia-a100` 条目配置），使用官方 upstream
  **Triton** 编译器而非 FlagTree，用于检验官方 Triton 与 Ampere 架构下的基线兼容性。每个分片收集覆盖率数据，并作为
  `op-ut-coverage-shard<N>` 构件（artifact）上传。
- `ascend-op` —— 将 `[{"backend":"ascend-cann900","total_shards":8}]`
  提交给 `backend-test-matrix.yaml`，以 `test_mode: full`、
  `quick_tests: true`、`coverage: true` 运行同一套完整测试的 8 个分片。
  调度层从 `.github/backends.json` 解析 `cann9` runner 和 GPU 检查脚本；
  每个分片只调用单 job 的 `backend-test.yaml`，不会创建无关厂商的跳过作业。
  构件仍命名为 `op-ut-coverage-ascend-cann900-shard<N>`。
  详见[共享后端测试](backend-testing.md)。
- `examples` —— 在 `nvidia-a100-0` runner 上、与 `triton-test` 相同的容器镜像内，对所有示例/模型测试运行 `tools/test-examples.sh`。

### 全量测试黑名单

`tools/test-op.sh` 只在全量模式（`CHANGED_FILES=__ALL__`）下加载以下黑名单，
不影响 PR 的增量测试：

| 作业 | 黑名单文件 | 加载条件（除全量模式外） |
| --- | --- | --- |
| `triton-test` | [`tools/daily-triton-test-blacklist.txt`](https://github.com/flagos-ai/FlagGems/blob/master/tools/daily-triton-test-blacklist.txt) | `DAILY_TRITON_TEST=1` |
| `ascend-op` | [`tools/ascend-daily-op-blacklist.txt`](https://github.com/flagos-ai/FlagGems/blob/master/tools/ascend-daily-op-blacklist.txt) | `BACKEND` 包含 `ascend` |

每行写一个不含空白字符的选择器，可在末尾用 `#` 注明 CI run ID 和失败原因；
空行和注释行会被忽略。`tests/test_example.py` 会在分片前排除整个文件，
`tests/test_example.py::test_example[case0]` 则作为 pytest `--deselect` 的节点 ID 前缀，
只排除匹配的用例。优先修复原因明确的回归；暂时无法修复时，只隔离已确认失败的最小范围，
并用 `pytest --collect-only` 核对用例选择。不要把 runner、网络或依赖安装故障加入黑名单；
根因修复并复测通过后，移除相应条目。

### 使用 `flaggems-daily-fix` 排查失败

在包含 [`flaggems-daily-fix`](https://github.com/flagos-ai/FlagGems/blob/master/.agents/skills/flaggems-daily-fix/SKILL.md)
的 FlagGems 检出目录中启动 Codex CLI，并确认 `gh` 有权读取 GitHub Actions 日志。
在 Codex 提示中指定 `$flaggems-daily-fix`、daily run 的 URL 或 ID，以及要排查的作业。例如：

```text
$flaggems-daily-fix 检查 daily run <run-id> 的 triton-test，用本地空闲 GPU 复测。
$flaggems-daily-fix 检查 daily run <run-id> 的 ascend-op，用本地空闲 NPU 复测。
```

skill 会用 `gh` 检查所选作业的失败分片，区分测试回归和环境故障，尝试修复简单问题，
并将已确认但暂时无法修复的用例加入对应黑名单。`triton-test` 复测通过
`nvidia-smi` 确认可用的空闲 GPU，并用 `CUDA_VISIBLE_DEVICES` 隔离单卡；
`ascend-op` 复测需要已配置的 Ascend 环境和非交互式 `sudo` 权限，
用 `sudo -n -- npu-smi info` 检查空闲 NPU，并在测试进程中设置 `ASCEND_RT_VISIBLE_DEVICES`。
如果缺少设备、运行环境或权限，只报告已经确认的结果和未能复测的原因。

## `coverage.yaml` — 将覆盖率发布到文档站点

**触发条件：** `daily` 工作流执行完成后触发（`workflow_run`）；此外支持手动
触发（`workflow_dispatch`），需提供 `run_id` 参数。

下载 `daily` 这次运行中名称为 `op-ut-coverage` 或以 `op-ut-coverage-` 开头的全部
构件（每个 NVIDIA 或 Ascend 分片一个）；一个都没有时不发布任何内容。每个构件只含
各自分片的 HTML 报告，原始覆盖率数据没有上传，因此这些报告不会被合并，而是分别发布：
HTML 报告放到 `docs/static/coverage/<COVERAGE_ID>`，汇总 markdown 放到
`docs/content/en/references/test/unit/<COVERAGE_ID>-summary.md`。`COVERAGE_ID` 来自
构件中的一个文件，开头为日期（例如 `20261113-shard0`）。提交会直接推送到 `gh-pages`
分支。`coverage` 完成后以及 `gh-pages` 收到推送时，`hugo-site.yaml` 会重新构建并发布站点。

## `ops-test.yaml` —— 多厂商 QA 验收测试

**触发条件：** 仅支持手动触发（`workflow_dispatch`），可选参数包括
`branch`、`vendors`、`ops`、`upload_log`、`send_feishu`。该工作流不使用
GitHub Actions 原生的 `schedule` 触发器——因为在负载较高时，原生定时触发
曾出现延迟甚至丢失运行的情况（延迟 1-5 小时），这对于 GPU 测试的调度而言
是不可接受的。取而代之的方案是：在一台常驻运行的控制面服务器上部署
`.github/scripts/trigger_workflow.sh` 作为 crontab 任务，默认按
`30 21 * * 3,6`（每周三、周六北京时间 21:30）的节奏调用 GitHub API 来
触发本工作流，实际的 runner 分配和执行仍由 GitHub 完成。该脚本在失败时
会自动重试，并在重试前检查是否已有重复运行，以避免重复触发。

针对所有已启用的厂商后端运行完整（或经过筛选）的算子测试套件，用于 QA
验收测试——既可以是通过外部调度脚本发起的定期全量测试，也可以是发布前
针对指定分支/厂商/算子手动发起的测试。`prepare` 作业会解析代码检出引用
（默认为 `master`），并基于 `.github/configs/backends/config.yaml` 以及
每个后端对应的独立 YAML 文件构建后端矩阵，根据 `vendors` 输入参数进行
筛选（不区分大小写，留空表示所有已启用的厂商）；`ops` 输入参数同样用于
将测试范围缩小到指定算子（留空则通过 `--stages all` 运行全部测试阶段）。

所有后端都在同一个 `test-container` 作业中运行，使用后端对应的 Docker 镜像。
作业超时时间为 1440 分钟（24 小时），这是测试运行的唯一超时设置，用于适配耗时最长的
厂商测试（例如 Ascend 910B）。

矩阵中的每个作业最多尝试检出代码 3 次（首次失败后最多重试 2 次，
每次重试前等待 30 秒），随后安装
FlagGems、检查 GPU 可用性、运行 `tools/run_tests.py`（通过 `--ops` 或
`--stages all` 参数控制测试范围）、使用
`add_labels`/`psum_text`/`psum_html` 汇总结果，并将结果打包为每个厂商
对应的压缩包；除非通过 `upload_log`/`send_feishu` 输入参数禁用，还会将
压缩包上传到内部 op-monitor 服务，并发送包含结果的飞书通知。

## 手动触发的辅助工作流

以下工作流只有 `workflow_dispatch` 触发器，需要在 **Actions** 页面点击
**Run workflow**，或通过 `gh workflow run` 手动运行。

### `random-test.yaml` —— 在指定 runner 上测试指定算子

**触发方式：** `workflow_dispatch`，包含三个必填输入：

| 输入 | 含义 | 示例 |
|---|---|---|
| `runner` | 运行所用的 runner 标签 | `a100`、`h100`、`h20`、`ascend`、`cann9`、`metax`、`maca381`、`enflame`、`cambricon` |
| `operators` | 以逗号分隔的算子名 | `add,mul,softmax` |
| `gpus` | 以逗号分隔的 GPU 编号 | `0,1` |

```bash
gh workflow run random-test.yaml \
  -f runner=a100 -f operators=add,mul,softmax -f gpus=0,1
```

`check-permission` 作业会先检查触发者是否属于 `FlagGems` 团队，不属于则跳过
测试作业。随后 `test-operator` 作业把 runner 标签映射为厂商和 backend
profile（例如 `a100`/`h100`/`h20` → `nvidia-cuda133`，`ascend`/`cann9` →
`ascend-cann900`；标签未知时直接用标签本身作为两者的值），检出代码，运行对应
厂商的 GPU 检查脚本和 `setup-project`（来自 `flagos-ai/FlagOps`），再执行
`tools/run_tests.py --ops <operators> --gpus <gpus>`。`results/` 目录会作为
名为 `random-test` 的构件上传。

`operators` 和 `gpus` 会直接拼接到命令行，因此其中不要带空格。如需在本地复现，
可直接运行 `tools/run_tests.py`。

### `probe-node.yaml` —— 探测自托管 runner 的环境

**触发方式：** `workflow_dispatch`，有一个必填输入 `runner`（runner 标签，
默认 `h100`）。

收集自托管 runner 的环境信息，用于为其选择合适的 backend profile（例如
`nvidia-cuda133` 还是 `nvidia-cuda128`）。它只要求 runner 上有 bash，也不会
检出仓库。输出内容包括：

- 系统与 Python：`uname -a`、`python3 --version`
- 容器 / 虚拟化：`/.dockerenv`、`/proc/1/cgroup`、`systemd-detect-virt`、
  PID 1
- 内存：`free -h` 以及 cgroup 内存上限
- GPU：`nvidia-smi`，以及每张卡的显存总量 / 已用 / 空闲
- CUDA 工具链：`nvcc --version` 和 `/usr/local/cuda*`

输出会写入作业日志和该次运行的 **Summary** 页面（`$GITHUB_STEP_SUMMARY`）。
该探测是只读的，且没有团队成员权限检查。GPU 与 CUDA 相关探测仅针对 NVIDIA；
在其他厂商的机器上这些项会显示 "not found"，其余部分仍然有效。

### `review-stats.yaml` —— 拉取请求分析报告

**触发方式：** `workflow_dispatch`，有两个可选输入 `report_date_start` 和
`report_date_end`，格式均为 `dd/MM/YYYY`。

在 `ubuntu-latest` 上运行，使用
[`AlexSim93/pull-request-analytics-action`](https://github.com/AlexSim93/pull-request-analytics-action)
统计 `flagos-ai/FlagGems` 在给定日期范围内的拉取请求数据（评审响应时间、活跃度
等指标）。工作时间配置为 `Asia/Shanghai` 时区的 9:00–23:00。报告会以 issue
的形式创建在 `flagos-ai/FlagGems` 仓库中，因此该作业需要 `issues: write`
权限（以及对 contents、pull requests、statuses 的读权限）。

```bash
gh workflow run review-stats.yaml \
  -f report_date_start=01/09/2026 -f report_date_end=30/09/2026
```

## `pr-patrol.yaml` —— PR 分流与无活动生命周期

`pr-patrol.yaml` 每天 **北京时间 20:13 / UTC 12:13** 定时运行，也支持手动运行。
该工作流负责对 PR 进行分类、批准待审批的 CI 运行、更新分流看板并执行无活动生命周期管理。
等待评审或可合并的 PR 在 60 天无人工活动后标记为 `status/stale`；六类待处理问题 PR
在首次扫描发送提醒后，若 30 天内无人工活动也会标记为 `status/stale`。标记为 stale
后再过 30 天仍无人工活动，PR 将被自动关闭。具体类别、重置规则及只读预览见 [PR 巡检](pr-patrol.md)。

## 评论触发的 PR 命令

- `command.yaml`（`/test <算子名>:<runner>`）和 `fix-sort.yaml`（`/fix-sort`）
  是通过在 PR 下评论启动的，而非 `workflow_dispatch` 或定时触发，因此它们与各自
  配合的检查一并记录在[拉取请求检查](pull-request.md)中。

## 飞书与监控集成

- `ci-report-feishu.yaml` 会将每一次 `rule-check` 的执行结果上报到飞书
  多维表格（Bitable），用于跟踪长期的通过/失败趋势。它由 `workflow_run`
  （而非 `pull_request`）触发，因此在基础仓库上下文中执行，即使是来自 fork
  的 PR 也能拿到密钥；该运行本身只需要 `tools/ci_report_feishu.py` 和令牌，
  （仅依赖标准库），所以运行在自托管的 `cpu-runner` 上，并使用
  `flagos-ai/FlagOps` 的 `robust-checkout` 检出（5 轮，先 SSH 后 HTTPS）。由于 GitHub API 可能滞后于已完成的工作流，
  脚本会先等待 5 秒，再以 10 秒 / 20 秒的退避最多重试 3 次。它在 PR 流程中的
  作用见[拉取请求检查](pull-request.md)。
- `ops-test.yaml` 会通过 `.github/scripts/notify_feishu.py` 发送飞书群消息通知。
- `ops-test.yaml` 还会将结果上传到内部的 "op-monitor" HTTP 服务，用于
  生成长期监控看板。

这些均属于可观测性（observability）相关的工作流，并不会阻塞 PR 的合并。
