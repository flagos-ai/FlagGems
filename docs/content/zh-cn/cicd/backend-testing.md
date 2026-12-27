---
title: 共享后端测试
weight: 15
---

<!-- Copyright 2026 FlagOS Contributors; SPDX-License-Identifier: Apache-2.0 -->

# 共享后端测试

`daily.yaml`、`unittest.yaml` 和 `command.yaml` 的后端测试共用以下调用链：

```text
daily.yaml ─────┐
unittest.yaml ──┼─> backend-test-matrix.yaml ─> backend-test.yaml
command.yaml ──┘        解析配置并展开矩阵          单个后端/分片
```

三个入口选择测试范围，并保留各自事件相关的行为。调度层从
`.github/backends.json` 读取硬件配置、展开分片。执行层只包含一个 job：
容器化目标传入容器对象，原生 runner 传入空字符串。因此 Ascend 的每个分片
不会再创建其他厂商的 skipped 作业；只有空请求会跳过调度层的矩阵作业。

## 请求与执行模式

`targets` 是 JSON 数组。每个对象必须且只能指定一个 `backend` ID 或命令
`alias`，可选整数 `total_shards`（1–256）。例如：

```yaml
uses: ./.github/workflows/backend-test-matrix.yaml
with:
  targets: '[{"backend":"ascend-cann900","total_shards":8}]'
  test_mode: full
  run_tag: daily-20261218
  quick_tests: true
  coverage: true
```

也可以通过 `labels` 传入 PR 标签的 JSON 数组，仅选择已启用且匹配标签的后端。
显式 backend/alias 请求允许选择未启用的条目，便于后端启用自动 PR CI 前进行
手动验证。重复目标会去重；未知后端和非法分片数在分配硬件前报错。
合并后的矩阵最多包含 256 个 job。

| 模式 | 入口 | 测试行为 |
|---|---|---|
| `changed` | `unittest.yaml` | 向 `tools/test-op.sh` 传入 `changed_files` |
| `full` | `daily.yaml` | 设置 `CHANGED_FILES=__ALL__` 并传入分片参数 |
| `experimental` | `unittest.yaml` 的 alpha 作业 | 运行 `tools/test-op-experimental.sh` |
| `ondemand` | `command.yaml` | 测试 `ops` 指定的单个算子；已有算子与 `baseline_ref` 对比 |

`run_tag` 标识一次请求，不再要求是 PR 编号；分片标识会附加后端和分片编号。
并发组区分入口、测试模式、后端、runner、请求和分片，不同模式可以独立运行，
同一目标的重复请求会替代旧请求。`quick_tests` 控制全量测试的用例缩减；
`coverage` 控制全量报告和摘要的上传，全量测试脚本本身仍会收集覆盖率。
构件命名继续兼容 `coverage.yaml`。

`checkout_ref` 可指定待测试版本。对于 `/test`，命令处理阶段记录 PR head/base
提交 SHA，支持 fork PR。执行层先保存辅助脚本，再切换到指定版本，并在 base
版本中查找算子的 pytest marker。切换到基线后会无依赖重装代码，确保加载基线
实现。公共报告动作上传结果、发布对比评论。命令入口保留权限校验和 PR 写权限；
可复用工作流继承调用方权限，不额外提升权限。

## 后端配置与维护

runner 标签、命令别名、编译器选择、GPU 检查、容器镜像、设备选项和卷挂载统一
放在 `.github/backends.json`。`command_runners` 可为特定别名覆盖 runner，
例如 `a100` 和 `h100`；其余别名使用后端的标准 runner。容器目标按仓库选择
`runs_on_default` 或 `runs_on_vllm`。

依赖版本仍以 `src/flag_gems/backends.yaml` 为准。原生 runner 使用公共
`setup-project` 动作；厂商镜像使用 `.github/scripts/backend-setup.sh`，
保留镜像的编译器管理方式并核对依赖版本。昆仑芯工作区清理、XPU 重置和事件设置，
以及海光 flash-attention-backward 专用测试路径均保留。新增容器厂商还需在
安装脚本中补充对应分支。

无需设备的调度检查可以这样运行：

```bash
node --test .github/scripts/resolve_backend_tests.test.cjs
for script in .github/scripts/backend-*.sh; do bash -n "$script" || exit 1; done
```

这些检查验证调度行为和 shell 语法。设备环境准备、精度/性能测试、覆盖率上传和
PR 评论仍需在对应硬件的 GitHub Actions 运行中验证。
