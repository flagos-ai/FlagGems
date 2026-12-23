---
title: PR 巡检
weight: 25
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

# PR 巡检

`pr-patrol` 工作流（`.github/workflows/pr-patrol.yaml`）扫描所有未关闭的 PR，
汇总各 PR 的后续处理事项。任务计划于**每天北京时间 20:13（UTC 12:13）**执行，
GitHub 调度可能导致实际启动时间延后。实现位于 `.github/scripts/pr_patrol.py`。

## 输出结果

每次扫描为各 PR 同步一个互斥的 `status/*` 标签，并创建或更新其机器人状态卡评论。同时原地更新 [PR Daily Patrol Dashboard](https://github.com/flagos-ai/FlagGems/issues/12766)
的正文，不会每次新建 issue。看板和 Actions 任务摘要会展示各分类数量、可合并 PR
以及长期无人工活动的 PR。配置所需凭据后，还会向飞书发送汇总通知。

## 状态类别

按下表从上至下匹配，第一个满足的条件决定 PR 状态。检查结果均取 PR 的最新提交。

| 标签 | 条件 |
|---|---|
| `status/draft` | PR 处于草稿状态。 |
| `status/needs-rebase` | GitHub 检测到合并冲突。 |
| `status/needs-cla` | 存在 `license/cla` 检查且尚未通过。 |
| `status/changes-requested` | 仍有评审意见等待作者回复或更新。 |
| `status/ci-failed` | 适用范围内的检查失败、超时、被取消或需要进一步操作。 |
| `status/ready-to-merge` | PR 可合并且状态为 clean，`rule-check-required` 已通过，评审已批准且无未解决的讨论。 |
| `status/first-time-contributor` | 首次贡献者的 PR 尚无实质性 CI 检查结果，或缺少 `rule-check-required` 结果。 |
| `status/no-ci-results` | 尚无实质性 CI 检查（仅包含 CLA、triage 或 collect 检查不计入）。 |
| `status/needs-rereview` | 必需 CI 和描述校验通过；作者已回应评审意见，或已有人工评审记录，等待复查。 |
| `status/needs-review` | 必需 CI 和描述校验通过，尚无人工评审记录，等待首次评审。 |
| `status/needs-info` | 缺少 PR 描述中的必填章节，或必需检查尚未通过。 |
| `status/stale` | 已进入无活动提醒阶段；见下文 60 天 / 30 天生命周期规则。 |

名为 **`backend-tests / ascend-cann900 / test`** 的检查，仅在 PR 带有
**`vendor/Ascend`** 标签时，其失败才计入 `status/ci-failed`。
未带此标签时，巡检会忽略该检查的失败；其他检查的失败仍正常计入。
此规则只影响巡检分类，不改变工作流结果或分支保护规则。

`unittest-required` 完全不参与 CI 分类，也不计为实质性检查。
巡检对所有 PR 忽略 **`backend-tests / enflame-tops1929 / test`** 的失败，
不受厂商标签影响；其他 Enflame 检查的失败仍计入分类。

PR 描述校验按模板生效时间兼容历史 PR：模板生效前创建的 PR 豁免必填章节校验。
巡检分类用于辅助分流，是否合并仍由维护者决定。

## 首次评审、修改与复查

- `status/needs-review`：尚无人工评审记录，等待首次评审。
- `status/changes-requested`：仍有意见需要作者处理。每个未解决讨论都需要作者回复其最新人工评论，
  或有晚于该评论的作者署名 head 提交；只有部分讨论得到回应时仍属于此类。
- `status/needs-rereview`：作者已回应所有待处理讨论、解决讨论或提交更新，等待评审者复查；
  已有人工评审且没有待作者处理的问题，也归入此类。评审者再次追问后会回到 `changes-requested`。

正式的 `CHANGES_REQUESTED` 评审还要求有晚于该评审的作者回复或提交，或所有讨论均已解决。
机器人回复不算作者回应；阻塞评审数据缺失或截断时保守保留 `changes-requested`。
作者回复或提交只表示可以复查，不代表问题已被评审者认可。巡检不会自动解决讨论、撤销修改请求，
也不替代 GitHub 的批准要求。等待复查的 PR 若有 CI 失败，优先归为 `status/ci-failed`。

## 自动 CI 审批

每次扫描都会独立检查非草稿 PR 当前提交中匹配的 `pull_request` 运行，不依赖分类或作者身份。
对 `action_required` 且尚无 job 的每个运行，每次扫描批准一次；批准前重新确认打开状态、
草稿状态和 head 提交。已经执行后的测试失败不会因此重跑。

## 无活动提醒、stale 与关闭

以下时间均按 UTC 实际经过天数计算，**一个月按 30 天计算**。
每次扫描先计算常规状态，再应用生命周期规则：

| 原分类 | 提醒与 stale 转换 | 自动关闭 |
|---|---|---|
| `status/needs-review`、`status/needs-rereview`、`status/ready-to-merge` | 至少 60 天无人工活动：标记 `status/stale` 并发送 stale 提醒。 | stale 提醒后再过 30 天无人工活动。 |
| `status/draft`、`status/needs-cla`、`status/needs-rebase`、`status/changes-requested`、`status/ci-failed`、`status/needs-info` | 首次扫描到时发送处理提醒；提醒后 30 天无人工活动：标记 `status/stale` 并发送新的 stale 提醒。 | stale 提醒后再过 30 天无人工活动。 |
| `status/first-time-contributor`、`status/no-ci-results` | 不参与此生命周期的自动 stale 和关闭；需排查 CI 执行。 | 不自动关闭。 |

人工评论及编辑、评审、可归属的人工提交和支持的人工元数据操作会重置生命周期；机器人更新不会。
问题分类变化时重新开始处理提醒计时；进入 stale 前问题已解决的，按新类别规则处理。
进入 stale 后，只要没有新的人工活动，即使原问题仍存在，也继续执行 stale 提醒的倒计时。
每个 PR 仍只有一个状态标签，stale 替代常规状态。看板分类表格和 stale 列表均遵循互斥规则。

提醒时间保存在独立的机器人评论中，与普通状态卡分开。计时从提醒评论实际创建时间开始，
不依据 PR 创建时间、旧标签时间或旧状态卡。已有 stale 标签但没有生命周期提醒记录的 PR，
会收到新提醒，并获得完整的 30 天宽限期。历史评论分页读取，仅认可 GitHub Actions
机器人的生命周期评论。关闭前再次读取 head、打开状态和人工活动；扫描期间有变化的跳过关闭。
自动关闭不会删除分支。旧 `activity/stale` 标签会在同步时移除。

## 手动执行

在 **Actions → pr-patrol → Run workflow** 中启动：

| 输入 | 默认值 | 作用 |
|---|---|---|
| `dry_run` | `false` | 预览分类和生命周期动作，不写标签、评论、批准、关闭或飞书消息。 |
| `comment` | `true` | 创建或更新普通状态卡；不会关闭独立的生命周期提醒和自动关闭功能。 |
| `dashboard` | `true` | 创建或更新看板 issue。 |

工作流在定时和手动运行时均启用标签同步、CI 审批及无活动生命周期。
直接运行脚本时，需加 `--inactivity` 启用提醒、stale 转换和自动关闭；
`--comment` 仅控制普通状态卡。只读预览命令：

```bash
gh workflow run pr-patrol.yaml -f dry_run=true
```

巡检修改合入后，应在 `master` 上新启动运行以使用新代码，重跑旧任务仍使用旧版本。
