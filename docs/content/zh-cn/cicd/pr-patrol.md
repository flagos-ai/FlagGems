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
| `status/stale` | 无其他待处理问题，且最后人工活动时间距今超过 90 天；在常规分类后替代符合条件的等待评审或合并状态。 |

名为 **`backend-tests / ascend-cann900 / test`** 的检查，仅在 PR 带有
**`vendor/Ascend`** 标签时，其失败才计入 `status/ci-failed`。
未带此标签时，巡检会忽略该检查的失败；其他检查的失败仍正常计入。
此规则只影响巡检分类，不改变工作流结果或分支保护规则。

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

每次扫描时，巡检都会检查每个非草稿 PR 的当前提交是否存在等待审批的工作流运行，
不受 PR 状态分类或作者身份限制。对于匹配的 `pull_request` 运行，仅在状态为
`action_required` 且尚无 job 时才执行批准；批准前会再次确认 PR 仍处于打开状态、
非草稿且 head 提交未发生变化。已执行完成的测试失败不会通过此审批路径重跑。

## 长期无活动标记

`status/stale` 是互斥类别，条件为**没有其他待处理问题，且最后人工活动距今超过 90 天**。
巡检先进行常规分类，仅将 `status/needs-review`、`status/needs-rereview` 和
`status/ready-to-merge` 转为 `status/stale`。草稿、合并冲突、CLA 问题、待作者处理的评审意见、
CI 失败、缺少 CI 结果和缺少必需信息等问题优先保留对应分类。恰好 90 天不算 stale。

人工评论及编辑、评审、可归属的人工提交和支持的人工元数据操作计入活动；机器人更新不会重置计时。
看板在分类表格中展示 `status/stale`，并列出 stale PR 的最后人工活动时间。
每个 PR 只计入一个状态行，表格各状态数量之和等于未关闭 PR 总数。
出现新的人工活动或检测到其他问题后，下次巡检会转回相应类别。
旧的 `activity/stale` 标签会在同步标签时移除。

## 手动执行

在 **Actions → pr-patrol → Run workflow** 中启动任务，支持以下输入：

| 输入 | 默认值 | 作用 |
|---|---|---|
| `dry_run` | `false` | 计算分类并输出摘要，不修改 GitHub 状态、不批准 CI，也不发送飞书通知。 |
| `comment` | `true` | 创建或更新各 PR 的机器人状态卡。 |
| `dashboard` | `true` | 创建或更新看板 issue。 |

正常执行时默认启用标签同步和 CI 审批。可通过 GitHub CLI 进行只读预览：

```bash
gh workflow run pr-patrol.yaml -f dry_run=true
```

巡检代码合入后，应在 `master` 上发起新的工作流运行以使用新代码。
重跑历史任务仍会使用该任务原本对应的代码版本。
