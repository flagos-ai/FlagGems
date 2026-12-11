---
title: 版本管理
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

# 版本管理

FlagGems 使用 [setuptools-scm](https://github.com/pypa/setuptools-scm)
从 git 标签自动生成符合 [PEP 440](https://peps.python.org/pep-0440/) 规范的版本号。

## 版本格式

| 场景 | 版本号示例 |
|------|-----------|
| 位于发布标签 `v5.5.0` | `5.5.0` |
| 位于候选版本标签 `v5.5.0rc1` | `5.5.0rc1` |
| 位于开发标签 `v5.6.0.dev0` | `5.6.0.dev0` |
| 开发标签 `v5.6.0.dev0` 之后的任意 `master` 提交 | `5.6.0.dev0+g<hash>` |

**源码中不硬编码任何版本号。** 版本号完全在构建时从 git 标签派生。

`+g<hash>` 后缀（本地版本标签）会包含在本地安装和可编辑安装中，
开发者可以通过 `git checkout <hash>` 定位到对应的提交进行调试。
发布到 PyPI 时，该后缀会被自动去除。

由于使用 `version_scheme = "only-version"`，版本号就是最近的标签本身，
不会附加 `.devN` 距离后缀。因此 `master` 上两个 dev 标签之间的所有提交都报告
同一个 `5.6.0.dev0+g<hash>`，靠 commit hash 区分不同的构建。

## 标签命名规则

| 标签格式 | 用途 | 是否触发发布 CI？ |
|----------|------|-------------------|
| `v5.5.0` | 稳定版发布 | ✅ 是 |
| `v5.6.0.dev0` | `master` 上开发周期开始 | ❌ 否 |
| `v5.5.0rc1` | 候选版本 | ❌ 否 |
| `v5.5.0.post1` | 修订版发布 | ✅ 是 |

## 开发周期

下一个开发周期的起点是**切出发布分支**的时刻，而不是稳定版发布的时刻。
所有候选版本（`v5.5.0rc1`、`v5.5.0rc2`……）和最终的 `v5.5.0` 都打在发布分支上，
因此 `master` 可以立即转入下一个版本。

**dev 标签不能和发布标签（或 rc 标签）打在同一个 commit 上。** 两个标签位于同一
commit 时，`git describe` 会任意选中其中一个，派生出的版本号不可预测。请用一个
专门的空提交作为 dev 标签的锚点。

```bash
# 从当前 master 顶端切出发布分支：
git checkout -b release/v5.5.0 master
git push origin release/v5.5.0

# 回到 master，启动下一个开发周期（master 受保护，空提交需通过 PR 合入）：
git commit --allow-empty -m "Start v5.6.0 development cycle"
git tag v5.6.0.dev0
git push origin master v5.6.0.dev0
```

```
master ──●──●──●──●──●── Start v5.6.0 development cycle  ← 空提交
         │              v5.6.0.dev0                     ← dev 标签
         │
         └─ release/v5.5.0 ──●──●──●──●
                            │  │  │
                            │  │  v5.5.0        ← 稳定版发布
                            │  v5.5.0rc2
                            v5.5.0rc1          ← 分支点
```

此后 `master` 上的所有提交都报告 `5.6.0.dev0+g<hash>`，而发布分支在打上
`v5.5.0` 之前报告 `5.5.0rcN+g<hash>`。

**不要把发布分支合并回 `master`。** 修复的流转方向只有一个：先进入 `master`，
再 cherry-pick 到发布分支。若把发布分支合并回来，`v5.5.0` 会成为 `master` 最近的
标签，合并之后的 `master` 构建会错误地报告稳定版版本号 `5.5.0+g<hash>`。

## 发布流程

### 切发布分支并启动下一开发周期（例如 release/v5.5.0）

1. **该版本所有 PR 合并后，从 `master` 顶端切出发布分支：**
   ```bash
   git checkout master
   git pull origin master
   git checkout -b release/v5.5.0
   git push origin release/v5.5.0
   ```

2. **在 `master` 上用空提交启动下一个开发周期**（`master` 受保护，空提交通过 PR 合入），并打上 dev 标签：
   ```bash
   git commit --allow-empty -m "Start v5.6.0 development cycle"
   git tag v5.6.0.dev0
   git push origin master v5.6.0.dev0
   ```
   此后 `master` 上的所有提交生成 `5.6.0.dev0+gabcdef0` 格式的版本号。

3. **所有候选版本和最终发布都打在发布分支上**，不要打在 `master` 上：
   ```bash
   git checkout release/v5.5.0
   git tag v5.5.0rc1        # 之后是 v5.5.0rc2……
   git push origin v5.5.0rc1
   ```
   发布分支上的构建仍然生成 `5.5.0rcN+g<hash>`，因此与 `master` 的构建可清晰区分。

4. **在发布分支上打最终发布标签：**
   ```bash
   git tag v5.5.0
   git push origin v5.5.0
   ```

CI 自动构建发布产物：`release.yaml` 工作流会在推送稳定版标签
（`v<major>.<minor>.<patch>`）时触发，构建 wheel 并发布到 PyPI。

### 发布补丁版本（例如 v5.5.1）

1. 如尚无发布分支，创建之：
   ```bash
   git checkout -b release/v5.5.0 v5.5.0
   ```
2. Cherry-pick 或合并修复。
3. 打标签并推送：
   ```bash
   git tag v5.5.1
   git push origin v5.5.1
   ```

### 候选版本

使用 `v5.5.0rc1`、`v5.5.0rc2` 等格式，**打在发布分支上**。这些属于 PEP 440
预发布版本，**不会**触发发布工作流（仅匹配稳定版标签）。如需构建候选版本的
wheel，可手动触发工作流或临时调整标签过滤规则。

## 查看当前版本

```bash
# 从 git 检出目录查看（诊断用途，安装时不需要）：
python -m setuptools_scm

# 从已安装的包查看：
python -c "import flag_gems; print(flag_gems.__version__)"
```
