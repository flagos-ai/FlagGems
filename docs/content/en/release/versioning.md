---
title: Versioning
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


# Versioning

FlagGems uses [setuptools-scm](https://github.com/pypa/setuptools-scm) to
auto-generate version numbers from git tags following
[PEP 440](https://peps.python.org/pep-0440/).

## Version Format

| Scenario | Example version |
|----------|-----------------|
| On a release tag `v5.5.0` | `5.5.0` |
| On a release candidate tag `v5.5.0rc1` | `5.5.0rc1` |
| On a dev tag `v5.6.0.dev0` | `5.6.0.dev0` |
| Any commit on `master` after `v5.6.0.dev0` | `5.6.0.dev0+g<hash>` |

**No version is hardcoded in any source file.** The version is derived entirely
from git tags at build time.

The `+g<hash>` suffix (local version label) is included in local and editable
installs, allowing developers to `git checkout <hash>` for debugging. This
suffix is automatically stripped when publishing to PyPI.

`version_scheme = "only-version"` means the version string is *exactly* the
nearest tag, with no `.devN` distance suffix. Every commit on `master` between
two dev tags therefore reports the same `5.6.0.dev0+g<hash>` version, and the
commit hash is what distinguishes builds.

## Tag Naming Rules

| Tag pattern | Purpose | Triggers release CI? |
|-------------|---------|---------------------|
| `v5.5.0` | Stable release | ✅ Yes |
| `v5.6.0.dev0` | Start of dev cycle on `master` | ❌ No |
| `v5.5.0rc1` | Release candidate | ❌ No |
| `v5.5.0.post1` | Post-release fix | ✅ Yes |

## Development Cycle

The next development cycle starts when the release branch is **cut**, not when
the stable tag is published. All release candidates (`v5.5.0rc1`, `v5.5.0rc2`,
…) and the final `v5.5.0` are tagged on the release branch, so `master` is free
to move on to the next version immediately.

**Place the dev tag on the first commit on `master` after the branch was cut.**
That commit is already distinct from the branch point, where the `rc` tag sits,
so the two tags never share a commit. Keeping the dev tag off the branch point
matters: when two tags share a commit, `git describe` picks one of them
arbitrarily and the derived version becomes unpredictable.

```bash
# Cut the release branch from the current master tip:
git checkout -b release/v5.5.0 master
git push origin release/v5.5.0

# Back on master, tag the first commit after the cut (no empty commit needed —
# it is the first PR that landed on master after the branch was created):
git tag v5.6.0.dev0 <first-commit-after-cut>
git push origin v5.6.0.dev0
```

```
master ──●──●──●──●──●  ← first commit after the cut: v5.6.0.dev0
         │
         └─ release/v5.5.0 ──●──●──●──●
                            │  │  │
                            │  │  v5.5.0        ← stable release
                            │  v5.5.0rc2
                            v5.5.0rc1          ← branch point
```

Every commit on `master` from this point reports `5.6.0.dev0+g<hash>`, while the
release branch reports `5.5.0rcN+g<hash>` until `v5.5.0` is tagged.

**Never merge the release branch back into `master`.** Backports flow one way —
a fix lands on `master` first and is then cherry-picked onto the release branch.
If the release branch were merged back, `v5.5.0` would become the nearest tag to
`master`, and `master` builds after the merge would claim the stable version
`5.5.0+g<hash>`.

## Release Process

### Cutting a release branch and starting the next cycle (e.g. release/v5.5.0)

1. **Cut the release branch from the tip of `master`** once all PRs for the
   release are merged:
   ```bash
   git checkout master
   git pull origin master
   git checkout -b release/v5.5.0
   git push origin release/v5.5.0
   ```

2. **Tag the first commit on `master` after the cut** as the dev tag. That
   commit is already distinct from the branch point where `v5.5.0rc1` sits, so
   no extra commit is needed:
   ```bash
   git fetch origin master
   git tag v5.6.0.dev0 <first-commit-after-cut>
   git push origin v5.6.0.dev0
   ```
   From this point, all commits on `master` produce versions like
   `5.6.0.dev0+gabcdef0`.

3. **All release candidates and the final release are tagged on the release
   branch**, never on `master`:
   ```bash
   git checkout release/v5.5.0
   git tag v5.5.0rc1        # then v5.5.0rc2, …
   git push origin v5.5.0rc1
   ```
   The release branch keeps producing `5.5.0rcN+g<hash>` versions, so a wheel
   built from it is clearly distinguishable from a `master` build.

4. **Tag the final release on the release branch:**
   ```bash
   git tag v5.5.0
   git push origin v5.5.0
   ```

CI builds release artifacts automatically: the `release.yaml` workflow triggers
on stable version tags (`v<major>.<minor>.<patch>`) and builds the wheel, then
publishes to PyPI.

### Releasing a patch (e.g. v5.5.1)

1. Create a release branch if none exists:
   ```bash
   git checkout -b release/v5.5.0 v5.5.0
   ```
2. Cherry-pick or merge fixes.
3. Tag and push:
   ```bash
   git tag v5.5.1
   git push origin v5.5.1
   ```

### Release candidates

Tag as `v5.5.0rc1`, `v5.5.0rc2`, etc. **on the release branch.** These are PEP 440
pre-releases and will **not** trigger the release workflow (it only matches
stable tags). To build RC wheels, trigger the workflow manually or adjust the
tag filter temporarily.

## Checking the Current Version

```bash
# From a git checkout (diagnostic, not required for install):
python -m setuptools_scm

# From an installed package:
python -c "import flag_gems; print(flag_gems.__version__)"
```
