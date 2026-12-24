---
name: flaggems-pr-review
description: Review a FlagGems pull request, branch, commit range, or working-tree diff. Use for FlagGems code review and follow-up review, including ATen behavior, Triton kernels, backend dispatch, and operator validation evidence.
---

# FlagGems PR review

Read the repository's `AGENTS.md` and the [PR review guide](../../../docs/content/en/code-review/_index.md). The [Chinese guide](../../../docs/content/zh-cn/code-review/_index.md) covers the same rules. Consult the review guide for the checks that apply to the diff and use the user's language for the report.

## Identify the changes

- **GitHub PR**. Read the PR description, base and head SHAs, diff, review threads, and check results through the available GitHub integration or `gh`. Use the repository in the PR URL, or `flagos-ai/FlagGems` for a bare number unless the user specifies another repository. Read surrounding files at the reviewed head. If the PR advances during the review, update the diff and the evidence together or state which head was reviewed. Report any unavailable metadata or files.
- **Local branch or commits**. Honor a supplied diff or range. For a branch review, use `git diff <base>...<head>` with the explicit or identifiable PR target. If you infer the base from the repository's default branch, state that assumption. If you cannot identify a usable base, report the scope you can verify and ask for the base if needed.
- **Working tree**. Use `git status --short` and `git diff HEAD` for staged and unstaged tracked changes. Inspect relevant untracked files from the status output. Use the staged diff alone when the user requests it. Keep local changes intact when inspecting a different revision.

## Verify findings

1. Follow each changed path from its normal entry point to the implementation. For operators, trace the ATen overload or public wrapper, backend selection and launch, then check that the affected test or benchmark reaches that same path. Confirm the accepted input or configuration, check existing guards and fallbacks, and compare against the base before attributing a defect to the change.
2. For an operator change, inspect both numerical accuracy and performance evidence. Match the candidate results to the reviewed revision, backend, and relevant cases. Distinguish results you reproduced from those supplied by the author or CI. If you run checks, use the repository harness in a suitable environment and isolate the assigned device on shared nodes. Record skipped cases, unavailable hardware, or stale runs with the command or job needed to verify them.
3. On a follow-up review, resolve earlier findings against the current code and discussions. Group findings with the same root cause.

## Deliver the review

Lead with findings ordered by impact. Use **Blocking**, **Needs verification**, or **Suggestion** as defined in the guide. Give a changed `path:line` where available, the triggering case, the impact, the evidence, and a fix or concrete verification step. Put evidence gaps without a line in the summary.

End with the reviewed revision or diff scope, the checks and results you verified, any material gaps, and a recommendation. Recommend changes for confirmed blockers, wait for required evidence or checks when pending, and recommend merge when the guide's criteria are met. If there are no actionable findings, say so and record the verification scope. Return the review in the conversation by default. Post it to GitHub, submit a formal review, or trigger CI only when the user explicitly requests that action.
