#!/bin/bash
UPSTREAM_RAW="https://raw.githubusercontent.com/flagos-ai/FlagGems/master"

FILES=(
".github/CODEOWNERS"
".github/labeler.yml"
".github/workflows/backend-test.yaml"
".github/workflows/daily.yaml"
".github/workflows/triage.yaml"
".github/workflows/unittest.yaml"
"benchmark/conftest.py"
"benchmark/core_shapes.yaml"
"benchmark/test_blas_perf_parallel.py"
"conf/operators.yaml"
"docs/content/en/getting-started/_index.md"
"docs/content/en/overview/features.md"
"docs/content/en/overview/pointwise-dynamic.md"
"docs/content/en/references/experimental.md"
"docs/content/zh-cn/contribution/backend.md"
"docs/content/zh-cn/contribution/cpp-wrapper.md"
"docs/content/zh-cn/contribution/overview.md"
"docs/content/zh-cn/getting-started/_index.md"
"docs/content/zh-cn/getting-started/install.md"
"docs/content/zh-cn/overview/features.md"
"docs/content/zh-cn/overview/platforms.md"
"docs/content/zh-cn/overview/pointwise-dynamic.md"
"docs/content/zh-cn/references/changelog.md"
"docs/content/zh-cn/references/experimental.md"
)

for f in "${FILES[@]}"; do
  mkdir -p "$(dirname "$f")"
  echo "Fetching $f"
  curl -s -f "$UPSTREAM_RAW/$f" -o "$f"
done
