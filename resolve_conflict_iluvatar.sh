#!/bin/bash
git checkout --theirs .
git add .

KEEP_FILES=(
  "src/flag_gems/runtime/backend/_iluvatar"
  "tests/test_addmm_iluvatar.py"
  "benchmark/bench_addmm_iluvatar.py"
)

for f in "${KEEP_FILES[@]}"; do
  if [ -e "$f" ] || [ -e "$f/" ]; then
    git checkout --ours "$f"
    git add "$f"
  fi
done

git commit -m "merge: sync upstream master, retain iluvatar addmm fix, test and benchmark"
