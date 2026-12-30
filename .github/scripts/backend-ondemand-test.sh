#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ "$CONTAINERIZED" == false ]]; then
  # Vendor activation scripts can reference unset environment variables.
  set +u
  source .venv/bin/activate
  set -u
fi
if [[ "$BACKEND" == kunlunxin-* ]]; then export XPU_EVENT_KL3_ENABLE=1; fi
# Trust the mounted workspace for this process and its children only.
workspace_dir=$(pwd -P)
git_config_index=${GIT_CONFIG_COUNT:-0}
export "GIT_CONFIG_KEY_${git_config_index}=safe.directory"
export "GIT_CONFIG_VALUE_${git_config_index}=$workspace_dir"
export GIT_CONFIG_COUNT=$((git_config_index + 1))

# A reused runner may still contain results from an earlier request.
rm -rf results results_new results_old report.md
# Resolve once, so a branch moving during the test cannot change the baseline.
git fetch --no-tags origin "$BASELINE_REF"
baseline_sha=$(git rev-parse FETCH_HEAD)
existing=false
if git grep -q -E "pytest\\.mark\\.${OPS}([^[:alnum:]_]|$)" "$baseline_sha" -- tests; then
  existing=true
fi

available_gpus=${AVAILABLE_GPUS:-0}
tools/run_tests.py --ops "$OPS" --gpus "$available_gpus" --dump-output --output-dir results_new
if [[ "$existing" == false ]]; then
  tools/psum_text --format markdown --output report.md --single results_new
  mv results_new results
else
  git checkout --detach "$baseline_sha"
  # Both native and container installs may be non-editable; test baseline code.
  pip install --no-deps .
  tools/run_tests.py --ops "$OPS" --gpus "$available_gpus" --dump-output --output-dir results_old
  mkdir results
  mv results_old results/before
  mv results_new results/after
  tools/psum_text --format markdown --single --compare --output report.md results
fi
