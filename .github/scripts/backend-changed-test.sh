#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0 (the "License");
#
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


set -euo pipefail

if [[ "$BACKEND" == hygon-* && "$TEST_MODE" == changed ]]; then
  flash_backward_changed=false
  flash_backward_only=true
  for file in $CHANGED_FILES; do
    case "$file" in
      src/flag_gems/runtime/backend/_hygon/gfx936/ops/flash_attention_backward.py)
        flash_backward_changed=true ;;
      src/flag_gems/runtime/backend/*/ops/flash_attention_backward.py|\
      src/flag_gems/runtime/backend/_thead/ops/__init__.py|\
      tests/test_flash_attention_backward.py|benchmark/test_flash_attention_backward.py|\
      .github/workflows/backend-test.yaml)
        ;;
      *) flash_backward_only=false; break ;;
    esac
  done
  if [[ "$GITHUB_EVENT_NAME" == pull_request ]] &&
     $flash_backward_changed && $flash_backward_only; then
    # The shared files also cover other ATen operators. Keep the full
    # matrix for the changed operator and cap its CPU oracle threads.
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    PYTHONUNBUFFERED=1 timeout "${TEST_BATCH_TIMEOUT:-3600}" \
      python3 -m coverage run -m pytest -s -v -x -m flash_attention_backward \
        tests/test_flash_attention_backward.py
    python3 -m pytest -s --level core --record log --warmup 200 -m flash_attention_backward \
      benchmark/test_flash_attention_backward.py
  else
    tools/test-op.sh "$RUN_TAG"
  fi
else
  tools/test-op.sh "$RUN_TAG"
fi
