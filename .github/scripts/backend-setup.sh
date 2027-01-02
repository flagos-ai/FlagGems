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

# The runtime image owns the driver and compiler side trees. Reconcile pinned
# dependencies rather than rebuilding a venv and replacing the image's stack.
vendor=${BACKEND%%-*}
case "$vendor" in
  kunlunxin|metax|thead|enflame|hygon|mthreads|iluvatar) ;;
  *) echo "Unsupported container backend: $BACKEND" >&2; exit 1 ;;
esac

# T-Head reconciles its compiler package directly; other images also expose a
# compiler helper managing /opt side trees. Kunlunxin requires a FlagTree pin.
if [[ "$vendor" != thead ]]; then
  flagtree_pin=$(python3 -c 'import sys, yaml; cfg=yaml.safe_load(open("src/flag_gems/backends.yaml"))["backends"][sys.argv[1]]; print((cfg.get("flagtree") or "").partition("==")[2])' "$BACKEND")
  if [[ "$vendor" == kunlunxin && -z "$flagtree_pin" ]]; then
    echo 'Kunlunxin requires a pinned FlagTree version' >&2
    exit 1
  fi
  if [[ -n "$flagtree_pin" ]]; then compiler flagtree "$flagtree_pin"; fi
fi
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip config set global.extra-index-url "https://mirrors.aliyun.com/pypi/simple/ https://mirrors.cloud.tencent.com/pypi/simple/"
pip config set global.trusted-host "pypi.tuna.tsinghua.edu.cn mirrors.aliyun.com mirrors.cloud.tencent.com"

if [[ "$vendor" == hygon ]]; then
  # Hygon reconciles pins before installing checkout and test dependencies.
  python3 tools/reconcile_backend_deps.py "$BACKEND"
  pip install ".[test]"
else
  pip install --no-deps .
  python3 tools/reconcile_backend_deps.py "$BACKEND"
fi
BACKEND="$BACKEND" VIRTUAL_ENV="${VIRTUAL_ENV:-}" \
  python3 tools/enforce_pinned_compiler.py "$BACKEND"
case "$vendor" in
  kunlunxin) pip install ".[test]" filelock ;;
  hygon) ;;
  *) pip install ".[test]" ;;
esac
