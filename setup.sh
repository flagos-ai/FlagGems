#!/bin/bash

# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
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

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

ok()   { printf " ${GREEN}[OK]${NC}\n"; }
fail() { printf " ${RED}[FAILED]${NC}\n"; exit 1; }

# Force uv to copy files into the venv instead of hardlinking from the cache.
# In CI the uv cache and the venv often live on different filesystems, where
# hardlinking silently falls back and can leave a partially-populated package
# (dist-info written, files missing). Copying is deterministic.
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

# Default uv HTTP timeout (30s) is too tight on flaky networks and causes
# spurious download failures. Give it more headroom.
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-120}"

# Verify that the installed Triton/FlagTree package is actually complete.
# uv's exit code only tells us it wrote the dist-info; it does not catch a
# truncated install where files listed in RECORD never landed on disk. That
# leaves `import triton` degraded to an empty namespace package (no
# triton.Config). We check both: every recorded file exists, and the package
# imports with its real API surface.
verify_triton_install() {
  python - <<'PY'
import importlib.metadata as md
import site
import sys

# Restrict the search to the venv's own site-packages. A global compiler
# side dir (e.g. /opt/flagtree, added to PYTHONPATH by base-image profile
# scripts) can otherwise shadow the venv install and get inspected instead.
venv_site_packages = site.getsitepackages()[0]

for name in ("flagtree", "triton"):
    for dist in md.Distribution.discover(name=name, path=[venv_site_packages]):
        break
    else:
        continue
    break
else:
    print("no triton/flagtree metadata found in venv site-packages")
    sys.exit(1)

files = dist.files or []
missing = [str(f) for f in files if not f.locate().exists()]
if missing:
    print(f"{len(missing)} recorded file(s) missing, e.g. {missing[:5]}")
    sys.exit(1)

# On ascend, triton's backend package imports torch/torch_npu as a side
# effect (for its do_bench_npu helper) while triton itself is still
# mid-import. torch_npu's import in turn reaches back into triton.language,
# which doesn't exist on the triton module yet -> circular-import
# AttributeError. Fully importing torch/torch_npu first, standalone, means
# that reentrant import is a cheap no-op (modules already initialized)
# instead of a reentrant partial import.
import torch  # noqa: F401

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

import triton

if triton.__file__ is None or not hasattr(triton, "Config"):
    print(f"triton import incomplete (__file__={triton.__file__})")
    sys.exit(1)

print("triton install verified OK")
PY
}

BACKENDS_YAML="src/flag_gems/backends.yaml"

# ── Validate argument ─────────────────────────────────────────
UV_PYTHON_BUILD_DATE=""

usage() {
  echo "Usage: $0 [--python-build-date <DATE>] <BACKEND>"
  echo "  --python-build-date  python-build-standalone release tag (default: 20261124, or 20261009 for Python 3.10)"
}

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --python-build-date)
      [ -n "${2:-}" ] || { echo "Error: --python-build-date requires a value"; exit 1; }
      UV_PYTHON_BUILD_DATE="$2"; shift 2 ;;
    -*)
      echo "Error: unknown option '$1'"; usage; exit 1 ;;
    *)
      break ;;
  esac
done

[ "$#" -eq 1 ] || { usage; exit 1; }

BACKEND="${1}"

# ── Read config from backends.yaml ────────────────────────────
if [ ! -f "$BACKENDS_YAML" ]; then
  echo "Error: $BACKENDS_YAML not found. Run from the FlagGems repo root."
  exit 1
fi

# Phase 1: Extract only python version and vendor using grep/awk
# (no pyyaml dependency — runs before venv creation)
PYTHON_VERSION=$(awk "/^  ${BACKEND}:/{found=1} found && /python:/{print \$2; exit}" "$BACKENDS_YAML" | tr -d '"')
if [ -z "${PYTHON_VERSION}" ]; then
  echo "Error: unknown backend '${BACKEND}'"
  echo "Available backends:"
  awk '/^  [a-z].*:$/{gsub(/:$/,""); print "  "$1}' "$BACKENDS_YAML"
  exit 1
fi

VENDOR=$(echo "${BACKEND}" | sed 's/-[^-]*$//')
[ "${VENDOR}" = "${BACKEND}" ] && VENDOR="${BACKEND}"
PYPI_BASE=$(grep '^pypi_base:' "$BACKENDS_YAML" | sed 's/^pypi_base: *"//;s/"$//')
FLAGOS_PYPI=$(echo "${PYPI_BASE}" | sed "s/{vendor}/${VENDOR}/")
MIRROR=$(grep '^mirror:' "$BACKENDS_YAML" | sed 's/^mirror: *"//;s/"$//')

printf "Backend: ${BACKEND} (vendor: ${VENDOR})"
ok

# ── Detect or install uv ─────────────────────────────────────
UV_VERSION="0.11.22"
UV_MIRROR="https://resource.flagos.net/repository/flagos-filestore/utils"

printf "Checking uv ..."
export PATH="${HOME}/.local/bin:$PATH"
if command -v uv &>/dev/null; then
  printf " $(uv --version)"
  ok
else
  printf " not found, installing ...\n"
  ARCH=$(uname -m)
  mkdir -p "$HOME/.local/bin"
  curl -sSf "${UV_MIRROR}/uv-${ARCH}-${UV_VERSION}-linux-gnu.tar.gz" \
    | tar xz --strip-components=1 -C "$HOME/.local/bin" 2>/dev/null \
    || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  command -v uv &>/dev/null || { printf "uv installation"; fail; }
  printf "Installed $(uv --version)"
  ok
fi
# Persist PATH for subsequent GitHub Actions steps
[ -n "${GITHUB_PATH:-}" ] && echo "$HOME/.local/bin" >> "$GITHUB_PATH"

# ── Install Python via uv ────────────────────────────────────
# Use the selected release even when uv's bundled manifest is out of sync.
printf "Installing Python ${PYTHON_VERSION} ..."
_NJU_BASE="https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone"
_PBS_BASE="https://github.com/astral-sh/python-build-standalone/releases/download"
_PYTHON_ARCH=$(uname -m)
_CPY_TARGET="${_PYTHON_ARCH}-unknown-linux-gnu"

# The November release has no 3.10 builds. Pin a published 3.10 release
# for backends that still require that ABI.
if [ -z "${UV_PYTHON_BUILD_DATE}" ] && [ "${PYTHON_VERSION}" = "3.10" ]; then
  UV_PYTHON_BUILD_DATE="20261009"
  _CPY_FILENAME="cpython-3.10.22+${UV_PYTHON_BUILD_DATE}-${_CPY_TARGET}-install_only_stripped.tar.gz"
else
  UV_PYTHON_BUILD_DATE="${UV_PYTHON_BUILD_DATE:-20261124}"
  _CPY_FILENAME=$(curl -sSf --connect-timeout 10 --max-time 30 "${_NJU_BASE}/${UV_PYTHON_BUILD_DATE}/" 2>/dev/null \
    | grep -o "cpython-${PYTHON_VERSION//./\\.}[^\"]*${_CPY_TARGET}-install_only_stripped\.tar\.gz" \
    | grep -v '%2B' | head -1 || true)
fi

if [ -n "${_CPY_FILENAME}" ]; then
  _CPY_ASSET="${UV_PYTHON_BUILD_DATE}/${_CPY_FILENAME}"
  _CPY_VERSION=$(echo "${_CPY_FILENAME}" | sed 's/cpython-//;s/+.*//')
  _UV_PYTHON_DIR="$(uv python dir)/cpython-${_CPY_VERSION}-linux-${_PYTHON_ARCH}-gnu"
  if [ ! -x "${_UV_PYTHON_DIR}/bin/python${PYTHON_VERSION}" ]; then
    _CPY_TAR=$(mktemp)
    trap 'rm -f "${_CPY_TAR}"' EXIT
    curl -fsSL --connect-timeout 10 --max-time 1800 --retry 3 "${_NJU_BASE}/${_CPY_ASSET}" -o "${_CPY_TAR}" \
      || curl -fsSL --connect-timeout 10 --max-time 1800 --retry 3 "${_PBS_BASE}/${_CPY_ASSET}" -o "${_CPY_TAR}" \
      || fail
    mkdir -p "${_UV_PYTHON_DIR}"
    tar -xf "${_CPY_TAR}" --strip-components=1 -C "${_UV_PYTHON_DIR}" || fail
    rm -f "${_CPY_TAR}"
    trap - EXIT
  fi
  ok
else
  UV_PYTHON_INSTALL_MIRROR="${_NJU_BASE}" \
    uv python install "${PYTHON_VERSION}" --python-preference only-managed -q \
    || uv python install "${PYTHON_VERSION}" --python-preference only-managed -q \
    || fail
  ok
fi

# ── Create virtual environment ────────────────────────────────
printf "Creating virtual environment ..."
# Use the exact patch version discovered above when available so uv
# finds the already-installed interpreter without hitting the network.
uv venv .venv --python "${_CPY_VERSION:-${PYTHON_VERSION}}" --python-preference only-managed -q || fail
ok
source .venv/bin/activate

printf "Python: $(python --version)"
ok

# ── Source vendor environment ─────────────────────────────────
export USE_TRITON="${USE_TRITON:-}"
source tools/env.sh "${BACKEND}"

# ── Install build tools ──────────────────────────────────────
printf "Installing build tools ..."
uv pip install -q \
  "wheel==0.45.0" \
  "setuptools>=64.0,<77" \
  "setuptools-scm>=8,<10" \
  "scikit-build-core==0.12.2" \
  "pybind11==3.0.3" \
  "cmake>=3.20,<4" \
  "ninja==1.13.0" \
  "PyYAML==6.0.3" \
  --index "${MIRROR}" \
  || fail
ok

# ── Phase 2: Full YAML parse (pyyaml now available in venv) ──
eval $(python3 -c "
import yaml, sys

cfg = yaml.safe_load(open('${BACKENDS_YAML}'))
b = cfg['backends']['${BACKEND}']

cmake_backend = b.get('cmake_backend', '')
print(f'CMAKE_BACKEND={cmake_backend}')

extra_index = b.get('extra_index', '')
print(f'EXTRA_INDEX={extra_index}')

ft = b.get('flagtree', '')
if isinstance(ft, list):
    ft = ' '.join(ft)
print(f'FLAGTREE_PKGS=\"{ft}\"')

tr = b.get('triton', '')
if isinstance(tr, list):
    tr = ' '.join(tr)
print(f'TRITON_PKGS=\"{tr}\"')

triton_post = []
for item in b.get('triton_post_install', []):
    if isinstance(item, str):
        triton_post.append(item)
print(f'TRITON_POST_INSTALL=\"{\" \".join(triton_post)}\"')
")

# ── C++ extensions ───────────────────────────────────────────
# Set ENABLE_CPP=1 to build C++ wrapped operators.
# Default: OFF (C++ extensions require vendor SDK and toolchain).
# The main package is pure Python; when ENABLE_CPP=1 the native extension is
# built and installed separately from the cpp/ subdirectory (see below).
if [ "${ENABLE_CPP:-0}" = "1" ]; then
  if [ -z "${CMAKE_BACKEND}" ]; then
    echo "Error: ENABLE_CPP=1 but backend '${BACKEND}' does not support C++ extensions"
    exit 1
  fi
  printf "C++ extensions: ON (${CMAKE_BACKEND})"
  ok
else
  printf "C++ extensions: OFF"
  ok
fi

# ── Install FlagGems ──────────────────────────────────────────
# Use --no-build-isolation so the build process reuses the build tools
# already installed in the current venv.
# Fetch tags and deepen history for setuptools-scm version detection.
# Shallow clones (CI default) lack tag reachability.
git fetch --tags --unshallow --quiet 2>/dev/null \
  || git fetch --tags --depth=500 --quiet 2>/dev/null \
  || git fetch --tags --quiet 2>/dev/null \
  || true
printf "Installing FlagGems [${BACKEND}] ..."
uv pip install --no-build-isolation ".[${BACKEND}]" \
  --default-index "${FLAGOS_PYPI}" \
  --index "${MIRROR}" \
  ${EXTRA_INDEX:+--index "${EXTRA_INDEX}"} \
  || fail
ok

# ── Install C++ wrapped operators (optional) ─────────────────
# The native extension is a separate distribution (flag-gems-cpp-<vendor>) that
# installs its .so files into the flag_gems/ namespace. Build it from cpp/ with
# the vendor name injected into cpp/pyproject.toml.
if [ "${ENABLE_CPP:-0}" = "1" ]; then
  vendor_lc="$(echo "${CMAKE_BACKEND}" | tr '[:upper:]' '[:lower:]')"
  tools/set_cpp_vendor.sh "${vendor_lc}" || fail
  printf "Installing FlagGems C++ extensions [${CMAKE_BACKEND}] ..."
  CMAKE_ARGS="-DFLAGGEMS_BUILD_C_EXTENSIONS=ON -DFLAGGEMS_BACKEND=${CMAKE_BACKEND}" \
    uv pip install --no-build-isolation ./cpp \
    --default-index "${FLAGOS_PYPI}" \
    --index "${MIRROR}" \
    || fail
  ok
fi

# ── Compiler selection ───────────────────────────────────────
# COMPILER controls which Triton-compatible compiler to use:
#   COMPILER=flagtree → use FlagTree (error if unavailable)
#   COMPILER=triton   → use vendor Triton
#   unset             → auto: FlagTree if available, otherwise Triton
COMPILER="${COMPILER:-}"

if [ -z "${COMPILER}" ]; then
  if [ -n "${FLAGTREE_PKGS}" ]; then
    COMPILER=flagtree
  else
    printf "WARNING: FlagTree is not available for ${BACKEND}, falling back to Triton.\n"
    COMPILER=triton
  fi
fi

SITE_PACKAGES="$(python -c 'import site; print(site.getsitepackages()[0])')"

if [ "${COMPILER}" = "flagtree" ]; then
  if [ -n "${FLAGTREE_PKGS}" ]; then
    uv pip uninstall triton 2>/dev/null || true
    for attempt in 1 2 3; do
      printf "Installing FlagTree (attempt ${attempt}) ..."
      if uv pip install -q --reinstall ${FLAGTREE_PKGS} \
           --default-index "${FLAGOS_PYPI}" --index "${MIRROR}" \
           ${EXTRA_INDEX:+--index "${EXTRA_INDEX}"} && verify_triton_install; then
        ok
        break
      fi
      printf " ${RED}[incomplete]${NC}, cleaning cache and retrying ...\n"
      uv pip uninstall flagtree 2>/dev/null || true
      uv cache clean flagtree 2>/dev/null || true
      rm -rf "${SITE_PACKAGES}/triton"
      [ "${attempt}" = 3 ] && { printf "FlagTree install"; fail; }
    done
  else
    echo "Error: COMPILER=flagtree but FlagTree is not available for '${BACKEND}'."
    exit 1
  fi
fi

if [ "${COMPILER}" = "triton" ] && [ -n "${TRITON_PKGS}" ]; then
  uv pip uninstall flagtree 2>/dev/null || true
  for attempt in 1 2 3; do
    printf "Installing Triton (attempt ${attempt}) ..."
    if uv pip install -q --reinstall ${TRITON_PKGS} \
         --default-index "${FLAGOS_PYPI}" --index "${MIRROR}" \
         ${EXTRA_INDEX:+--index "${EXTRA_INDEX}"} && verify_triton_install; then
      ok
      break
    fi
    printf " ${RED}[incomplete]${NC}, cleaning cache and retrying ...\n"
    uv pip uninstall triton 2>/dev/null || true
    uv cache clean triton 2>/dev/null || true
    rm -rf "${SITE_PACKAGES}/triton"
    [ "${attempt}" = 3 ] && { printf "Triton install"; fail; }
  done
elif [ "${COMPILER}" = "triton" ] && [ -z "${TRITON_PKGS}" ]; then
  echo "Error: COMPILER=triton but no triton packages configured for '${BACKEND}'"
  exit 1
fi

if [ "${COMPILER}" != "flagtree" ] && [ "${COMPILER}" != "triton" ]; then
  echo "Error: unknown COMPILER value '${COMPILER}' (expected 'flagtree' or 'triton')"
  exit 1
fi

# ── Triton-specific post-install ──────────────────────────────
if [ -n "${TRITON_POST_INSTALL}" ] && [ "${COMPILER}" = "triton" ]; then
  for pkg in ${TRITON_POST_INSTALL}; do
    printf "Triton post-install: ${pkg} ..."
    uv pip install -q "${pkg}" --default-index "${FLAGOS_PYPI}" --index "${MIRROR}" || fail
    ok
  done
fi

# ── Install test dependencies ─────────────────────────────────
printf "Installing test dependencies ..."
uv pip install -q ".[test]" --index "${MIRROR}" || fail
ok

# ── Write env into .venv/bin/activate ────────────────────────
# So that `source .venv/bin/activate` sets up the full environment.
printf "Writing environment to .venv/bin/activate ..."
python3 -c "
import os
import yaml

cfg = yaml.safe_load(open('${BACKENDS_YAML}'))
b = cfg['backends']['${BACKEND}']

lines = []
lines.append('')
lines.append('# --- FlagGems environment (${BACKEND}) ---')

for k, v in b.get('env', {}).items():
    lines.append(f'export {k}={v}')

repo_root = os.getcwd()
helper = os.path.join(repo_root, 'tools', 'source_env_bash.sh')

for script in b.get('env_source', []):
    # Vendor scripts (e.g. the hygon DTK env.sh) locate themselves via the
    # bash-only \${BASH_SOURCE[0]}, which resolves incorrectly when the
    # script is sourced transitively (activate -> env.sh) instead of run
    # directly, silently pointing LD_LIBRARY_PATH etc. at the wrong tree.
    # Route through tools/source_env_bash.sh, which sources it under a
    # clean bash and re-exports only the resulting diff.
    lines.append(f'[ -f {script} ] && eval \"\$(bash {helper} {script})\" || true')

lines.append('# --- end FlagGems environment ---')

with open('.venv/bin/activate', 'a') as f:
    f.write('\n'.join(lines) + '\n')
" || fail
ok

printf "\n${GREEN}FlagGems setup complete for ${BACKEND}${NC}\n"
printf "Run: ${GREEN}source .venv/bin/activate${NC}\n"
