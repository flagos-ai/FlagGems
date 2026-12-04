#!/usr/bin/env bash
set -euo pipefail

chip=${1:?usage: tools/run_pointwise.sh CHIP RESULTS_ROOT [PYTHON]}
results_root=${2:?provide a fresh result root}
python=${3:-python}
root="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$results_root"
results_root="$(cd "$results_root" && pwd)"
cd "$root"
out="$results_root/$chip"
mkdir "$out"
runner=("$python")
bench_args=()
case "$chip" in
  h100|h20) vendor=nvidia; utility=(nvidia-smi) ;;
  v150) vendor=iluvatar; utility=(ixsmi) ;;
  810e) vendor=thead; utility=(ppu-smi) ;;
  910b4) vendor=ascend; utility=(npu-smi info) ;;
  p800)
    vendor=kunlunxin
    utility=(xpu-smi)
    runner=("$python" -S tools/kunlunxin_python.py)
    ;;
  bw1100) vendor=hygon; utility=(rocm-smi --showproductname --showdriverversion --showuse) ;;
  *) printf 'Unknown device %s\n' "$chip" >&2; exit 2 ;;
esac
if [[ "$chip" == h100 ]]; then
  bench_args+=(--jiterator)
fi
export FLAGGEMS_DEVICE_VENDOR="$vendor"
export FLAGGEMS_CACHE_DIR="${FLAGGEMS_CACHE_DIR:-$out/cache/flaggems}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$out/cache/triton}"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"

"${utility[@]}" > "$out/device.txt" 2>&1
if [[ "$vendor" == nvidia ]]; then
  "${runner[@]}" - <<'PY' | tee "$out/compiler.json"
import json
import sys

import triton

sys.path.insert(0, 'benchmark')
from pointwise_paper import compiler_evidence

print(json.dumps(compiler_evidence(triton, 'nvidia'), indent=2))
PY
fi
status=0
"${runner[@]}" -m pytest -q --disable-warnings tests --junitxml="$out/accuracy.xml" \
  > "$out/accuracy.log" 2>&1 || status=1
operator_run() {
  local name=$1
  shift
  "${runner[@]}" benchmark/pointwise_paper.py --expect-vendor "$vendor" \
    --output "$out/$name.jsonl" "$@" > "$out/$name.log" 2>&1 || status=1
}
if [[ "$chip" == p800 ]]; then
  # Bound the lifetime of the XPU runtime and its compiled operators per process.
  for size in 8192 4096 2048 1024; do
    for dtype in float16 float32; do
      operator_run "operators-$size-$dtype" --sizes "$size" --dtypes "$dtype"
    done
  done
else
  operator_run operators "${bench_args[@]}"
fi
if [[ "$chip" == h100 ]]; then
  "${runner[@]}" benchmark/pointwise_rank_paper.py --side-log2 12 \
    --output "$out/rank.jsonl" > "$out/rank.log" 2>&1 || status=1
fi

tail -5 "$out/accuracy.log"
for artifact in "$out"/operators*.jsonl "$out/rank.jsonl"; do
  if [[ -s "$artifact" ]]; then tail -1 "$artifact"; fi
done
exit "$status"
