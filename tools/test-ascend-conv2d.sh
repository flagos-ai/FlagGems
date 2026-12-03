#!/usr/bin/env bash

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

set -eo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project="$script_dir/.."
if [[ ! -f "$project/pytest.ini" ]]; then
    project="$script_dir/../../FlagGems"
fi
cd -- "${FLAG_GEMS_ASCEND_CONV2D_PROJECT_DIR:-$project}"
if [[ ! -f benchmark/test_conv2d_ascend.py || ! -f tests/test_conv2d_ascend.py ]]; then
    printf 'Ascend Conv2D changes are missing from the FlagGems checkout: %s\n' "$PWD" >&2
    exit 1
fi

build_dir=${FLAG_GEMS_ASCEND_CONV2D_BUILD_DIR:-$PWD/build/FlagGems/ascend-conv2d}
for core in core1 core2 core3 core4 core5; do
    for dtype in fp16 bf16; do
        target="flaggems_conv2d_${core}_${dtype}"
        build="$build_dir/${core}_${dtype}"
        artifacts=("$build/lib/lib$target.so")
        if [[ "$core" == core1 || "$core" == core4 ]]; then
            artifacts+=("$build/auto_gen/$target/host_stub.cpp")
        fi
        for artifact in "${artifacts[@]}"; do
            if [[ ! -s "$artifact" ]]; then
                printf 'Missing FlagGems Ascend Conv2D build artifact: %s\n' "$artifact" >&2
                printf 'Build FlagGems with FLAGGEMS_BUILD_ASCEND_CONV2D=ON or set FLAG_GEMS_ASCEND_CONV2D_BUILD_DIR to the existing ascend-conv2d build directory.\n' >&2
                exit 1
            fi
        done
    done
done
FLAG_GEMS_ASCEND_CONV2D_BUILD_DIR=$(cd -- "$build_dir" && pwd -P)
export FLAG_GEMS_ASCEND_CONV2D_BUILD_DIR

full=0
base_args=()
if [[ ${1:-} == --full ]]; then
    full=1
    shift
    if [[ ${1:-} == --base-data=* ]]; then
        base_args=("$1")
        shift
    fi
fi

export ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-/usr/local/Ascend/cann-9.0.0}"
source "$ASCEND_CANN_PACKAGE_PATH/set_env.sh"
export TASK_QUEUE_ENABLE=0
export ASCEND_LAUNCH_BLOCKING=0
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
unset USE_C_EXTENSION

python3 - <<'PY'
import torch

import flag_gems

if flag_gems.vendor_name != "ascend" or not torch.npu.is_available():
    raise SystemExit("The Ascend Conv2D tests require an Ascend NPU")
device = torch.npu.get_device_name()
if device != "Ascend910B4-1":
    raise SystemExit(f"Expected Ascend910B4-1, got {device}")
if not flag_gems.conv2d.__module__.endswith("_ascend.ops.conv2d"):
    raise SystemExit(f"The Ascend Conv2D backend is missing: {flag_gems.conv2d.__module__}")
print(f"Testing {flag_gems.conv2d.__module__} on {device}")
PY

python3 -m pytest -q -rs -x --ref cpu tests/test_conv2d_ascend.py tests/test_conv2d.py "$@"
if [[ "$full" == 0 ]]; then
    exit
fi

python3 - <<'PY'
from importlib import import_module

import flag_gems
from benchmark.test_conv2d_ascend import _DTYPES, _input_fn

module = import_module(flag_gems.conv2d.__module__)
for index, shape in enumerate(module._WORKLOADS):
    for dtype in _DTYPES:
        (kwargs,) = next(_input_fn(shape, dtype, flag_gems.device))
        plan = module._prepare_conv2d(**kwargs)
        if plan is None or plan.problem.index != index:
            raise SystemExit(f"Specialized benchmark dispatch failed: core{index + 1}/{dtype}")
        launcher = getattr(plan, "launch", None)
        if launcher is None:
            path = "Triton FP32"
        elif getattr(launcher, "op_name", None):
            path = "TLE Raw"
        else:
            path = "native Cube"
        print(f"core{index + 1}/{dtype}: {path}")
        del plan, kwargs
PY

benchmark=benchmark/test_conv2d_ascend.py
eager_case="$benchmark::test_conv2d_ascend_eager"
python3 -m pytest -q -s -rs "$eager_case" --level core --mode kernel --record none "${base_args[@]}"
python3 -m pytest -q -s -rs "$eager_case" --level core --mode operator --warmup 5 --iter 10 --record none
python3 -m pytest -q -s -rs "$benchmark::test_conv2d_ascend_graph" --level core --record none
