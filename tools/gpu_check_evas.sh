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

# Configuration parameters
mem_threshold="${EVAS_MEM_THRESHOLD_MB:-30000}"   # Minimum free memory required (MiB)
sleep_time="${EVAS_SLEEP_SECONDS:-120}"           # Wait time between retries (seconds)
max_wait="${EVAS_MAX_WAIT_SECONDS:-600}"          # Maximum total wait time (seconds)

shopt -s nullglob
ev_devs=(/dev/ev[0-9]*)
shopt -u nullglob
if [ ${#ev_devs[@]} -eq 0 ]; then
    echo "Error: No /dev/ev* PCIe device nodes found. Please check if the EVAS driver is loaded."
    exit 1
fi

ev_smi_bin=""
if command -v ev-smi >/dev/null 2>&1; then
    ev_smi_bin="$(command -v ev-smi)"
elif [ -n "${EVAS_SDK_ROOT:-}" ] && [ -x "${EVAS_SDK_ROOT}/tools/ev-smi/bin/ev-smi" ]; then
    ev_smi_bin="${EVAS_SDK_ROOT}/tools/ev-smi/bin/ev-smi"
fi

if [ -z "${ev_smi_bin}" ]; then
    echo "Error: ev-smi command not found in PATH or \${EVAS_SDK_ROOT}/tools/ev-smi/bin/ev-smi."
    exit 1
fi

ev_smi_output=$("${ev_smi_bin}" 2>&1)
if [ $? -ne 0 ]; then
    echo "Failed to run ev-smi. Please check if the EVAS driver and SDK are properly configured."
    echo "${ev_smi_output}"
    exit 1
fi

mapfile -t init_mem_lines < <(echo "${ev_smi_output}" | awk '/\|[[:space:]]*Processes:/ { exit } { print }' | grep -Eo '[0-9]+[[:space:]]*MiB[[:space:]]*/[[:space:]]*[0-9]+[[:space:]]*MiB' || true)
lpu_count=${#init_mem_lines[@]}

if [ "${lpu_count}" -eq 0 ]; then
    echo "No EVAS LPU devices detected. Please ensure EVAS devices are installed and properly configured."
    exit 1
fi

echo "Detected ${lpu_count} EVAS LPU device(s)."
echo "${ev_smi_output}"

waited_time=0
while true; do
    ev_smi_output=$("${ev_smi_bin}" 2>/dev/null)
    if [ $? -ne 0 ]; then
        echo "Failed to query EVAS LPU information."
        exit 1
    fi

    mapfile -t mem_lines < <(echo "${ev_smi_output}" | awk '/\|[[:space:]]*Processes:/ { exit } { print }' | grep -Eo '[0-9]+[[:space:]]*MiB[[:space:]]*/[[:space:]]*[0-9]+[[:space:]]*MiB' || true)
    busy_devices=$(echo "${ev_smi_output}" | awk '
        /\|[[:space:]]*Processes:/ { in_proc=1; next }
        in_proc && /^\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+/ {
            gsub(/\|/, "", $0)
            print $1
        }
    ' | sort -u)

    available_gpus=()
    i=0

    printf " LPU  Total (MiB)  Used (MiB)  Free (MiB)\n"
    for line in "${mem_lines[@]}"; do
        used_i=$(echo "${line}" | awk -F'/' '{gsub(/[^0-9]/, "", $1); print $1}')
        total_i=$(echo "${line}" | awk -F'/' '{gsub(/[^0-9]/, "", $2); print $2}')

        if [ -z "${used_i}" ] || [ -z "${total_i}" ]; then
            echo "Warning: Failed to parse memory info for LPU ${i}."
            i=$((i + 1))
            continue
        fi

        free_i=$((total_i - used_i))
        printf "%4d%'13d%'12d%'12d\n" "${i}" "${total_i}" "${used_i}" "${free_i}"

        is_busy=0
        if [ -n "${busy_devices}" ] && echo "${busy_devices}" | grep -qx "${i}"; then
            echo "LPU ${i} has active compute process(es); skipping."
            is_busy=1
        fi

        if [ "${is_busy}" -eq 0 ] && [ "${free_i}" -ge "${mem_threshold}" ]; then
            available_gpus+=("${i}")
        fi
        i=$((i + 1))
    done

    if [ ${#available_gpus[@]} -gt 0 ]; then
        AVAILABLE_GPUS=$(IFS=,; echo "${available_gpus[*]}")
        echo "Available GPUs: ${AVAILABLE_GPUS}"
        break
    fi

    echo "No idle EVAS LPU has sufficient memory, waiting for ${sleep_time} seconds..."
    sleep "${sleep_time}"
    waited_time=$((waited_time + sleep_time))
    if [ "${waited_time}" -ge "${max_wait}" ]; then
        echo "Error: Timed out waiting for available EVAS LPU."
        exit 1
    fi
done
