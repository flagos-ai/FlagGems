#!/usr/bin/env python3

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

# -*- coding: utf-8 -*-
"""
run_tests.py - FlagGems Operator Accuracy & Performance Automated Test Scheduler
=================================================================================

Overview
--------
This script batch-runs FlagGems operator accuracy tests and performance benchmarks.
It supports multi-GPU parallel scheduling: each GPU corresponds to a worker process
that pulls operators from a shared queue and sequentially runs pytest accuracy tests
and benchmark tests.

When stdout is a TTY, a live-refreshing display with GPU status lines is shown;
when output is redirected, it falls back to plain line-by-line output without ANSI
colors.

Operator Source
---------------
By default, the operator list is read from conf/operators.yaml and filtered by
stage (alpha/beta/stable). You can also explicitly specify operators via --ops or
--op-list-file.

Output Structure
----------------
All test results are written to the directory specified by --output-dir
(default: logs_results_YYYYMMDD_HHMM). Directory layout::

    <output-dir>/
    ├── summary.json              # Aggregated results (with env info)
    ├── summary0.json             # Intermediate results for GPU0
    ├── summary1.json             # Intermediate results for GPU1 (if any)
    └── <op_name>/
        ├── accuracy_result.json  # Accuracy test pytest records
        ├── accuracy_stdout.log   # Accuracy test stdout (requires --dump-output)
        ├── accuracy_stderr.log   # Accuracy test stderr (requires --dump-output)
        ├── performance_result.json
        ├── performance_stdout.log
        └── performance_stderr.log

CLI Arguments
-------------
  --ops OPS           Comma-separated operator ID list. Directly specify which
                      operators to test, bypassing operators.yaml stage filtering.
                      Example: --ops "add,mul,softmax"

  --op-list-file FILE Read operator list from file, one ID per line (# = comment).
                      Mutually exclusive with --ops.
                      Priority: --ops > --op-list-file > --stages

  --start OP_ID       Start from this operator ID; only test operators with
                      lexicographic order >= this ID. Useful for resuming.

  --gpus GPUS         Comma-separated GPU ID list, or "all" for all detected GPUs.
                      Default: "0" (single GPU).
                      Example: --gpus "0,1,2,3" or --gpus all

  --output-dir DIR    Test results output directory (relative or absolute path).
                      Default: logs_results_YYYYMMDD_HHMM (current timestamp).

  --stages STAGES     Comma-separated operator stage filter.
                      Options: alpha, beta, stable, all, removed
                      Default: "stable" (only test stable-stage operators).
                      Example: --stages "stable,beta"

  --dump-output       Save each test's stdout/stderr to log files.
                      Without this flag, subprocess output is discarded.

  --color MODE        ANSI color output mode.
                      Options: auto (TTY only), always, never
                      Default: "auto"

Examples
--------
  # Run all stable operators on 4 GPUs, saving logs
  python run_tests.py --gpus 0,1,2,3 --dump-output

  # Test specific operators only
  python run_tests.py --ops "add,softmax,multinomial" --gpus 0

  # Read operator list from file, use all GPUs
  python run_tests.py --op-list-file my_ops.txt --gpus all

  # Resume from "mul", test stable+beta stages
  python run_tests.py --start mul --stages "stable,beta" --gpus 0,1

  # Show help
  python run_tests.py -h
"""

import argparse
import datetime
import json
import os
import platform
import queue as queue_module
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
from decimal import getcontext
from importlib import metadata
from multiprocessing import Process, Queue
from pathlib import Path

import distro
import yaml

import flag_gems

try:
    # Imported as a module (e.g. `from tools import run_tests`).
    from . import consts
except ImportError:
    # Run as a script (`python tools/run_tests.py`): tools/ is on sys.path.
    import consts

getcontext().prec = 18
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[93m"
CYAN = "\033[36m"
DIM = "\033[2m"
NC = "\033[0m"

ROOT = Path(__file__).parent.parent

OPTS = argparse.Namespace()
CFG = types.SimpleNamespace()

GLOBAL_RESULTS = {}
ENV_INFO = {}

TIMEOUT = -100
WORKER_PROCESSES = []
INTERRUPTED = False

IS_TTY = sys.stdout.isatty()
USE_COLORS = IS_TTY

if not USE_COLORS:
    RED = GREEN = YELLOW = CYAN = DIM = NC = ""


def pinfo(msg, **kwargs):
    print(f"{GREEN}[INFO]{NC} {msg}", flush=True, **kwargs)


def perror(msg, **kwargs):
    print(f"{RED}[ERROR]{NC} {msg}", flush=True, **kwargs)


def pwarn(msg, **kwargs):
    print(f"{YELLOW}[WARN]{NC} {msg}", flush=True, **kwargs)


def resolve_base_data_path(path):
    """Resolve a baseline path passed by CI to a file pytest can open later."""
    if not path:
        return None

    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return str(candidate)

    for root in (ROOT, ROOT / "tools"):
        resolved = root / candidate
        if resolved.is_file():
            return str(resolved)

    return path


def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)
    # set directory permissions to 755/0o755 (drwxr-xr-x)
    p.chmod(0o755)


class LiveDisplay:
    """Manages terminal output with a pinned footer for GPU status lines."""

    def __init__(self, gpu_ids, op_count, op_width=20):
        self.gpu_ids = gpu_ids
        self.op_count = op_count
        self.op_width = op_width
        self.gpu_index = {gid: i + 1 for i, gid in enumerate(gpu_ids)}
        # Match progress line width to scrolling log lines (55 + op_width visible chars).
        # Progress line: "[Progress] [" (12) + bar + "]  " (3) + nums_str
        nums_width = len(f"{op_count}/{op_count} ops")
        self.bar_width = max(20, 55 + op_width - 12 - 3 - nums_width)
        self.nums_width = nums_width
        progress_line = self._fmt_progress(0)
        gpu_lines = [f"{DIM}[GPU {gid:2d}] idle{NC}" for gid in gpu_ids]
        self.footer = [progress_line] + gpu_lines
        self.n = len(self.footer)
        self.footer_drawn = False

    def _fmt_progress(self, tests_done):
        total_tests = self.op_count * 2
        color = GREEN if tests_done >= total_tests else CYAN
        bar = (
            _progress_bar(tests_done, total_tests, self.bar_width, color=color)
            if self.op_count
            else " " * self.bar_width
        )
        ops_done = tests_done // 2
        nums = f"{ops_done}/{self.op_count} ops"
        return f"[Progress] [{color}{bar}{NC}]  {nums:>{self.nums_width}}"

    def _draw_footer(self):
        if not IS_TTY:
            return
        for line in self.footer:
            sys.stdout.write(line + "\n")
        sys.stdout.flush()
        self.footer_drawn = True

    def _erase_footer(self):
        if not IS_TTY or not self.footer_drawn:
            return
        for _ in range(self.n):
            sys.stdout.write("\033[A\033[2K")

    def init(self):
        if IS_TTY:
            self._draw_footer()

    def log(self, msg):
        """Print a scrolling log line above the footer."""
        if IS_TTY:
            self._erase_footer()
            sys.stdout.write(msg + "\n")
            self._draw_footer()
        else:
            sys.stdout.write(msg + "\n")
            sys.stdout.flush()

    def update_gpu(self, gpu_id, status_line):
        """Update a GPU's footer line."""
        idx = self.gpu_index.get(gpu_id)
        if idx is None:
            return
        self.footer[idx] = status_line
        if IS_TTY:
            self._erase_footer()
            self._draw_footer()

    def update_progress(self, tests_done):
        """Update the global progress bar."""
        self.footer[0] = self._fmt_progress(tests_done)
        if IS_TTY:
            self._erase_footer()
            self._draw_footer()
        else:
            sys.stdout.write(self.footer[0] + "\n")
            sys.stdout.flush()

    def finish(self):
        """Clear the footer when done."""
        if IS_TTY:
            self._erase_footer()
            sys.stdout.flush()


def _progress_bar(done, total, width=40, color=""):
    if not total:
        return " " * width
    frac = done * width / total
    full = int(frac)
    has_half = (frac - full) >= 0.5 and full < width
    empty = width - full - (1 if has_half else 0)
    bar = "█" * full
    if has_half:
        bar += f"{DIM}█{NC}{color}"
    bar += " " * empty
    return bar


def _format_status(status, dur):
    STATUS_MAP = {
        "Passed": (GREEN, "OK"),
        "Failed": (RED, "FAILED"),
        "Timeout": (RED, "TIMEOUT"),
        "Error": (RED, "ERROR"),
        "NotFound": (YELLOW, "NOTFOUND"),
        "Skipped": (YELLOW, "SKIPPED"),
    }
    color, label = STATUS_MAP.get(status, (YELLOW, status.upper()))
    return f"{color}[{label:<8} {dur:>6.1f}s]{NC}"


def get_ops_from_inventory():
    catalog = []
    try:
        op_inventory = ROOT / "conf" / "operators.yaml"
        with open(str(op_inventory), "r") as f:
            data = yaml.safe_load(f)
            catalog = data.get("ops", [])
    except Exception as e:
        perror(f"Failed to load operator inventory: {e}")
    return catalog


def _probe_torch():
    ENV_INFO.setdefault("torch", {})
    try:
        import torch

        version = torch.__version__
        ENV_INFO["torch"]["version"] = version
        pinfo(f"PyTorch detected ... {version}")
    except Exception as e:
        perror(f"pytorch not installed, please fix it - {e}")
        sys.exit(-1)

    try:
        cuda_available = torch.cuda.is_available()
        ENV_INFO["torch"]["cuda_available"] = cuda_available
        pinfo(f"PyTorch CUDA support ... {cuda_available}")
    except Exception:
        ENV_INFO["torch"]["cuda_available"] = False

    try:
        dev_name = torch.cuda.get_device_name()
        ENV_INFO["torch"]["device_name"] = dev_name
        pinfo(f"PyTorch device name ... {dev_name}")
    except Exception:
        ENV_INFO["torch"]["device_name"] = "N/A"

    try:
        dev_count = torch.cuda.device_count()
        ENV_INFO["torch"]["device_count"] = dev_count
        pinfo(f"PyTorch device count ... {dev_count}")
    except Exception:
        ENV_INFO["torch"]["device_count"] = 0
        dev_count = 0

    if dev_count > 0:
        return

    try:
        # Is this a TsingMicro chip?
        import torch_txda

        dev_count = torch_txda.device_count()

        ENV_INFO["torch"]["device_count"] = dev_count
        pinfo(f"TorchTXDA device count ... {dev_count}")
    except Exception:
        pass

    try:
        # Is this a Ascend chip?
        import torch.npu

        dev_count = torch.npu.device_count()

        ENV_INFO["torch"]["device_count"] = dev_count
        pinfo(f"Torch NPU device count ... {dev_count}")
    except Exception:
        pass

    if dev_count > 0:
        return

    try:
        # Is this an EVAS LPU?
        import torch_lpu  # noqa: F401

        if hasattr(torch, "lpu"):
            dev_count = torch.lpu.device_count()
            ENV_INFO["torch"]["device_count"] = dev_count
            pinfo(f"Torch LPU device count ... {dev_count}")
            if dev_count > 0:
                dev_name = torch.lpu.get_device_name()
                ENV_INFO["torch"]["device_name"] = dev_name
                pinfo(f"Torch LPU device name ... {dev_name}")
    except Exception:
        pass


def _probe_triton():
    try:
        version = metadata.version("flagtree")
        ENV_INFO["flagtree"] = version
        pinfo(f"FlagTree (flagtree) detected ... {version}")
        has_flagtree = True
    except Exception:
        has_flagtree = False
        ENV_INFO["flagtree"] = None
        pwarn("FlagTree (flagtree) not installed, testing Triton ...")

    try:
        import triton

        version = triton.__version__
        ENV_INFO["triton"] = {"version": version}
        pinfo(f"Triton (triton) detected ... {version}")

        if version:
            has_config = hasattr(triton, "Config")
            ENV_INFO["triton"]["has_config"] = has_config
            pinfo(f"Triton (triton) has Config ... [{has_config}]")
    except Exception:
        ENV_INFO["triton"] = None
        if not has_flagtree:
            perror("Neither FlagTree nor Triton is installed, please fix it.")
            sys.exit(-1)


def _probe_flaggems():
    try:
        version = flag_gems.__version__
        ENV_INFO["flag_gems"] = {"version": version}
        pinfo(f"flag_gems detected ... {version}")
    except Exception as e:
        perror(f"{e}")
        perror("flag_gems has not been installed, please run `uv pip install -e .`")
        sys.exit(-1)

    try:
        vendor = flag_gems.vendor_name
        ENV_INFO["flag_gems"]["vendor"] = vendor
        pinfo(f"flag_gems vendor detection ... {vendor}")
    except Exception as e:
        perror(f"{e}")
        perror("flag_gems failed to detect vendor info.`")
        sys.exit(-1)

    try:
        device = flag_gems.device
        ENV_INFO["flag_gems"]["device"] = device
        pinfo(f"flag_gems device detection ... {device}")
    except Exception as e:
        perror(f"{e}")
        perror("flag_gems failed to detect device info.`")
        sys.exit(-1)


def _probe_vllm():
    try:
        import vllm

        version = vllm.__version__
        ENV_INFO["vllm"] = {"version": version}
        pinfo(f"vllm detected ... {version}")
    except ImportError:
        ENV_INFO["vllm"] = {"version": None}
        pwarn(
            "vllm is NOT installed (some ops like grouped_topk/topk_softmax may skip)"
        )
    except Exception as e:
        ENV_INFO["vllm"] = {"version": None}
        pwarn(f"vllm detection failed: {e}")


def _strip_cpu_fallback():
    """Drop vendor debug settings that force every op onto the CPU.

    The enflame runtime image exports
    ENFLAME_PT_OP_DEBUG_CONFIG=fallback_cpu=all_ops from
    /etc/profile.d/runtime_env.sh, which routes *every* aten op through a
    host round-trip. Accuracy still passes (the reference runs on CPU
    anyway), but the performance baseline then measures D2H + CPU + H2D
    instead of the device, inflating the reported speedup by ~60x. Strip it
    here so the setting cannot silently reach the benchmark subprocesses,
    whatever the image or the login shell did.
    """
    var = "ENFLAME_PT_OP_DEBUG_CONFIG"
    value = os.environ.get(var)
    if value and "fallback_cpu" in value:
        pwarn(f"{var}={value} forces CPU fallback; unsetting it for the test run")
        del os.environ[var]


def _read_cann_version():
    """Read CANN version from $ASCEND_HOME_PATH/opp/version.info (best-effort).

    The file holds a ``Version=8.5.0`` line; return the value after ``Version=``.
    """
    roots = [
        os.environ.get(v)
        for v in (
            "ASCEND_HOME_PATH",
            "ASCEND_TOOLKIT_HOME",
            "ASCEND_TOOLKIT_LATEST_HOME",
        )
    ]
    roots.append("/usr/local/Ascend/ascend-toolkit/latest")
    for root in filter(None, roots):
        info = Path(root) / "opp" / "version.info"
        if info.is_file():
            try:
                m = re.search(r"^Version=([\w.]+)", info.read_text(), re.MULTILINE)
                if m:
                    return m.group(1)
            except Exception:
                pass
    return None


def _read_xpu_version():
    """Read Kunlunxin XRE version from /usr/local/xpu/version.txt (first line)."""
    txt = Path("/usr/local/xpu/version.txt")
    if txt.is_file():
        try:
            first = txt.read_text().strip().splitlines()[0].strip()
            if first:
                return first
        except Exception:
            pass
    return None


def _read_tops_version():
    """Read Enflame TOPS version from the ``EFSMI:`` field of ``efsmi`` output."""
    try:
        out = subprocess.run(
            ["efsmi"], capture_output=True, text=True, timeout=30
        ).stdout
        m = re.search(r"EFSMI:\s*([\d.]+)", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return None


def _read_ppu_version():
    """Read T-Head PPU version from /usr/local/PPU_SDK/release.yaml.

    The file has a ``version: 2.1.0-a5f865`` line; keep the numeric part.
    """
    yml = Path("/usr/local/PPU_SDK/release.yaml")
    if yml.is_file():
        try:
            m = re.search(r"^version:\s*(\d+\.\d+\.\d+)", yml.read_text(), re.MULTILINE)
            if m:
                return m.group(1)
        except Exception:
            pass
    return None


def _read_evas_version():
    """Read EVAS runtime version from the ``Runtime_Version:`` field of ``ev-smi``."""
    ev_smi = shutil.which("ev-smi")
    if not ev_smi:
        sdk_root = os.environ.get("EVAS_SDK_ROOT")
        if sdk_root:
            candidate = Path(sdk_root) / "tools" / "ev-smi" / "bin" / "ev-smi"
            if candidate.is_file():
                ev_smi = str(candidate)
    if not ev_smi:
        return None
    try:
        out = subprocess.run(
            [ev_smi], capture_output=True, text=True, timeout=30
        ).stdout
        m = re.search(r"Runtime_Version:\s*([\d.]+)", out)
        if m:
            return m.group(1)
    except Exception:
        pass
    return None


def _probe_sdk():
    """Probe the accelerator SDK version.

    Most domestic torch builds encode their SDK version in the PyPI local
    version suffix (``torch==<ver>+<vendor><sdk>``); scan those first. Then a
    vendor fallback for stacks that expose the SDK elsewhere (Ascend/CANN,
    Kunlunxin/XRE) -- these come before generic CUDA because such boxes also
    report a CUDA-compatible version we do not want to pick. Finally plain CUDA
    via ``torch.version.cuda`` for NVIDIA and pure CUDA-compatible stacks.
    """
    import torch

    full = metadata.version("torch")
    name, version = None, None

    # (display name, regex capturing the SDK version from the torch suffix)
    SDK_SUFFIX = (
        ("COREX", r"corex\.?(\d+\.\d+\.\d+)"),  # iluvatar: 4.5.0.20260804 -> 4.5.0
        ("METAX", r"metax(\d+\.\d+\.\d+)"),  # metax:    3.8.1.0       -> 3.8.1
        ("MUSA", r"musa(\d+\.\d+\.\d+)"),  # mthreads: 5.2.0
        ("DTK", r"dtk(\d+)"),  # hygon:    2604
    )
    for sdk_name, pat in SDK_SUFFIX:
        m = re.search(pat, full)
        if m:
            name, version = sdk_name, m.group(1)
            if sdk_name == "DTK":  # 2604 -> 26.04 (year.month)
                version = f"{version[:2]}.{version[2:]}"
            break

    if version is None:
        vendor = ENV_INFO.get("flag_gems", {}).get("vendor", "")
        if vendor == "ascend":
            name = "CANN"
            version = os.environ.get("ASCEND_TOOLKIT_VERSION") or _read_cann_version()
        elif vendor == "kunlunxin":
            name = "XRE"
            version = _read_xpu_version()
        elif vendor == "enflame":
            name = "TOPS"
            version = _read_tops_version()
        elif vendor == "evas":
            name = "EVAS"
            version = _read_evas_version()
        elif vendor == "thead":
            name = "PPU"
            version = _read_ppu_version()

    if version is None:
        v = getattr(torch.version, "cuda", None)
        if v:
            name, version = "CUDA", v

    ENV_INFO["sdk"] = {"name": name, "version": version}
    pinfo(f"SDK detection ... {name} {version}")


def probe_env():
    ENV_INFO["architecture"] = platform.machine()
    ENV_INFO["os_name"] = distro.id()
    ENV_INFO["os_release"] = distro.version()
    ENV_INFO["python"] = platform.python_version()

    _strip_cpu_fallback()
    _probe_torch()
    _probe_triton()
    _probe_flaggems()
    _probe_vllm()
    _probe_sdk()


def get_env(gpu_ids):
    env = os.environ.copy()
    vendor = ENV_INFO.get("flag_gems", {}).get("vendor", "")

    vendor_env_map = {
        "ascend": ["ASCEND_RT_VISIBLE_DEVICES", "NPU_VISIBLE_DEVICES"],
        "hygon": ["HIP_VISIBLE_DEVICES"],
        "metax": ["MACA_VISIBLE_DEVICES"],
        "mthreads": ["MUSA_VISIBLE_DEVICES"],
        "tsingmicro": ["TXDA_VISIBLE_DEVICES"],
        "iluvatar": ["ILUVATAR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"],
        "thead": ["CUDA_VISIBLE_DEVICES"],
        "cambricon": ["MLU_VISIBLE_DEVICES"],
        "kunlunxin": ["CUDA_VISIBLE_DEVICES"],
        "sunrise": ["TANG_VISIBLE_DEVICES"],
        "enflame": ["TOPS_VISIBLE_DEVICES"],
        "evas": ["EV_SET_DEVICES"],
    }

    env_vars = vendor_env_map.get(vendor, None)
    # new vendor not in the map, fallback to CUDA_VISIBLE_DEVICES with a warning
    if env_vars is None:
        pwarn(
            f"No vendor-specific device masking for '{vendor}', falling back to  CUDA_VISIBLE_DEVICES"
        )
        env_vars = ["CUDA_VISIBLE_DEVICES"]
    for var in env_vars:
        env[var] = gpu_ids
    return env


def run_cmd(op, cmd, cwd=None, env=None, timeout=1800, flavor=None):
    stdout = subprocess.DEVNULL
    stderr = subprocess.DEVNULL
    if CFG.dump_output:
        op_dir = CFG.output_dir.joinpath(op)
        stdout_log = str(op_dir / f"{flavor}_stdout.log")
        stderr_log = str(op_dir / f"{flavor}_stderr.log")
        try:
            stdout = open(stdout_log, "w")
            stderr = open(stderr_log, "w")
            # Log the executed command to stderr log for debugging
            stderr.write(f"[CMD] {cmd}\n")
            stderr.write(f"[CWD] {cwd}\n\n")
            stderr.flush()
        except Exception:
            pass

    p = subprocess.Popen(
        shlex.split(cmd),
        cwd=cwd,
        env=env,
        stdout=stdout,
        stderr=stderr,
        start_new_session=True,
    )

    try:
        p.wait(timeout=timeout)
        return p.returncode
    except subprocess.TimeoutExpired:
        pgid = os.getpgid(p.pid)
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return TIMEOUT
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        return TIMEOUT
    except Exception as e:
        perror(f"run_cmd failed: {e}")
        return -1
    finally:
        if stdout != subprocess.DEVNULL:
            stdout.close()
        if stderr != subprocess.DEVNULL:
            stderr.close()


def parse_accuracy_data(result_file):
    raw_data = {}
    try:
        with result_file.open("r") as f:
            raw_data = json.load(f)
    except (json.JSONDecodeError, ValueError):
        return {
            "total": 0,
            "skipped": 0,
            "failed": 0,
            "passed": 0,
            "status": "Error",
            "details": {"error": f"Invalid JSON in {result_file}"},
        }

    passed = []
    skipped = {}
    failed = {}
    num_skipped = 0
    num_failed = 0
    num_passed = 0
    skipped_with_issue = False
    for test_case, item in raw_data.items():
        case_str = test_case[: test_case.find("[")]
        result = item.get("result", "")
        params = [case_str]
        for k, v in item.get("params", {}).items():
            params.append(str(v).replace(" ", ""))
        param_str = ":".join(params)

        if result == "passed":
            passed.append(param_str)
            num_passed += 1
        elif result == "skipped":
            reason = item.get("reason", "Unknown")
            if "Issue" in reason:
                skipped_with_issue = True
            skipped.setdefault(reason, set())
            skipped[reason].add(param_str)
            num_skipped += 1
        else:
            reason = item.get("reason", "Unknown")
            failed.setdefault(reason, set())
            failed[reason].add(param_str)
            num_failed += 1

    num_total = num_passed + num_skipped + num_failed
    result = {
        "total": num_total,
        "skipped": num_skipped,
        "failed": num_failed,
        "passed": num_passed,
        "details": {},
    }
    if len(skipped) == 0 and len(failed) == 0:
        if len(passed) == 0:
            result["status"] = "NotFound"
        else:
            result["status"] = "Passed"
        return result

    if num_failed > 0:
        result["status"] = "Failed"
        for k, v in failed.items():
            failed[k] = list(v)
        result["details"]["failed"] = failed
        return result

    # Some tests skipped but none failed.
    # If there are also passing tests, treat overall status as Passed
    # (e.g. to_copy skips "same dtype conversion" but other cases pass).
    if num_passed > 0:
        result["status"] = "Passed"
    elif skipped_with_issue:
        result["status"] = "Failed"
    else:
        result["status"] = "Skipped"

    for k, v in skipped.items():
        skipped[k] = list(v)
    result["details"]["skipped"] = skipped
    return result


_PERF_OUTCOME_PRIORITY = {"skipped": 0, "passed": 1, "failed": 2}


def _normalize_perf_key(key):
    """Normalize a benchmark result key for operator matching.

    ``benchmark/conftest.py`` records timing details under the benchmark's
    ``op_name`` but records the pass/fail outcome under the first pytest marker
    mapped back to an operator id. The two spellings can differ from the
    operator id being parsed (``copy_from_and_resize`` vs
    ``underscore_copy_from_and_resize``, ``_linalg_eigvals`` vs
    ``linalg_eigvals``), so strip the ``underscore_`` marker prefix, leading
    underscores and the dot separator before comparing.
    """
    key = key.replace(".", "_")
    while key.startswith("underscore_"):
        key = key[len("underscore_") :]
    return key.lstrip("_")


def _perf_entries_for_op(raw_data, op):
    """Select the benchmark result entries grouped under the requested marker.

    The result file is produced by a single ``-m <marker>`` run, so every entry
    belongs to the requested marker group. Tests selected by that marker can be
    filed under sibling keys (e.g. ``<op>`` plus ``<op>_grad_input``, or
    ``histogram.bin_ct`` / ``histogram.bins_tensor``), so collect every entry
    whose normalized key is ``op`` or starts with ``<op>_``: a failing sibling
    case has to count even when the default case passes.
    """
    normalized_op = _normalize_perf_key(op)
    entries = []
    for key, entry in raw_data.items():
        if not isinstance(entry, dict):
            continue
        normalized_key = _normalize_perf_key(key)
        if normalized_key == normalized_op or normalized_key.startswith(
            normalized_op + "_"
        ):
            entries.append(entry)
    return entries


def parse_perf_data(op, result_file):
    raw_data = {}
    try:
        with result_file.open("r") as f:
            raw_data = json.load(f)
    except (json.JSONDecodeError, ValueError):
        return {
            "status": "Error",
            "reason": f"Invalid JSON in {result_file}",
        }

    entries = _perf_entries_for_op(raw_data, op)
    if not entries:
        return {"status": "NotFound"}

    # Details and outcome may be filed under different key spellings; pick the
    # strongest outcome recorded for this operator.
    outcome = None
    for entry in entries:
        if "result" not in entry:
            continue
        if outcome is None or _PERF_OUTCOME_PRIORITY.get(
            entry.get("result"), -1
        ) > _PERF_OUTCOME_PRIORITY.get(outcome.get("result"), -1):
            outcome = entry

    result = outcome.get("result", "NotFound") if outcome else "NotFound"
    if result in ["failed", "skipped"]:
        return {
            "status": result.title(),
            "reason": outcome.get("reason", "Unknown"),
            "test_case": outcome.get("test_case", "Unknown"),
        }

    bench_res = {}
    records = []
    for entry in entries:
        records.extend(entry.get("details") or [])

    # Collect, deduplicated, every "no baseline match" reason reported by the
    # benchmark layer (op / shape / dtype missing). Only populated when
    # --base-data was passed and some shape failed to match.
    base_miss_reasons = []
    seen_reasons = set()

    for item in records:
        # Older custom benchmarks stored a JSON string per dtype. A bad
        # performance record must not discard the completed accuracy run.
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except json.JSONDecodeError:
                return {"status": "Error", "reason": f"Invalid detail in {result_file}"}
        if not isinstance(item, dict) or "dtype" not in item:
            return {"status": "Error", "reason": f"Missing dtype in {result_file}"}
        dtype = consts.DTYPE_MAP.get(item["dtype"], item["dtype"])
        # An operator may have several sub-tests emitting entries for the same
        # dtype (e.g. histogram.bin_ct and histogram.bins_tensor), so merge
        # per-dtype details instead of letting the last group overwrite.
        bench_entry = bench_res.setdefault(
            dtype, {"result": "Unknown", "details": {}, "speedup": None}
        )
        details = bench_entry["details"]
        for res in item.get("result", []):
            shape = str(res.get("shape_detail", "Unknown")).replace(" ", "")
            details.setdefault(shape, {})
            details[shape]["base"] = res.get("latency_base", 0.0)
            details[shape]["gems"] = res.get("latency", 0.0)
            # Two ratios may be present: "speedup" is the on-machine
            # gems-vs-torch ratio (always computed), "compared_speedup" is the
            # vs-baseline ratio (only when --base-data matched this
            # op/shape/dtype). summary.json reports a single value per shape; how
            # we pick between the two is controlled by CFG.speedup_source:
            #   - "speedup" (default): prefer the on-machine ratio, fall back to
            #     compared_speedup only when speedup is missing.
            #   - "compared_speedup": prefer the vs-baseline ratio, fall back to
            #     the on-machine ratio when compared_speedup is missing.
            # Without --base-data, compared_speedup is always None, so only the
            # on-machine speedup is available regardless of the option.
            # "origin" names the on-machine gems-vs-torch ratio (res["speedup"]);
            # "nv_baseline" names the vs-baseline ratio (res["compared_speedup"],
            # only present when --base-data matched). CFG.speedup_source picks
            # which one to prefer; the other is a fallback. speedup_source below
            # records the source actually used after fallback, so each shape says
            # where its number came from.
            measured = res.get("speedup", 0.0)
            compared = res.get("compared_speedup", None)
            if getattr(CFG, "speedup_source", "origin") == "nv_baseline":
                if compared is not None:
                    speedup, used = compared, "nv_baseline"
                else:
                    speedup, used = measured, "origin"
            else:
                if measured is not None:
                    speedup, used = measured, "origin"
                else:
                    speedup, used = compared, "nv_baseline"
            # Latency-only records (no reference implementation on this
            # machine) carry speedup=None. Keep the None per shape and leave it
            # out of the mean instead of counting it as 0; its source is unknown.
            if speedup is None:
                used = None
            details[shape]["speedup"] = speedup
            details[shape]["speedup_source"] = used
            miss = res.get("base_miss_reason", None)
            if miss:
                details[shape]["base_miss_reason"] = miss
                if miss not in seen_reasons:
                    seen_reasons.add(miss)
                    base_miss_reasons.append(miss)

    for bench_entry in bench_res.values():
        # Average the final merged shape rows so a row overwritten by a later
        # measurement of the same shape is not counted twice.
        speedups = [
            row["speedup"]
            for row in bench_entry["details"].values()
            if isinstance(row.get("speedup"), (int, float))
        ]
        if speedups:
            bench_entry["result"] = "OK"
            bench_entry["speedup"] = sum(speedups) / len(speedups)
        elif bench_entry["details"]:
            # Only latency was measured (no valid speedup for any shape):
            # report Unknown with the latency details and no speedup.
            bench_entry["result"] = "Unknown"
            bench_entry["speedup"] = None
        else:
            bench_entry["result"] = "Unknown"
            bench_entry["details"] = {}
            bench_entry["speedup"] = 0

    record = {
        "status": result.title(),
        "data": bench_res,
        "test_case": outcome.get("test_case", "Unknown") if outcome else "Unknown",
    }
    if base_miss_reasons:
        record["base_miss_reasons"] = base_miss_reasons
    return record


def op_marker(op):
    """Return the pytest marker name for an operator id.

    Operators whose id starts with an underscore (e.g. ``_stack``) cannot use
    that id verbatim as a pytest marker, because ``pytest.mark._stack`` is
    rejected by ``pytest.mark``'s attribute access. The convention is:

      1. Strip the leading underscore(s): ``_stack`` -> ``stack``.
      2. If the stripped name collides with an existing operator id (e.g. the
         distinct ``stack`` operator), prefix it with ``underscore_`` instead:
         ``_stack`` -> ``underscore_stack``.

    Non-underscore operator ids are returned unchanged. This mirrors the markers
    declared in the test files and enforced by
    ``tools/ci_checks/check_operator_markers.py``.
    """
    if not op.startswith("_"):
        return op
    stripped = op.lstrip("_")
    if stripped in CFG.all_op_ids:
        return f"underscore_{stripped}"
    return stripped


def _target_files(file_map, marker, rel_dir):
    """Return pytest file args for ``marker`` relative to the run cwd.

    ``file_map`` maps marker -> absolute-ish paths (relative to the repo root,
    e.g. ``tests/test_add.py``). ``rel_dir`` is the directory pytest is invoked
    from (``tests`` or ``benchmark``). Returns an empty list when the marker has
    no recorded file, so callers fall back to a full-suite ``-m`` selection.
    """
    files = file_map.get(marker) if file_map else None
    if not files:
        return []
    out = set()
    for f in files:
        try:
            out.add(os.path.relpath(f, rel_dir))
        except ValueError:
            out.add(f)
    return sorted(out)


def run_accuracy_q(gpu_id, op):
    """Run accuracy test for one op. Returns result dict."""
    env = get_env(str(gpu_id))

    marker = op_marker(op)
    # Restrict collection to just the files that declare this marker. Otherwise
    # every op re-collects the whole suite (~200k items, ~60s per subprocess).
    targets = _target_files(getattr(CFG, "accuracy_files", {}), marker, "tests")
    files_arg = (" " + " ".join(shlex.quote(t) for t in targets)) if targets else ""
    base = f'pytest{files_arg} -m "{marker}" --record json --output accuracy_{op}.json'
    if op not in CFG.skip_cpu_tests:
        base += " --ref cpu"
    if CFG.quick:
        base += " --quick"
    cmd = base + " --continue-on-collection-errors -vs"

    accuracy_dir = ROOT.joinpath("tests")
    result_file = accuracy_dir / f"accuracy_{op}.json"
    if result_file.exists():
        result_file.unlink()

    op_dir = CFG.output_dir.joinpath(op)
    ensure_dir(op_dir)
    dur = time.time()
    code = run_cmd(op, cmd, cwd=accuracy_dir, env=env, flavor="accuracy")
    dur = time.time() - dur

    if code == TIMEOUT:
        return {
            "status": "Timeout",
            "exit_code": TIMEOUT,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 0,
            "duration": dur,
        }

    if not result_file.exists():
        return {
            "status": "Error",
            "exit_code": code,
            "total": 0,
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 1,
            "duration": dur,
            "data_file": None,
        }

    op_dir = CFG.output_dir.joinpath(op)
    dest = op_dir / "accuracy_result.json"
    shutil.move(result_file, str(dest))
    result_file = dest

    result = parse_accuracy_data(result_file)
    result["exit_code"] = code
    result["duration"] = dur
    result["data_file"] = str(result_file.relative_to(CFG.output_dir))
    return result


def run_benchmark_q(gpu_id, op):
    """Run benchmark for one op. Returns result dict."""
    env = get_env(str(gpu_id))

    benchmark_dir = ROOT / "benchmark"
    result_file = benchmark_dir / f"benchmark_{op}.json"
    if result_file.exists():
        result_file.unlink()

    op_dir = CFG.output_dir.joinpath(op)
    ensure_dir(op_dir)

    dur = time.time()
    marker = op_marker(op)
    # Restrict collection to just the files that declare this marker (see
    # run_accuracy_q). Falls back to full-suite selection when unknown.
    targets = _target_files(getattr(CFG, "benchmark_files", {}), marker, "benchmark")
    files_arg = (" " + " ".join(shlex.quote(t) for t in targets)) if targets else ""
    cmd = (
        f"pytest{files_arg} -m \"{marker}\" --level core --record json "
        f"--output benchmark_{op}.json --continue-on-collection-errors"
    )
    if getattr(CFG, "base_data", None):
        # Use "--base-data=<path>" (with '=') rather than a space-separated
        # value. pytest resolves rootdir BEFORE conftest registers this option,
        # so a space-separated absolute path (e.g. one living outside the repo)
        # is mistaken for a positional test path, dragging rootdir to that
        # path's directory. Then pytest.ini is not found and every custom option
        # (--level/--record/--base-data) becomes "unrecognized". Gluing the
        # value with '=' keeps it a single '--'-prefixed token that early
        # parsing ignores, so rootdir stays inside the repo.
        cmd += f" --base-data={shlex.quote(CFG.base_data)}"
    code = run_cmd(op, cmd, cwd=benchmark_dir, env=env, flavor="performance")
    dur = time.time() - dur

    if code == TIMEOUT:
        return {
            "status": "Timeout",
            "exit_code": TIMEOUT,
            "duration": dur,
            "data": {},
        }

    if not result_file.exists():
        return {
            "status": "NotFound",
            "duration": dur,
            "exit_code": code,
            "data": {},
        }

    dest = op_dir / "performance_result.json"
    shutil.move(result_file, str(dest))
    result_file = dest

    record = {
        "duration": dur,
        "exit_code": code,
        "data_file": str(result_file.relative_to(CFG.output_dir)),
        "data": {},
    }
    record.update(parse_perf_data(op, result_file))
    return record


def worker_proc(gpu_id, work_queue, display_queue):
    # Redirect stdout/stderr to /dev/null to avoid file handle issues in subprocesses.
    # Open file handles in forked processes can cause deadlocks.
    sys.stdout = open(os.devnull, "w")
    sys.stderr = open(os.devnull, "w")

    notfound_result = {
        "status": "NotFound",
        "exit_code": 0,
        "total": 0,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "duration": 0,
    }

    worker_result = {}
    # try/finally ensures the exit signal is always sent, even if the worker
    # crashes midway. Without this, display_loop would wait forever for a signal
    # that never arrives, causing the entire test run to hang indefinitely.
    try:
        while True:
            try:
                op = work_queue.get_nowait()
            except queue_module.Empty:
                break
            op = op.strip()
            if not op:
                continue

            op_dir = CFG.output_dir.joinpath(op)
            ensure_dir(op_dir)

            # Wrap per-op execution in try/except to prevent one bad op from
            # crashing the entire worker and orphaning remaining ops in the queue.
            # This allows the worker to continue processing other ops even if one fails.
            try:
                if op in CFG.accuracy_marks:
                    display_queue.put(("start", gpu_id, "accuracy", op))
                    acc = run_accuracy_q(gpu_id, op)
                    display_queue.put(
                        (
                            "done",
                            gpu_id,
                            "accuracy",
                            op,
                            acc.get("status", "Error"),
                            acc.get("duration", 0),
                        )
                    )
                else:
                    acc = notfound_result
                    display_queue.put(("done", gpu_id, "accuracy", op, "NotFound", 0))

                if op in CFG.benchmark_marks:
                    display_queue.put(("start", gpu_id, "benchmark", op))
                    perf = run_benchmark_q(gpu_id, op)
                    display_queue.put(
                        (
                            "done",
                            gpu_id,
                            "benchmark",
                            op,
                            perf.get("status", "Error"),
                            perf.get("duration", 0),
                        )
                    )
                else:
                    perf = {
                        "status": "NotFound",
                        "exit_code": 0,
                        "duration": 0,
                        "data": {},
                    }
                    display_queue.put(("done", gpu_id, "benchmark", op, "NotFound", 0))

                customized_ops = [
                    o[0] for o in flag_gems.runtime.backend.get_customized_ops()
                ]
                result = {
                    "customized": op in customized_ops,
                    "accuracy": acc,
                    "performance": perf,
                }
                worker_result.setdefault(op, result)

                json_path = CFG.output_dir.joinpath(f"summary{gpu_id}.json")
                tmp_path = json_path.with_suffix(".tmp")
                with open(tmp_path, "w") as f:
                    json.dump(worker_result, f, indent=2)
                os.replace(tmp_path, json_path)

            except Exception:
                # Mark op as Error and continue with next op
                display_queue.put(("done", gpu_id, "accuracy", op, "Error", 0))
                display_queue.put(("done", gpu_id, "benchmark", op, "Error", 0))

    finally:
        # Always send exit signal, even if worker crashes midway.
        # This is critical: display_loop waits for exactly N exit signals (one per worker).
        # If any worker dies without sending this signal, the main loop hangs forever.
        display_queue.put(("exit", gpu_id))


def display_loop(queue, display, workers):
    """Main progress display loop.

    Args:
        queue: Message queue from workers
        display: LiveDisplay instance
        workers: List of Process objects (not count), used to detect dead workers

    This loop waits for "exit" signals from all workers. To prevent infinite hangs
    when a worker crashes without sending its signal, we use Process.is_alive() checks
    during queue timeouts to detect dead workers and break the loop gracefully.
    """
    # Track which workers have exited (by their Process object id)
    exited = set()
    # Build a map from gpu_id to Process for liveness checks
    gpu_to_proc = {getattr(p, "_gpu_id", None): p for p in workers}

    tests_done = 0
    per_gpu_done = {gid: 0 for gid in display.gpu_ids}

    while len(exited) < len(workers):
        try:
            msg = queue.get(timeout=1)
        except Exception:
            # Timeout: check if any worker died without sending "exit".
            # This handles hard crashes (OOM-kill, segfault, etc.) where the
            # worker's finally block never executes.
            for p in workers:
                if p not in exited and not p.is_alive():
                    gpu_id = getattr(p, "_gpu_id", "?")
                    n = per_gpu_done.get(gpu_id, 0)
                    display.log(
                        f"{RED}[ERROR]{NC} worker pid={p.pid} (GPU {gpu_id}) "
                        f"died without exit signal, exitcode={p.exitcode}"
                    )
                    display.update_gpu(
                        gpu_id,
                        f"{RED}[GPU {gpu_id:2d}] DIED ({n} ops, code={p.exitcode}){NC}",
                    )
                    exited.add(p)
            continue

        kind = msg[0]

        if kind == "exit":
            gpu_id = msg[1]
            n = per_gpu_done.get(gpu_id, 0)
            display.update_gpu(gpu_id, f"{DIM}[GPU {gpu_id:2d}] done ({n} ops){NC}")
            # Mark the corresponding Process as exited
            proc = gpu_to_proc.get(gpu_id)
            if proc:
                exited.add(proc)
            else:
                # Fallback: if we can't map gpu_id to proc, just count it
                # (shouldn't happen with proper setup, but defensive)
                exited.add(gpu_id)

        elif kind == "start":
            _, gpu_id, phase, op = msg
            label = "accuracy " if phase == "accuracy" else "benchmark"
            op_display = (
                op
                if len(op) <= display.op_width
                else op[: display.op_width - 3] + "..."
            )
            op_col = op_display.ljust(display.op_width)
            n = per_gpu_done.get(gpu_id, 0)
            if IS_TTY:
                display.update_gpu(
                    gpu_id,
                    f"[GPU {gpu_id:2d}] ({n:>3} done)  {label} {op_col}",
                )
            else:
                ts = datetime.datetime.now().strftime("%H:%M:%S")
                display.log(f"[INFO] [{ts}][GPU {gpu_id:2d}]" f" {label} {op_col} ...")

        elif kind == "done":
            _, gpu_id, phase, op, status, dur = msg
            ts = datetime.datetime.now().strftime("%H:%M:%S")
            label = "accuracy " if phase == "accuracy" else "benchmark"
            op_display = (
                op
                if len(op) <= display.op_width
                else op[: display.op_width - 3] + "..."
            )
            op_col = op_display.ljust(display.op_width)
            status_str = _format_status(status, dur)
            log_line = (
                f"{GREEN}[INFO]{NC} [{ts}][GPU {gpu_id:2d}]"
                f" {label} {op_col} {status_str}"
            )

            tests_done += 1
            if phase == "benchmark":
                per_gpu_done[gpu_id] = per_gpu_done.get(gpu_id, 0) + 1

            ops_done = tests_done // 2
            total_ops = display.op_count
            pct = ops_done * 100 // total_ops
            if not IS_TTY:
                total_w = len(str(total_ops))
                log_line += f"  ({pct:>3}% {ops_done:>{total_w}}/{total_ops} ops)"

            # Update progress state BEFORE log so the footer is drawn once
            # with the correct progress value.
            display.footer[0] = display._fmt_progress(tests_done)
            display.log(log_line)


def cleanup_intermediate_files():
    patterns = [
        (ROOT / "tests", "accuracy_*.json"),
        (ROOT / "benchmark", "benchmark_*.json"),
    ]
    for directory, pattern in patterns:
        for f in directory.glob(pattern):
            try:
                f.unlink()
            except OSError:
                pass

    if hasattr(CFG, "output_dir"):
        for f in CFG.output_dir.glob("summary*.tmp"):
            try:
                f.unlink()
            except OSError:
                pass


def terminate_workers():
    for p in WORKER_PROCESSES:
        if p.is_alive():
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
            except (OSError, ProcessLookupError):
                pass
    for p in WORKER_PROCESSES:
        p.join(timeout=5)
        if p.is_alive():
            p.kill()


def handle_interrupt(signum, frame):
    global INTERRUPTED
    if INTERRUPTED:
        return
    INTERRUPTED = True
    if IS_TTY:
        sys.stdout.write("\n")
    pwarn("Interrupted. Cleaning up ...")
    terminate_workers()
    cleanup_intermediate_files()
    pwarn("Cleanup done.")
    sys.exit(1)


def get_ops_to_test():
    op_catalog = get_ops_from_inventory()
    skip_cpu_tests = []
    for op in op_catalog:
        labels = op.get("labels", [])
        if "NoCPU" in labels:
            skip_cpu_tests.append(op["id"])
    CFG.skip_cpu_tests = skip_cpu_tests
    CFG.all_op_ids = {op["id"] for op in op_catalog}

    if OPTS.ops:
        ops = []
        for op in OPTS.ops.split(","):
            ops.append(op.strip())
        return ops

    if OPTS.op_list_file:
        lines = []
        try:
            with open(OPTS.op_list_file, "r") as f:
                lines = f.readlines()
        except Exception as e:
            perror(f"Failed reading the specified op list file: {e}")
            return []

        ops = []
        for ln in lines:
            ln = ln.strip()
            if ln.startswith("#"):
                continue
            ops.append(ln)
        return ops

    effective_stages = []
    for s in OPTS.stages.split(","):
        stage = s.strip()
        if stage not in ["alpha", "beta", "stable", "all", "removed"]:
            pwarn(f"ignoring unsupported stage name '{s}'...")
            continue
        if stage == "all":
            effective_stages = ["alpha", "beta", "stable"]
            break
        effective_stages.append(stage)

    if not effective_stages:
        effective_stages = ["stable"]

    ops = []
    for op in op_catalog:
        stages = op.get("stages", [])
        if len(stages) == 0:
            continue
        stage = next(iter(stages[-1].keys()), None)
        if stage not in effective_stages:
            continue
        if OPTS.start is not None and op["id"] < OPTS.start:
            continue
        ops.append(op["id"])

    return ops


def _parse_marks_file(marks_file):
    """Parse a --collect-marks YAML report.

    Returns ``(marks, mark_to_files)`` where ``marks`` is the set of all
    operator markers and ``mark_to_files`` maps each marker to the set of test
    files (paths relative to the repo root) that declare it. The file mapping
    lets each operator run be restricted to just the files that contain its
    marker, instead of re-collecting the entire test suite (~200k items, ~60s)
    for every single operator.
    """
    marks = set()
    mark_to_files = {}
    try:
        with open(marks_file, "r") as f:
            data = yaml.safe_load(f)
        if data:
            for item in data:
                fpath = item.get("file")
                for mark in item.get("marks", []):
                    marks.add(mark)
                    if fpath:
                        mark_to_files.setdefault(mark, set()).add(fpath)
    except Exception as e:
        pwarn(f"Failed to read or parse marks file {marks_file}: {e}")
    return marks, mark_to_files


def collect_marks(ops):
    if len(ops) <= 10:
        pinfo(f"Only {len(ops)} operators requested, skipping mark collection")
        return set(ops), set(ops), {}, {}

    accuracy_marks = set()
    benchmark_marks = set()
    accuracy_files = {}
    benchmark_files = {}

    with tempfile.TemporaryDirectory() as tmpdir:
        acc_file = os.path.join(tmpdir, "accuracy_marks.yaml")
        bench_file = os.path.join(tmpdir, "benchmark_marks.yaml")

        pinfo("Collecting accuracy test marks ...")
        subprocess.call(
            [
                "pytest",
                f"--collect-marks={acc_file}",
                "--continue-on-collection-errors",
                "tests/",
            ],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(acc_file):
            accuracy_marks, accuracy_files = _parse_marks_file(acc_file)
            if accuracy_marks:
                pinfo(f"Found accuracy tests for {len(accuracy_marks)} operators")
            else:
                pwarn("Marks file empty, falling back to all ops for accuracy")
                accuracy_marks = set(ops)
        else:
            pwarn(
                "Failed to collect accuracy marks, all ops will be tested for accuracy"
            )
            accuracy_marks = set(ops)

        pinfo("Collecting benchmark marks ...")
        subprocess.call(
            [
                "pytest",
                f"--collect-marks={bench_file}",
                "--continue-on-collection-errors",
                "benchmark/",
            ],
            cwd=str(ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if os.path.exists(bench_file):
            benchmark_marks, benchmark_files = _parse_marks_file(bench_file)
            if benchmark_marks:
                pinfo(f"Found benchmark tests for {len(benchmark_marks)} operators")
            else:
                pwarn("Marks file empty, falling back to all ops for benchmark")
                benchmark_marks = set(ops)
        else:
            pwarn("Failed to collect benchmark marks, all ops will be benchmarked")
            benchmark_marks = set(ops)

    # Ensure all requested ops are included even if mark collection missed them
    accuracy_marks.update(ops)
    benchmark_marks.update(ops)
    return accuracy_marks, benchmark_marks, accuracy_files, benchmark_files


def main():
    global OPTS

    signal.signal(signal.SIGINT, handle_interrupt)
    signal.signal(signal.SIGTERM, handle_interrupt)

    parser = argparse.ArgumentParser(
        description=(
            "FlagGems operator accuracy & performance automated test scheduler.\n"
            "Supports multi-GPU parallel scheduling: each GPU has a worker process\n"
            "that sequentially runs pytest accuracy tests and benchmark tests.\n"
            "Operator list defaults to conf/operators.yaml, filtered by --stages."
        ),
        epilog=(
            "Examples:\n"
            "  python run_tests.py --gpus 0,1,2,3 --dump-output\n"
            '  python run_tests.py --ops "add,softmax,multinomial" --gpus 0\n'
            "  python run_tests.py --op-list-file my_ops.txt --gpus all\n"
            '  python run_tests.py --start mul --stages "stable,beta" --gpus 0,1\n'
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--ops",
        required=False,
        metavar="OPS",
        help=(
            "Comma-separated operator ID list. Directly specify operators to test, "
            "bypassing operators.yaml stage filtering. "
            'Example: --ops "add,mul,softmax"'
        ),
    )
    parser.add_argument(
        "--op-list-file",
        required=False,
        metavar="FILE",
        help=(
            "Read operator list from file, one ID per line (# = comment). "
            "Priority: --ops > --op-list-file > --stages"
        ),
    )
    parser.add_argument(
        "--start",
        required=False,
        metavar="OP_ID",
        help=(
            "Start from this operator ID; only test operators with "
            "lexicographic order >= this ID. Useful for resuming."
        ),
    )
    parser.add_argument(
        "--gpus",
        default="0",
        metavar="GPUS",
        help=(
            'Comma-separated GPU ID list, or "all" for all detected GPUs. '
            'Default: "0" (single GPU). Example: --gpus "0,1,2,3"'
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        metavar="DIR",
        help=(
            "Test results output directory (relative or absolute path). "
            "Default: logs_results_YYYYMMDD_HHMM"
        ),
    )
    parser.add_argument(
        "--stages",
        required=False,
        default="stable",
        metavar="STAGES",
        help=(
            "Comma-separated operator stage filter. "
            "Options: alpha, beta, stable, all, removed. "
            'Default: "stable". Example: --stages "stable,beta"'
        ),
    )
    parser.add_argument(
        "--dump-output",
        action="store_true",
        default=False,
        help="Save each test's stdout/stderr to log files (default: discard)",
    )
    parser.add_argument(
        "--base-data",
        required=False,
        default=None,
        metavar="FILE",
        help=(
            "Path to an NVIDIA baseline JSON (e.g. op_perf_baseline.json). "
            "When provided, benchmarks show an extra 'vs Base' column. "
            "If omitted, behavior is unchanged."
        ),
    )
    parser.add_argument(
        "--speedup-source",
        choices=["origin", "nv_baseline"],
        default="origin",
        help=(
            "Which ratio summary.json reports per shape when --base-data is set. "
            "'origin' (default): prefer the on-machine gems-vs-torch speedup and "
            "fall back to the vs-baseline ratio only when the on-machine one is "
            "absent. 'nv_baseline': prefer the vs-baseline ratio and fall back to "
            "the on-machine speedup. Without --base-data only the on-machine ratio "
            "exists, so this option has no effect. Each shape's "
            "'speedup_source' field records the source actually used."
        ),
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        default=False,
        help="Run tests in quick mode (reduced parameter combinations for faster testing)",
    )
    parser.add_argument(
        "--color",
        choices=["auto", "always", "never"],
        default="auto",
        help="ANSI color output mode: auto (TTY only), always, never. Default: auto",
    )
    OPTS = parser.parse_args()
    CFG.dump_output = OPTS.dump_output
    CFG.quick = OPTS.quick
    CFG.start = OPTS.start
    CFG.base_data = resolve_base_data_path(OPTS.base_data)
    CFG.speedup_source = OPTS.speedup_source

    # Apply color mode (IS_TTY controls cursor-based footer, USE_COLORS controls ANSI colors)
    global USE_COLORS, RED, GREEN, YELLOW, CYAN, DIM, NC
    if OPTS.color == "always":
        USE_COLORS = True
        RED, GREEN, YELLOW, CYAN, DIM, NC = (
            "\033[31m",
            "\033[32m",
            "\033[93m",
            "\033[36m",
            "\033[2m",
            "\033[0m",
        )
    elif OPTS.color == "never":
        USE_COLORS = False
        RED = GREEN = YELLOW = CYAN = DIM = NC = ""

    # ---- Record the start time of the whole test run ----
    # Kept as a datetime object so the total elapsed time can be computed
    # once all accuracy/benchmark tests finish.
    test_start_time = datetime.datetime.now()
    pinfo(f"Test started at ... {test_start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    probe_env()

    ops = get_ops_to_test()
    op_count = len(ops)
    if op_count == 0:
        pwarn("No operators to test. Please specify at lease one operator.")
        sys.exit(1)
    pinfo(f"Testing {op_count} operators ...")

    (
        CFG.accuracy_marks,
        CFG.benchmark_marks,
        CFG.accuracy_files,
        CFG.benchmark_files,
    ) = collect_marks(ops)

    CFG.ops = ops

    if OPTS.output_dir is None:
        output_dir = Path(
            f"logs_results_{datetime.datetime.now().strftime('%Y%m%d_%H%M')}"
        )
    else:
        output_dir = Path(OPTS.output_dir)
    ensure_dir(output_dir)
    CFG.output_dir = output_dir

    if OPTS.gpus.strip().lower() == "all":
        dev_count = ENV_INFO.get("torch", {}).get("device_count", 0)
        if dev_count == 0:
            perror("--gpus all specified but no devices detected.")
            sys.exit(1)
        gpu_ids = list(range(dev_count))
    else:
        gpu_list = OPTS.gpus.strip().split(",")
        if len(gpu_list) == 0:
            pwarn("Empty GPU list specified.")
            sys.exit(1)
        gpu_ids = [int(x) for x in gpu_list if x.strip()]
    gpu_count = len(gpu_ids)

    # Don't spawn more workers than there are ops to test
    if gpu_count > op_count:
        gpu_ids = gpu_ids[:op_count]
        gpu_count = op_count

    op_width = min(max(len(op) for op in ops), 40) if ops else 20

    work_queue = Queue()
    for op in ops:
        work_queue.put(op)

    display_queue = Queue()
    display = LiveDisplay(gpu_ids, op_count, op_width=op_width)

    for gpu in gpu_ids:
        p = Process(target=worker_proc, args=(gpu, work_queue, display_queue))
        p._gpu_id = gpu  # Attach gpu_id for display_loop to identify dead workers
        p.start()
        WORKER_PROCESSES.append(p)

    display.init()
    display_loop(
        display_queue, display, WORKER_PROCESSES
    )  # Pass process list, not count

    for p in WORKER_PROCESSES:
        p.join()

    display.finish()

    # ---- Record the end time of the whole test run ----
    # Replaces the old `timestamp`; the run's end time is stored directly as
    # `end_time` in summary.json and reused for the elapsed-time calculation.
    test_end_time = datetime.datetime.now()

    # Total wall-clock time the whole run took (start -> end).
    total_duration = round((test_end_time - test_start_time).total_seconds(), 2)
    total_duration_str = str(datetime.timedelta(seconds=int(total_duration)))

    op_data = {}
    for gpu_id in gpu_ids:
        gpu_file = CFG.output_dir.joinpath(f"summary{gpu_id}.json")
        if not gpu_file.exists():
            perror(f"GPU {gpu_id} failed to produce a summary, recovery needed.")
            continue
        with gpu_file.open("r") as f:
            try:
                result = json.load(f)
            except (json.JSONDecodeError, ValueError):
                perror(f"GPU {gpu_id} summary is invalid JSON, skipping.")
                continue
            op_data.update(result)

    final_data = {
        "timestamp": test_end_time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_duration": total_duration_str,
        "env": ENV_INFO,
        "result": op_data,
    }

    json_path = CFG.output_dir.joinpath("summary.json")
    with json_path.open("w") as f:
        json.dump(final_data, f, indent=2)

    cleanup_intermediate_files()
    pinfo(f"Total elapsed time ... {total_duration_str} ({total_duration}s)")
    pinfo("Test completed.")


if __name__ == "__main__":
    main()
