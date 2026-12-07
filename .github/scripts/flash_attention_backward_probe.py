# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import inspect
import json
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import torch
import triton

import flag_gems as fg

OP = "scaled_dot_product_cudnn_attention_backward"
TEST = "tests/test_flash_attention_backward.py"
BENCH = "benchmark/test_flash_attention_backward.py"
CASE = f"{TEST}::test_{OP}[dtype0-False-False-True-64-2-4-512-512]"
OUT = Path(os.environ["OUT"])


def verify():
    env = dict(
        sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        device=torch.cuda.get_device_name(0),
        triton=triton.__version__,
        compiler=triton.__file__,
        flagtree=metadata.version("flagtree"),
        torch=torch.__version__,
        vendor=fg.vendor_name,
        module=fg.__file__,
        route=inspect.getfile(getattr(fg, OP)),
        python=sys.version,
    )
    print(json.dumps(env))
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    assert env["sha"] == os.environ["CANDIDATE"]
    assert env["vendor"] == "iluvatar" and "BI-V150" in env["device"]
    assert env["flagtree"] == "0.7.0+iluvatar3.6" and "corex.4.5" in env["torch"]
    pkg = Path.cwd() / "src/flag_gems"
    assert Path(fg.__file__).resolve() == pkg / "__init__.py"
    assert (
        Path(env["route"]).resolve()
        == pkg / "runtime/backend/_iluvatar/ops/flash_attention_backward.py"
    )


def run(name, args, seconds):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    result = folder / "result.json"
    cmd = [
        "timeout",
        str(seconds),
        sys.executable,
        "-m",
        "pytest",
        "-sv",
        "--tb=long",
        "--maxfail=0",
        "--record",
        "json",
        "--output",
        str(result),
        *args,
    ]
    print(cmd)
    env = dict(os.environ)
    for key in ("TRITON_CACHE_DIR", "FLAGGEMS_CACHE_DIR", "TORCH_EXTENSIONS_DIR"):
        env[key] = str(Path(env["RUNNER_TEMP"]) / env["GITHUB_RUN_ID"] / name / key)
    start = time.monotonic()
    with (folder / "stdout").open("w") as out, (folder / "stderr").open("w") as err:
        rc = subprocess.run(cmd, stdout=out, stderr=err, env=env).returncode
    summary = dict(rc=rc, seconds=time.monotonic() - start, command=cmd)
    print(summary)
    (folder / "status.json").write_text(json.dumps(summary, indent=2))
    for f in ("stdout", "stderr"):
        lines = (folder / f).read_text(errors="replace").splitlines()
        print("\n".join(lines[-12:]))
    if rc:
        sys.exit(rc)
    data = json.loads(result.read_text())
    if name in ("repro", "operator", "full"):
        assert data[CASE]["result"] == "passed"
        if name == "operator":
            assert len(data) == 192 and all(
                k.startswith(f"{TEST}::test_{OP}[") for k in data
            )
        if name == "full":
            assert len(data) == 952
    else:
        assert data[OP]["details"]


if __name__ == "__main__":
    verify()
    if sys.argv[1] == "operator":
        run("repro", [CASE], 1800)
        run("operator", [TEST, "-m", OP], 1800)
        run("core", [BENCH, "-m", OP, "--level", "core"], 1800)
    else:
        assert sys.argv[1] == "files"
        run("full", [TEST], 3600)
        run("full-core", [BENCH, "--level", "core"], 3600)
