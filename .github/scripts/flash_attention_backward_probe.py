# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import faulthandler
import inspect
import json
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from threading import Thread

OP = "scaled_dot_product_cudnn_attention_backward"
TEST = "tests/test_flash_attention_backward.py"
BENCH = "benchmark/test_flash_attention_backward.py"
CASE = f"{TEST}::test_{OP}[dtype0-False-False-True-64-2-4-512-512]"
OUT = Path(os.environ["OUT"])


def verify():
    faulthandler.dump_traceback_later(90, repeat=True)
    print("Importing torch and triton", flush=True)
    import torch
    import triton

    print(torch.__version__, metadata.version("torch"), triton.__file__, flush=True)
    print("Initializing CoreX", flush=True)
    torch.cuda.init()
    print("Device", torch.cuda.get_device_name(0), flush=True)
    assert torch.cuda.device_count() == 1
    for dtype in (torch.float32, torch.float64):
        print("Allocating", dtype, flush=True)
        sample = torch.empty(4, 4, dtype=dtype, device="cuda")
        torch.cuda.synchronize()
        print("Generating random values", dtype, flush=True)
        sample.normal_()
        torch.cuda.synchronize()
        print("Completed", dtype, flush=True)
    print("Importing flag_gems", flush=True)
    import flag_gems as fg

    print("Imported", fg.__file__, "checking device and registration", flush=True)
    env = dict(
        sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        device=torch.cuda.get_device_name(0),
        triton=triton.__version__,
        compiler=triton.__file__,
        flagtree=metadata.version("flagtree"),
        torch=metadata.version("torch"),
        torch_runtime=torch.__version__,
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


def stream(pipe, path, console):
    with path.open("w") as saved:
        for line in pipe:
            saved.write(line)
            saved.flush()
            print(line, end="", file=console, flush=True)


def run(name, args, seconds):
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    result = folder / "result.json"
    cmd = [
        "timeout",
        "-k",
        "30s",
        str(seconds),
        sys.executable,
        "-u",
        "-X",
        "faulthandler",
        "-m",
        "pytest",
        "-o",
        "faulthandler_timeout=180",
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
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env=env,
    ) as proc:
        readers = [
            Thread(target=stream, args=(proc.stdout, folder / "stdout", sys.stdout)),
            Thread(target=stream, args=(proc.stderr, folder / "stderr", sys.stderr)),
        ]
        for th in readers:
            th.start()
        while True:
            try:
                rc = proc.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                print(
                    name, "elapsed seconds", int(time.monotonic() - start), flush=True
                )
        for th in readers:
            th.join()
    summary = dict(rc=rc, seconds=time.monotonic() - start, command=cmd)
    print(summary)
    (folder / "status.json").write_text(json.dumps(summary, indent=2))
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
    # Match backend-test.yaml, where the container exposes only /dev/iluvatar0.
    for variable in ("CUDA_VISIBLE_DEVICES", "ILUVATAR_VISIBLE_DEVICES"):
        os.environ.pop(variable, None)
    stage = sys.argv[1]
    if stage == "verify":
        verify()
    else:
        args, seconds = {
            "repro": ([CASE], 1800),
            "operator": ([TEST, "-m", OP], 1800),
            "core": ([BENCH, "-m", OP, "--level", "core"], 1800),
            "full": ([TEST], 3600),
            "full-core": ([BENCH, "--level", "core"], 3600),
        }[stage]
        run(stage, args, seconds)
