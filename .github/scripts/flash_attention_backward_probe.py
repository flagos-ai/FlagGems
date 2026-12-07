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

OP = "scaled_dot_product_efficient_attention_backward"
TEST = "tests/test_flash_attention_backward.py"
BENCH = "benchmark/test_flash_attention_backward.py"
CASES = [
    f"{TEST}::test_{OP}[dtype0-grad_input_mask{mask}-False-{causal}-64-2-4-512-512]"
    for mask, causal in [(0, True), (3, False), (4, False)]
]
OUT = Path(os.environ["OUT"])


def verify():
    faulthandler.dump_traceback_later(90, repeat=True)
    print("Importing torch and triton", flush=True)
    import torch
    import triton

    print(torch.__version__, metadata.version("torch"), triton.__file__, flush=True)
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
        route=inspect.getfile(fg.flash_attention_backward),
        cudnn=inspect.getfile(fg.scaled_dot_product_cudnn_attention_backward),
        efficient=inspect.getfile(getattr(fg, OP)),
        python=sys.version,
    )
    print(json.dumps(env))
    (OUT / "environment.json").write_text(json.dumps(env, indent=2))
    assert env["sha"] == os.environ["CANDIDATE"]
    assert env["vendor"] == "iluvatar" and "BI-V150" in env["device"]
    assert env["flagtree"] == "0.7.0+iluvatar3.6" and "corex.4.5" in env["torch"]
    pkg = Path.cwd() / "src/flag_gems"
    assert env["route"] == env["cudnn"]
    assert Path(env["efficient"]).resolve() == pkg / "ops/flash_attention_backward.py"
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
        "-c",
        "import faulthandler, runpy; faulthandler.dump_traceback_later(120, repeat=True); "
        "runpy.run_module('pytest', run_name='__main__')",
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
    if name == "full":
        assert len(data) == 952
        assert all(data[key]["result"] == "passed" for key in CASES)
        flash = [
            v
            for k, v in data.items()
            if k.startswith(f"{TEST}::test_flash_attention_backward")
        ]
        assert len(flash) == 168 and sum(v["result"] == "passed" for v in flash) >= 156
    else:
        assert set(data) == {"flash_attention_backward"}
        groups = data["flash_attention_backward"]["details"]
        assert groups and all(g["level"] == "core" for g in groups)
        measured = [
            r for g in groups for r in g["result"] if (r.get("latency") or 0) > 0
        ]
        print("flash_attention_backward timed rows", len(measured))
        assert len(measured) == 88


if __name__ == "__main__":
    stage = sys.argv[1]
    subprocess.run(["git", "diff", "--exit-code", "HEAD"], check=True)
    if stage == "verify":
        verify()
    else:
        args, seconds = {
            "full": ([TEST], 3600),
            "core": (
                [BENCH, "-m", "flash_attention_backward", "--level", "core"],
                1800,
            ),
        }[stage]
        run(stage, args, seconds)
