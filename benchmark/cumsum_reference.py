"""Measure the separate FlagGems master prefix scan against eager PyTorch."""

import argparse
import hashlib
import importlib.util
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

from pointwise_examples import DTYPES, MASTER, SIZES
from pointwise_paper import checked_latency, compiler_evidence, git_state, timer_for, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-repo", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    upstream_path = "src/flag_gems/ops/cumsum.py"
    source = subprocess.check_output(["git", "-C", str(args.upstream_repo),
                                      "show", f"{MASTER}:{upstream_path}"])

    import triton

    compiler = compiler_evidence(triton, "nvidia")

    import flag_gems
    import torch
    from flag_gems import utils
    from flag_gems.runtime import torch_device_fn

    if flag_gems.vendor_name != "nvidia" or not torch_device_fn.is_available():
        parser.error("this reference uses NVIDIA's master scan and upstream Triton")
    time, timing = timer_for(torch_device_fn, SimpleNamespace(warmup=25, samples=101))
    utils.get_device_properties = torch_device_fn.get_device_properties
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with tempfile.TemporaryDirectory() as directory, args.output.open("x") as stream, torch.inference_mode():
        path = Path(directory) / "cumsum_master.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("cumsum_master", path)
        scan = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scan)
        write_jsonl(stream, {"record": "environment", "suite": "master_prefix_scan",
                             "master": MASTER, "upstream_path": upstream_path,
                             "source_sha256": hashlib.sha256(source).hexdigest(),
                             "source": git_state(flag_gems.__file__), "timing": timing,
                             "compiler": compiler, "torch": torch.__version__,
                             "device_name": torch_device_fn.get_device_name()})
        for side in SIZES:
            for dtype in DTYPES:
                generator = torch.Generator().manual_seed(42)
                inp = torch.randint(0, 4, (side, side), generator=generator).to(
                    dtype=getattr(torch, dtype), device=flag_gems.device)
                for dim in (-1, 0):
                    row = {"record": "case", "size": side, "dtype": dtype, "dim": dim}
                    try:
                        expected = torch.cumsum(inp, dim)
                        actual = scan.cumsum(inp, dim)
                        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                        base_ms = checked_latency(time(lambda: torch.cumsum(inp, dim)))
                        scan_ms = checked_latency(time(lambda: scan.cumsum(inp, dim)))
                        row.update(status="passed", native_ms=base_ms, scan_ms=scan_ms,
                                   speedup=base_ms / scan_ms)
                    except Exception as error:
                        row.update(status="failed", error_type=type(error).__name__, error=str(error))
                        failures += 1
                    write_jsonl(stream, row)
        write_jsonl(stream, {"record": "end", "cases": len(SIZES) * len(DTYPES) * 2,
                             "failed": failures})
    return int(failures != 0)



if __name__ == "__main__":
    raise SystemExit(main())
