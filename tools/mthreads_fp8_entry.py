# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Run FP8 acceptance pytest after initializing a pinned vendor runtime.

This is an optional standalone validation entry point, not a scheduler hook.
It initializes vLLM-MUSA before pytest imports FlagGems so that the vendor
baseline is captured before operator registration. Invoke it explicitly with
--environment-lock LOCK.json --evidence-dir DIR -- followed by pytest arguments.

The environment lock is an explicit JSON mapping of package versions plus
the loaded Triton version, compiler file hashes and baseline_sha256.
Installed distribution metadata and the loaded Triton source can differ for
an editable compiler installation; both are checked. Different dependencies fail
before pytest; no dependency installation or baseline fallback occurs here.
"""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import sys
import types
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment-lock", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("pytest_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    pytest_args = args.pytest_args
    if pytest_args[:1] == ["--"]:
        pytest_args = pytest_args[1:]
    if not pytest_args:
        parser.error("Pass pytest arguments after --")
    lock = json.loads(args.environment_lock.read_text())
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "torch_musa", "torchada", "vllm", "vllm-musa", "triton")
    }
    if versions != lock["versions"]:
        raise RuntimeError(f"Acceptance package versions differ from lock: {versions}")
    if "flag_gems" in sys.modules:
        raise RuntimeError("Initialize the vendor runtime before importing FlagGems")

    import torch
    import torch_musa  # noqa: F401
    import torchada  # noqa: F401
    import triton
    import vllm_musa

    vllm_musa._register_patches()
    from vllm_musa.model_executor.kernels.linear.scaled_mm.torch_scaled_mm import (
        MUSAChannelWiseTorchFP8ScaledMMLinearKernel,
    )

    vendor_apply = MUSAChannelWiseTorchFP8ScaledMMLinearKernel.apply_scaled_mm
    compiler = Path(triton.__file__).resolve().parent / "_C" / "libtriton.so"
    baseline = Path(inspect.getsourcefile(vendor_apply)).resolve()
    actual = {
        "versions": versions,
        "triton_version": triton.__version__,
        "compiler_sha256": digest(compiler),
        "compiler_files": {},
        "baseline_sha256": digest(baseline),
    }
    compiler_root = Path(triton.__file__).resolve().parent
    for name in lock["compiler_files"]:
        path = (compiler_root / name).resolve()
        if not path.is_relative_to(compiler_root):
            raise ValueError(f"Compiler file must be inside the Triton package: {name}")
        actual["compiler_files"][name] = digest(path)
    if actual != lock:
        raise RuntimeError(
            f"Acceptance compiler or baseline differs from lock: {actual}"
        )
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    report = {
        **actual,
        "compiler_path": str(compiler),
        "triton_path": str(Path(triton.__file__).resolve()),
        "baseline_path": str(baseline),
        "baseline_method": vendor_apply.__module__ + "." + vendor_apply.__qualname__,
        "baseline_source": inspect.getsource(vendor_apply),
        "pytest_args": pytest_args,
        "environment_lock_sha256": digest(args.environment_lock),
        "input_dtype": "torch.float8_e4m3fn",
        "output_dtype": "torch.bfloat16",
    }
    runtime = types.ModuleType("flaggems_mthreads_fp8_acceptance")
    runtime.torch = torch
    runtime.vendor_apply = vendor_apply
    sys.modules[runtime.__name__] = runtime
    os.environ["FLAGGEMS_BMM_FP8_BASELINE"] = "vllm_musa"
    native_scaled_mm = torch._scaled_mm
    dispatch = torch._C._dispatch_dump_table("aten::_scaled_mm")
    report_path = args.evidence_dir / "vendor-runtime.json"
    if report_path.exists():
        raise FileExistsError(f"Use a fresh evidence directory: {args.evidence_dir}")
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    repository = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(repository / "src"), str(repository)]
    import pytest

    import flag_gems

    candidate_file = Path(inspect.getsourcefile(flag_gems.bmm_w8a8_fp8)).resolve()
    expected_file = (
        repository / "src/flag_gems/runtime/backend/_mthreads/ops/bmm_w8a8_fp8.py"
    )
    if candidate_file != expected_file:
        raise RuntimeError(f"Wrong FP8 BMM implementation loaded: {candidate_file}")
    report["candidate_path"] = str(candidate_file)
    report["candidate_sha256"] = digest(candidate_file)
    mm_file = Path(
        inspect.getsourcefile(flag_gems.bmm_w8a8_fp8.__globals__["mm_w8a8_fp8_out"])
    ).resolve()
    if mm_file != expected_file.with_name("mm_w8a8_fp8.py"):
        raise RuntimeError(f"Wrong FP8 MM implementation loaded: {mm_file}")
    report["source_hashes"] = {
        str(path.relative_to(repository)): digest(path)
        for path in (
            candidate_file,
            mm_file,
            Path(__file__).resolve(),
            repository / "benchmark/test_bmm.py",
        )
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    code = int(pytest.main(pytest_args))
    report["pytest_exit_code"] = code
    report["native_dispatch_unchanged"] = (
        torch._scaled_mm is native_scaled_mm
        and torch._C._dispatch_dump_table("aten::_scaled_mm") == dispatch
    )
    report["sources_unchanged"] = all(
        digest(repository / name) == value
        for name, value in report["source_hashes"].items()
    )
    report["environment_unchanged"] = (
        digest(compiler) == actual["compiler_sha256"]
        and digest(baseline) == actual["baseline_sha256"]
        and digest(args.environment_lock) == report["environment_lock_sha256"]
        and all(
            digest(compiler_root / name) == value
            for name, value in actual["compiler_files"].items()
        )
    )
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if not report["native_dispatch_unchanged"]:
        raise RuntimeError("The native FP8 baseline dispatch changed during acceptance")
    if not report["sources_unchanged"]:
        raise RuntimeError("Candidate source changed during acceptance")
    if not report["environment_unchanged"]:
        raise RuntimeError(
            "Compiler, baseline or environment lock changed during acceptance"
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
