#!/usr/bin/env python3
"""One-command reproduction of all PointwiseDynamic demo measurements."""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time

import torch
import triton

import pointwise_dynamic as pwd


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference" / "src" / "flag_gems"
PAPER_COMMIT = "ff7102e53df794a4d3371f48e517151e0c370ae5"
DTYPES = {"float16": torch.float16, "float32": torch.float32}


def verify_environment() -> dict:
    triton_path = Path(triton.__file__).resolve()
    if triton.__version__ != "3.6.0":
        raise RuntimeError(f"requires triton==3.6.0, found {triton.__version__}")
    if "flagtree" in str(triton_path).lower():
        raise RuntimeError(f"FlagTree Triton is not allowed: {triton_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA GPU is required")
    device = torch.cuda.get_device_name(0)
    return {
        "device": device,
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "triton_path": str(triton_path),
        "flagtree_loaded": any("flagtree" in str(v).lower() for v in sys.modules.values()),
    }


def _bench(fn, repeats: int, warmup: int, rep: int) -> float:
    values = []
    for _ in range(repeats):
        value = triton.testing.do_bench(fn, warmup=warmup, rep=rep, quantiles=[0.5])
        values.append(float(value[0] if isinstance(value, (tuple, list)) else value))
    return statistics.median(values)


def _gbps(ms: float, tensors: list[torch.Tensor]) -> float:
    return sum(t.numel() * t.element_size() for t in tensors) / (ms * 1e-3) / 1e9


def _cleanup(*objects) -> None:
    del objects
    gc.collect()
    torch.cuda.empty_cache()


def _layouts(side: int, dtype: torch.dtype) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    a = torch.randn((side, side), device="cuda", dtype=dtype)
    b = torch.randn_like(a)
    return {
        "contiguous": (a, b),
        "both_transposed": (a.t(), b.t()),
        "one_transposed": (a.t(), b.t().contiguous()),
        "broadcast_row": (a, b[:1]),
    }


def accuracy_suite(quick: bool) -> dict:
    torch.manual_seed(0)
    sides = [31] if quick else [1, 31, 67]
    rows = []
    failures = []
    for dtype_name, dtype in DTYPES.items():
        for side in sides:
            layouts = _layouts(side, dtype)
            for layout, (x, y) in layouts.items():
                for op in ("add", "mul"):
                    fn = getattr(pwd, op)
                    ref = x + y if op == "add" else x * y
                    got = fn(x, y)
                    diff = (got.float() - ref.float()).abs()
                    tolerance = 2e-3 if dtype == torch.float16 else 2e-5
                    ok = bool(torch.allclose(got, ref, rtol=tolerance, atol=tolerance))
                    row = {"op": op, "dtype": dtype_name, "shape": list(ref.shape),
                           "layout": layout, "max_abs_err": diff.max().item(), "pass": ok}
                    rows.append(row)
                    if not ok:
                        failures.append(row)
            x = torch.randn((side, side + 2), device="cuda", dtype=dtype).t()
            for op in ("gelu", "silu"):
                fn = getattr(pwd, op)
                ref = (torch.nn.functional.gelu(x) if op == "gelu"
                       else torch.nn.functional.silu(x))
                got = fn(x)
                diff = (got.float() - ref.float()).abs()
                tolerance = 2e-3 if dtype == torch.float16 else 2e-5
                ok = bool(torch.allclose(got, ref, rtol=tolerance, atol=tolerance))
                row = {"op": op, "dtype": dtype_name, "shape": list(x.shape),
                       "layout": "transposed", "max_abs_err": diff.max().item(), "pass": ok}
                rows.append(row)
                if not ok:
                    failures.append(row)
    if failures:
        raise AssertionError(f"{len(failures)} accuracy cases failed")
    return {"passed": len(rows), "failed": 0, "rows": rows}


def operator_suite(quick: bool, repeats: int) -> dict:
    sizes = [1024] if quick else [1024, 4096, 8192]
    rows = []
    for dtype_name, dtype in DTYPES.items():
        for side in sizes:
            a = torch.randn((side, side), device="cuda", dtype=dtype)
            b = torch.randn_like(a)
            cases = {
                "add": (lambda: pwd.add(a, b), lambda: torch.add(a, b), [a, b]),
                "mul": (lambda: pwd.mul(a, b), lambda: torch.mul(a, b), [a, b]),
                "gelu": (lambda: pwd.gelu(a), lambda: torch.nn.functional.gelu(a), [a]),
                "silu": (lambda: pwd.silu(a), lambda: torch.nn.functional.silu(a), [a]),
            }
            for op, (candidate, baseline, inputs) in cases.items():
                candidate(); baseline(); torch.cuda.synchronize()
                warmup, rep = ((5, 20) if quick else (25, 100))
                candidate_ms = _bench(candidate, repeats, warmup, rep)
                aten_ms = _bench(baseline, repeats, warmup, rep)
                output = candidate()
                rows.append({"op": op, "dtype": dtype_name, "shape": [side, side],
                             "pwd_ms": candidate_ms, "aten_ms": aten_ms,
                             "speedup": aten_ms / candidate_ms,
                             "pwd_gbps": _gbps(candidate_ms, inputs + [output])})
            _cleanup(a, b)
    return {"rows": rows}


def layout_suite(quick: bool, repeats: int) -> dict:
    sizes = [1024] if quick else [2048, 4096, 8192]
    rows = []
    for side in sizes:
        layouts = _layouts(side, torch.float16)
        for name, (x, y) in layouts.items():
            candidate = lambda x=x, y=y: pwd.add(x, y)
            baseline = lambda x=x, y=y: torch.add(x, y)
            out = candidate(); baseline(); torch.cuda.synchronize()
            warmup, rep = ((5, 20) if quick else (25, 100))
            candidate_ms = _bench(candidate, repeats, warmup, rep)
            aten_ms = _bench(baseline, repeats, warmup, rep)
            rows.append({"shape": [side, side], "layout": name,
                         "fast_path": name in ("contiguous", "both_transposed"),
                         "pwd_ms": candidate_ms, "aten_ms": aten_ms,
                         "pwd_gbps": _gbps(candidate_ms, [x, torch.broadcast_to(y, x.shape), out]),
                         "aten_gbps": _gbps(aten_ms, [x, torch.broadcast_to(y, x.shape), out]),
                         "speedup": aten_ms / candidate_ms})
        _cleanup(layouts)
    return {"dtype": "float16", "rows": rows}


def rank_suite(quick: bool, repeats: int) -> dict:
    total = 2**18 if quick else 2**24
    rows = []
    for rank in range(1, 7):
        shape = [2] * (rank - 1) + [total // (2 ** (rank - 1))]
        a = torch.randn(shape, device="cuda", dtype=torch.float32)
        b = torch.randn_like(a)
        fn = lambda: pwd.add(a, b, force_generic=rank > 1)
        out = fn(); torch.cuda.synchronize()
        warmup, rep = ((5, 20) if quick else (25, 100))
        ms = _bench(fn, repeats, warmup, rep)
        rows.append({"rank": rank, "shape": shape, "numel": total, "ms": ms,
                     "gbps": _gbps(ms, [a, b, out])})
        _cleanup(a, b, out)
    return {"dtype": "float32", "constant_numel": total, "rows": rows}


def reorder_suite(quick: bool, repeats: int) -> dict:
    sizes = [1024] if quick else [2048, 4096, 8192]
    flatten, reorder = [], []
    for side in sizes:
        a = torch.randn((side, side), device="cuda", dtype=torch.float32)
        b = torch.randn_like(a)
        warmup, rep = ((5, 20) if quick else (25, 100))
        fast = _bench(lambda: pwd.add(a, b), repeats, warmup, rep)
        generic = _bench(lambda: pwd.add(a, b, force_generic=True), repeats, warmup, rep)
        flatten.append({"shape": [side, side], "rank1_ms": fast, "rankn_ms": generic,
                        "flatten_speedup": generic / fast})
        bt = b.t()
        default = _bench(lambda: pwd.add(a, bt), repeats, warmup, rep)
        swapped = _bench(lambda: pwd.add(a.t(), b), repeats, warmup, rep)
        out_cm = torch.empty_like(a).t()
        colmajor = _bench(lambda: pwd.add(a, bt, out=out_cm), repeats, warmup, rep)
        values = {"default": default, "swapped": swapped, "colmajor": colmajor}
        best_name = min(values, key=values.get)
        reorder.append({"shape": [side, side], **{f"{k}_ms": v for k, v in values.items()},
                        "best_traversal": best_name,
                        "reorder_recovery": default / values[best_name]})
        _cleanup(a, b, bt, out_cm)
    return {"dtype": "float32", "flatten": flatten, "reorder": reorder}


def jiterator_suite(quick: bool, repeats: int) -> dict:
    if not hasattr(torch.cuda, "jiterator"):
        return {"available": False, "rows": []}
    jadd = torch.cuda.jiterator._create_jit_fn(
        "template <typename T> T add2(T a, T b) { return a + b; }")
    sizes = [1024] if quick else [2048, 4096, 8192]
    rows = []
    for side in sizes:
        warmup, rep = ((5, 20) if quick else (25, 100))
        for name, (x, y) in _layouts(side, torch.float32).items():
            fns = {"pwd": lambda x=x, y=y: pwd.add(x, y),
                   "aten": lambda x=x, y=y: torch.add(x, y),
                   "jiterator": lambda x=x, y=y: jadd(x, y)}
            outputs = {key: fn() for key, fn in fns.items()}
            torch.cuda.synchronize()
            times = {key: _bench(fn, repeats, warmup, rep) for key, fn in fns.items()}
            bytes_tensors = [x, torch.broadcast_to(y, torch.broadcast_shapes(x.shape, y.shape)), outputs["pwd"]]
            rows.append({"shape": [side, side], "layout": name,
                         **{f"{key}_ms": val for key, val in times.items()},
                         **{f"{key}_gbps": _gbps(val, bytes_tensors) for key, val in times.items()}})
        _cleanup()
    return {"available": True, "dtype": "float32", "rows": rows}


def source_audit() -> dict:
    generator = REFERENCE / "utils" / "pointwise_dynamic.py"
    config = REFERENCE / "utils" / "codegen_config_utils.py"
    if not generator.exists() or not config.exists():
        raise RuntimeError("reference source snapshot is incomplete")
    op_files = list((REFERENCE / "ops").glob("*.py")) + list((REFERENCE / "fused").glob("*.py"))
    decorated = []
    sites = 0
    promotions: dict[str, int] = {}
    for path in op_files:
        source = path.read_text(errors="replace")
        count = len(re.findall(r"^@pointwise_dynamic", source, re.M))
        if count:
            decorated.append(path)
            sites += count
        for match in re.finditer(r'promotion_methods\s*=\s*\[(.*?)\]', source, re.S):
            for kind in re.findall(r'"([A-Z_]+)"', match.group(1)):
                promotions[kind] = promotions.get(kind, 0) + 1
    source = generator.read_text(errors="replace")
    emitters = re.findall(r"^\s+def (gen_body_[a-zA-Z0-9_]+)\(", source, re.M)
    fork_paths = sorted((REFERENCE / "runtime" / "backend").glob("**/pointwise_dynamic.py"))
    forks = [{"path": str(path.relative_to(REFERENCE.parent.parent.parent)),
              "lines": path.read_text(errors="replace").count("\n")}
             for path in fork_paths]
    tree = ast.parse(config.read_text(errors="replace"))
    policy_backends = []
    policy_fields = []
    policy_records = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "CodeGenConfig":
            policy_fields = [stmt.target.id for stmt in node.body
                             if isinstance(stmt, ast.AnnAssign)
                             and isinstance(stmt.target, ast.Name)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "CODEGEN_COFIGS" for t in node.targets):
            policy_backends = [ast.unparse(k).replace("vendors.", "") for k in node.value.keys]
            for key, value in zip(policy_backends, node.value.values):
                call = value
                if isinstance(call, ast.IfExp):
                    call = call.body
                if not isinstance(call, ast.Call):
                    continue
                values = [ast.unparse(arg) for arg in call.args]
                record = dict(zip(policy_fields, values))
                record.update({kw.arg: ast.unparse(kw.value) for kw in call.keywords})
                policy_records[key] = record
    return {"pinned_commit": PAPER_COMMIT,
            "generator_lines": len(source.splitlines()),
            "decorated_files": len(decorated), "decorator_sites": sites,
            "promotion_kinds": promotions, "body_emitters": emitters,
            "policy_fields": policy_fields, "policy_backends": policy_backends,
            "policy_records": policy_records, "forks": forks,
            "snapshot_files": len(list(REFERENCE.glob("**/*.py")))}


def summaries(result: dict) -> dict:
    layout = result["performance"]["layouts"]["rows"]
    largest = max(row["shape"][0] for row in layout)
    at_largest = {row["layout"]: row["pwd_gbps"] for row in layout if row["shape"][0] == largest}
    return {
        "accuracy": f"{result['accuracy']['passed']}/{result['accuracy']['passed']} passed",
        "largest_layout_shape": [largest, largest],
        "largest_layout_gbps": at_largest,
        "other_chip_runtime_data": "*",
        "note": "All runtime numbers are newly measured; * means not measured on that platform.",
    }


def write_latex(result: dict, output: Path) -> Path:
    """Emit the exact macros consumed by the paper from the JSON result."""
    def row(section: str, predicate):
        return next(r for r in result["performance"][section]["rows"] if predicate(r))

    layout_rows = result["performance"]["layouts"]["rows"]
    largest = max(r["shape"][0] for r in layout_rows)
    layouts = {r["layout"]: r for r in layout_rows if r["shape"][0] == largest}
    op_rows = result["performance"]["operators"]["rows"]
    largest_op = max(r["shape"][0] for r in op_rows)
    ops = {(r["op"], r["dtype"]): r for r in op_rows
           if r["shape"][0] == largest_op}
    ranks = result["performance"]["rank"]["rows"]
    jit_rows = result["performance"]["jiterator"]["rows"]
    jit = next(r for r in jit_rows if r["shape"][0] == largest and r["layout"] == "one_transposed")
    reorder = result["performance"]["reorder"]["reorder"]
    audit = result["source_audit"]
    values = {
        "DemoDevice": result["environment"]["device"],
        "DemoTorch": result["environment"]["torch"],
        "DemoTriton": result["environment"]["triton"],
        "DemoAccuracyPassed": result["accuracy"]["passed"],
        "DemoGeneratorLines": audit["generator_lines"],
        "DemoDecoratedFiles": audit["decorated_files"],
        "DemoDecoratorSites": audit["decorator_sites"],
        "DemoPolicyBackends": len(audit["policy_backends"]),
        "DemoBodyEmitters": len(audit["body_emitters"]),
        "DemoLayoutShape": largest,
        "DemoContigBW": round(layouts["contiguous"]["pwd_gbps"]),
        "DemoBothTBW": round(layouts["both_transposed"]["pwd_gbps"]),
        "DemoMixedBW": round(layouts["one_transposed"]["pwd_gbps"]),
        "DemoBroadcastBW": round(layouts["broadcast_row"]["pwd_gbps"]),
        "DemoBroadcastSpeedup": f'{layouts["broadcast_row"]["speedup"]:.2f}',
        "DemoJitMixedPwd": round(jit["pwd_gbps"]),
        "DemoJitMixedJiterator": round(jit["jiterator_gbps"]),
        "DemoJitRatio": f'{jit["jiterator_gbps"] / jit["pwd_gbps"]:.2f}',
        "DemoRankMinBW": round(min(r["gbps"] for r in ranks)),
        "DemoRankMaxBW": round(max(r["gbps"] for r in ranks)),
        "DemoReorderMax": f'{max(r["reorder_recovery"] for r in reorder):.2f}',
    }
    for dtype in DTYPES:
        for op in ("add", "mul", "gelu", "silu"):
            r = ops[(op, dtype)]
            suffix = "FpSixteen" if dtype == "float16" else "FpThirtyTwo"
            values[f"Demo{op.title()}{suffix}BW"] = round(r["pwd_gbps"])
            values[f"Demo{op.title()}{suffix}Speedup"] = f'{r["speedup"]:.2f}'
    tex = ["% Generated by: python reproduce.py --output results/h100.json"]
    for name, value in values.items():
        escaped = str(value).replace("_", r"\_")
        tex.append(rf"\newcommand{{\{name}}}{{{escaped}\xspace}}")
    tex_path = output.with_suffix(".tex")
    tex_path.write_text("\n".join(tex) + "\n")
    return tex_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/h100.json")
    parser.add_argument("--quick", action="store_true", help="small smoke workload, not paper data")
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args()
    repeats = args.repeats or (1 if args.quick else 5)
    env = verify_environment()
    print(f"environment: {env['device']}, torch {env['torch']}, triton {env['triton']}", flush=True)
    started = time.time()
    result = {
        "schema_version": 1,
        "mode": "quick" if args.quick else "paper",
        "environment": env,
        "source_audit": source_audit(),
        "accuracy": accuracy_suite(args.quick),
        "performance": {},
    }
    print(f"accuracy: {result['accuracy']['passed']} passed", flush=True)
    for key, fn in (("operators", operator_suite), ("layouts", layout_suite),
                    ("rank", rank_suite), ("reorder", reorder_suite),
                    ("jiterator", jiterator_suite)):
        print(f"running {key}...", flush=True)
        result["performance"][key] = fn(args.quick, repeats)
    result["summary"] = summaries(result)
    result["elapsed_seconds"] = time.time() - started
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    tex_path = write_latex(result, output)
    print(f"wrote {output} and {tex_path} ({result['elapsed_seconds']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
