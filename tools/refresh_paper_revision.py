"""Render the original PointwiseDynamic manuscript tables from recorded evidence."""

import argparse
import ast
from itertools import product
import json
import math
import statistics
from pathlib import Path

from collect_pointwise_paper import CHIPS, load_chip, load_rank, timing_metrics

MASTER = "09eccb25eda1b3426d0e8cca0e56b8b946e1466d"
SIZES = (1024, 4096, 8192)
DTYPES = ("float16", "float32")
OPS = {"isfinite": "isfinite", "isclose": "isclose", "l1_loss": "l1_loss (none)"}
DECLARED = {
    "ascend": "Ascend", "kunlunxin": "Kunlunxin", "nvidia": "NVIDIA", "spacemit": "SpacemiT",
    "iluvatar": "Iluvatar", "mthreads": "Moore Threads", "hygon": "Hygon", "metax": "MetaX",
    "enflame": "Enflame", "tsingmicro": "Tsingmicro", "cambricon": "Cambricon",
}


def load_examples(path, vendor, device_markers):
    env, *cases, end = map(json.loads, path.read_text().splitlines())
    if (env["master"], env["vendor"], env["source"]["tracked_changes"]) != (MASTER, vendor, []):
        raise ValueError(f"{path}: unexpected source or vendor")
    if env["compiler"]["flagtree_detected"] or not any(
        marker in env["device_name"].upper() for marker in device_markers
    ):
        raise ValueError(f"{path}: unexpected device or compiler")
    if vendor == "nvidia" and env["compiler"]["version"] != "3.6.0":
        raise ValueError(f"{path}: expected upstream Triton 3.6.0")
    keys = {(row["size"], row["dtype"], row["operator"]): row for row in cases}
    names = env["operators"]
    if not names or set(names) - OPS.keys():
        raise ValueError(f"{path}: unexpected operators")
    expected = set(product(SIZES, DTYPES, names))
    if set(keys) != expected or len(cases) != len(expected):
        raise ValueError(f"{path}: unexpected example matrix")
    failures = sum(row["status"] == "failed" for row in cases)
    if any(row["status"] not in {"passed", "failed"} for row in cases) or end != {
        "record": "end", "cases": len(expected), "failed": failures
    }:
        raise ValueError(f"{path}: invalid example terminal record")
    for (_, dtype, op), row in keys.items():
        if row["status"] != "passed":
            continue
        side = row["size"]
        size = 4 if dtype == "float32" else 2
        bytes_per_element = {"isfinite": size + 1, "isclose": 2 * size + 1, "l1_loss": 3 * size}
        if row["logical_bytes"] != side * side * bytes_per_element[op] or any(
            not math.isfinite(row[name]) or row[name] <= 0 for name in ("native_ms", "generated_ms")
        ):
            raise ValueError(f"{path}: invalid timing or traffic")
        row["speedup"] = row["native_ms"] / row["generated_ms"]
        row["effective_gbps"] = row["logical_bytes"] / (1e6 * row["generated_ms"])
    return env, keys


def policies(audit, baseline):
    source = audit["policy_source"]
    actual = {row[0]["vendor"]: row[0]["add_codegen_policy"] for row in baseline.values()}
    rows = []
    for backend, label in DECLARED.items():
        bounds = source["bounds"][backend]
        declaration = ast.parse(source["declared_policy"][f"vendors.{backend.upper()}"], mode="eval").body
        call = declaration.body if isinstance(declaration, ast.IfExp) else declaration
        flat = next(keyword.value for keyword in call.keywords if keyword.arg == "prefer_1d_tile")
        flat = ast.literal_eval(flat) if isinstance(flat, ast.Constant) else False
        tile, warps = bounds["tile"], bounds["warps"]
        block = bounds["block_pointer_declared"] and not flat
        grid = bounds["grid"]
        grid = str(ast.literal_eval(grid)[0]) if grid.startswith("(") else "$C$"
        if backend in actual:
            observed = actual[backend]
            tile, warps = observed["max_tile_size"], observed["max_num_warps_per_cta"]
            grid = str(observed["max_grid_size"][0])
            block, flat = observed["prefer_block_pointer"], observed["prefer_1d_tile"]
        grid = {"65536": "$2^{16}$", "2147483647": "$2^{31}-1$"}.get(grid, grid)
        rows.append([label, str(tile), grid, str(warps), "yes" if block else "no", "yes" if flat else "no"])
    return rows


def generate(evidence, out):
    baseline = {chip: load_chip(evidence, chip) for chip in CHIPS}
    rank_env, rank = load_rank(evidence)
    examples = {chip: load_examples(evidence / "revision" / chip / "examples.jsonl", vendor, names)
                for chip, (_, vendor, names) in CHIPS.items()}
    if any(examples["h100"][1][case]["status"] != "passed"
           for case in product(SIZES, DTYPES, OPS)):
        raise ValueError("all H100 examples must pass")
    scan_env, *scan_rows, end = map(
        json.loads, (evidence / "revision" / "h100" / "cumsum.jsonl").read_text().splitlines())
    expected_scan = set(product(SIZES, DTYPES, (-1, 0)))
    scan_failures = sum(row.get("status") == "failed" for row in scan_rows)
    scan = {(row["size"], row["dtype"], row["dim"]): row for row in scan_rows}
    if (scan_env["master"] != MASTER or scan_env["source"]["tracked_changes"]
        or scan_env["compiler"]["version"] != "3.6.0" or scan_env["compiler"]["flagtree_detected"]
        or "H100" not in scan_env["device_name"] or set(scan) != expected_scan
        or len(scan_rows) != len(expected_scan)
        or end != {"record": "end", "cases": len(expected_scan), "failed": scan_failures}):
        raise ValueError("unexpected master prefix-scan evidence")
    audit = json.loads((evidence / "revision" / "master-audit.json").read_text())
    if audit["revision"] != MASTER:
        raise ValueError("unexpected master audit revision")
    h100_env, acc, original, _ = baseline["h100"]
    cases = examples["h100"][1]
    source = audit["policy_source"]
    bounds = source["bounds"]
    tiles = [p["tile"] for p in bounds.values()]
    warps = [p["warps"] for p in bounds.values()]
    override_vendors = {Path(row["path"]).parts[4].lstrip("_")
                        for row in audit["backend_generator_files"]}
    mixed = [rank[f"mixed_rank{n}"] for n in range(2, 7)]
    jiterator = original["add", "one_transposed", 8192, "float32"]
    jbw = jiterator["jiterator"]["gbps"]
    pbw = timing_metrics(jiterator)["pwd_gbps"]
    metrics = {
        "PwdCommit": MASTER[:9], "PwdSites": audit["definition_count"],
        "PwdFiles": audit["files_with_definitions"], "PwdNumBackends": len(bounds),
        "PwdTileMin": min(tiles), "PwdTileMax": max(tiles), "PwdTileRatio": max(tiles)//min(tiles),
        "PwdWarpMin": min(warps), "PwdWarpMax": max(warps),
        "PwdNumPromotionKinds": len(audit["promotion_counts"]),
        "PwdTopPromotion": max(audit["promotion_counts"], key=audit["promotion_counts"].get),
        "PwdNumFields": len(source["fields"]),
        "PwdNumEmitters": len(audit["generator"]["body_emitters"]),
        "CpNumShared": len(bounds.keys() - override_vendors),
        "RkcLineStep": mixed[1]["generated_source"]["lines"] - mixed[0]["generated_source"]["lines"],
        "DemoGeneratorLines": audit["generator"]["lines"], "DemoTriton": h100_env["compiler"]["version"],
        "DemoDecoratorSites": audit["definition_count"], "DemoDecoratedFiles": audit["files_with_definitions"],
        "DemoBodyEmitters": len(audit["generator"]["body_emitters"]), "DemoPolicyBackends": len(bounds),
        "DemoDevice": h100_env["device_name"], "DemoTorch": h100_env["torch"],
        "DemoAccuracyPassed": acc["passed"], "DemoDevices": len(baseline),
        "DemoDeviceCases": len(cases), "DemoLayoutShape": 8192,
        "DemoExamplePassed": sum(row["status"] == "passed" for _, rows in examples.values()
                                 for row in rows.values()),
        "DemoExamplePlanned": len(examples) * len(cases),
        "DemoRankMinBW": round(min(row["effective_gbps"] for row in mixed)),
        "DemoRankMaxBW": round(max(row["effective_gbps"] for row in mixed)),
        "DemoReorderMax": f'{max(rank["mixed_swapped_iteration"]["effective_gbps"], rank["mixed_column_major_output"]["effective_gbps"])/mixed[0]["effective_gbps"]:.2f}',
        "DemoJitMixedPwd": round(pbw), "DemoJitMixedJiterator": round(jbw),
        "DemoJitRatio": f"{max(pbw,jbw)/min(pbw,jbw):.2f}",
        "DemoScanFirst": f'{scan[1024,"float32",0]["speedup"]:.2f}',
        "DemoScanLast": f'{scan[1024,"float32",-1]["speedup"]:.2f}',
        "DemoScanPassed": len(expected_scan) - scan_failures,
        "DemoScanCases": len(expected_scan),
        "DemoSmallFiniteMin": f'{min(cases[1024, dtype, "isfinite"]["speedup"] for dtype in DTYPES):.2f}',
        "DemoSmallCloseMin": f'{min(cases[1024, dtype, "isclose"]["speedup"] for dtype in DTYPES):.2f}',
        "DemoSmallLossMin": f'{min(cases[1024, dtype, "l1_loss"]["speedup"] for dtype in DTYPES):.2f}',
        "DemoLargeScanZero": f'{scan[8192, "float32", 0]["speedup"]:.2f}',
        "DemoRankLowHost": f'{mixed[0]["host_submit_us"]:.1f}',
        "DemoRankHighHost": f'{mixed[-1]["host_submit_us"]:.1f}',
        "DemoRankLowLines": mixed[0]["generated_source"]["lines"],
        "DemoRankHighLines": mixed[-1]["generated_source"]["lines"],
    }
    for layout, macro in [("contiguous", "Contig"), ("both_transposed", "BothT"),
                          ("one_transposed", "Mixed"), ("row_broadcast", "Broadcast")]:
        r = timing_metrics(original["add", layout, 8192, "float16"])
        metrics[f"Demo{macro}BW"] = round(r["pwd_gbps"])
        metrics[f"Demo{macro}Speedup"] = f'{r["speedup"]:.2f}'

    out.mkdir(parents=True, exist_ok=True)
    (out / "demo_results.tex").write_text(
        "% Generated by tools/refresh_paper_revision.py\n" +
        "".join(fr"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in metrics.items()))
    policy_rows = policies(audit, baseline)
    (out / "tab_pwd_policy.tex").write_text(
        r"""\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrcc@{}}
\toprule
Backend & Max tile & Grid limit & Warps & Block & 1-D \\
 & (elems) & (dim 0) & /CTA & ptr & tile \\
\midrule
""" + "".join(" & ".join(row) + r" \\" + "\n" for row in policy_rows) +
        "\\bottomrule\n\\end{tabular}\n\\setlength{\\tabcolsep}{6pt}\n")
    table_rows = []
    for key, label in OPS.items():
        r = [cases[8192, dtype, key] for dtype in DTYPES]
        table_rows.append([label, *(v for row in r for v in
                           (str(round(row["effective_gbps"])), f'{row["speedup"]:.2f}'))])
    (out / "demo_ops_fast.tex").write_text("".join(
        r"\texttt{" + row[0].replace("_", r"\_") + "} & " + " & ".join(row[1:]) + r" \\" + "\n"
        for row in table_rows) + "\\bottomrule\n")
    def data_table(filename, header, table_rows, columns):
        output = (fr"\begin{{tabular}}{{@{{}}{columns}@{{}}}}" + "\n"
                  + "\\toprule\n" + " & ".join(header) + r" \\" + "\n\\midrule\n"
                  + "".join(" & ".join(row) + r" \\" + "\n" for row in table_rows)
                  + "\\bottomrule\n\\end{tabular}\n")
        (out / filename).write_text(output)

    shape_rows = []
    for side in SIZES:
        for dtype in DTYPES:
            shape_rows.append([str(side), dtype.replace("float", "FP"),
                               *(f'{cases[side, dtype, op]["speedup"]:.2f}' for op in OPS)])
    data_table("demo_shape_sweep.tex", ["Side", "Type", "isfinite", "isclose", "L1 loss"],
               shape_rows, "lrrrr")

    platform_rows = []
    layout_rows = []
    for chip, (label, _, _) in CHIPS.items():
        examples_for_chip = examples[chip][1]
        means = []
        for op in OPS:
            rows = [examples_for_chip.get((8192, dtype, op), {}) for dtype in DTYPES]
            means.append(f"{statistics.geometric_mean(row['speedup'] for row in rows):.2f}"
                         if all(row.get("status") == "passed" for row in rows) else "--")
        platform_rows.append([label, *means])
        operations = baseline[chip][2]
        values = [timing_metrics(operations["add", layout, 8192, "float32"])
                  for layout in ("contiguous", "both_transposed", "one_transposed", "row_broadcast")]
        layout_rows.append([label, *(str(round(row["pwd_gbps"])) for row in values),
                            f'{values[2]["speedup"]:.2f}'])
    data_table("demo_examples_xgpu.tex", ["Device", "isfinite", "isclose", "L1 loss"],
               platform_rows, "lrrr")
    data_table("demo_layout_xgpu.tex", ["Device", "C/C", "T/T", "C/T", "Bcast", "C/T $\\times$"],
               layout_rows, "lrrrrr")

    rank_rows = []
    for name, row in rank.items():
        rank_rows.append([name.replace("_", " "), str(row["task_rank"]),
                          str(round(row["effective_gbps"])), f'{row["host_submit_us"]:.1f}',
                          str(row["generated_source"]["lines"])])
    data_table("demo_rank_detail.tex", ["Traversal", "Rank", "GB/s", r"Host ($\mu$s)", "LoC"],
               rank_rows, "lrrrr")

    evidence_summary = {
        "metrics": metrics, "table_1": policy_rows, "table_2": table_rows, "rank": list(rank.values()),
        "shape_rows": shape_rows, "platform_rows": platform_rows,
        "layout_rows": layout_rows, "rank_rows": rank_rows,
        "examples": {key: {"environment": env, "cases": list(rows.values())}
                     for key, (env, rows) in examples.items()},
        "scan": {"environment": scan_env, "cases": scan_rows},
    }
    (out / "pointwise-revision-data.json").write_text(
        json.dumps(evidence_summary, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    generate(args.evidence, args.out)


if __name__ == "__main__":
    main()
