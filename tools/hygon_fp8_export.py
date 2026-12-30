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

"""Build a deterministic Hygon FP8 dispatch policy from offline FlagTune timings.

Use fresh inputs from one gfx938 target, compiler build and operator revision.
Each database is an independent run. Inputs have no layout or build fingerprint.
The consumer must still check candidate and tensor compatibility at dispatch.

Use --replay-db with a single reference run to preserve its FP32 accumulation
order on each logical device. Keep the same device mapping for inference.
Optional --db or --jsonl samples then cover shapes absent from the reference.

Example for the seven supported gfx938 projections with FP32 row/column scales
and BF16 output. Run the workload in a separate process with
FLAGGEMS_HYGON_FP8_DISPATCH=tune and FLAGGEMS_DB_URL=sqlite:////tmp/fp8.db.
After the process exits, export its timings and set these inference variables:

    python tools/hygon_fp8_export.py --db /tmp/fp8.db --out /tmp/fp8.json
    export FLAGGEMS_HYGON_FP8_PROFILE=/tmp/fp8.json
    export FLAGGEMS_HYGON_FP8_DISPATCH=heuristic
    export USE_FLAGTUNE=0

To keep an existing profile's winners and append measured single-kernel
fallbacks, use the two profile arguments instead of timing inputs. The
included gfx938 WS_PANEL fallback covers M=577..640, N=1792, K=5120 when
the primary is unavailable. Point FLAGGEMS_HYGON_FP8_PROFILE at the new file.

    python tools/hygon_fp8_export.py --base-profile /tmp/fp8.json \\
        --add-bucket-fallbacks tools/hygon_fp8_gfx938_fallbacks.json \\
        --out /tmp/fp8-prefill.json

For M=961..1024 a legal generic primary can hide the measured assembly
candidate. Promote the latter only in the supplied buckets, keeping the
old primary as a fallback. Exact and device-specific choices still win.

    python tools/hygon_fp8_export.py --base-profile /tmp/fp8-prefill.json \\
        --add-bucket-fallbacks tools/hygon_fp8_gfx938_961_1024.json \\
        --prefer-over-generic --out /tmp/fp8-large-prefill.json

For builds supporting 12-wave assembly, update the measured 1024x4608x5120
winner separately. The patch checks the prior winner and leaves device pins
intact. It can also be supplied alongside --add-bucket-fallbacks.

    python tools/hygon_fp8_export.py --base-profile /tmp/fp8-large-prefill.json \\
        --update-exact tools/hygon_fp8_gfx938_exact.json --out /tmp/fp8-final.json

To fill gaps in a sparse profile, supply measured primaries and optional
fallbacks. Existing primaries, exact winners and per-device pins are retained.
The runtime still checks each candidate against its legal specialization set.

    python tools/hygon_fp8_export.py --base-profile /tmp/fp8-final.json \\
        --fill-missing-buckets tools/hygon_fp8_gfx938_prefill.json \\
        --out /tmp/fp8-complete.json

With FLAGGEMS_HYGON_FP8_DISPATCH=heuristic and USE_FLAGTUNE=0, leave
FLAGGEMS_HYGON_FP8_PROFILE unset to use the built-in gfx938 projection rules.
An explicit profile replaces these rules, even for shapes absent from that file.
The default dispatch retains online tuning. Restart with a new file name after
updating an external profile. Rebuild it after changing the backend or search space.
"""

import argparse
import gzip
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean, median

PROJECTIONS = {
    (1792, 5120),
    (4096, 1280),
    (4608, 5120),
    (5120, 2304),
    (5120, 8192),
    (25600, 6144),
    (32768, 1280),
}
DTYPES = (
    "torch.float8_e4m3fn",
    "torch.float8_e4m3fn",
    "torch.float32",
    "torch.float32",
    "torch.bfloat16",
)
REQUIRED = {
    "BLOCK_M",
    "BLOCK_N",
    "BLOCK_K",
    "GROUP_M",
    "SPLIT_K",
    "num_warps",
    "num_stages",
}
# ConfigCache pads conditional fields with zeros. Historical JSONL strips them.
DEFAULTS = dict.fromkeys(
    "FAMILY LONG_K CACHE_WRITEBACK BUFFER_MODE FIXED_INDEXER_NK FORCE_LAYOUT "
    "LOOP_UNROLL PAD_M_LOAD SCALE_ASM SINGLE_M_TILE WAVE_PRIORITY".split(),
    0,
)
DEFAULTS["num_ctas"] = 1


def from_db(path, *, winners=False):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        tables = db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB '_pipeline*'"
        )
        for (table,) in tables:
            escaped = table.replace('"', '""')
            cur = db.execute(f'SELECT * FROM "{escaped}"')
            cols = {col[0] for col in cur.description}
            if ("p50" in cols) == winners:
                continue
            keys = {f"key_{i}" for i in range(11)}
            if not (REQUIRED | keys) <= cols:
                continue
            fields = cols & (REQUIRED | DEFAULTS.keys())
            if winners and cols != keys | fields:
                raise ValueError(f"unsupported winner schema in {table}")
            for row in cur:
                if tuple(row[f"key_{i}"] for i in range(6, 11)) != DTYPES:
                    continue
                yield (
                    "db",
                    *(row[f"key_{i}"] for i in range(6)),
                    {name: row[name] for name in fields},
                    None if winners else row["p50"],
                )


def from_jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as src:
        for line in src:
            if line.strip():
                yield json.loads(line)


def valid(m, n, k, sa, sb, device, cfg):
    if not (all(type(v) is int and v > 0 for v in (m, n, k)) and (n, k) in PROJECTIONS):
        return False
    if sa != (m == 1) or sb != 0 or not isinstance(device, str) or not device:
        return False
    return valid_config(cfg)


def valid_config(cfg):
    if not isinstance(cfg, dict) or not REQUIRED <= cfg.keys() <= (
        REQUIRED | DEFAULTS.keys()
    ):
        return False
    return (
        all(isinstance(v, int) and v >= 0 for v in cfg.values())
        and all(cfg[name] > 0 for name in REQUIRED)
        and cfg.get("FAMILY", 0) <= 12
        and cfg.get("num_ctas", 1) == 1
    )


def shape_scores(devices):
    # Collapse repeated measurements before comparing devices, avoiding bias
    # towards devices with extra samples. All p50 values cancel their units.
    rows = []
    for timings in devices.values():
        row = {cfg: median(times) for cfg, times in timings.items()}
        best = min(row.values())
        rows.append({cfg: t / best for cfg, t in row.items()})
    return {
        cfg: median(row[cfg] for row in rows)
        for cfg in set.intersection(*map(set, rows))
    }


def choose(scores):
    common = set.intersection(*map(set, scores))
    if not common:
        return None
    selected = min(common, key=lambda cfg: (mean(row[cfg] for row in scores), cfg))
    return dict(selected)


def key(*shape):
    return ",".join(map(str, shape))


def reference_configs(path):
    # Timing medians across devices can select a different split-K reduction.
    # Read ConfigCache itself, including its device key, for exact replay.
    exact = {}
    for _, m, n, k, sa, sb, device, cfg, _ in from_db(path, winners=True):
        if (n, k) not in PROJECTIONS or sa != (m == 1) or sb != 0:
            continue
        shape = key(m, n, k)
        if not valid(m, n, k, sa, sb, device, cfg):
            raise ValueError(f"invalid reference configuration for {shape} on {device}")
        devices = exact.setdefault(shape, {})
        config = {**DEFAULTS, **cfg}
        if devices.setdefault(device, config) != config:
            raise ValueError(f"ambiguous reference for {shape} on {device}")
    if not exact:
        raise ValueError("no compatible FP8 ConfigCache entries in reference")
    return exact


def build(sources):
    samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    kept = skipped = 0
    for run, rows in enumerate(sources):
        for tag, m, n, k, sa, sb, device, cfg, timing in rows:
            if not (
                isinstance(timing, (float, int))
                and math.isfinite(timing)
                and timing > 0
                and valid(m, n, k, sa, sb, device, cfg)
            ):
                skipped += 1
                continue
            candidate = tuple(sorted({**DEFAULTS, **cfg}.items()))
            samples[m, n, k][run, tag, device][candidate].append(timing)
            kept += 1
    exact = {}
    groups = defaultdict(list)
    for (m, n, k), devices in samples.items():
        scores = shape_scores(devices)
        if scores:
            exact[key(m, n, k)] = choose([scores])
        if m > 32:
            groups[key((m + 63) // 64, n, k)].append(scores)
    buckets = {}
    for bucket, rows in groups.items():
        cfg = choose(rows)
        if cfg:
            buckets[bucket] = cfg
    print(
        f"{kept} valid samples, {skipped} skipped, "
        f"{len(exact)}/{len(samples)} shapes, {len(buckets)}/{len(groups)} buckets"
    )
    return {"exact": exact, "buckets": buckets}


def _check_profile(profile):
    if not isinstance(profile, dict) or not all(
        isinstance(profile.get(k), dict) for k in ("exact", "buckets")
    ):
        raise ValueError("expected a profile with exact and buckets mappings")


def fill_missing_buckets(profile, patch):
    """Add measured bucket primaries without overriding existing selections."""
    _check_profile(profile)
    if not isinstance(patch, dict) or set(patch) - {"buckets", "bucket_fallbacks"}:
        raise ValueError("expected a bucket patch")
    additions = patch.get("buckets")
    if not isinstance(additions, dict) or not additions:
        raise ValueError("expected a non-empty mapping of bucket primaries")
    buckets = dict(profile["buckets"])
    for bucket, cfg in additions.items():
        index, n, k = map(int, bucket.split(","))
        if (
            bucket != key(index, n, k)
            or not 1 <= index <= 16
            or (n, k) not in PROJECTIONS
            or not valid_config(cfg)
            or (cfg.get("FAMILY") and cfg["SPLIT_K"] != 1)
        ):
            raise ValueError(f"invalid bucket primary for {bucket}")
        buckets.setdefault(bucket, {**DEFAULTS, **cfg})
    result = {**profile, "buckets": buckets}
    fallbacks = patch.get("bucket_fallbacks", {})
    return result if fallbacks == {} else append_fallbacks(result, fallbacks)


def append_fallbacks(profile, additions, *, prefer_over_generic=False):
    """Append candidates, optionally promoting the first over a generic primary."""
    _check_profile(profile)
    if not isinstance(additions, dict) or not additions:
        raise ValueError("expected a non-empty mapping of fallback candidates")
    buckets = dict(profile["buckets"])
    fallbacks = dict(profile.get("bucket_fallbacks", {}))
    for bucket, configs in additions.items():
        if bucket not in profile["buckets"]:
            raise ValueError(f"missing primary for bucket {bucket}")
        index, n, k = map(int, bucket.split(","))
        if (
            index < 1
            or (n, k) not in PROJECTIONS
            or not isinstance(configs, list)
            or not configs
        ):
            raise ValueError(f"expected fallback candidates for bucket {bucket}")
        existing = list(fallbacks.get(bucket, []))
        primary = buckets[bucket]
        seen = [{**DEFAULTS, **cfg} for cfg in [primary, *existing]]
        for cfg in configs:
            if not valid_config(cfg) or cfg["SPLIT_K"] != 1:
                raise ValueError(f"invalid single-kernel fallback for bucket {bucket}")
            candidate = {**DEFAULTS, **cfg}
            if candidate not in seen:
                existing.append(candidate)
                seen.append(candidate)
        if (
            prefer_over_generic
            and not primary.get("FAMILY", 0)
            and configs[0].get("FAMILY")
        ):
            preferred = {**DEFAULTS, **configs[0]}
            buckets[bucket] = preferred
            existing = [primary] + [
                cfg for cfg in existing if {**DEFAULTS, **cfg} != preferred
            ]
        if existing:
            fallbacks[bucket] = existing
    return {**profile, "buckets": buckets, "bucket_fallbacks": fallbacks}


def update_exact(profile, updates):
    """Replace measured winners only when the input matches the expected policy."""
    _check_profile(profile)
    if not isinstance(updates, dict) or not updates:
        raise ValueError("expected a non-empty mapping of exact updates")
    exact = dict(profile["exact"])
    for shape, patch in updates.items():
        m, n, k = map(int, shape.split(","))
        if not isinstance(patch, dict) or set(patch) != {"previous", "preferred"}:
            raise ValueError(f"invalid exact update for {shape}")
        previous, preferred = patch["previous"], patch["preferred"]
        if (
            m < 1
            or (n, k) not in PROJECTIONS
            or not valid_config(previous)
            or not valid_config(preferred)
            or preferred["SPLIT_K"] != 1
        ):
            raise ValueError(f"invalid exact configuration for {shape}")
        current = exact.get(shape)
        if not valid_config(current) or {**DEFAULTS, **current} not in (
            {**DEFAULTS, **previous},
            {**DEFAULTS, **preferred},
        ):
            raise ValueError(f"missing or unexpected exact winner for {shape}")
        exact[shape] = {**DEFAULTS, **preferred}
    return {**profile, "exact": exact}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        type=Path,
        action="append",
        default=[],
        help="SQLite tuning database (repeatable)",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        action="append",
        default=[],
        help="Extracted p50 rows, optionally gzip compressed (repeatable)",
    )
    parser.add_argument(
        "--replay-db",
        type=Path,
        help="Pin per-device winners from a reference ConfigCache database",
    )
    parser.add_argument("--base-profile", type=Path, help="Existing inference profile")
    parser.add_argument(
        "--add-bucket-fallbacks",
        type=Path,
        help="JSON mapping bucket keys to ordered single-kernel candidates",
    )
    parser.add_argument(
        "--prefer-over-generic",
        action="store_true",
        help="Prefer the first supplied specialization over a FAMILY=0 bucket primary",
    )
    parser.add_argument(
        "--update-exact",
        type=Path,
        help="JSON mapping exact shape keys to previous and preferred configurations",
    )
    parser.add_argument(
        "--fill-missing-buckets",
        type=Path,
        help="JSON containing missing bucket primaries and optional ordered fallbacks",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = [p.resolve() for p in args.db + args.jsonl]
    patches = [
        p
        for p in (
            args.add_bucket_fallbacks,
            args.update_exact,
            args.fill_missing_buckets,
        )
        if p
    ]
    if args.prefer_over_generic and not args.add_bucket_fallbacks:
        parser.error("--prefer-over-generic requires --add-bucket-fallbacks")
    if args.base_profile or patches:
        if not args.base_profile or not patches or inputs or args.replay_db:
            parser.error(
                "use --base-profile with at least one profile patch and no timing inputs"
            )
        inputs = [args.base_profile.resolve(), *(p.resolve() for p in patches)]
    elif (not inputs and not args.replay_db) or len(set(inputs)) != len(inputs):
        parser.error("provide unique timing inputs or a --replay-db")
    if args.replay_db:
        inputs.append(args.replay_db.resolve())
    if args.out.resolve() in inputs or (
        args.out.exists() and any(args.out.samefile(p) for p in inputs)
    ):
        parser.error("output must be separate from the inputs")
    if args.base_profile:
        policy = json.loads(args.base_profile.read_text(encoding="utf-8"))
        if args.fill_missing_buckets:
            policy = fill_missing_buckets(
                policy,
                json.loads(args.fill_missing_buckets.read_text(encoding="utf-8")),
            )
        if args.add_bucket_fallbacks:
            policy = append_fallbacks(
                policy,
                json.loads(args.add_bucket_fallbacks.read_text(encoding="utf-8")),
                prefer_over_generic=args.prefer_over_generic,
            )
        if args.update_exact:
            policy = update_exact(
                policy, json.loads(args.update_exact.read_text(encoding="utf-8"))
            )
    else:
        policy = build(
            [from_db(p) for p in args.db] + [from_jsonl(p) for p in args.jsonl]
        )
        if args.replay_db:
            policy["device_exact"] = reference_configs(args.replay_db)
        elif not policy["exact"]:
            parser.error("no usable FP8 samples with shared candidates")
    args.out.write_text(
        json.dumps(policy, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
