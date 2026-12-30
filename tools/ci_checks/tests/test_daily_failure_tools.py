import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEGRADE = ROOT / "tools" / "degrade_stages.py"
RECORD = ROOT / "tools" / "record_failures.py"

# Same layout as the real conf/operators.yaml: column-0 `- id` entries under
# a top-level `ops:` key, two-space fields and stage entries.
OPERATORS_YAML = """ops:
- id: add
  description: add.
  for:
  - add.Tensor
  labels:
  - aten
  kind:
  - Math
  stages:
  - stable: '5.3'
- id: mul
  description: mul.
  for:
  - mul.Tensor
  labels:
  - aten
  kind:
  - Math
  stages:
  - stable: '5.3'
- id: relu
  description: relu.
  for:
  - relu
  labels:
  - aten
  kind:
  - Activation
  stages:
  - beta: '5.3'
"""


def test_degrade_stages_matches_real_yaml_format(tmp_path):
    from datetime import date, timedelta

    today = date.today()
    yaml_path = tmp_path / "operators.yaml"
    yaml_path.write_text(OPERATORS_YAML, encoding="utf-8")
    db_path = tmp_path / "daily_failures.json"
    db_path.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "run": "r1",
                        "date": (today - timedelta(days=1)).isoformat(),
                        "failed_ops": {"add": 1},
                    },
                    {
                        "run": "r2",
                        "date": today.isoformat(),
                        "failed_ops": {"add": 2},
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    r = subprocess.run(
        [
            sys.executable,
            str(DEGRADE),
            "--db",
            str(db_path),
            "--yaml",
            str(yaml_path),
            "--version",
            "5.4",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "add: stable -> beta" in r.stdout
    text = yaml_path.read_text(encoding="utf-8")
    assert "  stages:\n  - stable: '5.3'\n  - beta: '5.4'\n- id: mul" in text
    # mul has no failures, relu is already beta -> unchanged
    assert "- id: relu" in text and "alpha" not in text

    # Second run at the same version must not demote again.
    r2 = subprocess.run(
        [
            sys.executable,
            str(DEGRADE),
            "--db",
            str(db_path),
            "--yaml",
            str(yaml_path),
            "--version",
            "5.4",
        ],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0
    assert yaml_path.read_text(encoding="utf-8").count("- beta: '5.4'") == 1


def test_record_failures_merges_regular_and_quick_modes(tmp_path):
    node = "tests/test_binary.py::test_add[shape0]"
    regular = tmp_path / "regular_results.json"
    quick = tmp_path / "quick_results.json"
    regular.write_text(
        json.dumps({node: {"params": {}, "result": "failed", "opname": ["add"]}}),
        encoding="utf-8",
    )
    # Quick mode reruns the same node id and passes; it must not hide the failure.
    quick.write_text(
        json.dumps(
            {
                node: {"params": {}, "result": "passed", "opname": ["add"]},
                "tests/test_math.py::test_mul": {
                    "params": {},
                    "result": "failed",
                    "opname": ["mul"],
                },
            }
        ),
        encoding="utf-8",
    )
    db = tmp_path / "daily_failures.json"
    r = subprocess.run(
        [
            sys.executable,
            str(RECORD),
            "--run",
            "20260102",
            "--results",
            str(regular),
            "--results",
            str(quick),
            "--db",
            str(db),
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    data = json.loads(db.read_text(encoding="utf-8"))
    run = data["runs"][0]
    assert set(run["failed_ops"]) == {"add", "mul"}
    assert node in run["failed_tests"]
