# PointwiseDynamic reproducibility demo

This branch is a standalone artifact for the PointwiseDynamic paper. It keeps
only the operator implementation, correctness tests, performance experiments,
and the pinned PointwiseDynamic source snapshot needed for static code counts.
It does not import FlagGems or FlagTree.

## Environment

- NVIDIA H100 80GB HBM3 for the paper numbers
- Python 3.12 and PyTorch 2.11.0+cu128
- upstream PyPI `triton==3.6.0`

Install the direct dependency set into an environment that already has a
CUDA-enabled PyTorch build:

```bash
python -m pip install -r requirements-demo.txt
```

The driver rejects a Triton import whose path contains `FlagTree`, even when
that package reports version 3.6.0.

## One-command reproduction

Run every accuracy case, H100 performance experiment, rank/layout intervention,
Jiterator comparison, and pinned-source audit with:

```bash
python reproduce.py --output results/h100.json
```

`results/h100.json` is the checked-in machine-readable H100 paper artifact.
The report always records the actual device, so the same full command can be
run on another Triton-compatible accelerator with a platform-specific output
name, for example `--output results/mi300x.json`. Jiterator is recorded as
unavailable on platforms that do not expose it. For development, use the
non-authoritative smoke workload:

```bash
python reproduce.py --quick --output results/smoke.json
```

Run the focused accuracy tests with:

```bash
python -m pytest -q test_accuracy.py
```

Runtime values for chips other than the measured H100 are represented as `*`
in the paper until this same driver is ported and run on that platform. Static
fork counts come from the vendored source snapshot at commit
`ff7102e53df794a4d3371f48e517151e0c370ae5`; they do not claim runtime support.

## Artifact contents

- `pointwise_dynamic.py`: pure Triton 3.6 PointwiseDynamic operators.
- `reproduce.py`: the one-command accuracy, performance, and source audit.
- `test_accuracy.py`: focused pytest accuracy coverage.
- `reference/`: decorated PointwiseDynamic operator definitions, the shared
  generator/policy record, and backend generator forks from the pinned revision.
- `LICENSE`: Apache-2.0 license.
