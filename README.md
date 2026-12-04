# PointwiseDynamic reproducibility demo

This branch contains a standalone PointwiseDynamic demo and source snapshots of
the backend-specific implementations present in FlagGems upstream. The
standalone demo (`pointwise_dynamic.py`, `reproduce.py`, and `test_accuracy.py`)
currently runs on CUDA. Files under `backends/` and `shared/` are upstream
implementation references and retain their original `flag_gems.*` imports;
they are not imported by the standalone demo. Backend source and filenames are
listed in `reference/` as well for the pinned source-count audit.

## Backend coverage

| Device | Upstream source in this branch | Backend mapping |
| --- | --- | --- |
| NVIDIA H100 | `backends/nvidia/`, `shared/` | `_nvidia`; H100 uses the Hopper specialization |
| NVIDIA H20 | `backends/nvidia/`, `shared/` | `_nvidia`; same backend directory as H100 |
| Iluvatar V150 | `backends/iluvatar/`, `shared/` | `_iluvatar` policy/generator fork |
| T-Head 810E | `backends/thead/`, `shared/` | `_thead` policy and Mul implementation; no generator fork in upstream |
| Ascend 910B4 | `backends/ascend/`, `shared/` | generic `_ascend` implementation; no 910B4-specific directory or generator fork |
| Kunlunxin P800 | `backends/kunlunxin/`, `shared/` | `_kunlunxin` policy, generator fork, and operators |
| Hygon BW1100 | `backends/hygon/`, `shared/` | `_hygon` policy, generator fork, and operators |

Only backend material found in the pinned upstream source is included. NVIDIA
H100 and H20 share a backend; separate chip directories are unnecessary. The
Ascend sources are the generic Ascend backend and exclude the A5-specific
directory.

## Dependencies by backend

`requirements-demo.txt` groups common test tooling and the known framework
versions by backend. Install `pytest` from that file, then install the framework,
compiler, driver, and SDK packages from the appropriate vendor distribution.
The commented framework pins document the upstream environment; pip cannot
install them as-is because the vendors distribute custom wheels through their
own indexes. Use one vendor environment per machine/virtual environment; do not
combine the backend framework stacks.

| Backend | Framework/compiler environment |
| --- | --- |
| NVIDIA H100 / H20 | CUDA 12.8 PyTorch build and public `triton==3.6.0`. H100 artifact measured with PyTorch 2.11.0+cu128. |
| Iluvatar V150 | CoreX 4.5 vendor PyTorch (2.10.0+corex.4.5.0.20260804) and matching device runtime/compiler. |
| T-Head 810E | PPU SDK 2.0+ and vendor PyTorch (2.10.0+v0.1.0.ppu2.1.1); use the compiler shipped for that PPU environment. |
| Ascend 910B4 | CANN 8.5 compatible `torch==2.9.0+cpu` and `torch-npu==2.9.0`, plus matching CANN/runtime. |
| Kunlunxin P800 | XRE 5371 vendor Torch/plugin and compiler stack (upstream pin includes Torch 2.9.0+cu129 and `torch_plugin==0.1.0`). |
| Hygon BW1100 | DTK 2604 vendor PyTorch 2.9.0+das.opt1.dtk2604 and matching DTK runtime/compiler. |

The backend source snapshots may depend on upstream FlagGems integration and
vendor packages beyond the small pointwise test requirements. The standalone
test commands below do not validate those source snapshots.

## Tests

### NVIDIA H100

On the H100 machine, install a CUDA-enabled PyTorch build and public Triton 3.6.0,
then run:

```bash
python -m pip install -r requirements-demo.txt
python -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'triton==3.6.0'
python -m pytest -q test_accuracy.py
python reproduce.py --output results/h100.json
```

If the vendor wheel index provides PyTorch, install that build instead of the
example PyTorch index command. The reproduction driver rejects Triton builds
loaded from FlagTree, even if they report version 3.6.0. For a short, non-paper
smoke run:

```bash
python reproduce.py --quick --output results/smoke.json
```

### NVIDIA H20

Use the same CUDA backend and compatible CUDA PyTorch/public Triton environment
as H100, on the H20 host. Run the focused correctness suite and the smoke
reproduction:

```bash
python -m pytest -q test_accuracy.py
python reproduce.py --quick --output results/h20-smoke.json
```

The full reproduction can be run with a distinct output path. Its results must
not be presented as H100 measurements:

```bash
python reproduce.py --output results/h20.json
```

### Iluvatar V150, T-Head 810E, Ascend 910B4, Kunlunxin P800, Hygon BW1100

Install the matching vendor driver, SDK, PyTorch, and Triton/compiler packages
from the backend matrix above. The current standalone `test_accuracy.py` and
`reproduce.py` allocate CUDA tensors and call `torch.cuda`; they are not yet
runnable as-is on these five non-NVIDIA runtimes. To exercise PointwiseDynamic
on a supported vendor stack, use a full FlagGems checkout at the same upstream
revision as the source snapshots and run its generator correctness suite:

```bash
python -m pytest -q tests/test_pointwise_dynamic.py
```

Run that command from the FlagGems checkout with its backend test configuration
and vendor environment activated. The test suite exercises the shared
generator and policy behavior on `flag_gems.device`; it is not a direct test of
each demo operator snapshot. Kunlunxin is currently marked skipped for the whole
upstream file (`Issue #2836`), so that command will not execute generator tests
there. For Kunlunxin, use the vendor's integration suite or remove/resolve that
upstream skip before treating the run as coverage. Record the exact device and
compiler version with each result. These snapshots alone do not provide
standalone runtime support.

Per-device test command (from the full FlagGems checkout, with the matching
vendor environment active):

| Device | Command / coverage |
| --- | --- |
| Iluvatar V150 | `python -m pytest -q tests/test_pointwise_dynamic.py` |
| T-Head 810E | `python -m pytest -q tests/test_pointwise_dynamic.py` |
| Ascend 910B4 | `python -m pytest -q tests/test_pointwise_dynamic.py` |
| Kunlunxin P800 | Upstream test file is globally skipped; run vendor integration tests or resolve the skip first. |
| Hygon BW1100 | `python -m pytest -q tests/test_pointwise_dynamic.py` |

## Artifact contents

- `pointwise_dynamic.py`: standalone Triton PointwiseDynamic operators.
- `reproduce.py`: H100 accuracy, performance, and source-audit driver.
- `test_accuracy.py`: standalone CUDA accuracy tests.
- `shared/` and `backends/`: extracted upstream files grouped by shared code
  and backend; their original package imports are preserved.
- `reference/`: pinned upstream source used by the paper's static source audit.
- `results/h100.json`: checked-in H100 machine-readable measurement artifact.

The reference source snapshot is pinned to commit
`ff7102e53df794a4d3371f48e517151e0c370ae5`; the separately grouped files under
`shared/` and `backends/` were copied from FlagGems `origin/master` at
`09eccb25eda1b3426d0e8cca0e56b8b946e1466d`.
