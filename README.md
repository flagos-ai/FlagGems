# FlagGems PointwiseDynamic demo

This branch follows the FlagGems layout. Operator functions live in
`src/flag_gems/ops`, backend-specific code in
`src/flag_gems/runtime/backend`, accuracy tests in `tests`, benchmarks in
`benchmark`, and paper data tools in `tools`. The demo exercises the
PointwiseDynamic implementations of add, multiply, GELU, and SiLU.

## Hardware and compilers

Use a single idle accelerator. On H100 and H20, activate Conda in the SSH job.
On the five other machines, enter the existing development container with
`docker exec -it huangyiqun_1 /bin/bash`. Keep device visibility settings in
the experiment shell. Choose the IDs for your machine after checking the
device utility. The recorded runs used device index 0 on each platform
except P800, which used index 1.

| Run ID | Device | PyTorch stack | Triton distribution |
| --- | --- | --- | --- |
| `h100` | NVIDIA H100 80GB HBM3 | Python 3.12, PyTorch 2.11.0+cu128 | Upstream `triton==3.6.0` |
| `h20` | NVIDIA H20-3e | Python 3.12, PyTorch 2.14.0+cu130 | Upstream `triton==3.6.0` |
| `v150` | Iluvatar BI-V150 OAM | Python 3.12, CoreX 4.4.0, PyTorch 2.7.1 | `triton==3.1.0+corex.4.4.0` |
| `810e` | T-Head PPU-ZW810E | Python 3.12, PPU SDK, PyTorch 2.10.0 | `triton==3.7.1+v0.1.0.ppu2.2.0` |
| `910b4` | Ascend 910B4 | Python 3.11, CANN 9.0.0, PyTorch 2.9.0+cpu, torch-npu 2.9.0.post2 | `triton==3.5.0`, then `triton-ascend==3.2.1` |
| `p800` | Kunlunxin P800 OAM | Python 3.10, PyTorch 2.9.0+cu129 and torch-plugin 0.1.0 | `triton==3.6.0+gitcd2d6c1b` |
| `bw1100` | Hygon BW1100 series, enumerated as BW1101 | Python 3.10, DTK 26.04, PyTorch 2.10.0+das.opt1.dtk2604.20260325.g6b060a | `triton==3.5.1+das.opt1.dtk2604.torch290` |

### NVIDIA

In a Conda environment with the corresponding CUDA-enabled PyTorch build,
install upstream [Triton 3.6.0 from PyPI](https://pypi.org/project/triton/3.6.0/).
The runner checks the imported package and its owning distribution before
accuracy tests, and the benchmark repeats the check for its own process.
Use the SHA-256 on the PyPI release page if downloading the wheel via a mirror.

```bash
python -m pip --isolated install --index-url https://pypi.org/simple \
  --no-deps --only-binary=:all: 'triton==3.6.0'
python -m pip install -r requirements-demo.txt
export CUDA_VISIBLE_DEVICES=0
# Set PYTHONPATH before benchmarking if the image injected a compiler checkout.
export PYTHONPATH="$PWD/src"
```

On the H20 CUDA 13 image, make CUDA 12.8 runtime libraries available to
Triton 3.6.0 for a cold compilation. Use a clean environment that exposes the
CUDA PyTorch packages and the upstream Triton wheel. The default image can
inject its own Triton from `/opt/flagtree`. The recorded run used the
Conda-derived `upstream-only` environment with the following CUDA runtime:

```bash
python -m pip install --no-deps 'nvidia-cuda-runtime-cu12==12.8.90'
cuda12="$(python -c 'from importlib.metadata import distribution; print(distribution("nvidia-cuda-runtime-cu12").locate_file("nvidia/cuda_runtime/lib"))')"
export LD_LIBRARY_PATH="$cuda12${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

On jobs with automatic shell setup, invoke the runner with
`env -u BASH_ENV -u ENV bash --noprofile --norc tools/run_pointwise.sh` and
the arguments below. Set `PYTHONPATH="$PWD/src"` in the calling shell after
activating Conda.

### Vendor containers

Preserve the vendor PyTorch and SDK from the table. The vendor wheels in the
table are distributed through the corresponding FlagOS package index. For
example, from the matching container use the following commands with
`vendor=iluvatar` and `compiler=3.1.0+corex.4.4.0`, or substitute the values
above for T-Head, Kunlunxin, or Hygon.

```bash
index="https://resource.flagos.net/repository/flagos-pypi-${vendor}/simple"
python -m pip --isolated install --index-url "$index" --no-deps "triton==$compiler"
```

Use an isolated Python environment when the container's default environment
already loads a different compiler or an editable FlagGems checkout. Keep the
vendor PyTorch available in that environment. Use the following target settings
in addition to the usual SDK environment.

- **V150** uses `CUDA_VISIBLE_DEVICES`. For CoreX 4.4.0, keep
  `/usr/local/corex-4.4.0/lib64/python3/dist-packages` on `PYTHONPATH` when
  PyTorch is supplied directly by CoreX.
- **810E** uses `CUDA_VISIBLE_DEVICES` and the PPU SDK environment. The demo
  lowers GELU's `erf` and `tanh` through Triton arithmetic on this SDK.
- **910B4** uses `ASCEND_RT_VISIBLE_DEVICES`. Source the CANN 9.0 environment,
  then install the two Triton packages in order. The Ascend wheel supplies the
  device compiler and overlays files from the base package.

  ```bash
  source /usr/local/Ascend/cann/set_env.sh
  index=https://resource.flagos.net/repository/flagos-pypi-ascend/simple
  python -m pip --isolated install --index-url "$index" --no-deps 'triton==3.5.0'
  python -m pip --isolated install --index-url "$index" --no-deps 'triton-ascend==3.2.1'
  export ASCEND_RT_VISIBLE_DEVICES=0
  ```
- **P800** uses the vendor PyTorch CUDA-compatible API. The runner calls
  `python -S` and explicitly loads the XPU PyTorch hook to avoid the image's
  editable FlagGems finder. Set `PYTHONPATH` to the compiler environment's
  site-packages followed by the vendor PyTorch environment's site-packages.
  Set `CUDA_VISIBLE_DEVICES`, `XPU_VISIBLE_DEVICES`, and
  `XPU_EVENT_KL3_ENABLE=1` for the Dakota XPU event interface.
- **BW1100** uses `HIP_VISIBLE_DEVICES`. Source `/opt/dtk/env.sh`, set
  `TRITON_HIP_CLANG_PATH=/opt/dtk/aillvm/bin/clang-18` and
  `AMDGCN_USE_BUFFER_OPS=0` for the DTK 26.04 compiler combination. Keep the
  vendor wheel's backend entry points isolated from any preinstalled compiler.

## Reproduce the measurements

Check out the measured revision named in the paper with a clean tracked
working tree. From the root, give the run ID, a new result root, and optionally
the path to the Python executable prepared above. Example on H100:

```bash
tools/run_pointwise.sh h100 "$PWD/results/paper" "$(command -v python)"
```

Repeat on each machine with its run ID and compiler environment. The script
captures the device utility output, 19 accuracy tests in JUnit XML, and the
56-case operator matrix in JSONL. H100 also runs the CUDA Jiterator comparison
and the nine-case rank and traversal ablation. Save each chip's output
directory and copy those directories to the same results root on H100. The
`cache/` directories can be left on the machines. A finalized JSONL starts
with environment and source metadata and ends with an `end` record. Failed
cases carry a reason and contribute to the run's nonzero exit status.

The operator sweep uses square tensors with sides 1024, 2048, 4096, and 8192
and seed 42. At each size it runs FP16 and FP32 contiguous add, multiply, GELU
and SiLU, plus both-transposed, one-transposed and row-broadcast add. It checks
generated outputs against the same device's eager PyTorch operations before
timing. Speedup is ATen milliseconds divided by PointwiseDynamic milliseconds.
Effective GB/s is logical bytes divided by event time, including logical reads
of broadcast elements. Each reported latency is the median of 101 accelerator
event samples after 25 warmup calls. Inputs and output allocation follow the
operator's natural interface. For small shapes, eager event time is sensitive
to host submission.

The rank ablation directly calls the generated wrappers with preallocated
outputs. It splits the outer dimension of a fixed 4096-by-4096 mixed-layout
buffer through rank 6. The contiguous reference measures the rank-1 wrapper
on flat views and the forced rank-2 wrapper. Further cases swap traversal through transposed views or
allocate column-major output. The JSONL records emitted module line counts,
hashes, device event time, and median host submission over 31 calls.

## Regenerate the paper tables

The branch includes the recorded seven-device inputs under `evidence/`.
Verify the published data without an accelerator by running the collector on
that directory.

```bash
python tools/collect_pointwise_paper.py evidence --out results/verify-paper
```

Use the historical FlagGems source revision pinned by the paper. The H100 study
repository already contains the Git object. A separate full upstream checkout
containing that revision also works with `--repo`. The packaged repository
includes the Git object on its `paper-source-audit` ref. This audit scans the shared
operator definition directories and emits declared policies and backend
generator evidence. Run the extractor from the demo checkout with the seven
result directories present.

```bash
python tools/audit_pointwise_source.py --repo /home/hyq/FlagGems \
  --ref ff7102e53df794a4d3371f48e517151e0c370ae5 \
  > results/paper/upstream-audit.json
python tools/collect_pointwise_paper.py results/paper \
  --out /home/hyq/FlagGems-paper/paper/generated
cd /home/hyq/FlagGems-paper/paper
bash build.sh
```

The extractor checks the common case matrix, source revision, device identity,
and NVIDIA compiler provenance. It emits the paper macros, policy and
measurement tables, and a machine-readable data summary. The device support
table counts passes over all planned tests and cases. Its speedup column is
the geometric mean over successfully timed cases.

## Revision of the original manuscript

The H100 operator-performance table uses the master-derived PointwiseDynamic
kernels for `isfinite`, `isclose`, and `l1_loss` with no reduction. The
benchmark compares each to the corresponding PyTorch eager operation. Its
three matrix sizes and two dtypes are fixed before timing. The paper reports
the largest size, and the raw data includes the smaller cases at which some
operators are slower. The kernels are taken from FlagGems master revision
`09eccb25eda1b3426d0e8cca0e56b8b946e1466d`. The demo supplies a
portable finite-value predicate for the predicate kernels and retains only
the elementwise L1 path.

After preparing the device environment above, set its vendor explicitly and
run the example suite with the same Python interpreter as the layout suite.
For P800, prepend the documented `-S tools/kunlunxin_python.py` wrapper.
For H20, use the isolated upstream Triton environment and clear any startup
script that inserts the image's compiler into `PYTHONPATH`.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export FLAGGEMS_DEVICE_VENDOR=nvidia   # Replace with the target vendor.
python benchmark/pointwise_examples.py --expect-vendor "$FLAGGEMS_DEVICE_VENDOR" \
  --output results/revision/h100/examples.jsonl
```

The archived runs contain 119 passing timings across seven devices out of
126 planned cases. The H20 FP32 `isclose` case at side 8192 ran out of
available device memory. The exploratory P800 L1 case yielded no result.
Use `--operators isfinite isclose` with the P800 wrapper to reproduce the
12 archived predicate cases. The other five devices completed all 18 cases.

The `cumsum` comparison is a separate master prefix-scan experiment. It loads
the scan source from the fixed Git object, tests both axes against native ATen,
and records only correctness-passing cases as timings. A nonzero exit status
indicates at least one failed scan case. The paper reports the pass count and
the passing fp32 comparison at side 1024.

```bash
# On H100, with the same NVIDIA environment.
python benchmark/cumsum_reference.py --upstream-repo /home/hyq/FlagGems \
  --output results/revision/h100/cumsum.jsonl
```

To rebuild the original manuscript's tables from the checked-in evidence:

```bash
mkdir -p results
python tools/audit_pointwise_source.py --repo /home/hyq/FlagGems \
  --ref 09eccb25eda1b3426d0e8cca0e56b8b946e1466d \
  > results/master-audit.json
cmp results/master-audit.json evidence/revision/master-audit.json
python tools/refresh_paper_revision.py evidence --out results/revision-tables
```

The original layout, Jiterator, and rank experiments remain under the
per-device evidence directories. The revision's source audit, elementwise
examples, and scan comparison are under `evidence/revision/`. Table 1 shows
the master policy declarations at Triton major version 3 and uses the
recorded add configuration for backends measured in the demo. `C` denotes a
core-count-dependent limit for an unmeasured backend.
