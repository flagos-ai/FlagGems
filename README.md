# FlagGems PointwiseDynamic demo

This branch follows the FlagGems layout. Operator functions live in
`src/flag_gems/ops`, backend-specific code in
`src/flag_gems/runtime/backend`, accuracy tests in `tests`, benchmarks in
`benchmark`, and paper data tools in `tools`. The demo contains ten
selected PointwiseDynamic forward operators: add, multiply, GELU, isclose,
isinf, softplus, binary cross entropy with logits, masked_fill, ldexp,
and isfinite. It pins operator sources to FlagGems master
revision 09eccb25eda1b3426d0e8cca0e56b8b946e1466d.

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

From a clean Git checkout, run the benchmark for the matching accelerator.
Select the vendor environment described above. For example, on H100:

    bash tools/run_pointwise.sh h100 "$PWD/results/paper" "$(command -v python)"

The output directory must be new. The script captures the device report,
17 layout and accuracy tests, and 100 reference-checked operator/layout
cases. On P800, each size and precision uses a separate benchmark process
and records a separate JSONL file. The collector verifies each file
before checking coverage of the full matrix. To reuse a compiled cache
for the same device and compiler, set `FLAGGEMS_CACHE_DIR` and
`TRITON_CACHE_DIR` before invoking the runner. H100 also records Jiterator
for add and the nine-case rank and
traversal experiment. Each JSONL ends with a count of cases and failures.
Failed cases carry a reason, and the paper collector requires the
entire measured suite to pass.

The operator matrix uses square sides 1024, 2048, 4096, and 8192. It uses
FP16 and FP32 except for unweighted, unreduced binary cross entropy with
logits, which is evaluated in FP32. The loss uses the master scalar
formula with a portable, compensated log1p. The portable isinf predicate
implements the master check with an absolute value and an infinity
comparison. The ldexp benchmark uses the master's floating-exponent
path with exponents sampled from -4 to 4 and stored in the same floating
dtype as the input. T-Head and Kunlunxin lower the same calculation
with `exp(exponent * ln(2))`. The masked_fill benchmark uses a Boolean mask
prepared before timing and a fill value of 0.25. The isfinite inputs
include finite values, positive and negative infinity, and NaN.

The baseline is the corresponding eager PyTorch call on each device, with
identical input tensors and output allocation conventions. The isclose
comparison uses the same default tolerances and NaN-equality flag on both
paths. This includes matching special values and deliberately nearby
inputs. Timing uses the median of 101 accelerator events after 25 warmup
calls. Effective bandwidth is logical bytes per event time, counting
one byte for Boolean masks and outputs and one logical read per result
for the broadcast operand. The rank experiment calls generated add wrappers
with preallocated output and reports host submit time independently.
It keeps element count and physical strides fixed across the mixed-rank
sweep, and varies traversal in separate cases.

## Rebuild the paper data

The replayable timing, correctness, and provenance inputs are checked in
under evidence. The collector generates the per-platform, per-operator
speedup table for contiguous 8192-by-8192 inputs separately for each
measured precision, along with the add layout, Jiterator, and rank
results. Run the collector:

    python3 tools/collect_pointwise_paper.py evidence --out results/tables

The accompanying FlagGems-paper checkout can regenerate its tables and
figures and build the PDF with pdflatex and BibTeX:

    cd ../FlagGems-paper/paper
    bash build.sh --tables

To verify the upstream source metadata independently, use a checkout of
the FlagGems upstream repository containing the fixed master commit:

    mkdir -p results
    python3 tools/audit_pointwise_source.py --repo /path/to/upstream/FlagGems \
      --ref 09eccb25eda1b3426d0e8cca0e56b8b946e1466d > results/master-audit.json
    cmp results/master-audit.json evidence/master-audit.json

The correctness and timing records name the exact measured demo commit
for each device, also listed in `evidence/source_revisions.json`. The
T-Head and Kunlunxin measurements use the revision with their ldexp
override. The other devices use the unchanged shared kernels from the
earlier revision. Both measured source revisions are in the release history.
