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

import importlib
import sys

import pytest
import torch
import torch.nn.functional as F

import flag_gems

from . import accuracy_utils as utils

try:
    from transformer_engine.pytorch import cpp_extensions as tex

    TE_OP = getattr(tex, "swiglu", None)
except ImportError:
    TE_OP = None
except RuntimeError as te_import_error:
    # The installed transformer-engine here is only the PyPI metapackage, so
    # transformer_engine.common aborts while importing and turns the whole
    # module uncollectable.  The TE reference op has no GCU implementation
    # (torch aten/TE not supported on this backend), so skip the module on
    # enflame with the real cause instead of failing collection for every
    # operator of the run.
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU: transformer-engine metapackage has no framework "
            f"extension ({te_import_error}); the TE reference op is not "
            "supported on this backend (torch aten/TE not supported on GCU)",
            allow_module_level=True,
        )
    raise


def generate_input(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    return torch.randn(shape, dtype=dtype, device=device).contiguous()


def filter_valid_shapes(shapes: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    valid_shapes = []
    for shape in shapes:
        if not shape:
            continue
        if shape[-1] % 2 == 0:
            valid_shapes.append(shape)
    return valid_shapes


VALID_POINTWISE_SHAPES = filter_valid_shapes(utils.SWIGLU_SPECIAL_SHAPES)


@pytest.mark.swiglu
@pytest.mark.skipif(
    flag_gems.vendor_name == "mthreads",
    reason="swiglu rejects MUSA tensors on mthreads",
)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro",
    reason="swiglu rejects tensors on tsingmicro",
)
@pytest.mark.parametrize("shape", VALID_POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_swiglu(shape: tuple[int, ...], dtype: torch.dtype):
    torch.manual_seed(42)
    device = flag_gems.device

    input_tensor = generate_input(shape, dtype, device)

    if TE_OP is not None:
        if flag_gems.vendor_name == "kunlunxin":
            otype = {
                torch.float16: tex.DType.kFloat16,
                torch.bfloat16: tex.DType.kBFloat16,
                torch.float32: tex.DType.kFloat32,
            }[dtype]
            ref_out = TE_OP(input_tensor, None, otype=otype)
            # TE's swiglu flattens leading dims to 2D; restore the original shape.
            ref_out = ref_out.view(
                *input_tensor.shape[:-1], input_tensor.shape[-1] // 2
            )
        else:
            ref_out = TE_OP(input_tensor, quantizer=None)
        ref_out = utils.to_reference(ref_out.to(device))
    else:
        # TransformerEngine is unavailable (e.g. on Ascend), so the golden is
        # the torch reference: silu on the first half times the second half.
        x1, x2 = input_tensor.float().chunk(2, dim=-1)
        ref_out = utils.to_reference(torch.nn.functional.silu(x1) * x2)

    res_out = flag_gems.swiglu(input_tensor, quantizer=None)

    utils.gems_assert_close(res_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# Hygon backend suite: shared with hcu_accuracy.py (--cases-attr HYGON_CASES)
# ---------------------------------------------------------------------------

OP_NAME = "swiglu"
ON_HYGON = flag_gems.vendor_name == "hygon"
HYGON_VERSIONS = ("v0", "v1", "v2")

# Official shapes from benchmark/core_shapes.yaml (defined once there; listed
# here only by tuple for accuracy coverage across all three float dtypes).
_OFFICIAL_SHAPES = (
    (4, 32),
    (256, 128),
    (8192, 128),
    (15000, 128),
    (2560, 2048),
    (15000, 2048),
)


def _case(case_id: str, shape: tuple[int, ...], dtype: torch.dtype, **extra) -> dict:
    item = {"id": case_id, "shape": shape, "dtype": dtype, "layout": "contiguous"}
    item.update(extra)
    return item


def _dtype_tag(dtype: torch.dtype) -> str:
    return {
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.float32: "fp32",
    }[dtype]


HYGON_CASES: list[dict] = []

# 1. Official benchmark shapes x {fp16, bf16, fp32}
for _sh in _OFFICIAL_SHAPES:
    for _dt in (torch.float16, torch.bfloat16, torch.float32):
        HYGON_CASES.append(
            _case(f"official_{'x'.join(map(str, _sh))}_{_dtype_tag(_dt)}", _sh, _dt)
        )

# 2. LLM FFN probe shapes, odd-H non-vector-aligned tails, and multi-dim shapes
for _sh, _dt in (
    ((1, 7168), torch.bfloat16),
    ((32, 11008), torch.bfloat16),
    ((128, 28672), torch.bfloat16),
    ((2048, 8192), torch.bfloat16),
    ((1, 2), torch.float16),
    ((7, 6), torch.bfloat16),
    ((33, 258), torch.bfloat16),  # H=129 (odd)
    ((333, 258), torch.float16),  # prime M=333, odd H=129
    ((17, 1030), torch.float32),  # odd M=17, odd H=515
    ((64,), torch.bfloat16),  # 1D input
    ((3, 17, 256), torch.bfloat16),  # 3D input
    ((2, 5, 9, 130), torch.float16),  # 4D input with odd H=65
):
    HYGON_CASES.append(
        _case(f"tail_{'x'.join(map(str, _sh))}_{_dtype_tag(_dt)}", _sh, _dt)
    )

# 3. Empty tensors (both M==0 and H==0)
for _sh in ((0, 128), (4, 0), (2, 0, 64)):
    HYGON_CASES.append(
        _case(f"empty_{'x'.join(map(str, _sh))}_bf16", _sh, torch.bfloat16)
    )

# 4. Non-contiguous layouts embedded inside sentinel-guarded backing storage
for _layout, _sh, _dt in (
    ("row_padded", (64, 256), torch.bfloat16),
    ("row_padded_odd_h", (37, 258), torch.float16),
    ("col_step2", (32, 128), torch.bfloat16),
    ("transposed_2d", (48, 64), torch.float32),
    ("transposed_3d", (8, 16, 128), torch.bfloat16),
    ("broadcast_rows", (16, 256), torch.bfloat16),
    ("sliced_offset", (29, 192), torch.float16),
    ("single_row_odd_stride", (1, 64), torch.bfloat16),
):
    HYGON_CASES.append(
        _case(
            f"strided_{_layout}_{'x'.join(map(str, _sh))}_{_dtype_tag(_dt)}",
            _sh,
            _dt,
            layout=_layout,
        )
    )

# 5. Extreme finite values (large negative/positive x_a testing exp(-x_a) stability)
for _dt in (torch.float16, torch.bfloat16, torch.float32):
    HYGON_CASES.append(
        _case(f"extremes_16x64_{_dtype_tag(_dt)}", (16, 64), _dt, layout="extremes")
    )

SMALL_CASE_ID = "official_4x32_bf16"
LARGE_CASE_ID = "official_15000x2048_bf16"


def _seed_from_id(case_id: str) -> int:
    acc = 2166136261
    for ch in case_id.encode("utf-8"):
        acc = ((acc ^ ch) * 16777619) & 0x7FFFFFFF
    return acc


def _build_on_cpu(case: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (backing_storage_cpu, view_cpu) deterministically on CPU."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(_seed_from_id(case["id"]))
    shape = case["shape"]
    dtype = case["dtype"]
    layout = case["layout"]

    if any(d == 0 for d in shape):
        t = torch.empty(shape, dtype=dtype, device="cpu")
        return t, t

    if layout == "contiguous":
        # Guard with leading/trailing sentinel elements in flat 1D backing
        numel = 1
        for d in shape:
            numel *= d
        backing = torch.randn(numel + 32, generator=gen, dtype=dtype, device="cpu")
        view = backing[16 : 16 + numel].view(shape)
        return backing, view

    if layout in ("row_padded", "row_padded_odd_h"):
        rows, cols = shape
        backing = torch.randn(
            (rows + 4, cols + 64), generator=gen, dtype=dtype, device="cpu"
        )
        view = backing[2 : 2 + rows, :cols]
        return backing, view

    if layout == "col_step2":
        rows, cols = shape
        backing = torch.randn(
            (rows, cols * 2), generator=gen, dtype=dtype, device="cpu"
        )
        view = backing[:, ::2]
        return backing, view

    if layout == "transposed_2d":
        rows, cols = shape
        backing = torch.randn((cols, rows), generator=gen, dtype=dtype, device="cpu")
        view = backing.transpose(0, 1)
        return backing, view

    if layout == "transposed_3d":
        b0, b1, cols = shape
        backing = torch.randn((b1, b0, cols), generator=gen, dtype=dtype, device="cpu")
        view = backing.transpose(0, 1)
        return backing, view

    if layout == "broadcast_rows":
        rows, cols = shape
        backing = torch.randn((1, cols), generator=gen, dtype=dtype, device="cpu")
        view = backing.expand(rows, cols)
        return backing, view

    if layout == "sliced_offset":
        rows, cols = shape
        backing = torch.randn(
            (rows + 10, cols + 48), generator=gen, dtype=dtype, device="cpu"
        )
        view = backing[5 : 5 + rows, 16 : 16 + cols]
        return backing, view

    if layout == "single_row_odd_stride":
        rows, cols = shape
        backing = torch.randn(cols + 128, generator=gen, dtype=dtype, device="cpu")
        view = torch.as_strided(
            backing, size=(rows, cols), stride=(777, 1), storage_offset=16
        )
        return backing, view

    if layout == "extremes":
        rows, cols = shape
        half = cols // 2
        vals = torch.tensor(
            [
                -100.0,
                -89.0,
                -50.0,
                -20.0,
                -1.0,
                -0.0,
                0.0,
                1.0,
                20.0,
                50.0,
                89.0,
                100.0,
            ],
            dtype=torch.float32,
        )
        idx = torch.randint(0, len(vals), (rows, half), generator=gen)
        x1 = vals[idx].to(dtype)
        x2 = torch.randn((rows, half), generator=gen, dtype=dtype, device="cpu")
        backing = torch.cat([x1, x2], dim=-1).contiguous()
        return backing, backing

    raise ValueError(f"unknown layout {layout!r}")


def _reference_cpu(x_cpu: torch.Tensor) -> torch.Tensor:
    x1, x2 = x_cpu.float().chunk(2, dim=-1)
    return (F.silu(x1) * x2).to(x_cpu.dtype)


def _materialize_on_device(
    backing_cpu: torch.Tensor, view_cpu: torch.Tensor, device
) -> tuple[torch.Tensor, torch.Tensor]:
    if view_cpu.numel() == 0:
        dev_t = view_cpu.to(device)
        return dev_t, dev_t
    backing_dev = backing_cpu.to(device)
    view_dev = torch.as_strided(
        backing_dev,
        size=view_cpu.shape,
        stride=view_cpu.stride(),
        storage_offset=view_cpu.storage_offset(),
    )
    return backing_dev, view_dev


def run_case(op, case: dict) -> None:
    """Run one case on the accelerator and compare against the CPU golden."""
    backing_cpu, view_cpu = _build_on_cpu(case)
    expected = _reference_cpu(view_cpu)

    backing_dev, view_dev = _materialize_on_device(
        backing_cpu, view_cpu, flag_gems.device
    )
    backing_before = backing_dev.clone()

    returned = op(view_dev)
    torch.cuda.synchronize()

    expected_shape = (*view_cpu.shape[:-1], view_cpu.shape[-1] // 2)
    assert isinstance(returned, torch.Tensor)
    assert tuple(returned.shape) == expected_shape
    assert returned.dtype == view_cpu.dtype
    assert returned.device.type == view_dev.device.type
    assert returned.is_contiguous()
    # Input storage (including sentinel regions outside the view) must stay untouched.
    assert torch.equal(backing_dev.cpu(), backing_before.cpu())
    if returned.numel() > 0 and view_dev.numel() > 0:
        assert returned.data_ptr() != backing_dev.data_ptr()

    if expected.numel() == 0:
        assert torch.equal(returned.cpu(), expected)
    else:
        utils.gems_assert_close(returned.cpu(), expected, case["dtype"])


@pytest.mark.swiglu
@pytest.mark.skipif(not ON_HYGON, reason="Hygon swiglu backend suite")
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize("case", HYGON_CASES, ids=[c["id"] for c in HYGON_CASES])
def test_swiglu_hygon(monkeypatch, version: str, case: dict):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    run_case(flag_gems.swiglu, case)


def _native_op():
    return importlib.import_module("flag_gems.fused.swiglu").swiglu


# Native fused/swiglu.py has a known ZeroDivisionError when shape[-1] == 0;
# keep it untouched and run all other cases against it.
_NATIVE_CASES = [c for c in HYGON_CASES if c["shape"][-1] != 0]


@pytest.mark.swiglu
@pytest.mark.skipif(not ON_HYGON, reason="exercise native Triton reference on Hygon")
@pytest.mark.parametrize("case", _NATIVE_CASES, ids=[c["id"] for c in _NATIVE_CASES])
def test_swiglu_hygon_native(case: dict):
    run_case(_native_op(), case)


SHARED_UNSUPPORTED = [
    (
        "odd_last_dim",
        lambda x: ((torch.randn((4, 31), dtype=x.dtype, device=x.device),), {}),
        "even",
    ),
    (
        "cpu_tensor",
        lambda x: ((torch.randn((4, 32), dtype=torch.bfloat16, device="cpu"),), {}),
        "CPU|CUDA|accelerator",
    ),
]

HYGON_ONLY_UNSUPPORTED = [
    (
        "not_a_tensor",
        lambda x: (([1.0, 2.0],), {}),
        "Tensor",
    ),
    (
        "scalar_0d",
        lambda x: ((torch.randn((), dtype=x.dtype, device=x.device),), {}),
        "1D|dimension",
    ),
    (
        "unsupported_int32",
        lambda x: ((torch.ones((4, 32), dtype=torch.int32, device=x.device),), {}),
        "fp16|bf16|fp32|dtype|supported",
    ),
    (
        "unsupported_fp64",
        lambda x: ((torch.randn((4, 32), dtype=torch.float64, device=x.device),), {}),
        "fp16|bf16|fp32|dtype|supported",
    ),
    (
        "non_none_quantizer",
        lambda x: ((x,), {"quantizer": object()}),
        "quantizer",
    ),
]


@pytest.mark.swiglu
@pytest.mark.skipif(not ON_HYGON, reason="Hygon contract rejection checks")
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize(
    "builder,match",
    [(fn, m) for _, fn, m in SHARED_UNSUPPORTED + HYGON_ONLY_UNSUPPORTED],
    ids=[name for name, _, _ in SHARED_UNSUPPORTED + HYGON_ONLY_UNSUPPORTED],
)
def test_swiglu_hygon_rejects_unsupported(
    monkeypatch, version: str, builder, match: str
):
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    valid = torch.randn((4, 32), dtype=torch.bfloat16, device=flag_gems.device)
    args, kwargs = builder(valid)
    with pytest.raises((ValueError, NotImplementedError), match=match):
        flag_gems.swiglu(*args, **kwargs)


@pytest.mark.swiglu
@pytest.mark.skipif(not ON_HYGON, reason="shared contract checks on native swiglu")
@pytest.mark.parametrize(
    "builder,match",
    [(fn, m) for _, fn, m in SHARED_UNSUPPORTED],
    ids=[name for name, _, _ in SHARED_UNSUPPORTED],
)
def test_swiglu_hygon_native_rejects_unsupported(builder, match: str):
    valid = torch.randn((4, 32), dtype=torch.bfloat16, device=flag_gems.device)
    args, kwargs = builder(valid)
    with pytest.raises((ValueError, NotImplementedError), match=match):
        _native_op()(*args, **kwargs)


class _LaunchRecorder:
    def __init__(self, tag: str, launches: list[str]):
        self.tag = tag
        self.launches = launches

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.launches.append(self.tag)


@pytest.mark.swiglu
@pytest.mark.skipif(not ON_HYGON, reason="Hygon large-negative/huge-x2 stability check")
@pytest.mark.parametrize("version", HYGON_VERSIONS)
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_swiglu_hygon_extreme_large_scale(
    monkeypatch, version: str, dtype: torch.dtype
):
    """Verify finite large-negative x1 paired with huge x2 (e.g. (-88.0, 1e38)).

    Covers all three kernel dispatch families (flat / narrow_2d / row_slice)
    so `_silu_f32` avoids subnormal reciprocal flush-to-zero across v0/v1/v2.
    """
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    probe_x1 = torch.tensor(
        [-87.0, -87.4, -88.0, -88.5, -88.7, -88.72, -89.0, -100.0], dtype=dtype
    )
    probe_x2 = torch.full_like(probe_x1, 1.0e38)

    # Exercise all 3 kernel paths: flat (H=1), narrow_2d (H=16), row_slice (H=512).
    for shape in ((1, 2), (4, 32), (4, 1024)):
        rows, cols = shape
        half = cols // 2
        x1 = torch.zeros((rows, half), dtype=dtype)
        x2 = torch.ones((rows, half), dtype=dtype)
        if half == 1:
            x1[0, 0] = torch.tensor(-88.0, dtype=dtype)
            x2[0, 0] = torch.tensor(1.0e38, dtype=dtype)
        else:
            n_probe = min(half, probe_x1.numel())
            x1[0, :n_probe] = probe_x1[:n_probe]
            x2[0, :n_probe] = probe_x2[:n_probe]
        x_cpu = torch.cat([x1, x2], dim=-1).contiguous()
        expected = _reference_cpu(x_cpu)

        out = flag_gems.swiglu(x_cpu.to(flag_gems.device))
        torch.cuda.synchronize()
        utils.gems_assert_close(out.cpu(), expected, dtype)


@pytest.mark.swiglu
@pytest.mark.skipif(not ON_HYGON, reason="Hygon non-default device launch check")
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires at least 2 accelerator devices",
)
@pytest.mark.parametrize("version", HYGON_VERSIONS)
def test_swiglu_hygon_non_default_device(monkeypatch, version: str):
    """Ensure kernel launch and output allocation use input_tensor.device."""
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", version)
    prev_device = torch.cuda.current_device()
    try:
        torch.cuda.set_device(0)
        target_device = torch.device("cuda:1")
        gen = torch.Generator(device="cpu").manual_seed(2026)
        x_cpu = torch.randn((32, 256), generator=gen, dtype=torch.float32)
        expected = _reference_cpu(x_cpu)
        x_dev = x_cpu.to(target_device)

        out = flag_gems.swiglu(x_dev)
        torch.cuda.synchronize(target_device)

        assert out.device == target_device
        assert torch.cuda.current_device() == 0
        utils.gems_assert_close(out.cpu(), expected, torch.float32)
    finally:
        torch.cuda.set_device(prev_device)


@pytest.mark.swiglu
@pytest.mark.skipif(not ON_HYGON, reason="only Hygon backend dispatches v0/v1/v2")
def test_swiglu_hygon_version_dispatch(monkeypatch):
    backend = sys.modules[flag_gems.swiglu.__module__]
    assert backend.__name__.endswith("_hygon.ops.swiglu")
    assert flag_gems.swiglu is backend.swiglu

    small = next(c for c in HYGON_CASES if c["id"] == SMALL_CASE_ID)
    large = next(c for c in HYGON_CASES if c["id"] == LARGE_CASE_ID)

    orig_init = backend._init_hcu_tle
    monkeypatch.setattr(backend, "_tle", None)
    monkeypatch.setattr(backend, "_LAYOUT_CACHE", {})

    def forbidden(*_a, **_kw):
        raise AssertionError("_init_hcu_tle must not be called on v0")

    monkeypatch.setattr(backend, "_init_hcu_tle", forbidden)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v0")
    run_case(flag_gems.swiglu, small)
    run_case(flag_gems.swiglu, large)
    assert backend._tle is None

    _, x_small = _materialize_on_device(*_build_on_cpu(small), flag_gems.device)
    monkeypatch.setenv("GET_FLAGGEMS_VERSION", "v9")
    with pytest.raises(ValueError, match="GET_FLAGGEMS_VERSION"):
        flag_gems.swiglu(x_small)

    launches: list[str] = []
    # Restore real _init_hcu_tle so standalone execution initializes _tle for v1/v2.
    monkeypatch.setattr(backend, "_init_hcu_tle", orig_init)
    for attr in dir(backend):
        val = getattr(backend, attr)
        if hasattr(val, "run") and attr.startswith("_swiglu"):
            tag = "tle" if "tle" in attr else "plain"
            monkeypatch.setattr(backend, attr, _LaunchRecorder(tag, launches))

    for _, x_case in (
        ("small", x_small),
        (
            "large",
            _materialize_on_device(*_build_on_cpu(large), flag_gems.device)[1],
        ),
    ):
        for ver, expected in (
            ("v0", ["plain"]),
            ("v1", ["tle"]),
            ("v2", ["tle"]),
            (None, ["tle"]),
        ):
            if ver is None:
                monkeypatch.delenv("GET_FLAGGEMS_VERSION", raising=False)
            else:
                monkeypatch.setenv("GET_FLAGGEMS_VERSION", ver)
            launches.clear()
            flag_gems.swiglu(x_case)
            assert launches == expected, f"version={ver!r} launches={launches}"
    assert backend._tle is not None
