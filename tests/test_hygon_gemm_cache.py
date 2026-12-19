from importlib import import_module

import pytest
import torch
from triton.runtime import errors

import flag_gems


@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon GEMM dispatch")
@pytest.mark.parametrize("legacy_api", (False, True))
def test_gemm_tle_obeys_compiler_primitive_whitelist(monkeypatch, legacy_api):
    from triton.experimental import tle

    from flag_gems.runtime.backend._hygon.ops.gemm_utils import supports_hcu_tle

    if legacy_api:
        monkeypatch.delattr(tle, "is_tle_supported", raising=False)
        monkeypatch.setattr(
            tle,
            "is_primitive_supported",
            lambda backend, name: backend == "hcu" and name == "gpu.alloc",
            raising=False,
        )
    else:
        monkeypatch.setattr(
            tle,
            "is_tle_supported",
            lambda names: set(names) <= {"gpu.alloc"},
            raising=False,
        )
    assert supports_hcu_tle("gpu.alloc")
    assert not supports_hcu_tle("gpu.alloc", "load")


@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon GEMM dispatch")
@pytest.mark.parametrize(
    "exception,winner_survives",
    [
        (torch.OutOfMemoryError("transient allocation failure"), True),
        (errors.OutOfResources(65536, 32768, "shared memory"), False),
    ],
)
def test_cached_gemm_launch_handles_candidate_failure(exception, winner_survives):
    from flag_gems.runtime.backend._hygon.ops.gemm_utils import (
        GemmChoice,
        GemmChoiceCache,
    )

    cache = GemmChoiceCache()
    key = ("gemm",)
    choice = GemmChoice(index=1)
    cache.remember(key, choice)

    def unavailable():
        raise exception

    assert not cache.launch_candidate(key, choice, unavailable)
    if winner_survives:
        assert cache.get(key) is choice
        assert cache.launch_candidate(key, choice, lambda: None)
    else:
        assert cache.get(key).index == 0


@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon GEMM dispatch")
def test_cold_mv_resource_failure_does_not_publish_fallback(monkeypatch):
    mm = import_module("flag_gems.runtime.backend._hygon.ops.mm")
    cache = mm.GemmChoiceCache()
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def unavailable(*args):
        raise torch.OutOfMemoryError("transient")

    monkeypatch.setattr(mm, "_launch_mv_candidate", unavailable)
    key = ("mv",)
    choice = cache.get_or_measure(
        key, mm._measure_mv_family, None, None, None, lambda _: None, ("candidate",)
    )
    assert choice.index == 0
    assert cache.get(key) is None


@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon mm_out")
@pytest.mark.parametrize("rows,cols,k", [(3, 2, 4), (0, 2, 4), (3, 2, 0)])
def test_mm_out_prepares_shape_before_launch(rows, cols, k):
    a = torch.ones((rows, k), device=flag_gems.device)
    b = torch.ones((k, cols), device=flag_gems.device)
    out = torch.empty((1, 1), device=a.device)
    assert flag_gems.mm_out(a, b, out=out) is out
    torch.testing.assert_close(out, torch.mm(a, b))


@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon mm_out")
def test_mm_out_preserves_aliased_input_until_computation_finishes():
    a = torch.randn((5, 7), device=flag_gems.device)
    b = torch.randn((7, 3), device=a.device)
    expected = torch.mm(a, b)
    assert flag_gems.mm_out(a, b, out=a) is a
    torch.testing.assert_close(a, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon mm_out")
@pytest.mark.parametrize("left_dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("shape", ((3, 2), (1, 5), (5, 1)))
def test_mm_out_preserves_mixed_precision_in_either_order(left_dtype, shape):
    m, n = shape
    right_dtype = torch.float64 if left_dtype == torch.float32 else torch.float32
    a = torch.randn((m, 7), dtype=left_dtype)
    b = torch.randn((7, n), dtype=right_dtype)
    storage = torch.full((m, n * 2), -1.0, dtype=torch.float64, device=flag_gems.device)
    out = storage[:, ::2]
    assert flag_gems.mm_out(a.to(out.device), b.to(out.device), out=out) is out
    torch.testing.assert_close(out.cpu(), torch.mm(a.double(), b.double()))
    assert torch.all(storage[:, 1::2] == -1.0).item()


@pytest.mark.mm_out
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon mm_out")
def test_mm_out_rejects_internal_overlap():
    a = torch.ones((3, 4), device=flag_gems.device)
    b = torch.ones((4, 2), device=a.device)
    storage = torch.full((4,), -1.0, device=a.device)
    with pytest.raises(RuntimeError, match="non-overlapping output"):
        flag_gems.mm_out(a, b, out=storage.as_strided((3, 2), (1, 1)))
    assert torch.all(storage == -1.0).item()
