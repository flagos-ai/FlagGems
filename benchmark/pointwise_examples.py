"""Benchmark master-derived elementwise examples against eager PyTorch."""

import argparse
from pathlib import Path
import platform
from types import SimpleNamespace

from pointwise_paper import checked_latency, compiler_evidence, git_state, timer_for, write_jsonl


MASTER = "09eccb25eda1b3426d0e8cca0e56b8b946e1466d"
SIZES = (1024, 4096, 8192)
DTYPES = ("float16", "float32")
OP_NAMES = ("isfinite", "isclose", "l1_loss", "binary_cross_entropy_with_logits")


def operations(torch):
    from flag_gems.ops.binary_cross_entropy_with_logits import binary_cross_entropy_with_logits
    from flag_gems.ops.isclose import isclose
    from flag_gems.ops.isfinite import isfinite
    from flag_gems.ops.l1_loss import l1_loss

    fn = torch.nn.functional

    def torch_isclose(lhs, rhs):
        return torch.isclose(lhs, rhs, equal_nan=True)

    def gems_isclose(lhs, rhs):
        return isclose(lhs, rhs, equal_nan=True)

    def torch_l1(lhs, rhs):
        return fn.l1_loss(lhs, rhs, reduction="none")

    def torch_bce(lhs, rhs):
        return fn.binary_cross_entropy_with_logits(lhs, rhs, reduction="none")

    return {
        "isfinite": (torch.isfinite, isfinite),
        "isclose": (torch_isclose, gems_isclose),
        "l1_loss": (torch_l1, l1_loss),
        "binary_cross_entropy_with_logits": (torch_bce, binary_cross_entropy_with_logits),
    }


def make_inputs(torch, name, side, dtype, device):
    generator = torch.Generator().manual_seed(42)
    lhs = torch.rand((side, side), dtype=dtype, generator=generator)
    lhs = lhs.mul_(16).sub_(8)
    if name in {"isfinite", "isclose"}:
        lhs[0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")], dtype=dtype)
    if name == "isfinite":
        return (lhs.to(device),)
    rhs = torch.rand((side, side), dtype=dtype, generator=generator)
    if name == "isclose":
        rhs[0, :3] = lhs[0, :3]
        rhs[1].copy_(lhs[1])
        rhs[2].copy_(lhs[2] * 1.000004)
    return lhs.to(device), rhs.to(device)


def measure(torch, name, inputs, native, candidate, time):
    expected = native(*inputs)
    actual = candidate(*inputs)
    tolerance = {"rtol": 0.003, "atol": 0.003} if name.endswith("logits") else {}
    torch.testing.assert_close(actual.cpu(), expected.cpu(), **tolerance)
    logical_bytes = sum(t.numel() * t.element_size() for t in (*inputs, expected))
    del actual, expected
    base_ms = checked_latency(time(lambda: native(*inputs)))
    generated_ms = checked_latency(time(lambda: candidate(*inputs)))
    return {"status": "passed", "native_ms": base_ms, "generated_ms": generated_ms,
            "logical_bytes": logical_bytes, "speedup": base_ms / generated_ms,
            "effective_gbps": logical_bytes / (1e6 * generated_ms)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect-vendor", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", type=int, default=SIZES)
    args = parser.parse_args()
    if min(args.sizes) <= 0 or len(args.sizes) != len(set(args.sizes)):
        parser.error("--sizes requires distinct positive sides")

    import triton

    compiler = compiler_evidence(triton, args.expect_vendor)

    import flag_gems
    import torch
    from flag_gems.runtime import torch_device_fn

    if flag_gems.vendor_name != args.expect_vendor or not torch_device_fn.is_available():
        parser.error(f"{args.expect_vendor} does not match the active accelerator")
    time, timing = timer_for(torch_device_fn, SimpleNamespace(warmup=25, samples=101))
    cases = operations(torch)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.output.open("x") as stream, torch.inference_mode():
        write_jsonl(stream, {
            "record": "environment", "schema_version": 1, "master": MASTER,
            "source": git_state(flag_gems.__file__), "vendor": flag_gems.vendor_name,
            "device_name": torch_device_fn.get_device_name(torch_device_fn.current_device()),
            "compiler": compiler, "python": platform.python_version(),
            "torch": torch.__version__, "timing": timing, "sizes": list(args.sizes),
            "dtypes": DTYPES, "operators": OP_NAMES, "seed": 42,
        })
        for side in args.sizes:
            for dtype in DTYPES:
                for name, (native, candidate) in cases.items():
                    row = {"record": "case", "operator": name, "size": side, "dtype": dtype}
                    try:
                        inputs = make_inputs(torch, name, side, getattr(torch, dtype), flag_gems.device)
                        row.update(measure(torch, name, inputs, native, candidate, time))
                    except Exception as error:
                        row.update(status="failed", error_type=type(error).__name__, error=str(error))
                        failures += 1
                    write_jsonl(stream, row)
        write_jsonl(stream, {"record": "end", "cases": len(args.sizes) * len(DTYPES) * len(cases),
                             "failed": failures})
    return int(failures != 0)


if __name__ == "__main__":
    raise SystemExit(main())
