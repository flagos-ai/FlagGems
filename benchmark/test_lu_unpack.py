import pytest
import torch

import flag_gems

from . import base

LU_UNPACK_DTYPES = [torch.float32]
if flag_gems.runtime.device.support_fp64:
    LU_UNPACK_DTYPES.append(torch.float64)

# Both cases below build their packed input with torch.linalg.lu_factor.  The
# GCU factorization aborts the whole process for wide matrices, so the shapes
# whose factorization aborts are not fed to this benchmark on enflame.  The
# abort is independent of the row count and was measured on GCU400 as:
# 1024x16384 and 1024x32768 factorize, 1024x49152, 64x65536 and 1024x65536
# abort.  Other vendors keep every shape.
_ENFLAME_LU_FACTOR_MAX_DIM = 32768


def _lu_factor_supported(m, n):
    if flag_gems.vendor_name != "enflame":
        return True
    return max(m, n) <= _ENFLAME_LU_FACTOR_MAX_DIM


@pytest.mark.lu_unpack
@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "torch_gcu has no PrivateUse1 kernel for aten::lu_unpack; the native "
        "baseline falls back to a CPU path, which measures nothing useful"
    ),
)
def test_lu_unpack():
    def lu_unpack_input_fn(shape, dtype, device):
        # shape here is a tuple from the auto-generated shapes
        # We only use 2D shapes for lu_unpack
        if len(shape) != 2:
            return
        m, n = shape
        if not _lu_factor_supported(m, n):
            return
        # Generate a random matrix and compute LU factorization
        # We precompute LU and pivots to focus on the lu_unpack performance
        A = torch.randn(m, n, dtype=dtype, device=device)
        LU, pivots = torch.linalg.lu_factor(A)
        yield LU, pivots

    bench = base.GenericBenchmark2DOnly(
        input_fn=lu_unpack_input_fn,
        op_name="lu_unpack",
        torch_op=torch.ops.aten.lu_unpack,
        # torch.linalg.lu_factor only supports float32/float64; half/bfloat16 not supported
        dtypes=LU_UNPACK_DTYPES,
    )
    bench.run()


if flag_gems.vendor_name == "enflame":

    def _lu_unpack_out_input_fn(shape, dtype, device):
        # ``lu_unpack.out`` shares the unpack kernels with ``lu_unpack`` and
        # differs only by writing into pre-allocated buffers, so the same
        # packed LU input drives both. The out buffers must match the shapes
        # that the unpack produces: P is (m, m), L is (m, k) and U is (k, n)
        # with k = min(m, n).
        m, n = shape
        if not _lu_factor_supported(m, n):
            return
        A = torch.randn(m, n, dtype=dtype, device=device)
        LU, pivots = torch.linalg.lu_factor(A)
        k = min(m, n)
        yield LU, pivots, {
            "P": torch.empty((m, m), dtype=dtype, device=device),
            "L": torch.empty((m, k), dtype=dtype, device=device),
            "U": torch.empty((k, n), dtype=dtype, device=device),
        }

    # Defined on enflame only: other vendors keep the original benchmark set.
    @pytest.mark.lu_unpack_out
    @pytest.mark.skip_native(
        vendors=["enflame"],
        reason=(
            "torch_gcu has no PrivateUse1 kernel for aten::lu_unpack.out; the "
            "native baseline falls back to a CPU path, which measures nothing "
            "useful"
        ),
    )
    def test_lu_unpack_out():
        bench = base.GenericBenchmark2DOnly(
            input_fn=_lu_unpack_out_input_fn,
            op_name="lu_unpack_out",
            torch_op=torch.ops.aten.lu_unpack.out,
            # torch.linalg.lu_factor only supports float32/float64; half/bfloat16 not supported
            dtypes=LU_UNPACK_DTYPES,
        )
        bench.set_gems(flag_gems.lu_unpack_out)
        bench.run()


class LuUnpackBackwardBenchmark(base.GenericBenchmark2DOnly):
    """Backward of `lu_unpack`: repack grad_L/grad_U into the packed grad_LU.

    The forward runs once per case outside the timed closure; the timer only
    calls `torch.autograd.grad` on the two differentiable unpacked matrices, so
    the measured latency is the packed-LU gradient path (the ATen composite
    `tril`/`triu`/`add`/`cat` natively, the fused FlagGems kernel under gems
    dispatch).
    """

    def _benchmark_callable(self, op, *args, **kwargs):
        LU_data, LU_pivots = args[:2]
        _, L, U = op(LU_data, LU_pivots)
        grad_L = torch.randn_like(L)
        grad_U = torch.randn_like(U)
        fn = lambda: torch.autograd.grad(
            (L, U), (LU_data,), (grad_L, grad_U), retain_graph=True
        )
        return fn, [LU_data]


@pytest.mark.lu_unpack_backward
def test_lu_unpack_backward():
    def lu_unpack_backward_input_fn(shape, dtype, device):
        # Only 2D core shapes are used; the packed LU data comes from the same
        # native factorization the forward benchmark uses.
        if len(shape) != 2:
            return
        m, n = shape
        if not _lu_factor_supported(m, n):
            return
        A = torch.randn(m, n, dtype=dtype, device=device)
        LU, pivots = torch.linalg.lu_factor(A)
        yield LU, pivots

    bench = LuUnpackBackwardBenchmark(
        input_fn=lu_unpack_backward_input_fn,
        op_name="lu_unpack",
        torch_op=torch.ops.aten.lu_unpack,
        # torch.linalg.lu_factor only supports float32/float64
        dtypes=LU_UNPACK_DTYPES,
        is_backward=True,
    )
    bench.set_gems(flag_gems.lu_unpack)
    bench.run()
