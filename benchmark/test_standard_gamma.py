import pytest
import torch

import flag_gems

from . import base, consts


@pytest.mark.skip_native(
    vendors=["enflame"],
    reason=(
        "aten::_standard_gamma has no GCU kernel; the CPU fallback raises "
        "\"gamma_cpu\" not implemented for 'Half', so the native baseline "
        "cannot be timed"
    ),
)
@pytest.mark.standard_gamma
def test_standard_gamma():
    bench = base.UnaryPointwiseBenchmark(
        op_name=(
            "_standard_gamma"
            if flag_gems.vendor_name == "enflame" and _ENFLAME_KEY_BY_OP_ID
            else "standard_gamma"
        ),
        torch_op=torch._standard_gamma,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.run()


@pytest.mark.standard_gamma_backward
def test_standard_gamma_backward():
    """Time the alpha backward of ``torch._standard_gamma`` through autograd.

    ``is_backward=True`` makes the timed callable
    ``torch.autograd.grad(sample, alpha, grad_output, retain_graph=True)``: the
    forward runs once outside the timer and only the backward is measured.  The
    unary shapes come from ``UnaryPointwiseBenchmark`` (the class
    ``test_standard_gamma`` already uses) filtered by the shared
    ``MAX_BACKWARD_ELEMENTS`` budget, so the case set is the repository default.
    """
    bench = base.UnaryPointwiseBenchmark(
        op_name=(
            "_standard_gamma"
            if flag_gems.vendor_name == "enflame" and _ENFLAME_KEY_BY_OP_ID
            else "standard_gamma"
        ),
        torch_op=torch._standard_gamma,
        dtypes=consts.FLOAT_DTYPES,
        is_backward=True,
    )
    if flag_gems.vendor_name == "enflame" and _ENFLAME_KEY_BY_OP_ID:
        bench.op_name = "_standard_gamma"
    bench.set_gems(flag_gems.standard_gamma)
    bench.run()


if flag_gems.vendor_name == "enflame":
    import sys

    from _pytest.mark.structures import Mark

    # run_tests.py selects by op-id marker and keys results by op_name.
    _ENFLAME_KEY_BY_OP_ID = any("underscore_standard_gamma" in arg for arg in sys.argv)
    if _ENFLAME_KEY_BY_OP_ID:
        for _bench_fn in (test_standard_gamma, test_standard_gamma_backward):
            _bench_fn.pytestmark = [
                Mark("_standard_gamma", (), {}, _ispytest=True),
                pytest.mark.underscore_standard_gamma.mark,
            ] + list(getattr(_bench_fn, "pytestmark", []))
