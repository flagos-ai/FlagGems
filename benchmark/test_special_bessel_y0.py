import pytest
import torch

import flag_gems

from . import base


@pytest.mark.special_bessel_y0
def test_special_bessel_y0():
    class BesselY0Benchmark(base.UnaryPointwiseBenchmark):
        def get_input_iter(self, cur_dtype):
            for shape in self.shapes:
                if cur_dtype == torch.float64:
                    inp = torch.randn(shape, dtype=torch.float64, device=self.device)
                else:
                    inp = base.generate_tensor_input(shape, cur_dtype, self.device)
                yield inp,

    dtypes = [torch.float32, torch.float64]
    # enflame GCU has no native FP64 arithmetic; benchmark float32 only.
    if flag_gems.vendor_name == "enflame":
        dtypes = [torch.float32]
    bench = BesselY0Benchmark(
        op_name="special_bessel_y0",
        torch_op=torch.special.bessel_y0,
        # torch.special.bessel_y0 supports float32 and float64
        dtypes=dtypes,
    )
    bench.run()
