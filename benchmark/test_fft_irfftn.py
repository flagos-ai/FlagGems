import pytest
import torch

import flag_gems
from benchmark.consts import COMPLEX_DTYPES

from . import base

# COMPLEX_DTYPES are used instead of FLOAT_DTYPES because fft_irfftn
# operates on complex input (half-Hermitian from rfftn).


# FFT irfftn benchmark shapes (1D and N-D). The kernels use a direct O(N^2)
# DFT; transformed dimensions are kept small.
FFT_IRFFTN_SHAPES = [
    (8,),
    (16,),
    (32,),
    (64,),
    (128,),
    (256,),
    (512,),
    (1024,),
    (4, 64),
    (8, 128),
    (2, 4, 32),
    (4, 8, 64),
]


def _kunlunxin_irfftn(x, s=None, dim=None, norm="backward"):
    shape = tuple(x.shape[:-1]) + (2 * (x.shape[-1] - 1),)
    y = x
    for i in range(len(shape) - 1):
        y = torch.fft.ifft(y.transpose(i, -1), dim=-1).transpose(i, -1)
    return torch.fft.irfft(y, n=shape[-1], dim=-1)


class FFTIRFFTNBenchmark(base.GenericBenchmark):
    """Benchmark for 1D and N-D fft_irfftn."""

    def set_shapes(self, shape_file_path=None):
        self.shapes = FFT_IRFFTN_SHAPES

    def get_input_iter(self, cur_dtype):
        for shape in self.shapes:
            # Generate a real input of shape = shape
            real_input = torch.randn(shape, dtype=torch.float32, device=self.device)
            # Get the half-Hermitian complex output from rfftn
            if flag_gems.vendor_name == "kunlunxin":
                complex_input = torch.fft.rfftn(real_input.cpu()).to(self.device)
            else:
                complex_input = torch.fft.rfftn(real_input)
            # Yield as single tensor; default s reconstructs original signal length
            yield (complex_input,)


def fft_irfftn_input_fn(shape, dtype, device):
    """Generate input for fft_irfftn benchmark.

    The input should be the half-Hermitian output from rfftn.
    """
    # Generate a real input of shape = shape
    real_input = torch.randn(shape, dtype=torch.float32, device=device)
    # Get the half-Hermitian complex output from rfftn
    complex_input = torch.fft.rfftn(real_input)
    yield (complex_input,)


@pytest.mark.fft_irfftn
def test_fft_irfftn():
    bench = FFTIRFFTNBenchmark(
        input_fn=fft_irfftn_input_fn,
        op_name="fft_irfftn",
        gems_op=flag_gems.fft_irfftn,
        torch_op=(
            _kunlunxin_irfftn
            if flag_gems.vendor_name == "kunlunxin"
            else torch.fft.irfftn
        ),
        dtypes=COMPLEX_DTYPES,
    )
    bench.run()
