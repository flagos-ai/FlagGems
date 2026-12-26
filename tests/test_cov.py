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

import pytest
import torch

import flag_gems
from flag_gems.utils import device_info

from . import accuracy_utils as utils


@pytest.fixture(autouse=True)
def _seed_random_inputs():
    torch.manual_seed(0)


# cov treats rows as variables and columns as observations, so the input is a
# 2D (variables x observations) matrix. These shapes cover a single-variable
# degenerate case, square matrices, and tall/wide matrices.
COV_SHAPES = [
    (1, 8),
    (2, 4),
    (4, 16),
    (8, 64),
    (16, 256),
    (32, 1024),
    (64, 128),
    (128, 512),
]


@pytest.mark.cov
@pytest.mark.parametrize("shape", COV_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cov(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, upcast=True)

    ref_out = torch.cov(ref_inp).to(dtype)

    before = inp.clone()
    res_out = flag_gems.cov(inp)
    utils.gems_assert_equal(inp.cpu(), before.cpu())

    # The covariance matrix is NxN; use a reduce_dim tolerance sized to the
    # observation count, since the matrix product accumulates over n_cols.
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[1])


@pytest.mark.cov
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cov_1d(dtype):
    # A 1D input represents a single variable observed across the elements;
    # torch.cov returns a 0D scalar (the variance).
    inp = torch.randn(64, dtype=dtype, device=flag_gems.device)

    ref_out = torch.cov(utils.to_reference(inp, upcast=True)).to(dtype)

    res_out = flag_gems.cov(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=64)


@pytest.mark.cov
@pytest.mark.parametrize("correction", [0, 1, 2])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cov_correction(correction, dtype):
    # correction controls the divisor (n_obs - correction); 0 is the biased
    # estimator, 1 is Bessel's correction (default), 2 exercises a larger shift.
    inp = torch.randn((8, 64), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, upcast=True)

    ref_out = torch.cov(ref_inp, correction=correction).to(dtype)

    res_out = flag_gems.cov(inp, correction=correction)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=64)


@pytest.mark.cov
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cov_fweights(dtype):
    # Frequency weights repeat observations; they must be a non-negative
    # integer vector the length of the observation axis.
    n_cols = 128
    inp = torch.randn((8, n_cols), dtype=dtype, device=flag_gems.device)
    fweights = torch.randint(1, 5, (n_cols,), device=flag_gems.device)
    ref_inp = utils.to_reference(inp, upcast=True)
    ref_fweights = utils.to_reference(fweights)

    ref_out = torch.cov(ref_inp, fweights=ref_fweights).to(dtype)

    res_out = flag_gems.cov(inp, fweights=fweights)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n_cols)


@pytest.mark.cov
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cov_aweights(dtype):
    # Analytic weights are positive real observation weights and change the
    # divisor via the sum-of-squared-weights term.
    n_cols = 128
    inp = torch.randn((8, n_cols), dtype=dtype, device=flag_gems.device)
    aweights = torch.rand((n_cols,), device=flag_gems.device) + 0.1
    result_dtype = torch.promote_types(dtype, aweights.dtype)
    ref_inp = utils.to_reference(inp, upcast=True)
    ref_aweights = utils.to_reference(aweights)

    ref_out = torch.cov(ref_inp, aweights=ref_aweights).to(result_dtype)

    res_out = flag_gems.cov(inp, aweights=aweights)

    utils.gems_assert_close(res_out, ref_out, result_dtype, reduce_dim=n_cols)


@pytest.mark.cov
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cov_fweights_aweights(dtype):
    # Both weight kinds combine multiplicatively over the observation axis.
    n_cols = 128
    inp = torch.randn((8, n_cols), dtype=dtype, device=flag_gems.device)
    fweights = torch.randint(1, 4, (n_cols,), device=flag_gems.device)
    aweights = torch.rand((n_cols,), device=flag_gems.device) + 0.1
    result_dtype = torch.promote_types(dtype, aweights.dtype)
    ref_inp = utils.to_reference(inp, upcast=True)
    ref_fweights = utils.to_reference(fweights)
    ref_aweights = utils.to_reference(aweights)

    ref_out = torch.cov(ref_inp, fweights=ref_fweights, aweights=ref_aweights).to(
        result_dtype
    )

    res_out = flag_gems.cov(inp, fweights=fweights, aweights=aweights)

    utils.gems_assert_close(res_out, ref_out, result_dtype, reduce_dim=n_cols)


@pytest.mark.cov
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_cov_non_contiguous(dtype):
    # Verify cov handles non-contiguous inputs by working on a strided slice of
    # a larger matrix.
    base = torch.randn(64, 256, dtype=dtype, device=flag_gems.device)
    inp = base[::2, ::2]
    ref_inp = utils.to_reference(inp, upcast=True)

    ref_out = torch.cov(ref_inp).to(dtype)

    res_out = flag_gems.cov(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=inp.shape[1])


@pytest.mark.cov
def test_cov_small_shared_memory(monkeypatch):
    # With 100 KB of shared memory per block a float32 input keeps two of the three stages
    # of the short reductions, a float16 one keeps all of them.
    monkeypatch.setattr(device_info, "get_max_shared_memory", lambda: 100 * 1024)
    assert device_info.pipeline_stages(3 + 1, 2 * 32 * 128 * 4) == 3
    assert device_info.pipeline_stages(3 + 1, 2 * 32 * 128 * 2) == 4
    monkeypatch.setattr(device_info, "get_max_shared_memory", lambda: 1)
    assert device_info.pipeline_stages(3 + 1, 2 * 32 * 128 * 4) == 4
    monkeypatch.setattr(device_info, "get_max_shared_memory", lambda: 100 * 1024)
    for shape, dtype in (
        ((8, 16), torch.float32),
        ((16, 256), torch.float32),
        ((8, 16), torch.float16),
    ):
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        ref_out = torch.cov(utils.to_reference(inp, upcast=True)).to(dtype)

        res_out = flag_gems.cov(inp)

        utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=shape[1])

    # A limit that holds one stage leaves one to the short reductions as well.
    monkeypatch.setattr(device_info, "get_max_shared_memory", lambda: 40 * 1024)
    assert device_info.pipeline_stages(3 + 1, 2 * 32 * 128 * 4) == 1
    inp = torch.randn((8, 16), dtype=torch.float32, device=flag_gems.device)
    ref_out = torch.cov(utils.to_reference(inp, upcast=True))

    res_out = flag_gems.cov(inp)

    utils.gems_assert_close(res_out, ref_out, torch.float32, reduce_dim=inp.shape[1])
