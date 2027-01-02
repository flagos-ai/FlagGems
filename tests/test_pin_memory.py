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

from contextlib import contextmanager

import pytest
import torch

import flag_gems
from flag_gems import _FULL_CONFIG

from . import accuracy_utils as utils

# Representative host buffers used for asynchronous host-to-device copies.
PIN_MEMORY_SHAPES = [(1024,), (1024, 1024), (4096, 4096)]


@pytest.mark.pin_memory
@pytest.mark.parametrize("shape", PIN_MEMORY_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pin_memory(shape, dtype):
    # pin_memory only accepts CPU tensors, so the input always lives on CPU.
    inp = torch.randn(shape, dtype=dtype, device="cpu")
    ref_inp = utils.to_reference(inp)

    # Reference: PyTorch native pin_memory
    ref_out = torch.ops.aten.pin_memory(ref_inp)

    # FlagGems implementation
    res_out = flag_gems.pin_memory(inp)

    # Verify the output is pinned
    assert res_out.is_pinned()

    # Verify content matches
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.pin_memory
def test_pin_memory_registered_on_composite_key():
    """``pin_memory`` must be registered under CompositeImplicitAutograd.

    The native op is a math kernel that decomposes into ``_pin_memory`` before
    reaching any backend key, so the composite key is the only place the
    registration can take effect. The accuracy test above calls the
    implementation directly and passes regardless of the key.
    """
    entry = next(e for e in _FULL_CONFIG if e[0] == "pin_memory")

    assert len(entry) == 4, "pin_memory needs an explicit dispatch key list"
    assert list(entry[3]) == ["CompositeImplicitAutograd"]


@pytest.mark.pin_memory
def test_pin_memory_preserves_already_pinned_storage():
    inp = torch.empty((2, 3), pin_memory=True)
    result = flag_gems.pin_memory(inp)
    assert result is inp
    assert result.data_ptr() == inp.data_ptr()


@contextmanager
def _registered_pin_memory():
    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=lib, include=["pin_memory", "_pin_memory"])
        assert {"pin_memory", "_pin_memory"} <= set(flag_gems.all_registered_keys())
        yield
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar


@pytest.mark.pin_memory
@pytest.mark.parametrize("device", [None, "musa", "musa:0"])
def test_pin_memory_musa_input_ids(device):
    if torch.device(flag_gems.device).type != "musa":
        pytest.skip("Requires a MUSA pinned-memory allocator")

    inp = torch.arange(273, dtype=torch.int64, device="cpu")
    ref = inp.pin_memory(device=device) if device is not None else inp.pin_memory()

    with _registered_pin_memory():
        result = (
            inp.pin_memory(device=device) if device is not None else inp.pin_memory()
        )
        assert result.device.type == "cpu"
        assert result.dtype == inp.dtype
        assert result.data_ptr() != inp.data_ptr()
        assert result.is_pinned(device="musa")
        utils.gems_assert_equal(result, ref)
        assert result.pin_memory() is result
        private = torch.ops.aten._pin_memory.default(inp, device)
        assert private.is_pinned(device="musa")
        utils.gems_assert_equal(private, ref)

    copied = result.to("musa:0", non_blocking=True)
    torch.musa.synchronize()
    utils.gems_assert_equal(copied.cpu(), inp)
