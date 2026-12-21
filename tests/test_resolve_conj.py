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

import random
import time

import contextlib

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

random.seed(time.time() // 100)


@pytest.mark.resolve_conj
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.cfloat])
def test_resolve_conj(shape, dtype):
    x = torch.randn(size=shape, dtype=dtype, device="cpu")
    y = x.conj()

    assert y.is_conj()

    res_y = y.to(device=flag_gems.device)
    z = flag_gems.resolve_conj(res_y)

    assert not z.is_conj()


@contextlib.contextmanager
def registered_conj():
    """``aten::conj``, ``aten::_conj`` and ``aten::resolve_conj`` answered by FlagGems.

    A view with a conjugate bit has to be made before entering: the registered
    ``_conj`` materialises, so it would not leave the bit set (#12721).
    """
    library = torch.library.Library("aten", "IMPL")
    previous = flag_gems.current_work_registrar
    try:
        flag_gems.only_enable(lib=library, include=["conj", "_conj", "resolve_conj"])
        yield
    finally:
        library._destroy()
        flag_gems.current_work_registrar = previous


def _complex(shape):
    real = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    imag = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return torch.complex(real, imag)


@pytest.mark.resolve_conj
@utils._SKIP_COMPLEX
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.cfloat])
def test_resolve_conj_registered_of_a_conjugate_view(shape, dtype):
    """Through the registration, resolve_conj of a conjugate view stops recursing (#12721)."""
    inp = _complex(shape)
    view = torch._conj(inp)
    assert view.is_conj()
    ref = utils.to_reference(inp).conj()

    with registered_conj():
        res = view.resolve_conj()

    assert not res.is_conj()
    utils.gems_assert_close(res, ref, dtype)


@pytest.mark.resolve_conj
@utils._SKIP_COMPLEX
@pytest.mark.parametrize("shape", utils.SPECIAL_SHAPES)
@pytest.mark.parametrize("dtype", [torch.cfloat])
def test_conj_registered_of_a_conjugate_view(shape, dtype):
    """conj of a conjugate view gives the values of the tensor itself, bit or not."""
    inp = _complex(shape)
    view = torch._conj(inp)
    assert view.is_conj()
    ref = utils.to_reference(inp)

    with registered_conj():
        res = view.conj()

    assert not res.is_conj()
    utils.gems_assert_close(res, ref, dtype)
