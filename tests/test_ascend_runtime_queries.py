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

from types import SimpleNamespace

import pytest
import torch
import triton

from flag_gems import runtime
from flag_gems.runtime.backend._ascend import utils


@pytest.fixture
def device_queries(monkeypatch):
    queried = []
    properties = [
        {"num_vectorcore": 24},
        SimpleNamespace(num_vectorcore=40),
        {},
    ]

    def get_device_properties(index):
        queried.append(index)
        return properties[index]

    driver = SimpleNamespace(
        active=SimpleNamespace(
            utils=SimpleNamespace(get_device_properties=get_device_properties)
        )
    )
    monkeypatch.setattr(triton.runtime, "driver", driver)
    utils._query_vector_core_count.cache_clear()
    yield queried
    utils._query_vector_core_count.cache_clear()


def test_ascend_core_count_is_cached_per_tensor_device(device_queries):
    assert utils.get_vector_core_count(torch.device("cuda:1"), default=32) == 40
    assert utils.get_vector_core_count(torch.device("cuda:0"), default=32) == 24
    assert utils.get_vector_core_count(torch.device("cuda:1"), default=32) == 40
    assert device_queries == [1, 0]


def test_ascend_core_count_uses_runtime_for_an_unindexed_device(
    device_queries, monkeypatch
):
    monkeypatch.setattr(
        runtime, "torch_device_fn", SimpleNamespace(current_device=lambda: 1)
    )
    assert utils.get_vector_core_count(torch.device("cuda"), default=32) == 40
    assert device_queries == [1]


def test_ascend_core_count_keeps_the_callers_fallback(device_queries):
    device = torch.device("cuda:2")
    assert utils.get_vector_core_count(device, default=32) == 32
    assert utils.get_vector_core_count(device, default=0) == 0
    assert device_queries == [2]
