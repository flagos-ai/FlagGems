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

"""The repeat/value spelling of a uniform tensor list, in benchmark/baseline.py.

A foreach_* operator takes a list of 16 identical tensors. Writing all 16
descriptors into every record made those operators 42% of the published
baseline file, so a baseline may instead carry one descriptor plus a count.
This must stay exactly as strict as the long form: same length, same per-tensor
fields. benchmark/baseline.py needs no device and imports torch only inside
describe_call, so these tests need no GPU.
"""

import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "benchmark" / "baseline.py"
_spec = importlib.util.spec_from_file_location("_fg_baseline", MODULE_PATH)
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)

PER_TENSOR = {"shape": [256, 256], "dtype": "torch.float16"}
# What describe_call() builds from the real tensors at benchmark time: one
# positional argument holding the list, each tensor carrying stride and
# requires_grad as well.
RUNTIME_CALL = {
    "args": [
        [dict(PER_TENSOR, stride=[256, 1], requires_grad=False) for _ in range(16)]
    ],
    "kwargs": {},
}


def compact(count=16, value=None):
    return {
        "args": [{"repeat": count, "value": dict(value or PER_TENSOR)}],
        "kwargs": {},
    }


def matches(expected):
    return baseline._matches_inputs(expected, RUNTIME_CALL, None, "cuda:0")


class TestRepeatedTensorList(unittest.TestCase):
    def test_one_entry_plus_a_count_matches_the_real_list(self):
        self.assertTrue(matches(compact()))

    def test_the_long_form_still_matches(self):
        # Records collected before this spelling existed must keep matching;
        # nothing already published is re-collected for it.
        self.assertTrue(
            matches({"args": [[dict(PER_TENSOR) for _ in range(16)]], "kwargs": {}})
        )

    def test_a_different_length_is_rejected(self):
        self.assertFalse(matches(compact(count=15)))
        self.assertFalse(matches(compact(count=17)))

    def test_per_tensor_fields_are_still_compared(self):
        self.assertFalse(matches(compact(value={**PER_TENSOR, "shape": [512, 512]})))
        self.assertFalse(
            matches(compact(value={**PER_TENSOR, "dtype": "torch.float32"}))
        )

    def test_a_flat_list_of_descriptors_does_not_match_one_list_argument(self):
        # 24 hand-written foreach modules described build_inputs' single list
        # argument as 16 positional arguments, so they could never match.
        flat = [dict(PER_TENSOR) for _ in range(16)]
        self.assertFalse(matches({"args": flat, "kwargs": {}}))

    def test_a_scalar_count_must_be_an_integer(self):
        # Left to the ordinary dict comparison rather than silently accepted.
        self.assertFalse(matches(compact(count=16.0)))
        self.assertFalse(matches(compact(count=True)))

    def test_a_parameter_that_merely_has_these_keys_is_unaffected(self):
        # "repeat"/"value" are only special with exactly that key set; a real
        # argument carrying them compares field by field as before.
        argument = {"repeat": 3, "value": 1, "mode": "nearest"}
        self.assertTrue(baseline._matches(argument, dict(argument)))
        self.assertFalse(baseline._matches(argument, {**argument, "mode": "linear"}))

    def test_a_non_list_actual_is_rejected(self):
        self.assertFalse(
            baseline._matches({"repeat": 2, "value": PER_TENSOR}, dict(PER_TENSOR))
        )


if __name__ == "__main__":
    unittest.main()
