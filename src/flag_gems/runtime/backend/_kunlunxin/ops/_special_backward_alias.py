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

"""Exports for the special-function backward operator IDs on Kunlunxin.

``conf/operators.yaml`` registers ``special_entr_backward``,
``special_erfcx_backward``, ``special_i0e_backward``,
``special_i1_backward``, ``special_log_ndtr_backward`` and
``special_ndtri_backward`` for the autograd paths of ``torch.special.*``.
Their implementations are the private ``_special_*_backward`` helpers in the
generic ``flag_gems.ops.special_*`` modules.  Re-export those helpers under
the registered operator IDs here so each ID has a same-named ``__all__``
export without modifying the generic operator package or changing dispatch.
"""

from flag_gems.ops.special_entr import _special_entr_backward
from flag_gems.ops.special_erfcx import _special_erfcx_backward
from flag_gems.ops.special_i0e import _special_i0e_backward
from flag_gems.ops.special_i1 import _special_i1_backward
from flag_gems.ops.special_log_ndtr import _special_log_ndtr_backward
from flag_gems.ops.special_ndtri import _special_ndtri_backward

special_entr_backward = _special_entr_backward
special_erfcx_backward = _special_erfcx_backward
special_i0e_backward = _special_i0e_backward
special_i1_backward = _special_i1_backward
special_log_ndtr_backward = _special_log_ndtr_backward
special_ndtri_backward = _special_ndtri_backward

__all__ = [
    "special_entr_backward",
    "special_erfcx_backward",
    "special_i0e_backward",
    "special_i1_backward",
    "special_log_ndtr_backward",
    "special_ndtri_backward",
]
