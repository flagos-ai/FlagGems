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


# Generate the matching dispatcher and standalone Triton source together.
set(generator "${PROJECT_SOURCE_DIR}/hygon_fp8_jit")
set(hygon "${PROJECT_SOURCE_DIR}/../src/flag_gems/runtime/backend/_hygon")
set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/triton_src")
set(dispatch "${output_dir}/hygon_fp8_dispatch.inc")
set(kernels "${output_dir}/hygon_fp8_kernels.py")
add_custom_command(
  OUTPUT "${dispatch}" "${kernels}"
  COMMAND "${Python_EXECUTABLE}" -B "${generator}/generate.py" "${output_dir}"
  DEPENDS "${generator}/generate.py" "${generator}/policy.py"
          "${hygon}/ops/mm_w8a8_fp8.py" "${hygon}/tune_configs.yaml"
          "${hygon}/mm_w8a8_fp8_policy.yaml"
  COMMENT "Generating HCU FP8 GEMM dispatch and Triton kernels"
  VERBATIM)
target_sources(operators PRIVATE "${dispatch}")
target_include_directories(operators PRIVATE "${output_dir}")
if(FLAGGEMS_INSTALL)
  include(GNUInstallDirs)
  install(FILES "${kernels}" DESTINATION "${CMAKE_INSTALL_LIBDIR}/triton_src")
endif()
