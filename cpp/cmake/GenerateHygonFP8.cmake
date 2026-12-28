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

# Build with the Python package sources in the same checkout as cpp/.
set(generator "${PROJECT_SOURCE_DIR}/hygon_fp8_aot")
set(hygon "${PROJECT_SOURCE_DIR}/../src/flag_gems/runtime/backend/_hygon")
set(image_dir "${CMAKE_CURRENT_BINARY_DIR}/hygon_fp8")
set(image "${image_dir}/fp8.hsaco")
set(manifest "${image_dir}/hygon_fp8_image.inc")
set(assembly "${image_dir}/hygon_fp8_image.S")
configure_file("${generator}/image.S.in" "${assembly}" @ONLY)
add_custom_command(
  OUTPUT "${image}" "${manifest}"
  COMMAND "${CMAKE_COMMAND}" -E env
          HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1
          FLAGTREE_BACKEND=hcu FLAGTREE_COMMON_IR=0 TRITON_JIT_BACKEND=HCU
          "${Python_EXECUTABLE}" -B "${generator}/generate.py" "${image_dir}"
  DEPENDS "${generator}/generate.py" "${generator}/link.py" "${generator}/policy.py"
          "${hygon}/ops/mm_w8a8_fp8.py" "${hygon}/tune_configs.yaml"
          "${hygon}/mm_w8a8_fp8_policy.yaml"
  COMMENT "Compiling gfx938 FP8 GEMM kernels from the built-in inference policy"
  VERBATIM)
set_source_files_properties("${assembly}" PROPERTIES OBJECT_DEPENDS "${image}")
target_sources(operators PRIVATE "${assembly}" "${manifest}")
target_include_directories(operators PRIVATE "${image_dir}")
