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

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.18)
    project(flaggems_ascend_conv2d_raw LANGUAGES NONE)
endif()

find_program(ASCEND_CONV2D_RAW_COMPILER NAMES ccec bisheng
    HINTS "${ASCEND_CANN_PACKAGE_PATH}/compiler/ccec_compiler/bin"
          "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/compiler/ccec_compiler/bin"
    REQUIRED
)
find_path(ASCEND_CONV2D_RAW_INCLUDE kernel_operator.h
    HINTS "${ASCENDC_CMAKE_DIR}/../tikcfw"
          "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/tikcfw"
          "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/tikcfw"
          "${ASCEND_CANN_PACKAGE_PATH}/include/ascendc"
    REQUIRED
)

set(kernel_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../../../src/flag_gems/runtime/backend/_ascend/kernels/conv2d")
set(output_dir "${CMAKE_BINARY_DIR}/ascend-conv2d/raw")
add_custom_target(flaggems_ascend_conv2d_raw ALL)
foreach(core IN ITEMS core1 core2 core3 core4 core5)
    foreach(dtype IN ITEMS fp16 bf16)
        if(dtype STREQUAL "fp16")
            set(CONV2D_SCALAR half)
            set(CONV2D_FIXPIPE_PATCHES 0)
        else()
            set(CONV2D_SCALAR bfloat16_t)
            set(CONV2D_FIXPIPE_PATCHES 1)
        endif()
        set(CONV2D_SYMBOL "flaggems_conv2d_${core}_${dtype}")
        set(source "${CMAKE_CURRENT_BINARY_DIR}/${CONV2D_SYMBOL}.cpp")
        set(bitcode "${output_dir}/${CONV2D_SYMBOL}.bc")
        configure_file("${kernel_dir}/${core}.cpp.in" "${source}" @ONLY)
        add_custom_command(OUTPUT "${bitcode}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${output_dir}"
            COMMAND "${ASCEND_CONV2D_RAW_COMPILER}" -O2 -x cce -std=c++17
                    --cce-aicore-only --cce-aicore-arch=dav-c220-cube
                    --cce-auto-sync=off --cce-generic-addrspace=off
                    --cce-enable-print --cce-enable-sanitizer -mllvm -disable-llvm-optzns
                    -DFLAGGEMS_CONV2D_TLE_RAW
                    "-I${ASCEND_CONV2D_RAW_INCLUDE}"
                    "-I${ASCEND_CONV2D_RAW_INCLUDE}/impl"
                    "-I${ASCEND_CONV2D_RAW_INCLUDE}/interface"
                    "-I${ASCEND_CANN_PACKAGE_PATH}/include"
                    "${source}" -emit-llvm -c -o "${bitcode}"
            DEPENDS "${source}"
            VERBATIM
        )
        add_custom_target("${CONV2D_SYMBOL}_raw_bc" DEPENDS "${bitcode}")
        add_dependencies(flaggems_ascend_conv2d_raw "${CONV2D_SYMBOL}_raw_bc")
    endforeach()
endforeach()
