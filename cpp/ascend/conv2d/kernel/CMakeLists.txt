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

cmake_minimum_required(VERSION 3.16)
project(flaggems_ascend_conv2d LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
set(RUN_MODE npu CACHE STRING "AscendC run mode")
set(SOC_VERSION "Ascend910B4-1" CACHE STRING "AscendC compiler target")

if(NOT CONV2D_CASE MATCHES "^core[1-5]$")
    message(FATAL_ERROR "Set CONV2D_CASE to core1 through core5")
endif()
if(CONV2D_DTYPE STREQUAL "fp16")
    set(CONV2D_SCALAR half)
    set(CONV2D_FIXPIPE_PATCHES 0)
elseif(CONV2D_DTYPE STREQUAL "bf16")
    set(CONV2D_SCALAR bfloat16_t)
    set(CONV2D_FIXPIPE_PATCHES 1)
else()
    message(FATAL_ERROR "Set CONV2D_DTYPE to fp16 or bf16")
endif()
if(NOT SOC_VERSION STREQUAL "Ascend910B4-1")
    message(FATAL_ERROR "The Conv2D Cube kernels target Ascend910B4-1")
endif()
if(NOT IS_DIRECTORY "${ASCEND_CANN_PACKAGE_PATH}" OR
   NOT EXISTS "${ASCENDC_CMAKE_DIR}/ascendc.cmake")
    message(FATAL_ERROR "Set ASCEND_CANN_PACKAGE_PATH and ASCENDC_CMAKE_DIR to the installed CANN paths")
endif()

set(CONV2D_SYMBOL "flaggems_conv2d_${CONV2D_CASE}_${CONV2D_DTYPE}")
set(CONV2D_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../src/flag_gems/runtime/backend/_ascend/kernels/conv2d")
set(KERNEL_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/${CONV2D_SYMBOL}.cpp")
configure_file("${CONV2D_KERNEL_DIR}/${CONV2D_CASE}.cpp.in" "${KERNEL_SOURCE}" @ONLY)
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
ascendc_library("${CONV2D_SYMBOL}" SHARED "${KERNEL_SOURCE}")
set_target_properties("${CONV2D_SYMBOL}" PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)
