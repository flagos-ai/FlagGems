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


include(ExternalProject)

set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}" CACHE PATH "CANN SDK path used by Ascend C")
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
endif()
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "${CANN_HOME}")
endif()
set(ASCENDC_CMAKE_DIR "$ENV{ASCENDC_CMAKE_DIR}" CACHE PATH "Directory containing ascendc.cmake")
if(NOT ASCENDC_CMAKE_DIR)
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
endif()
if(NOT IS_DIRECTORY "${ASCEND_CANN_PACKAGE_PATH}" OR
   NOT EXISTS "${ASCENDC_CMAKE_DIR}/ascendc.cmake")
    message(FATAL_ERROR "Set ASCEND_CANN_PACKAGE_PATH and ASCENDC_CMAKE_DIR to the installed CANN paths")
endif()

add_custom_target(flaggems_ascend_conv2d ALL)
foreach(core IN ITEMS core1 core2 core3 core4 core5)
    foreach(dtype IN ITEMS fp16 bf16)
        set(symbol "flaggems_conv2d_${core}_${dtype}")
        set(kernel_build "${CMAKE_BINARY_DIR}/ascend-conv2d/${core}_${dtype}")
        # Keep each CANN build and its generated launcher ABI in a separate binary directory.
        ExternalProject_Add("${symbol}_build"
            SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernel"
            BINARY_DIR "${kernel_build}"
            CMAKE_ARGS
                "-DCMAKE_BUILD_TYPE=Release"
                "-DCONV2D_CASE=${core}"
                "-DCONV2D_DTYPE=${dtype}"
                "-DASCEND_CANN_PACKAGE_PATH:PATH=${ASCEND_CANN_PACKAGE_PATH}"
                "-DASCENDC_CMAKE_DIR:PATH=${ASCENDC_CMAKE_DIR}"
            BUILD_ALWAYS TRUE
            BUILD_BYPRODUCTS "${kernel_build}/lib/lib${symbol}.so"
            INSTALL_COMMAND ""
            EXCLUDE_FROM_ALL TRUE
        )
        add_dependencies(flaggems_ascend_conv2d "${symbol}_build")
    endforeach()
endforeach()

set(cann_install_info "${ASCEND_CANN_PACKAGE_PATH}/${ASCEND_ARCH_DIR}/ascend_toolkit_install.info")
set(cann_version "")
if(EXISTS "${cann_install_info}")
    file(STRINGS "${cann_install_info}" cann_version_line
        REGEX "^version=[0-9]+\\.[0-9]+\\.[0-9]+" LIMIT_COUNT 1)
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" cann_version "${cann_version_line}")
endif()
if(cann_version VERSION_GREATER "9.0.0")
    message(STATUS "Ascend Conv2D: building TLE Raw bitcode for CANN ${cann_version}")
    add_subdirectory(raw)
    add_dependencies(flaggems_ascend_conv2d flaggems_ascend_conv2d_raw)
endif()
