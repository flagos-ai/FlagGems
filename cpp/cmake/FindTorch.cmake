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

# dependencies: torch
# Locate the current interpreter's Torch installation without initializing device backends.
if (NOT DEFINED Torch_ROOT)
  execute_process(COMMAND "${Python_EXECUTABLE}" "-c"
                  "from importlib.util import find_spec; spec = find_spec('torch'); print(spec.submodule_search_locations[0] + '/share/cmake' if spec and spec.submodule_search_locations else '')"
                  OUTPUT_VARIABLE Torch_ROOT
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
find_package(Torch CONFIG REQUIRED)

# message(STATUS "TORCH_INSTALL_PREFIX: ${TORCH_INSTALL_PREFIX}")
message(STATUS "TORCH_LIBRARIES: ${TORCH_LIBRARIES}")
# get_target_property(TMP_TORCH_LINKED_LIBRARIES torch INTERFACE_LINK_LIBRARIES)
# message(STATUS "torch linked libraries: ${TMP_TORCH_LINKED_LIBRARIES}")


# message(STATUS "TORCH_INCLUDE_DIRS: ${TORCH_INCLUDE_DIRS}")
# get_target_property(TMP_TORCH_INTERFACE_INCLUDE_DIR torch INTERFACE_INCLUDE_DIRECTORIES)
# message(STATUS "torch linked libraries: ${TMP_TORCH_INTERFACE_INCLUDE_DIR}")
# depending on targets other than cmake variables has better composability
# since TritonJIT publicly depends on torch, It is better to transitive(recursively) resolve
# all the dependencies when other targets dependens on TritonJIT::triton_jit
# But cmake variable have Direcory Scope, thus, those variables "TORCH_LIBRARIES" does not propagate
# So we would depend on the target instead. Using an alias is for better naming convention to have
# targets inside some namespace
if (NOT TARGET Torch::Torch)
  add_library(Torch::Torch INTERFACE IMPORTED)
  target_include_directories(Torch::Torch INTERFACE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(Torch::Torch INTERFACE ${TORCH_LIBRARIES})
  target_compile_options(Torch::Torch INTERFACE ${TORCH_CXX_FLAGS})

  # add torch_python
  add_library(Torch::Torch_Python INTERFACE IMPORTED)
  find_library(torch_python_lib
    NAMES torch_python
    PATHS "${TORCH_INSTALL_PREFIX}/lib"
    REQUIRED)
  message(STATUS "find torch_python lib: ${torch_python_lib}")
  target_include_directories(Torch::Torch_Python INTERFACE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(Torch::Torch_Python INTERFACE ${torch_python_lib})
  target_compile_options(Torch::Torch_Python INTERFACE ${TORCH_CXX_FLAGS})
endif()

# Since multiple libraries or executables need to link each other, while the torch
# we use is a pre-built library, we need to ensure ABI consistency
add_compile_options(${TORCH_CXX_FLAGS})
message(STATUS "Using ABI for the whole project from torch: ${TORCH_CXX_FLAGS}")
