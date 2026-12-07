cmake_minimum_required(VERSION 3.18)
project(iluvatar_ops CXX)

option(WITH_ILUVATAR "Build Iluvatar native kernels" OFF)

if (NOT WITH_ILUVATAR)
  message(STATUS "WITH_ILUVATAR=OFF, skip Iluvatar kernel build")
  return()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)

set(ILUVATAR_SDK_ROOT $ENV{ILUVATAR_SDK_ROOT} CACHE PATH "Iluvatar SDK root")
include_directories(${ILUVATAR_SDK_ROOT}/include)
link_directories(${ILUVATAR_SDK_ROOT}/lib)

pybind11_add_module(_iluvatar_ops
    binding.cc
    iluvatar_mm.cc
    iluvatar_addmm.cc
    iluvatar_bmm.cc
    iluvatar_conv2d.cc
    iluvatar_mm_glu.cc
    iluvatar_flash_mla.cc
    iluvatar_flash_attn_varlen.cc
)

target_link_libraries(_iluvatar_ops PRIVATE iluvatar_runtime)
install(TARGETS _iluvatar_ops LIBRARY DESTINATION .)
