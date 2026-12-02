cmake_minimum_required(VERSION 3.18)
project(iluvatar_ops)
find_package(Torch REQUIRED)
add_library(iluvatar_ops SHARED
    binding.cc
    mm_kernel.cc
    addmm_kernel.cc
    bmm_kernel.cc
    conv2d_kernel.cc
    mm_glu_kernel.cc
    flash_mla_kernel.cc
    flash_attn_varlen_kernel.cc
)
target_link_libraries(iluvatar_ops PRIVATE "${TORCH_LIBRARIES}" ${ILUVATAR_RUNTIME_LIB})
target_include_directories(iluvatar_ops PRIVATE ${ILUVATAR_SDK_INC})
set_target_properties(iluvatar_ops PROPERTIES PREFIX "")
