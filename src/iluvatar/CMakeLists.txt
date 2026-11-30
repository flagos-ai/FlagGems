if(FLAG_GEMS_ILUVATAR)
  file(GLOB ILUVATAR_SRCS
    flash_attention/fa_stub.cpp
    flash_attention/fa_bwd_stub.cpp
  )
  add_library(flag_gems_iluvatar OBJECT ${ILUVATAR_SRCS})
  target_compile_definitions(flag_gems_iluvatar PRIVATE FLAG_GEMS_ILUVATAR=1)
  target_include_directories(flag_gems_iluvatar PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/include
  )
endif()
