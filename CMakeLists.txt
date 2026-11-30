add_subdirectory(attention)

find_package(Torch REQUIRED)
if(NOT Torch_FOUND)
  message(FATAL_ERROR "Torch not found")
endif()


if(FLAGGEMS_PERF_TRACE_ENABLE)
  list(APPEND FLAG_GEMS_SRCS src/perf_trace.cpp)
endif()
option(FLAGGEMS_PERF_TRACE_ENABLE "Enable perf trace module" OFF)
option(FLAG_GEMS_ILUVATAR "Build for Iluvatar" OFF)

if(FLAGGEMS_PERF_TRACE_ENABLE)
    add_library(flag_gems_perf_trace src/perf_trace.cpp)
    target_include_directories(flag_gems_perf_trace PUBLIC include)
    if(FLAG_GEMS_ILUVATAR)
        target_compile_definitions(flag_gems_perf_trace PRIVATE FLAG_GEMS_ILUVATAR=1)
        target_link_libraries(flag_gems_perf_trace PRIVATE bilu)
    endif()
endif()
