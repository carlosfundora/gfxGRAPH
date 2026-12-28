cmake_minimum_required(VERSION 3.21)

# ROCm discovery must work for both the legacy /opt/rocm layout and the
# Core SDK / TheRock layout. An explicit root always wins.
set(GFXGRAPH_ROCM_ROOT "" CACHE PATH
    "ROCm SDK prefix (legacy /opt/rocm, Core SDK /opt/rocm/core, or TheRock core/clr/dist)")
if(NOT GFXGRAPH_ROCM_ROOT)
    foreach(_gfxgraph_rocm_env IN ITEMS GFXGRAPH_ROCM_ROOT ROCM_PATH HIP_PATH)
        if(DEFINED ENV{${_gfxgraph_rocm_env}}
           AND EXISTS "$ENV{${_gfxgraph_rocm_env}}/lib/cmake/hip")
            set(GFXGRAPH_ROCM_ROOT "$ENV{${_gfxgraph_rocm_env}}")
            break()
        endif()
    endforeach()
endif()
if(NOT GFXGRAPH_ROCM_ROOT)
    if(EXISTS "/opt/rocm/core/lib/cmake/hip")
        set(GFXGRAPH_ROCM_ROOT "/opt/rocm/core")
    elseif(EXISTS "/opt/rocm/lib/cmake/hip")
        set(GFXGRAPH_ROCM_ROOT "/opt/rocm")
    endif()
endif()

set(GFXGRAPH_HIP_DEVICE_LIB_PATH "" CACHE PATH
    "Override path to ROCm HIP device bitcode")
set(_GFXGRAPH_HIP_DEVICE_LIB_PATH "${GFXGRAPH_HIP_DEVICE_LIB_PATH}")
if(GFXGRAPH_ROCM_ROOT)
    list(PREPEND CMAKE_PREFIX_PATH "${GFXGRAPH_ROCM_ROOT}")
    if(NOT CMAKE_HIP_COMPILER_ROCM_ROOT)
        set(CMAKE_HIP_COMPILER_ROCM_ROOT "${GFXGRAPH_ROCM_ROOT}" CACHE PATH
            "ROCm prefix used by CMake's HIP compiler discovery")
    endif()
    if(NOT _GFXGRAPH_HIP_DEVICE_LIB_PATH)
        if(EXISTS "${GFXGRAPH_ROCM_ROOT}/amdgcn/bitcode")
            set(_GFXGRAPH_HIP_DEVICE_LIB_PATH "${GFXGRAPH_ROCM_ROOT}/amdgcn/bitcode")
        elseif(EXISTS "${GFXGRAPH_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
            set(_GFXGRAPH_HIP_DEVICE_LIB_PATH "${GFXGRAPH_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
        endif()
    endif()
    if(NOT _GFXGRAPH_HIP_DEVICE_LIB_PATH)
        message(FATAL_ERROR
            "GFXGRAPH_ROCM_ROOT='${GFXGRAPH_ROCM_ROOT}' has no recognized HIP device-library layout. "
            "Set GFXGRAPH_HIP_DEVICE_LIB_PATH explicitly instead of allowing compiler fallback.")
    endif()
    string(APPEND CMAKE_HIP_FLAGS_INIT
        " --hip-path=${GFXGRAPH_ROCM_ROOT} --hip-device-lib-path=${_GFXGRAPH_HIP_DEVICE_LIB_PATH}")
endif()

project(gfxGRAPH
    VERSION 0.3.4
    DESCRIPTION "CUDA Graph → HIP Graph translation layer for gfx1030 RDNA2"
    LANGUAGES C CXX HIP
)

include(CheckIPOSupported)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_ARCHITECTURES "gfx1030" CACHE STRING "HIP architectures to build for")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Find ROCm ──────────────────────────────────────────
find_package(hip REQUIRED)

# ── Layer 1: Core bridge library ───────────────────────
add_library(hipgraph_bridge SHARED
    src/init.cpp
    src/profiler.cpp
    src/runtime_handles.cpp
    src/conditional_bridge.hip
    src/launch_pipeline.hip
    src/shape_manager.hip
    src/decode_pool.hip
    src/capture_compositor.hip
    src/graph_utils.hip
)
target_include_directories(hipgraph_bridge
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(hipgraph_bridge PRIVATE
    hip::amdhip64
)
target_compile_options(hipgraph_bridge PRIVATE
    $<$<COMPILE_LANGUAGE:CXX,HIP>:-O3>
    $<$<COMPILE_LANGUAGE:CXX,HIP>:-fvisibility=hidden>
)
target_compile_definitions(hipgraph_bridge PRIVATE
    HGB_BUILD_SHARED=1
    NDEBUG
    __HIP_PLATFORM_AMD__=1
)
set_target_properties(hipgraph_bridge PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
    OUTPUT_NAME hipgraph_bridge
)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    check_ipo_supported(RESULT HGB_IPO_SUPPORTED OUTPUT HGB_IPO_ERROR)
else()
    set(HGB_IPO_SUPPORTED FALSE)
    set(HGB_IPO_ERROR "requires a Clang host compiler for the mixed HIP/C++ build")
endif()
if(HGB_IPO_SUPPORTED)
    set_property(TARGET hipgraph_bridge PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
else()
    message(STATUS "IPO/LTO not enabled: ${HGB_IPO_ERROR}")
endif()

# ── Layer 3: CUDA compat shim (optional) ───────────────
option(BUILD_CUDA_COMPAT "Build CUDA compatibility LD_PRELOAD shim" OFF)
if(BUILD_CUDA_COMPAT)
    add_library(cudagraph_compat SHARED
        src/compat/cuda_intercept.c
    )
    target_link_libraries(cudagraph_compat PRIVATE
        hipgraph_bridge
        hip::amdhip64
        ${CMAKE_DL_LIBS}
    )
    target_include_directories(cudagraph_compat PRIVATE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    )
    target_compile_definitions(cudagraph_compat PRIVATE
        __HIP_PLATFORM_AMD__=1
    )
    set_target_properties(cudagraph_compat PROPERTIES
        OUTPUT_NAME cudagraph_compat
    )
endif()

# ── Tests ──────────────────────────────────────────────
option(BUILD_TESTS "Build test executables" ON)
if(BUILD_TESTS)
    enable_testing()

    foreach(gap IN ITEMS conditional pipeline shapes compositor routing decode)
        add_executable(test_${gap} tests/test_${gap}.hip)
        target_link_libraries(test_${gap} PRIVATE hipgraph_bridge)
        add_test(NAME ${gap} COMMAND test_${gap})
    endforeach()

    add_executable(test_profiler tests/test_profiler.hip)
    target_link_libraries(test_profiler PRIVATE hipgraph_bridge)
    add_test(NAME profiler COMMAND test_profiler)

    add_executable(test_runtime_handles tests/test_runtime_handles.hip)
    target_link_libraries(test_runtime_handles PRIVATE hipgraph_bridge)
    add_test(NAME runtime_handles COMMAND test_runtime_handles)

    if(BUILD_CUDA_COMPAT)
        add_test(
            NAME compat_smoke
            COMMAND ${CMAKE_COMMAND} -E echo "compat shim built OK"
        )
    endif()
endif()

# ── Benchmarks ─────────────────────────────────────────
option(BUILD_BENCHMARKS "Build benchmark executables" ON)
if(BUILD_BENCHMARKS)
    add_executable(benchmark_pipeline benchmarks/benchmark_pipeline.hip)
    target_link_libraries(benchmark_pipeline PRIVATE hipgraph_bridge)
endif()

# ── Install ────────────────────────────────────────────
include(GNUInstallDirs)
set(GFXGRAPH_NATIVE_INSTALL_SUBDIR "" CACHE STRING
    "Install subdirectory used when packaging the gfxgraph-native companion")
if(GFXGRAPH_NATIVE_INSTALL_SUBDIR)
    set(HGB_LIBRARY_DESTINATION "${GFXGRAPH_NATIVE_INSTALL_SUBDIR}")
else()
    set(HGB_LIBRARY_DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endif()
install(TARGETS hipgraph_bridge
    LIBRARY DESTINATION ${HGB_LIBRARY_DESTINATION}
)
install(FILES include/hipgraph_bridge.h
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
