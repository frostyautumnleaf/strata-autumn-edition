# strata-gemma: Gemma 4 (E2B/E4B shape) and Muse-Glimmer GGUF engine.  Standalone like src/ling32:
#
#   cmake -S engine/src/gemma -B build-gemma [-DGEMMA_CUDA_ARCH="86;120"] && cmake --build build-gemma -j
#
# One CUDA program: quantized matrix-vector kernels (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, F16, BF16, F32 straight from the GGUF), split-KV attention, the layer-split over
# several cards, and the `--serve` line protocol of the other Strata engines.
cmake_minimum_required(VERSION 3.24)
project(strata_gemma LANGUAGES CXX CUDA)

set(GEMMA_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT GEMMA_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(GEMMA_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT GEMMA_VERSION)
  message(FATAL_ERROR "strata-gemma: no engine version found in engine/CMakeLists.txt")
endif()
message(STATUS "strata-gemma version ${GEMMA_VERSION}")

set(GEMMA_CUDA_ARCH "86;89;120" CACHE STRING "CUDA architectures (semicolon list)")
set(CMAKE_CUDA_ARCHITECTURES ${GEMMA_CUDA_ARCH})
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(strata-gemma gemma_main.cpp gemma_gguf.cpp gemma_serve.cpp gemma_engine.cu gemma_kernels.cu gemma_gemm.cu gemma_vision.cu gemma_dflash.cu)
target_compile_definitions(strata-gemma PRIVATE STRATA_GEMMA_VERSION="${GEMMA_VERSION}")
target_link_libraries(strata-gemma PRIVATE Threads::Threads CUDA::cudart CUDA::cublas)
target_compile_options(strata-gemma PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -lineinfo>)
