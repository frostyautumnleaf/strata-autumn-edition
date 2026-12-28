# strata-qwen3vl: Qwen3 / Qwen3-VL 32B from ComfyUI's int8 (ConvRot) safetensors files or a Q8_0 GGUF, every layer split over 1-8 NVIDIA cards.  Linux.  Standalone like src/gemma:
#
#   cmake -S engine/src/qwen3vl -B build-qwen3vl -DQWEN3VL_CUDA_ARCH=86 && cmake --build build-qwen3vl -j
#
# The cards exchange their sums through page-locked host memory; no peer access is used.  docs/QWEN3VL.md
cmake_minimum_required(VERSION 3.24)
project(strata_qwen3vl LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(QWEN3VL_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT QWEN3VL_VERSION)
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../../CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(QWEN3VL_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT QWEN3VL_VERSION)
  message(FATAL_ERROR "strata-qwen3vl: no engine version found in engine/CMakeLists.txt")
endif()

set(QWEN3VL_CUDA_ARCH "native" CACHE STRING "CUDA architectures: native (the cards of this PC), or a list such as 86;89;120")

find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_executable(strata-qwen3vl q3_main.cpp q3_model.cpp q3_engine.cu)
target_compile_definitions(strata-qwen3vl PRIVATE Q3_VERSION="${QWEN3VL_VERSION}")
target_link_libraries(strata-qwen3vl PRIVATE Threads::Threads CUDA::cublas CUDA::cuda_driver)
target_compile_options(strata-qwen3vl PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)
set_target_properties(strata-qwen3vl PROPERTIES CUDA_ARCHITECTURES "${QWEN3VL_CUDA_ARCH}" CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
