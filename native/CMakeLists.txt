cmake_minimum_required(VERSION 3.22)
project(ParaNAMPlayback LANGUAGES CXX)
if(APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(CMAKE_OSX_DEPLOYMENT_TARGET "12.0" CACHE STRING "Minimum macOS version" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(RUNTIME "${CMAKE_CURRENT_LIST_DIR}/../external/playback-runtime")
set(CORE "${RUNTIME}/external/nam_core_parametric")
set(AUDIO "${RUNTIME}/external/AudioDSPTools")
# The playback runtime pins the shared parametric core, which already includes
# native A2 SIMD, FiLMA2 and single-network, sample-accurate weight smoothing.
# Reject a stale checkout instead of trying to apply the obsolete patches.
foreach(header NAM/wavenet/a2_simd.h NAM/wavenet/film_a2.h NAM/kernel_weight_smoothing.h)
  if(NOT EXISTS "${CORE}/${header}")
    message(FATAL_ERROR "Shared playback core missing ${header}; update submodules")
  endif()
endforeach()
find_package(Python3 COMPONENTS Interpreter REQUIRED)
# Preserve the 100/100 ms single-network smoothing; accelerate only the
# conditioned delta convolution using the 0.5.2 plugin's preallocated GEMM.
execute_process(
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/apply-gemm-delta-kernel.py" "${CORE}"
  RESULT_VARIABLE GEMM_RESULT OUTPUT_VARIABLE GEMM_OUTPUT ERROR_VARIABLE GEMM_ERROR)
if(NOT GEMM_RESULT EQUAL 0)
  message(FATAL_ERROR "Playback GEMM delta-kernel smoothing patch: ${GEMM_ERROR}")
endif()
message(STATUS "${GEMM_OUTPUT}")
# Generic (non-A2) WaveNet retains the preallocated GEMM delta patch above.
file(GLOB CORE_SOURCES CONFIGURE_DEPENDS "${CORE}/NAM/*.cpp" "${CORE}/NAM/*/*.cpp")
# Keep the plugin DSP unchanged except for Windows Unicode path interpretation.
file(READ "${RUNTIME}/Source/DSP/NamModelEngine.cpp" ENGINE_SOURCE)
string(REPLACE "std::filesystem::path(modelPath)" "std::filesystem::u8path(modelPath)" ENGINE_SOURCE "${ENGINE_SOURCE}")
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/NamModelEngine.cpp" CONTENT "${ENGINE_SOURCE}" @ONLY)
add_library(paranam_playback SHARED playback.cpp "${CMAKE_CURRENT_BINARY_DIR}/NamModelEngine.cpp" ${CORE_SOURCES})
target_include_directories(paranam_playback PRIVATE "${RUNTIME}/Source")
target_include_directories(paranam_playback SYSTEM PRIVATE "${CORE}" "${CORE}/NAM"
  "${CORE}/Dependencies/eigen" "${CORE}/Dependencies/nlohmann" "${AUDIO}")
target_compile_definitions(paranam_playback PRIVATE EIGEN_MPL2_ONLY=1 EIGEN_NO_DEBUG=1
  NAM_SAMPLE_FLOAT=1 NAM_ENABLE_A2_FAST=1 NOMINMAX WIN32_LEAN_AND_MEAN)
if(MSVC)
  target_compile_options(paranam_playback PRIVATE /O2 /W0 /utf-8)
else()
  target_compile_options(paranam_playback PRIVATE -O3 -w)
endif()
install(TARGETS paranam_playback RUNTIME DESTINATION . LIBRARY DESTINATION .)
# Opt-in independent parity test for both stationary and ramp SIMD kernels.
add_executable(compare_a2_simd_parity EXCLUDE_FROM_ALL "${CORE}/tools/test/test_a2_simd_layer.cpp")
if(MSVC)
  target_compile_options(compare_a2_simd_parity PRIVATE /O2)
else()
  target_compile_options(compare_a2_simd_parity PRIVATE -O2)
endif()
enable_testing()
add_test(NAME compare_a2_simd_parity COMMAND compare_a2_simd_parity)
add_library(paranam_capture SHARED capture.cpp)
install(TARGETS paranam_capture RUNTIME DESTINATION . LIBRARY DESTINATION .)
