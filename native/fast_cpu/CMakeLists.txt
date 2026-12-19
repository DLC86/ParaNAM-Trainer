cmake_minimum_required(VERSION 3.24)
project(paranam_fast_cpu LANGUAGES C CXX)
set(MIKE_TRAINER "" CACHE PATH "Recursive checkout of mikeoliphant/nam-cpu-trainer at 562e61e")
set(OPTIMIZED_CPUGRAD "" CACHE PATH "Recursive checkout of cpugrad at c9d6e64")
if(NOT EXISTS "${OPTIMIZED_CPUGRAD}/cpugrad/OuterProduct.h")
  message(FATAL_ERROR "The pinned optimized cpugrad checkout is required (use packaging/build_fast_cpu.py)")
endif()
set(grad "${OPTIMIZED_CPUGRAD}")
set(audio "${grad}/deps/NeuralAudio")
# AudioFFT (Ooura, double) and PFFFT (float32) provide the real FFT for the MRSTFT gradient.
add_library(paranam_fast_cpu SHARED engine.cpp adam.cpp "${MIKE_TRAINER}/deps/cpugrad/deps/AudioFFT/AudioFFT.cpp"
            "${MIKE_TRAINER}/deps/cpugrad/deps/pffft/pffft.c")
# The final layer's audio conditioning reaches further back than its layer input.
# Match the conditioning slice used in ForwardNoLayerOutput().
file(READ "${MIKE_TRAINER}/NAM.h" nam_header)
string(REPLACE "#include \"ModelTrainer.h\"" "" nam_header "${nam_header}")
string(REPLACE "condition.Slice(offset, numSamplesOut), dActivationOut" "condition.Slice(condition.GetNumCols() - numSamplesOut, numSamplesOut), dActivationOut" nam_header "${nam_header}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/NAM.h" "${nam_header}")
# Use cpugrad's math only. Its standalone CLI requires newer libstdc++
# formatting and libc++ thread APIs than some of ParaNAM's targets ship.
foreach(header IN ITEMS Activation Dense Conv1D)
  configure_file("${grad}/cpugrad/${header}.h" "${CMAKE_CURRENT_BINARY_DIR}/${header}.h" COPYONLY)
endforeach()
file(READ "${grad}/cpugrad/BackpropModel.h" backprop_header)
string(REPLACE "#include <format>" "" backprop_header "${backprop_header}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/BackpropModel.h" "${backprop_header}")
target_include_directories(paranam_fast_cpu BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(paranam_fast_cpu PRIVATE cxx_std_20)
target_include_directories(paranam_fast_cpu PRIVATE "${grad}/cpugrad" "${MIKE_TRAINER}/deps/cpugrad/deps/AudioFFT" "${MIKE_TRAINER}/deps/cpugrad/deps/pffft" "${audio}/NeuralAudio" "${audio}/deps/eigen")
if(MSVC)
  target_compile_options(paranam_fast_cpu PRIVATE /bigobj /arch:AVX2)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  # Same baseline as /arch:AVX2 on Windows. Without it Clang targets plain x86-64 and Eigen falls back to SSE2.
  target_compile_options(paranam_fast_cpu PRIVATE -mavx2 -mfma)
endif()
# adam.cpp repeats NumPy's float32 operations exactly: no FMA contraction, and no errno from sqrt (its argument is
# never negative), which otherwise keeps the loop scalar.
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  set_source_files_properties(adam.cpp PROPERTIES COMPILE_OPTIONS "/clang:-fno-math-errno;/clang:-ffp-contract=off")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  set_source_files_properties(adam.cpp PROPERTIES COMPILE_OPTIONS "-fno-math-errno;-ffp-contract=off")
endif()
install(TARGETS paranam_fast_cpu RUNTIME DESTINATION . LIBRARY DESTINATION .)
