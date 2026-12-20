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
set(fast_cpu_sources engine.cpp adam.cpp "${MIKE_TRAINER}/deps/cpugrad/deps/AudioFFT/AudioFFT.cpp"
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
# Make the pinned cpugrad weight-gradient template call the optional AMX
# backend. Only Linux x86-64 compilers that support isolated AMX intrinsics
# build it; every other target retains the upstream FP32 SIMD path.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles([=[
        #include <immintrin.h>
        __attribute__((target("amx-tile,amx-bf16"))) void test() {
            _tile_zero(0); _tile_dpbf16ps(0,1,2); _tile_release();
        }
        int main() { return 0; }
    ]=] PARANAM_HAS_AMX)
    if(PARANAM_HAS_AMX)
        list(APPEND fast_cpu_sources amx_outer.cpp)
    endif()
endif()
file(READ "${grad}/cpugrad/OuterProduct.h" outer_header)
if(PARANAM_HAS_AMX)
    string(REPLACE "#include <Eigen/Core>" "#include <Eigen/Core>\n#include <type_traits>\n#include \"amx_outer.h\"" outer_header "${outer_header}")
    set(outer_marker "// Rows are loaded at the padded width")
    string(FIND "${outer_header}" "${outer_marker}" outer_at)
    if(outer_at EQUAL -1)
        message(FATAL_ERROR "Pinned cpugrad OuterProduct hook no longer matches")
    endif()
    string(REPLACE "${outer_marker}"
        "if constexpr (std::is_same_v<T, float>) {\n if (paranam_amx::accumulate(rows, columns, output, numFrames, NumRows, NumCols)) return;\n }\n ${outer_marker}"
        outer_header "${outer_header}")
endif()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/OuterProduct.h" "${outer_header}")
function(configure_fast_cpu target)
    add_library(${target} SHARED ${fast_cpu_sources})
    target_include_directories(${target} BEFORE PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(${target} PRIVATE cxx_std_20)
    target_include_directories(${target} PRIVATE "${grad}/cpugrad" "${MIKE_TRAINER}/deps/cpugrad/deps/AudioFFT" "${MIKE_TRAINER}/deps/cpugrad/deps/pffft" "${audio}/NeuralAudio" "${audio}/deps/eigen")
    if(MSVC)
      target_compile_options(${target} PRIVATE /bigobj /arch:AVX2)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
      # Same baseline as /arch:AVX2 on Windows. Without it Clang targets plain x86-64 and Eigen falls back to SSE2.
      target_compile_options(${target} PRIVATE -mavx2 -mfma)
    endif()
    install(TARGETS ${target} RUNTIME DESTINATION . LIBRARY DESTINATION .)
endfunction()
configure_fast_cpu(paranam_fast_cpu)

# Isolate each ISA in its own DSO. Eigen/cpugrad templates are instantiated
# entirely with that ISA; never mix different Eigen ABIs inside one library.
# The Python loader tests OS-enabled CPU features before loading a variant.
option(PARANAM_FAST_CPU_ISA_VARIANTS "Build optional advanced SIMD engines" ON)
if(PARANAM_FAST_CPU_ISA_VARIANTS)
    include(CheckCXXCompilerFlag)
    include(CheckCCompilerFlag)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
        if(MSVC)
            set(isa_flags /arch:AVX512)
        else()
            set(isa_flags -mavx2 -mfma -mavx512f -mavx512dq -mavx512bw -mavx512vl -mavx512cd)
        endif()
        string(JOIN " " isa_flags_string ${isa_flags})
        check_cxx_compiler_flag("${isa_flags_string}" PARANAM_HAS_AVX512_CXX)
        check_c_compiler_flag("${isa_flags_string}" PARANAM_HAS_AVX512_C)
        if(PARANAM_HAS_AVX512_CXX AND PARANAM_HAS_AVX512_C)
            configure_fast_cpu(paranam_fast_cpu_avx512)
            target_compile_options(paranam_fast_cpu_avx512 PRIVATE ${isa_flags})
        endif()
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
        foreach(isa IN ITEMS sve sve2)
            if(isa STREQUAL "sve")
                set(isa_flag "-march=armv8-a+sve")
            else()
                set(isa_flag "-march=armv8-a+sve2")
            endif()
            string(TOUPPER "${isa}" isa_upper)
            check_cxx_compiler_flag("${isa_flag}" PARANAM_HAS_${isa_upper}_CXX)
            check_c_compiler_flag("${isa_flag}" PARANAM_HAS_${isa_upper}_C)
            if(PARANAM_HAS_${isa_upper}_CXX AND PARANAM_HAS_${isa_upper}_C)
                configure_fast_cpu(paranam_fast_cpu_${isa})
                target_compile_options(paranam_fast_cpu_${isa} PRIVATE "${isa_flag}")
            endif()
        endforeach()
    endif()
endif()
# adam.cpp repeats NumPy's float32 operations exactly: no FMA contraction, and no errno from sqrt (its argument is
# never negative), which otherwise keeps the loop scalar.
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  set_source_files_properties(adam.cpp PROPERTIES COMPILE_OPTIONS "/clang:-fno-math-errno;/clang:-ffp-contract=off")
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  set_source_files_properties(adam.cpp PROPERTIES COMPILE_OPTIONS "-fno-math-errno;-ffp-contract=off")
endif()
