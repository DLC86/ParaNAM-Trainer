cmake_minimum_required(VERSION 3.24)
project(paranam_vulkan_a2 LANGUAGES CXX)
# The Vulkan SDK provides the loader import library, the headers and glslc.
if(APPLE)
  # Link the SDK's dylib loader, not vulkan.framework, which is not bundled.
  set(CMAKE_FIND_FRAMEWORK NEVER)
endif()
find_package(Vulkan REQUIRED COMPONENTS glslc)
find_package(Threads REQUIRED)
set(shaders rechannel layer_fwd head_fwd head_bwd layer_dpre layer_dx layer_wgrad head_wgrad rech_wgrad reduce mr_fwd mr_norm mr_bwd mr_ola loss loss_level loss_peak hyper gather)
set(generated)
foreach(shader IN LISTS shaders)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${shader}.inc")
  add_custom_command(
    OUTPUT "${out}"
    COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -mfmt=c -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
            -o "${out}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp"
    DEPENDS "shaders/${shader}.comp" "shaders/common.glsl" "shaders/fft.glsl"
    VERBATIM)
  list(APPEND generated "${out}")
endforeach()
# 16-bit storage builds (PARANAM_VULKAN_FP16=1) of the kernels that read or write activations and layer gradients.
foreach(shader IN ITEMS rechannel layer_fwd layer_dpre layer_dx layer_wgrad rech_wgrad)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${shader}_h16.inc")
  add_custom_command(
    OUTPUT "${out}"
    COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -mfmt=c -DH16 -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
            -o "${out}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp"
    DEPENDS "shaders/${shader}.comp" "shaders/common.glsl"
    VERBATIM)
  list(APPEND generated "${out}")
endforeach()
# Packed fp16 arithmetic trial (PARANAM_VULKAN_PACKED=1, with 16-bit storage).
foreach(shader IN ITEMS layer_fwd layer_dx)
  set(out "${CMAKE_CURRENT_BINARY_DIR}/${shader}_p16.inc")
  add_custom_command(
    OUTPUT "${out}"
    COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -mfmt=c -DH16 -DPACKED -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
            -o "${out}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${shader}.comp"
    DEPENDS "shaders/${shader}.comp" "shaders/common.glsl"
    VERBATIM)
  list(APPEND generated "${out}")
endforeach()
# Cooperative matrix is optional: old GLSL compilers/SDKs still build the
# normal shaders. The device must also advertise the exact FP16/FP32 tuple.
set(coop_out "${CMAKE_CURRENT_BINARY_DIR}/layer_fwd_coop.inc")
execute_process(COMMAND "${Vulkan_GLSLC_EXECUTABLE}" --target-env=vulkan1.2 -O -mfmt=c -DH16 -DPACKED -DCOOP
                -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" -o "${coop_out}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/layer_fwd.comp"
                RESULT_VARIABLE coop_result OUTPUT_QUIET ERROR_QUIET)
if(coop_result STREQUAL "0")
  add_custom_command(OUTPUT "${coop_out}"
    COMMAND Vulkan::glslc --target-env=vulkan1.2 -O -mfmt=c -DH16 -DPACKED -DCOOP
      -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders" -o "${coop_out}" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/layer_fwd.comp"
    DEPENDS "shaders/layer_fwd.comp" "shaders/common.glsl" VERBATIM)
  list(APPEND generated "${coop_out}")
  set(coop_available TRUE)
endif()
add_library(paranam_vulkan_a2 SHARED engine.cpp ${generated})
target_include_directories(paranam_vulkan_a2 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(paranam_vulkan_a2 PRIVATE cxx_std_17)
if(coop_available)
  target_compile_definitions(paranam_vulkan_a2 PRIVATE PARANAM_COOP_SHADER=1)
endif()
target_link_libraries(paranam_vulkan_a2 PRIVATE Vulkan::Vulkan Threads::Threads)
if(APPLE)
  # The source build can find the SDK; the frozen app can find its bundled loader.
  set_target_properties(paranam_vulkan_a2 PROPERTIES
    INSTALL_RPATH "@loader_path;@loader_path/.."
    INSTALL_RPATH_USE_LINK_PATH TRUE)
endif()
install(TARGETS paranam_vulkan_a2 RUNTIME DESTINATION . LIBRARY DESTINATION .)

