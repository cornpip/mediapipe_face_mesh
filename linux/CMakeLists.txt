# The Flutter tooling requires that developers have CMake 3.10 or later
# installed. You should not increase this version, as doing so will cause
# the plugin to fail to compile for some customers of the plugin.
cmake_minimum_required(VERSION 3.10)

project(mediapipe_face_mesh_library VERSION 0.0.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Only an arm64 runtime is bundled so far. See
# ../tool/tflite_runtime/linux/README.md for how it is built.
# The Flutter tool passes the target as FLUTTER_TARGET_PLATFORM. When it
# cross-builds, CMAKE_SYSTEM_PROCESSOR is still the host's, so the target
# is checked first.
if(FLUTTER_TARGET_PLATFORM)
  set(MPFM_TARGET "${FLUTTER_TARGET_PLATFORM}")
  set(MPFM_TARGET_IS_ARM64 FALSE)
  if(MPFM_TARGET STREQUAL "linux-arm64")
    set(MPFM_TARGET_IS_ARM64 TRUE)
  endif()
else()
  set(MPFM_TARGET "${CMAKE_SYSTEM_PROCESSOR}")
  set(MPFM_TARGET_IS_ARM64 FALSE)
  if(MPFM_TARGET MATCHES "^(aarch64|arm64)$")
    set(MPFM_TARGET_IS_ARM64 TRUE)
  endif()
endif()
if(NOT MPFM_TARGET_IS_ARM64)
  message(FATAL_ERROR
    "mediapipe_face_mesh bundles a TensorFlow Lite runtime for Linux arm64 "
    "only, not ${MPFM_TARGET}.")
endif()

# The bundled runtime is in a folder per architecture.
set(MPFM_TFLITE_RUNTIME "${CMAKE_CURRENT_SOURCE_DIR}/blobs/arm64/libmpfm_tensorflowlite_c.so")

add_library(mediapipe_face_mesh SHARED
  "../src/mediapipe_face_mesh.cc"
  "../src/mediapipe_face_detector.cc"
  "../src/mediapipe_face_geometry.cc"
  "../src/mediapipe_face_blendshapes.cc"
  "../src/mediapipe_tflite_interpreter.cc"
)

set_target_properties(mediapipe_face_mesh PROPERTIES
  PUBLIC_HEADER "../src/mediapipe_face.h"
  OUTPUT_NAME "mediapipe_face_mesh"
  # Dart opens this library with dlopen, and the runner's RUNPATH does not
  # apply to the libraries it needs. $ORIGIN finds the runtime next to it in
  # the bundle. The build-tree path is never used, so a moved bundle still
  # loads. It is set as a property because CMake 3.22 mangles $ORIGIN in a
  # link option.
  BUILD_WITH_INSTALL_RPATH ON
  INSTALL_RPATH "$ORIGIN"
)

# Flutter debug/profile app builds configure this target as a CMake Debug
# build, which compiles without optimization and makes the pixel-processing
# hot paths several times slower. Inference-adjacent code must always be
# optimized.
target_compile_options(mediapipe_face_mesh PRIVATE -O3 -ffp-contract=fast)

target_compile_definitions(mediapipe_face_mesh PUBLIC DART_SHARED_LIB)
target_include_directories(mediapipe_face_mesh PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/../src/include"
)
target_link_libraries(mediapipe_face_mesh PRIVATE "${MPFM_TFLITE_RUNTIME}")

# Bundle the plugin library and the TensorFlow Lite C runtime it links next
# to each other in the bundle's lib directory.
set(mediapipe_face_mesh_bundled_libraries
  $<TARGET_FILE:mediapipe_face_mesh>
  "${MPFM_TFLITE_RUNTIME}"
  PARENT_SCOPE
)
