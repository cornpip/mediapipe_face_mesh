# Builds mpfm_tensorflowlite_c.dll: the TensorFlow Lite C API with the
# MediaPipe custom operators registered. See README.md for the commands.
cmake_minimum_required(VERSION 3.16)
project(mpfm_tensorflowlite_c C CXX)

set(TF_SOURCE_DIR "" CACHE PATH "TensorFlow source tree with MediaPipe's patches applied")
set(MEDIAPIPE_SOURCE_DIR "" CACHE PATH "MediaPipe source tree")
if(NOT TF_SOURCE_DIR OR NOT MEDIAPIPE_SOURCE_DIR)
  message(FATAL_ERROR "Set TF_SOURCE_DIR and MEDIAPIPE_SOURCE_DIR")
endif()

# TensorFlow and MediaPipe sources are UTF-8. Without this MSVC reads them
# in the system code page.
add_compile_options(/utf-8)

# release_version.h needs these. Bazel passes them from tf_version.bzl, and
# the CMake build at this commit does not. The values are the ones the
# Bazel-built runtimes of the other platforms report.
add_compile_definitions(
  TF_MAJOR_VERSION=2
  TF_MINOR_VERSION=20
  TF_PATCH_VERSION=0
  "TF_VERSION_SUFFIX=\"-dev0+selfbuilt\""
)

set(TFLITE_C_BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
add_subdirectory("${TF_SOURCE_DIR}/tensorflow/lite/c" tflite_c)

# core/model_building.cc does not compile with MSVC at this commit (C2248).
# It is the experimental model builder, which the C API does not use.
get_target_property(TFLITE_SRCS tensorflow-lite SOURCES)
list(FILTER TFLITE_SRCS EXCLUDE REGEX "core/model_building\\.cc$")
set_target_properties(tensorflow-lite PROPERTIES SOURCES "${TFLITE_SRCS}")

# tensorflow-lite is a static library here, so its CMake file adds
# TFL_STATIC_LIBRARY_BUILD as a public option, on itself and on
# xnnpack-delegate. That empties TFL_CAPI_EXPORT in the DLL too, and the DLL
# then exports nothing. Both libraries end up inside the DLL, so drop the
# define everywhere.
foreach(TFLITE_TARGET tensorflow-lite xnnpack-delegate)
  foreach(PROP COMPILE_OPTIONS INTERFACE_COMPILE_OPTIONS)
    get_target_property(TFLITE_OPTS ${TFLITE_TARGET} ${PROP})
    if(TFLITE_OPTS)
      list(REMOVE_ITEM TFLITE_OPTS "-DTFL_STATIC_LIBRARY_BUILD")
      set_target_properties(${TFLITE_TARGET} PROPERTIES ${PROP} "${TFLITE_OPTS}")
    endif()
  endforeach()
endforeach()

set(MP_TFLITE "${MEDIAPIPE_SOURCE_DIR}/mediapipe/util/tflite")
set(GPU_COMMON "${TF_SOURCE_DIR}/tensorflow/lite/delegates/gpu/common")

# The same resolver source as the other platforms. It replaces the default
# tflite::CreateOpResolver(), which stays unused in the static library.
target_sources(tensorflowlite_c PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/../apple/create_op_resolver.cc"
  "${MP_TFLITE}/cpu_op_resolver.cc"
  "${MP_TFLITE}/operations/landmarks_to_transform_matrix.cc"
  "${MP_TFLITE}/operations/max_pool_argmax.cc"
  "${MP_TFLITE}/operations/max_unpooling.cc"
  "${MP_TFLITE}/operations/resampler.cc"
  "${MP_TFLITE}/operations/transform_landmarks.cc"
  "${MP_TFLITE}/operations/transform_tensor_bilinear.cc"
  "${MP_TFLITE}/operations/transpose_conv_bias.cc"
  # Attribute parsers the three transform operators call. MediaPipe's
  # org_tensorflow_custom_ops.diff adds them to the TensorFlow tree.
  "${GPU_COMMON}/mediapipe/landmarks_to_transform_matrix.cc"
  "${GPU_COMMON}/mediapipe/transform_landmarks.cc"
  "${GPU_COMMON}/mediapipe/transform_tensor_bilinear.cc"
  # What those parsers link against. The GPU delegate itself is not built.
  "${GPU_COMMON}/data_type.cc"
  "${GPU_COMMON}/model.cc"
  "${GPU_COMMON}/model_builder_helper.cc"
  "${GPU_COMMON}/object_reader.cc"
  "${GPU_COMMON}/operation_parser.cc"
  "${GPU_COMMON}/operations.cc"
  "${GPU_COMMON}/shape.cc"
)

target_link_libraries(tensorflowlite_c
  absl::any
  absl::check
  absl::log
  absl::status
  absl::strings
)

target_include_directories(tensorflowlite_c PRIVATE
  # An empty mediapipe/framework/port/logging.h, so cpu_op_resolver.cc does
  # not pull in the MediaPipe framework. It must come before the MediaPipe
  # tree.
  "${CMAKE_CURRENT_LIST_DIR}/stub"
  "${MEDIAPIPE_SOURCE_DIR}"
  # object_reader.h includes fp16.h.
  "${FP16_SOURCE_DIR}/include"
)

set_target_properties(tensorflowlite_c PROPERTIES OUTPUT_NAME mpfm_tensorflowlite_c)

# The XNNPACK delegate is its own static library, and nothing in the C API
# references it. Compile it with the export define like the other two
# targets, and force it into the DLL so its functions are exported.
target_compile_definitions(xnnpack-delegate PRIVATE TFL_COMPILE_LIBRARY)
target_link_options(tensorflowlite_c PRIVATE
  /INCLUDE:TfLiteXNNPackDelegateCreate
  /INCLUDE:TfLiteXNNPackDelegateDelete
  /INCLUDE:TfLiteXNNPackDelegateGetThreadPool
  /INCLUDE:TfLiteXNNPackDelegateOptionsDefault
)
