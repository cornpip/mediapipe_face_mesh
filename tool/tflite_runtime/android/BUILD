package(default_visibility = ["//visibility:private"])

cc_library(
    name = "create_op_resolver",
    srcs = ["create_op_resolver.cc"],
    deps = [
        "//mediapipe/util/tflite:cpu_op_resolver",
        "@org_tensorflow//tensorflow/lite:framework_stable",
        "@org_tensorflow//tensorflow/lite/kernels:builtin_ops",
    ],
    alwayslink = 1,
)

# Build once per ABI with the commands in README.md. The arm64-v8a build
# takes three --define flags there. Without them the SME kernels are
# compiled back in.
cc_binary(
    name = "libmpfm_tensorflowlite_c.so",
    linkopts = [
        "-Wl,--version-script,$(location @org_tensorflow//tensorflow/lite/c:version_script.lds)",
        # The Android loader resolves versioned symbols by SONAME, so it must
        # match the file name the plugin ships.
        "-Wl,-soname,libmpfm_tensorflowlite_c.so",
        "-Wl,-z,defs",
        "-Wl,-z,max-page-size=16384",
        "-Wl,--strip-all",
    ],
    linkshared = 1,
    deps = [
        ":create_op_resolver",
        "@org_tensorflow//tensorflow/lite/c:c_api_experimental_without_op_resolver",
        "@org_tensorflow//tensorflow/lite/c:c_api_without_op_resolver",
        "@org_tensorflow//tensorflow/lite/c:common",
        "@org_tensorflow//tensorflow/lite/c:version_script.lds",
        "@org_tensorflow//tensorflow/lite/delegates/xnnpack:xnnpack_delegate",
        "@org_tensorflow//tensorflow/lite/profiling/telemetry/c:profiler",
        "@org_tensorflow//tensorflow/lite/profiling/telemetry/c:telemetry_setting",
    ],
)
