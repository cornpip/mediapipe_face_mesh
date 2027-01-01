# Third-Party Notices

`mediapipe_face_mesh` is licensed under the BSD 3-Clause License (see
[`LICENSE`](LICENSE)). That license covers this project's own source code.

The package also redistributes third-party components that remain under their
own licenses. Those components and their notices are listed below. A verbatim
copy of the Apache License, Version 2.0 is included as
[`LICENSE-APACHE-2.0.txt`](LICENSE-APACHE-2.0.txt).

Apps that depend on this package pick these notices up automatically. The
`NOTICES` file in the package root carries the same attribution in the format
Flutter's license collector reads, so `showLicensePage()` in a consuming app
lists the bundled Apache-2.0 components alongside this package's BSD-3 license.

## TensorFlow Lite

Copyright The TensorFlow Authors. All Rights Reserved.
Licensed under the Apache License, Version 2.0.
Upstream: https://github.com/tensorflow/tensorflow

Redistributed in this package:

| Path | Contents |
| --- | --- |
| `src/include/tensorflow/**` | A subset of the TensorFlow source tree at the commit the runtimes are built from. The package's native sources compile against the headers in it |
| `android/src/main/jniLibs/arm64-v8a/libmpfm_tensorflowlite_c.so` | Prebuilt TensorFlow Lite C runtime, with its SONAME set to the file name |
| `android/src/main/jniLibs/armeabi-v7a/libmpfm_tensorflowlite_c.so` | Prebuilt TensorFlow Lite C runtime, with its SONAME set to the file name |
| `android/src/main/jniLibs/x86_64/libmpfm_tensorflowlite_c.so` | Prebuilt TensorFlow Lite C runtime, with its SONAME set to the file name |
| `ios/mediapipe_face_mesh/Frameworks/TensorFlowLiteC.xcframework` | Prebuilt TensorFlow Lite C runtime (`ios-arm64`, `ios-arm64_x86_64-simulator`) with a flattened copy of the C API headers |
| `macos/mediapipe_face_mesh/Frameworks/TensorFlowLiteC.xcframework` | Prebuilt TensorFlow Lite C runtime (`macos-arm64_x86_64`) with a flattened copy of the C API headers |
| `windows/blobs/x64/mpfm_tensorflowlite_c.dll` | Prebuilt TensorFlow Lite C runtime (x64) |
| `windows/blobs/x64/mpfm_tensorflowlite_c.lib` | Import library for the DLL above, generated from its export table |
| `linux/blobs/arm64/libmpfm_tensorflowlite_c.so` | Prebuilt TensorFlow Lite C runtime (arm64), with its SONAME set to the file name |

Each redistributed header retains its original Apache-2.0 file notice.

### Source versions

What each redistributed TensorFlow Lite component was built from.

| Component | TensorFlow | MediaPipe | XNNPACK | XNNPACK kernels compiled out | Build recipe |
| --- | --- | --- | --- | --- | --- |
| Headers in `src/include` | `fad6b3c` | not used | not applicable | not applicable | not applicable |
| Android `arm64-v8a` | `fad6b3c` | `e2f6a19` | `68167d1` | Arm SME, SME2, KleidiAI, i8mm | `tool/tflite_runtime/android/` |
| Android `armeabi-v7a` | `fad6b3c` | `e2f6a19` | `68167d1` | none (the kernels in this column do not exist for 32-bit Arm) | `tool/tflite_runtime/android/` |
| Android `x86_64` | `fad6b3c` | `e2f6a19` | `68167d1` | AVX512-AMX | `tool/tflite_runtime/android/` |
| iOS `ios-arm64` | `fad6b3c` | `e2f6a19` | `68167d1` | Arm SME, SME2, KleidiAI | `tool/tflite_runtime/apple/` |
| iOS `ios-arm64_x86_64-simulator` | `fad6b3c` | `e2f6a19` | `68167d1` | none on arm64, AVX512-AMX on x86_64 | `tool/tflite_runtime/apple/` |
| macOS `macos-arm64_x86_64` | `fad6b3c` | `e2f6a19` | `68167d1` | none on arm64, AVX512-AMX on x86_64 | `tool/tflite_runtime/apple/` |
| Windows x64 | `fad6b3c` | `e2f6a19` (CMake build) | `68167d1` | AVX-VNNI-INT8, AVX512-FP16, AVX512-BF16 | `tool/tflite_runtime/windows/` |
| Linux arm64 | `fad6b3c` | `e2f6a19` (CMake build) | `68167d1` | Arm SME, SME2, KleidiAI | `tool/tflite_runtime/linux/` |

The runtimes built at TensorFlow `fad6b3c` report their version as
`2.20.0-dev0+selfbuilt`.

Some of the entries are defaults of the build, not flags chosen for this
package. The MediaPipe workspace's `.bazelrc` turns the i8mm kernels off in
every Android build, which also leaves KleidiAI off there, and it turns the
AVX512-AMX kernels off in every build that runs on Linux or macOS. XNNPACK's
CMake build turns the AVX-VNNI-INT8, AVX512-FP16, and AVX512-BF16 kernels off
when the compiler is MSVC. The SME, SME2, and KleidiAI entries are flags
passed for that build.

The iOS simulator and macOS binaries were built by hand before their recipe
existed. The recipe was written afterwards and checked against them.

Windows and Linux are built with TensorFlow Lite's CMake build, not in the
MediaPipe workspace. Their MediaPipe column is the commit the operator sources
and the TensorFlow patches come from.

Every runtime in the table registers the seven MediaPipe custom operators
listed under "Modifications" below. A rebuilt runtime must keep them, or
`face_landmark_with_attention.tflite` no longer loads.

Full commit ids:

- TensorFlow `fad6b3cf5a7d51a437bd01ee929853bc8554b618`
- MediaPipe `e2f6a19ba4de1d21780d7e73bc101ce0d9b3306e`
- XNNPACK `68167d1fefa50296f0588ec280f48c58357ca898`

Update this table whenever a binary is rebuilt.

### Modifications (Apache-2.0 section 4(b))

The prebuilt runtime binaries listed above are **not** stock upstream releases.
They were rebuilt from source so that the TensorFlow Lite C API's default
operator resolver also registers the MediaPipe custom operators required by
`face_landmark_with_attention.tflite`:

`TransformTensorBilinear`, `TransformLandmarks`, `Landmarks2TransformMatrix`,
`MaxPoolingWithArgmax2D`, `MaxUnpooling2D`, `Convolution2DTransposeBias`,
`Resampler`.

- **Android, iOS, and macOS**: built from the MediaPipe Bazel workspace, which
  pins its own `org_tensorflow` commit and applies MediaPipe's TensorFlow
  patches. A local `tflite::CreateOpResolver()` returns
  `BuiltinOpResolverWithoutDefaultDelegates`, as upstream does, combined with
  MediaPipe's `MediaPipe_RegisterTfLiteOpResolver`. XNNPACK runs only
  when the XNNPACK delegate is added.
  The iOS device slice (`ios-arm64`) is built with XNNPACK's Arm SME, SME2,
  and KleidiAI kernels disabled (`xnn_enable_arm_sme=false`,
  `xnn_enable_arm_sme2=false`, `xnn_enable_kleidiai=false`), because they
  raise an illegal instruction on A18 and A19. The recipe is in
  `tool/tflite_runtime/apple/`.
  The Android runtimes are built by the recipe in
  `tool/tflite_runtime/android/`, from the same MediaPipe commit as the iOS
  device slice. The `arm64-v8a` one has the same three kernel sets disabled,
  because they have not been tested on an Android device that supports SME.
  On iOS and macOS every exported symbol of the runtime is renamed with an
  `mpfm_` prefix (`tool/prefix_apple_tflite_symbols.sh`), so it cannot be
  mistaken for another TensorFlow Lite in the same process.
- **Windows**: built with TensorFlow Lite's CMake build from the TensorFlow
  commit the MediaPipe workspace pins, with MediaPipe's TensorFlow patches
  applied and XNNPACK set to the commit that workspace pins. MediaPipe's CPU
  kernels for those operators are added to the build, and the same local
  `tflite::CreateOpResolver()` registers them. The build wrapper also sets
  the source encoding, excludes one experimental source file that MSVC
  rejects, and makes the DLL export the C API and the XNNPACK delegate
  functions. The recipe is in `tool/tflite_runtime/windows/`.
- **Linux**: built the same way as Windows, from the same sources. The build
  wrapper links every static library into one shared library, sets its
  SONAME to the file name, and makes it export the C API and the XNNPACK
  delegate functions. It is built with the same three XNNPACK kernel sets
  disabled as the Android `arm64-v8a` runtime. It is cross-compiled on
  Ubuntu 22.04, so it needs glibc 2.34 or newer and the libstdc++ of GCC 12
  or newer. The recipe is in `tool/tflite_runtime/linux/`.

No changes were made to TensorFlow Lite's inference behavior beyond operator
registration and the build configuration described above. The vendored headers
under `src/include` are unmodified upstream files. The copies inside the
xcframeworks differ only in their `#include` paths, which are flattened to bare
file names. The xcframeworks also carry two files that are not upstream: the
umbrella `TensorFlowLiteC.h` and the generated `mpfm_symbol_prefix.h`, which
maps the original `TfLite*` names to the prefixed symbols.

### Components linked into the prebuilt runtime binaries

The binaries above statically link TensorFlow Lite's own third-party
dependencies. These include, but are not limited to, XNNPACK (BSD 3-Clause),
FlatBuffers (Apache-2.0), Abseil (Apache-2.0), Eigen (MPL-2.0 with
BSD-licensed parts), ruy (Apache-2.0), gemmlowp (Apache-2.0), pthreadpool
(BSD 2-Clause), cpuinfo (BSD 2-Clause), FP16 (MIT), farmhash (MIT), and fft2d
(Ooura, freely distributable). For the authoritative set, see the dependency
licenses in the TensorFlow source tree each binary was built from, as listed
under "Source versions" above.

https://github.com/tensorflow/tensorflow/tree/fad6b3cf5a7d51a437bd01ee929853bc8554b618/third_party

- Android, iOS, and macOS: the MediaPipe workspace pins XNNPACK, KleidiAI,
  cpuinfo, and pthreadpool itself, in its `WORKSPACE` file, and those pins
  take precedence.
- Windows and Linux: XNNPACK is the commit in the table. The other
  dependencies are the versions TensorFlow's CMake modules fetch at that
  commit.

## MediaPipe

Copyright The MediaPipe Authors.
Licensed under the Apache License, Version 2.0.
Upstream: https://github.com/google-ai-edge/mediapipe

### Bundled models

The following files in `assets/models/` are MediaPipe models. Their contents are
unmodified; the packaging notes below describe how each one is bundled.

| File | Upstream model | Packaging |
| --- | --- | --- |
| `face_detection_short_range.tflite` | BlazeFace short-range face detection | as published |
| `face_detection_full_range.tflite` | BlazeFace full-range face detection | as published |
| `face_detection_full_range_sparse.tflite` | BlazeFace full-range sparse face detection | as published |
| `mediapipe_face_mesh.tflite` | Face landmark model | renamed |
| `face_landmark_with_attention.tflite` | Attention-mesh face landmark model | as published |
| `face_mesh_v2.tflite` | FaceMesh-V2 face landmark model (published as `face_landmarks_detector.tflite`) | renamed, extracted from the Face Landmarker task bundle |
| `iris_landmark.tflite` | Iris landmark model | as published |
| `face_blendshapes.tflite` | Blendshapes model | extracted from the Face Landmarker task bundle |

Sources:

- Model index:
  https://github.com/google-ai-edge/mediapipe/blob/master/docs/solutions/models.md
- Face Landmarker task bundle:
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task

### Derived data

`src/mediapipe_face_geometry_data.h` is generated from
`mediapipe/modules/face_geometry/data` (canonical face model vertices and
Procrustes solver weights) and reformatted as C++ constants. The numeric data
is MediaPipe's; only the file format differs.

### Custom operator kernels

The CPU kernels for the seven MediaPipe custom TensorFlow Lite operators listed
earlier originate from `mediapipe/util/tflite/operations` and are compiled into
the bundled runtime binaries.

### Scope

The verbatim MediaPipe material redistributed here is the model files, the
geometry data, and the custom operator kernels described above. The pipeline
code in `src/*.cc` is written for this package against MediaPipe's documented
graph and calculator behavior, with small constant tables mirroring MediaPipe's
landmark index sets so the outputs match.

## GNM

Copyright 2026 Google LLC.
Licensed under the Apache License, Version 2.0.
Upstream: https://github.com/google/gnm

### Derived data

The average head in `lib/src/gnm/average_head_data.dart` is derived from
the template head of GNM v4. `tool/make_gnm_average_head.py` moves it into
MediaPipe's canonical face space, cuts its skin below the chin and merges
the skin's vertices to about 3,700. The eyeballs, teeth, tongue and inner skin are kept
whole, with GNM's texture coordinates and the shifts of its OpenXR
expressions in another layout. It is not GNM's mesh as published.

### Code

`lib/src/gnm/` is this package's own code. Its landmark detection loop
follows the method of GNM's `IterativeDetector`.

### Files that are not bundled

`gnm_head.dart` downloads two files at run time from an address the app
gives. Neither is in the package.

| File | Contents |
| --- | --- |
| `glr_edge_xxs.tflite` | GNM v4's small landmark model, as published at https://huggingface.co/google/gnm-v4 |
| `gnm_fit.bin` | Parts of the GNM v4 head model in another layout: the template, the identity and expression bases at the landmark vertices, the identity basis of every vertex in 8 bits, the joints, the triangles with their texture coordinates, which part of the head each vertex is and the OpenXR expressions of its OpenXR variant. Made by `tool/make_gnm_head_data.py`. Not GNM's file as published |

An app that hosts or ships these files distributes Apache-2.0 material and
has to carry this notice and a copy of the license with them.

## Trademarks

"MediaPipe" and "TensorFlow" are trademarks of Google LLC. This project is not
affiliated with, endorsed by, or sponsored by Google LLC. Those names are used
descriptively to identify the upstream models and runtime that this package
bundles. Nothing in the BSD 3-Clause License or the Apache License, Version 2.0
grants trademark rights.

## Repository-only assets

The following are present in the source repository but excluded from the
published package by `.pubignore`:

- `bench/assets/portrait.jpg`: MediaPipe test asset, Apache-2.0.
- `bench/assets/bench_face_10s.mp4`: derived from NASA imagery, public domain
  as a US government work.

See `bench/assets/SOURCES.md` for details.
