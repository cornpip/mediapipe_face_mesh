## 3.7.0-wip

- add `FaceMeshGeometry.verticalFovDegrees` and `imageAspectRatio`
- add `gnm_head.dart` (experimental): GNM, Google's 3D head model, as data
  in the space of the face mesh
  - `GnmHeadRig.average` is the average head, built in, one `GnmHeadPart`
    at a time: skin, inner skin, eyeballs, teeth and tongue
  - `GnmHeadRig.shape` moves the head by a `FaceBlendshapes`, with GNM's
    68 expressions and the gaze of the eyeballs
  - `GnmMesh` has GNM's texture coordinates. `GnmHeadView` projects the
    head into the picture
  - `GnmHeadScan`, `GnmLandmarker` and `fitGnmHeadInBackground` make a
    person's head from five photos, with 17,821 vertices
  - `GnmHeadTracker` follows that head in the camera picture
  - `GnmLandmarker.detectIn` runs the landmark model on a known region.
    `gnmFaceMeshRegion` gives that region from the face mesh points and
    `gnmHeadRegion` gives it for a tracked head
  - `fitGnmTongue` estimates the tongue from GNM's landmarks
  - `gnmLandmarkVertices` maps the 729 landmarks to head vertices
  - `gnmExpressionWeights`, `gnmExpressionNames` and
    `gnmExpressionSources` map the 52 blendshapes to the 68 expressions
  - the two files a person's head needs, 56 MB in all, are not in the
    package. `GnmHeadFiles.download` fetches them from the `gnm-data-v5`
    release of this repository and caches them
- example: redesign the app and add a 3D Head demo

## 3.6.0

- `TfliteInterpreter` is no longer experimental
  - it now throws `TfliteException` instead of `FaceMeshException`. Code
    that catches `FaceMeshException` around interpreter calls has to catch
    `TfliteException`
- fix the face processors reusing a cached model file of the same size from
  another version, and a pipeline worker rewriting a model file that the
  spawning isolate was opening
  - cache file names now carry a hash of the model. A cache file of the
    expected size is opened without reading the asset. A pipeline worker
    asks the spawning isolate to cache its models
  - a model cache failure in a pipeline worker now reaches
    `FaceMeshIsolatePipeline.spawn` as the original error, not as
    `FaceMeshException`
  - cache files of earlier versions are no longer used and can be deleted
- add a privacy manifest on iOS and macOS. It declares file timestamp API
  use with reasons `C617.1` and `3B52.1`
- compile the native code with `-O3` in every build type on iOS and macOS.
  Debug builds used `-O0` and took about twice as long per frame

## 3.5.0

- `FaceMeshDelegate.xnnpack` is now the default `delegate` of
  `FaceDetectorProcessor`, `FaceMeshProcessor`, `FaceBlendshapesProcessor`,
  and `TfliteInterpreter`. Apps that pass no `delegate` keep the same speed
  - their `activeDelegate` now reports `xnnpack`, or `cpu` after a delegate
    fallback
- `FaceMeshDelegate.cpu` now runs TensorFlow Lite's built-in CPU kernels
  without XNNPACK. It is slower, except on Apple silicon Macs. Pass
  `xnnpack` or no `delegate` to keep the earlier speed
- add Linux arm64 support
  - the bundled TensorFlow Lite runtime is built for arm64 only, and the
    build stops on other Linux architectures
  - it needs glibc 2.34 or newer and the libstdc++ of GCC 12 or newer, such
    as Ubuntu 22.04, Debian 12, or Raspberry Pi OS bookworm

## 3.4.0

- add Android `armeabi-v7a` (32-bit ARM) support
  - an app that restricted `abiFilters` to `arm64-v8a` and `x86_64` because
    of this plugin can drop that restriction
- fix the Android `arm64-v8a` and `x86_64` TensorFlow Lite runtimes
  requiring Android 9 (API 28) libc symbols, which could fail to load on
  Android 7.0 to 8.1 although `minSdk` is 24
  - both are rebuilt for API 21 from the MediaPipe commit the iOS device
    slice uses, with XNNPACK's Arm SME, SME2, and KleidiAI kernels disabled
    on `arm64-v8a`
- rebuild the Windows TensorFlow Lite runtime from the TensorFlow and
  XNNPACK commits the other platforms use (it was TensorFlow 2.19.0)
  - `FaceMeshDelegate.cpu` no longer runs the mesh models 4~5x slower than
    `xnnpack` on Windows
- import `package:flutter/widgets.dart` instead of the deprecated
  `package:flutter/material.dart` in `FaceDetectionPainter` and
  `FaceMeshPainter`
  - the default colors are now plain `Color` values with the same ARGB as
    before, so they draw the same but are no longer `MaterialAccentColor`

## 3.3.0

- add `TfliteInterpreter` (experimental) in
  `package:mediapipe_face_mesh/tflite_interpreter.dart`, which runs any
  TensorFlow Lite model on the bundled runtime
  - `fromBuffer` loads a model from bytes, `fromFile` from a path
  - `run` and `runForMultipleInputs` take and fill nested lists
  - `setInput`, `invoke`, `output`, and `outputData` work on flat typed
    data of any numeric tensor type
  - `resizeInput` changes an input shape, and `run` does so when a nested
    list has another shape
  - `TfliteTensorInfo.quantization` exposes the scale and zero point
  - data that does not fit its tensor raises `ArgumentError` and leaves
    the tensor and the input shapes as they were
  - a single number or bool sets a one-element input
- rebuild the bundled iOS device runtime without XNNPACK's Arm SME and
  KleidiAI kernels, which crash during inference on iPhone 16 and 17
  (A18, A19)
- prefix the symbols of the bundled TensorFlow Lite runtime with `mpfm_`
  on iOS and macOS, so another TensorFlow Lite in the same app no longer
  resolves to it
  - an app-provided Flex delegate no longer attaches to the bundled runtime
    on these platforms
- CocoaPods support on iOS and macOS will be removed in 4.0.0, use Swift
  Package Manager

## 3.2.2

- fix a leak on the exception path of `*_create`, `*_process`, and
  `mp_face_geometry_estimate`

## 3.2.1

- rename the bundled TensorFlow Lite runtime to
  `libmpfm_tensorflowlite_c.so` (Android) and `mpfm_tensorflowlite_c.dll`
  (Windows)
- link the bundled TensorFlow Lite runtime directly (Android, Windows)

## 3.2.0

- require Flutter 3.44.0 (Dart 3.12.0) or later
- add macOS support (10.15+, Apple Silicon and Intel)
- add Swift Package Manager support on iOS and macOS
  - under Swift Package Manager the plugin builds as
    `mediapipe-face-mesh.framework`

## 3.1.0

- deprecate `FaceMeshInferenceStreamProcessor`, removed in 4.0.0. Call
  `FaceMeshInferencePipeline.process` per frame instead
- add `FaceMeshIsolatePipeline`, which runs a `FaceMeshInferencePipeline`
  in a worker isolate
- add `FaceMeshInferencePipeline.close`, which closes the detector and mesh
  it was given
- add `fromInference` and `fromMultiInference` constructors to
  `FaceMeshPainter` and `FaceDetectionPainter`, taking a pipeline result
  directly
- `FaceDetectionPainter` takes `extraRois` and a nullable `result`
- add `FaceMeshResult.hasIris`
- update example and docs

## 3.0.0

### Breaking

- every `process` method takes a `FaceMeshFrame` (`FaceMeshImage` or
  `FaceMeshNv21Image`). `processNv21`, `processNv21Rois`, and
  `processNv21MultiFace` are removed. Call `process`, `processRois`, and
  `processMultiFace` with the same arguments
- `FaceMeshInferencePipeline` smooths output landmarks by default
  - `landmarkSmoothing: null` turns it off
- `FaceMeshProcessor.create` defaults to `FaceMeshModel.v2` (478
  landmarks) instead of `FaceMeshModel.v1` (468)
- remove `enableAttentionMesh`. `model` is the only way to pick the mesh
  model
- remove `FaceMeshDelegate.gpuV2`
- `FaceMeshPixelFormat` is an enum instead of int constants
- `FaceDetection.faceRect` and `expandedFaceRect` are non-nullable
- rename `MpFaceMeshTriangle` to `FaceMeshTriangle`
- remove `FaceMeshProcessor.attentionMeshEnabled`
- remove ROI smoothing (`enableSmoothing`). Landmark smoothing covers it
- remove `FaceMeshProcessor.createForMultiFace`. `create()` serves both
  flows
- `FaceMeshInferenceResult.meshResult` and the multi-face `faces` list never
  carry a mesh with empty landmarks
- `maxMeshFaces` is required on the pipeline and stream `processMultiFace`
- remove `minDetectionConfidence` from `FaceMeshProcessor.create`.
  `minFacePresenceConfidence` covers it
- remove `FaceDetection.toNormalizedRect`. Use `expandedFaceRect`
- `FaceBlendshapesProcessor.process` returns `FaceBlendshapes?` (index with
  `[FaceBlendshape]`, `toMap()` for the full map) instead of
  `Map<FaceBlendshape, double>?`
- rename `MediapipeFaceMeshException` to `FaceMeshException`
- remove `FaceMeshStreamProcessor` and `FaceDetectorStreamProcessor`
  (`face_mesh_stream_processor.dart`). Use
  `FaceMeshInferenceStreamProcessor`, or wrap `FaceMeshProcessor.process` in
  your own stream when driving an external detector

## 2.9.0

- improve NV21 plane conversion (`FaceMeshNv21Image.tryFromYuv420Planes`,
  `tryFromYAndInterleavedVuPlanes`), about 2x faster on 720p frames. A
  tightly packed plane is now wrapped as a view without copying
- improve per-call overhead of `FaceBlendshapesProcessor.process` and
  `estimateGeometry()`
- add landmark smoothing to the multi-face flow with
  `enableLandmarkTracking: false`, matched across frames by ROI overlap
- fix one failed ROI dropping every face in `processRois`,
  `processNv21Rois`, and the pipeline's multi-face flow. The failed ROI now
  returns an empty result instead
- fix landmarks near the crop origin being decoded as already normalized
  and thrown across the frame
- fix out-of-range creation options being silently coerced. They now throw
  `ArgumentError`, and an explicit `0.0` confidence is honored
- fix native C++ exceptions aborting the app. They surface as
  `MediapipeFaceMeshException`, and error messages are never empty
- example: all processors select the XNNPACK delegate (4~5x faster on
  Windows), and the multi-face ROI overlay shows each face's movement label

## 2.8.1

- fix `Missing required TensorFlow Lite symbols.` at processor creation on
  iOS apps built with Swift Package Manager
  - SPM builds embed a stub `TensorFlowLiteC.framework` that the loader
    picked up. The loader now skips libraries lacking the required symbols
    and falls back to `RTLD_DEFAULT`

## 2.8.0

- add the FaceMesh-V2 model, upstream `face_landmarks_detector.tflite`,
  as `FaceMeshModel.v2`, the new recommended choice; package assets grow
  about 2.4MB
- add a `model` option on `FaceMeshProcessor.create` and
  `createForMultiFace` to select the mesh model
- example: add Camera options (display-side) and Image process options
  (input-side) panels
- docs: refresh the benchmark report; measurements now come from a
  harness that validates tracking, and the README quotes latency ranges
- docs: add `THIRD_PARTY_NOTICES.md` and the Apache-2.0 license text for the
  bundled TensorFlow Lite runtimes and MediaPipe models, including the
  modifications made to the runtime binaries
- add a `NOTICES` file so `showLicensePage()` in a consuming app lists the
  bundled Apache-2.0 components, not just this package's BSD-3 license

## 2.7.1

- docs: add a Performance section to the README and a benchmark report
  (`doc/BENCHMARKS.md`): single-image and streaming latency, and app size

## 2.7.0

- fix a crash on iOS when `FaceMeshDelegate.xnnpack` was selected, present
  since 2.1.0
  - the bundled `TensorFlowLiteC` headers and the shipped binary disagreed on
    the layout of `TfLiteXNNPackDelegateOptions`, so creating the delegate
    corrupted the stack
  - the default CPU delegate was never affected, and neither were Android,
    Windows, or macOS
  - the rest of the bundled iOS headers are now synced with the declarations
    the other platforms use, so the mismatch cannot recur in another header
- add native Apple Silicon simulator (arm64) support: the iOS runtime now ships
  as `TensorFlowLiteC.xcframework` instead of a fat `TensorFlowLiteC.framework`
  - Intel Macs keep an `x86_64` simulator slice
  - the bundled runtime grows from ~18 MB to ~25 MB, all of it simulator-only,
    so a shipped app is unaffected
  - **upgrading may need `pod deintegrate && pod install`** in `ios/` and a cleared
    build folder and DerivedData; a build that fails to link against
    `TensorFlowLiteC` is still picking up the old cached copy
- doc: a debug `flutter run` on a physical iOS 17+ device can hang on Flutter
  older than 3.38.0 (`doc/IOS_DEBUG_RUN.md`)

## 2.6.0

- Performance: large cross-the-board speedup of the inference path. On a
  Dimensity 9400 test device, streaming dropped from ~9.7ms to ~1.5ms per
  frame (468 mesh) and ~2.2ms with attention; a cold detector+mesh pass
  dropped from ~16ms to ~3ms. The changes:
  - native code is now always compiled with optimization (`-O3` / `/O2`),
    including Flutter debug and profile app builds, which previously built
    the plugin's C++ at `-O0`
  - per-call frame upload now reuses a per-processor native scratch buffer
    instead of allocating, zero-filling, copying, and freeing the whole
    frame on every call
  - `FaceMeshResult.triangles` is now built lazily on first access
    (the field became a getter; reading code is source-compatible)
  - landmark results are read through one typed-data view instead of a
    per-landmark FFI struct view
- `threads` now defaults to half the CPU cores clamped to 1..4 (MediaPipe's
  own default) instead of 2. The parameter type widened to `int?`; passing
  an explicit value behaves as before
- Delegate robustness: previously `allowDelegateFallback` only covered a
  delegate that could not be created. A delegate that was created but then
  failed while the interpreter was built or allocated made creation fail
  outright; that stage now falls back to CPU as well
- `FaceMeshDelegate.gpuV2` is now `@Deprecated` and will be removed in
  3.0.0. The bundled runtimes have never included the GPU delegate (the
  value has always fallen back to CPU), and benchmarks with a GPU-enabled
  runtime showed the delegate running these small models several times
  slower than CPU/XNNPACK while adding megabytes per ABI, so GPU support
  is not planned. Use `cpu` or `xnnpack`

## 2.5.0

- Windows: `enableAttentionMesh` is now supported. The bundled
  `tensorflowlite_c.dll` includes the MediaPipe custom TFLite ops the
  `face_landmark_with_attention` model needs
  - `FaceMeshProcessor.create(enableAttentionMesh: true)` no longer throws
    `UnsupportedError` on Windows
  - XNNPACK note: the custom ops run on the reference CPU kernels (XNNPACK
    partitions around them), same as on the other platforms
- example: the mesh-model dropdown now offers Attention Mesh on Windows too,
  and the default mesh mode is attention on all platforms

## 2.4.0

- add optional OneEuro landmark smoothing, a Dart port of the official
  FaceLandmarker stream-mode behavior (`LandmarksSmoothingCalculator`
  one_euro path, `min_cutoff 0.05 / beta 80 / derivate_cutoff 1.0`): pass
  `landmarkSmoothing: LandmarkSmoothingOptions()` to
  `FaceMeshInferencePipeline` (default off, so existing setups are unchanged)
  - smoothing applies to output landmarks only; ROI tracking keeps running on
    the raw mesh output, so tracking behavior is identical with it on or off
  - the multi-face flow smooths each tracked face independently; with
    `enableLandmarkTracking: false` the multi-face flow is not smoothed
  - filter state resets on face loss/re-acquisition, input geometry changes,
    and `resetTracking()`
  - the pipeline `process*` methods accept an optional `timestamp`; it
    defaults to an internal clock, pass frame timestamps when replaying
    recorded video
  - `FaceLandmarkSmoother` (smooths a `FaceMeshResult`), plus the underlying
    `OneEuroLandmarksSmoother` / `OneEuroFilter` / `LandmarkSmoothingOptions`,
    are public for custom pipelines
- example: the demo enables landmark smoothing on all its pipelines

## 2.3.0

- add Windows (x64) desktop support: the same native pipeline (detector, mesh,
  iris, blendshapes, geometry) now builds and runs on Windows via the Flutter
  Windows CMake toolchain
  - `enableAttentionMesh` is not supported on Windows — `create` throws an
    `UnsupportedError` there
  - GPU delegate (`FaceMeshDelegate.gpuV2`) is not available on Windows; the
    existing delegate fallback resolves to CPU/XNNPACK
  - the example app gains a Windows live demo using a USB (UVC) camera via
    `flutter_ffi_uvc`, feeding its RGBA frames straight into `FaceMeshImage`
- fix: `IrisRectFromEyeCorners` returned an uninitialized rect on a degenerate
  eye distance, which could bypass the invalid-ROI check with garbage values

## 2.2.0

- align tracking-confidence semantics with the official graph: when a tracked
  face's presence score falls below `minTrackingConfidence`, the native tracked
  ROI is now dropped (and `FaceMeshInferencePipeline` re-acquires via the
  detector on the next frame) instead of freezing the last ROI while landmarks
  kept coming — previously a documented caveat when raising
  `minTrackingConfidence` above 0.5
  - the first tracked ROI seed is no longer smoothed against the initial
    full-frame rect, so the first tracked frame crops the actual face extent
- add `FaceMeshProcessor.isTracking`: whether the internal ROI currently
  follows a face
- expose `minFacePresenceConfidence` on `FaceMeshProcessor.create` and
  `createForMultiFace` (the score below which a frame returns no landmarks;
  was always the native default 0.5 before) plus a matching getter
- add `FaceMeshProcessor.processRois` / `processNv21Rois`: one mesh inference
  per ROI on a single native frame upload, instead of copying the full frame
  into native memory once per face — if you loop `process(roi: ...)` per face
  on the same frame, switch to `processRois` for the single-upload path
  - `processMultiFace` / `processNv21MultiFace` and the
    `FaceMeshInferencePipeline` multi-face flow now route through it, so
    multi-face frames copy the frame across the FFI boundary once regardless
    of face count

## 2.1.0

- add `enableAttentionMesh` on `FaceMeshProcessor.create` and
  `FaceMeshProcessor.createForMultiFace` (default `false`, so existing setups are unchanged)
  - runs the official `face_landmark_with_attention` model, which refines lips, eyes, and
    irises in a single inference and outputs the 478-landmark layout directly, instead of the
    base 468-point mesh plus a separate iris pass
  - iris is always included when it is enabled, so it supersedes `enableIris` (the separate
    iris model is not loaded and `activeIrisDelegate` is null); `irisEnabled` stays true, so
    `FaceBlendshapesProcessor` keeps working
  - the attention outputs are merged into the existing index layout exactly as the official
    `LandmarksRefinementCalculator` does, so mesh/iris/blendshape/geometry consumers need no changes
  - XNNPACK does not support the model's custom ops; TFLite partitions the graph and runs those
    nodes on the reference CPU kernels, so `FaceMeshDelegate.xnnpack` accelerates only the rest
    of the model on the attention path
- add `FaceMeshProcessor.irisEnabled` (true whenever the processor returns 478 landmarks) and
  `FaceMeshProcessor.attentionMeshEnabled`
- rebuild the bundled TensorFlow Lite C runtimes (Android `arm64-v8a`/`x86_64`, iOS
  `TensorFlowLiteC.framework`) with the MediaPipe custom ops the attention model requires;
  the iOS framework also shrinks from ~47 MB to ~18 MB
- bundle `assets/models/face_landmark_with_attention.tflite` (~2.4 MB); it is only
  materialized to disk when `enableAttentionMesh` is set
- example: replace the `Iris` toggle with a mesh-mode selector (Base / Iris / Attention Mesh)

## 2.0.0

- **BREAKING**: `FaceMeshInferencePipeline` single-face flow now follows the official MediaPipe Face Mesh design — the detector runs only to (re)acquire a face, and tracked frames derive the mesh ROI from the previous frame's landmarks
  - improves mesh accuracy when the raw detection box is imprecise (e.g. a wide-open mouth no longer distorts the mesh) and roughly halves the per-frame compute on tracked frames
  - `FaceMeshInferenceResult.detectionResult` is now nullable; it is null on landmark-tracked frames where the detector did not run
  - on tracked frames `FaceMeshInferenceResult.selectedRoi` carries the tracked ROI used for mesh inference
  - since the detector is not consulted on tracked frames, `detectorRoi` and the detector ROI scale/shift overrides apply only to (re)acquisition frames
  - tracking resets automatically when input type, frame size, rotation, or mirroring changes; call `resetTracking()` when switching input sources that the pipeline cannot distinguish
  - add `FaceMeshInferencePipeline.isTracking` and `FaceMeshInferencePipeline.resetTracking()`, and `detectorRan` on both result types
  - add `FaceMeshProcessor.roiTrackingEnabled`; single-face landmark tracking requires a mesh processor created with `enableRoiTracking: true` (the default)
- **BREAKING**: multi-face pipeline methods (`processMultiFace`/`processNv21MultiFace`) also track by landmarks — each tracked face runs on an ROI derived from its previous frame's landmarks, and the detector runs only while fewer than `maxMeshFaces` faces are tracked, with IoU-gated association for newly detected faces (matching the official graph's `num_faces` behavior)
  - `FaceMeshMultiInferenceResult.detectionResult` is now nullable (null when all face slots were served by tracking) and results are exposed as `faces` — a `List<TrackedFaceMesh>` with a per-face `trackId` that stays stable while the face is tracked
  - multi-face tracking is managed in Dart with explicit per-face ROIs, so it works with `createForMultiFace` processors; the single- and multi-face flows share the native mesh state, so calling one resets the other's tracking and the other flow re-acquires via the detector on its next call
  - a tracked face is dropped — and its slot re-acquired via the detector — when its mesh presence score falls below `minTrackingConfidence` (now exposed as `FaceMeshProcessor.minTrackingConfidence`), matching the official tracking-confidence semantics
- add `FaceMeshResult.trackingRoi()` — the landmark-derived ROI a tracker uses for the next frame, matching the native formula; useful for custom pipelines
- add `FaceMeshPainter.scaleWithFace` — scales stroke widths and dot radii with each face's on-screen size (per face when drawing multiple results), so overlays keep their proportions as faces move closer or farther; the example enables it
- fix internal ROI tracking (`enableRoiTracking`) computing its square ROI in normalized space, which vertically stretched the ROI on portrait frames and degraded tracked landmark quality (present since 1.2.1); the ROI square and eye-line rotation are now computed in pixel space, matching the official graph
- fix ROI size sanitation clamping width and height independently, which could stretch very small or very large ROIs anisotropically; the size bounds are now applied with a single scale factor that preserves the ROI aspect
- fix a native result leak when copying a detector or mesh result to Dart throws; the native result is now released in a `finally`
- reduce internal ROI smoothing (alpha 0.8 → 0.5) so the tracked ROI follows fast face changes with less lag
- example: draw the tracked ROI overlay and show a `Tracking` status chip while the detector is skipped
- example: add a `Multi` toggle that switches to the multi-face tracking flow, rendering every tracked face's mesh and ROI with its `trackId` label
- example: remove the legacy ML Kit detector flow from the app; README links the v1.10.1 ML Kit integration for users who need an external detector example

### Migrating from 1.x

- `FaceMeshInferenceResult.detectionResult` and `FaceMeshMultiInferenceResult.detectionResult` are nullable — handle the null (tracked-frame) case; use `detectorRan` to tell the two frame types apart
- multi-face results moved from a `meshResults` constructor field to `faces` (`List<TrackedFaceMesh>`); reading `result.meshResults` still works via a getter
- to restore the previous every-frame detector behavior, pass `enableLandmarkTracking: false` to `FaceMeshInferencePipeline` (the nullable type change still applies)

## 1.10.1

- docs: update the example image
- add `.pubignore` to exclude README images from the published package (~7 MB smaller download)
- example: remove an unused asset

## 1.10.0

- add support for ARKit-style face blendshapes
  - `FaceBlendshapesProcessor`, a post-processor that turns a `FaceMeshResult` into the 52 blendshape coefficients (`Map<FaceBlendshape, double>`); requires a mesh created with `enableIris: true`
  - `FaceBlendshape` enum (52 categories, `neutral` at index 0)
  - bundles the `face_blendshapes.tflite` model (~0.9 MB)
- example: add a blendshapes-based expression detection demo

## 1.9.1

- patch release to re-trigger pub.dev analysis after 1.9.0 was stuck in pending state

## 1.9.0

- add `FaceMeshResult.estimateGeometry()` for 3D face geometry
  - `geometry.headPose` — head pose estimation (yaw, pitch, roll)
  - `geometry.distanceCm()` — centimeter distance between any two landmarks
  - `geometry.measurements` — preset bundle of common face measurements
  - accepts `verticalFovDegrees` for improved centimeter accuracy when the actual camera FOV is known (default: 63°)
- add `FaceMeshResult.distancePixels()` for 2D pixel distance between landmarks

## 1.8.1

- expose camera plane conversion logic as public `FaceMeshNv21Image` helper APIs

## 1.8.0

- add delegate fallback controls and active delegate diagnostics for face detector, face mesh, and optional iris model

## 1.7.1

- fix Android build configuration to align with Flutter 3.32.x (Dart 3.8.1) defaults
- set plugin `compileSdk` to 35 and `ndkVersion` to 26.3.11579264
- set example `minSdk` to 24

## 1.7.0

- add multi-face mesh inference APIs with `FaceMeshMultiInferenceResult`, `processMultiFace`, and `processNv21MultiFace`
- add reusable `FaceMeshPainter` and `FaceDetectionPainter` preview overlay painters as package files
- update the examples to use the public overlay painters
- update README docs for multi-face inference

## 1.6.0

- add `FaceMeshInferencePipeline` and `FaceMeshInferenceResult` for one-call unified detector and face mesh inference
- add `FaceMeshInferenceStreamProcessor` for stream-based unified inference
- update the MediaPipe detector example to use `FaceMeshInferencePipeline`
- update README usage docs for the unified inference API

## 1.5.0

- add bundled full-range dense and sparse face detector model support
- add `FaceDetectionModel` selection to `FaceDetectorProcessor.create`

## 1.4.1

- update docs

## 1.4.0

- add optional iris landmark output through `FaceMeshProcessor.create(enableIris: true)`

## 1.3.2

- add stream processing support to `FaceDetectorStreamProcessor` (`process` / `processNv21`)
- update README and example to cover FaceDetectorStreamProcessor stream inference

## 1.3.1

- lower the Dart SDK constraint to `^3.8.1`
- update the example camera adapter to handle multiple Android YUV layouts in Dart

## 1.3.0

- add `FaceDetectorProcessor` with bundled MediaPipe short-range face detection model
- support detector-driven ROI flow for face mesh inference and expose `FaceDetection` / `FaceDetectionResult`
- refactor example app to include both MediaPipe and ML Kit detection flows
- update README and change license to BSD 3-Clause

## 1.2.6

- add pub.dev topics and update package description

## 1.2.5

- rewrite example app: live camera demo using `google_mlkit_face_detection` + `FaceMeshStreamProcessor`
- render face mesh as polygon wireframe via `result.triangles` (`MpFaceMeshTriangle`)
- clean up README

## 1.2.4

- add MediaPipe face mesh triangulation topology and expose `FaceMeshResult.triangles`.
- sanitize the cache filename without `RegExp` to avoid the deprecation warning.

## 1.2.3

- update README to cover `FaceMeshResult` output fields, normalization rules, and ROI behavior
- add `toString()` overrides for core value classes (rect, box, image, landmark, result)

## 1.2.2

- add `enableRoiTracking` option in `FaceMeshProcessor.create` to control internal ROI tracking between frames

## 1.2.1

- add `enableRoiTracking` option in `FaceMeshProcessor.create` to control internal ROI tracking between frames

## 1.2.0

- improve README usage guidance and stream/camera documentation
- rename `FaceMeshStreamProcessor.processImages` to `FaceMeshStreamProcessor.process`
- adjust default `_boxScale` from 1.3 to 1.2 in `mediapipe_face_mesh.dart`

## 1.1.1

* document official LiteRT build instructions and expected binary locations in README

## 1.1.0

* replace bundled `tensorflow/lite` and `tensorflow/compiler` headers with upstream copies
* add runtime delegate selection (CPU / XNNPACK / GPU V2) and expose the option through the Dart API
* update README to reflect delegate support and document TensorFlow source folders

## 1.0.3

* run `dart format .` across the repo
* shorten `pubspec.yaml` description to satisfy length requirements

## 1.0.2

* add detailed plugin description and document key public APIs
* enable `public_member_api_docs` lint
* update README.md
* fix corrupted `example/assets/img.png` binary

## 1.0.1

* update docs

## 1.0.0

* Initial public release of the MediaPipe Face Mesh FFI plugin for Android and iOS
