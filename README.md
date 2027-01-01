# mediapipe_face_mesh

Face detection and a 478-landmark face mesh pipeline, on device, in a few
milliseconds per frame. Models and the TensorFlow Lite runtime ship inside
the package. The only dependency is `ffi`.

It also gives a 3D head from Google's GNM as data, with teeth, tongue and
eyeballs, in the space of the face mesh.

<img src="./screenshots/example_phone.webp" alt="the example in a phone-sized window, showing the face mesh" width="240"/> <img src="./screenshots/example_desktop.webp" alt="the example in a desktop window, showing head pose and face distances" width="560"/>

## Supported Platforms

| platform | requirement |
| --- | --- |
| Android | minSdk 24 (arm64-v8a, armeabi-v7a, x86_64) |
| iOS | 13.0+ |
| macOS | 10.15+ (arm64, x86_64) |
| Windows | x64 |
| Linux | arm64, glibc 2.34+ and libstdc++ of GCC 12+ (Ubuntu 22.04, Debian 12, Raspberry Pi OS bookworm, or newer) |

Requires Dart `>=3.12.0 <4.0.0` and Flutter `>=3.44.0`.

## Performance

Same device (Dimensity 9400, Android 16), same inputs. One call runs
detection plus the full face mesh in both packages.

| | mediapipe_face_mesh | google_mlkit_face_mesh_detection 0.5.0 |
| --- |---------------------| --- |
| single image, per call | 3~5 ms              | ~44 ms |
| streaming, per frame | 1~3 ms              | ~50 ms |

In streaming, mediapipe_face_mesh tracks the face between frames, while
ML Kit re-runs detection every frame (it has no tracking mode).
Single-image latency varies with device thermal state. Streaming is the
stable metric. Method, full matrix, and caveats in
[doc/BENCHMARKS.md](doc/BENCHMARKS.md).

## Install

```bash
flutter pub add mediapipe_face_mesh
```

## Usage

### Create Face Detector Processor

```dart
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

final faceDetectorProcessor = await FaceDetectorProcessor.create();
```

`model` selects the detector model.

- `FaceDetectionModel.shortRange` (default): for near faces, within
  roughly 2 meters.
- `FaceDetectionModel.fullRange`: dense model for faces farther from the
  camera.
- `FaceDetectionModel.fullRangeSparse`: sparse variant of the full-range
  model.

`maxResults` (default 1) caps the number of detections.

### Create Face Mesh Processor

```dart
final faceMeshProcessor = await FaceMeshProcessor.create();
```

`model` selects the mesh model.

- `FaceMeshModel.v2` (default): FaceMesh-V2, the current MediaPipe Face
  Landmarker model. Returns 478 landmarks, with 10 iris points at indices
  `468..477`.
- `FaceMeshModel.attention`: the official model before V2. Same
  478-landmark layout.
- `FaceMeshModel.v1`: the original mesh, 468 landmarks. `enableIris: true`
  adds a separate iris pass for the 478-landmark layout.

### Delegates

Every processor (`FaceDetectorProcessor`, `FaceMeshProcessor`,
`FaceBlendshapesProcessor`) accepts a `delegate` option.

- `FaceMeshDelegate.xnnpack` (default): runs on XNNPACK.
- `FaceMeshDelegate.cpu`: runs on TensorFlow Lite's built-in CPU kernels,
  without XNNPACK. Slower on Android, iOS devices, Windows, and Intel Macs.
  About as fast on Apple silicon Macs.

### Input Formats

Every `process` method takes a `FaceMeshFrame`, which is one of two types.

- `FaceMeshNv21Image`
  Use this for Android camera frames in NV21 layout.
- `FaceMeshImage`
  Use this for RGBA or BGRA buffers such as iOS camera frames, desktop/USB
  (UVC) camera frames, or any decoded image.

Android camera plugins deliver YUV420 in several layouts. `FaceMeshNv21Image`
has helpers that convert them to NV21. See the example camera image adapter.

### Camera Frames

Call `process` on the pipeline for every camera frame. Each call runs the
detector and the mesh for that frame and returns the result. The same call
serves a single decoded image.

```dart
final pipeline = FaceMeshInferencePipeline(
  detector: faceDetectorProcessor,
  mesh: faceMeshProcessor,
);

void onCameraFrame(FaceMeshNv21Image frame) {
  final FaceMeshInferenceResult result = pipeline.process(
    frame,
    rotationDegrees: rotationDegrees,
  );
  // detectionResult is null on landmark-tracked frames (detector skipped).
  final FaceDetectionResult? detections = result.detectionResult;
  if (detections != null) {
    onDetections(detections);
  }
  onMeshResult(result.meshResult);
}
```

Pipeline options (`FaceMeshInferencePipeline`), set once.

- `landmarkSmoothing`: output landmarks are smoothed across frames by
  default. Pass `null` for raw per-frame landmarks.
- `enableLandmarkTracking`: on by default. See
  [Mesh Landmark Tracking](#mesh-landmark-tracking).
- `detectionSelector`: picks the face to mesh when the detector finds
  several. Default is the highest score.

Call options (`process`, `processMultiFace`), per frame.

- `rotationDegrees`, `mirrorHorizontal`: transform applied to the frame
  before inference.
- `runMesh: false`: returns detector output without running the mesh.

The full option list and details are in the source (dartdoc).

The call is synchronous and blocks the calling isolate. To keep it off the
UI isolate, see [Background Isolate](#background-isolate).

### Multi-Face Inference

Multi-face inference tracks each face across frames with a stable `trackId`.

```dart
final faceMeshProcessor = await FaceMeshProcessor.create();
final faceDetectorProcessor = await FaceDetectorProcessor.create(
  maxResults: 4, // candidates per detector pass
);
final pipeline = FaceMeshInferencePipeline(
  detector: faceDetectorProcessor,
  mesh: faceMeshProcessor,
);

void onCameraFrame(FaceMeshNv21Image frame) {
  final FaceMeshMultiInferenceResult result = pipeline.processMultiFace(
    frame,
    // Faces tracked at once. The detector runs only while fewer are
    // tracked, to fill the free slots.
    maxMeshFaces: 2,
    rotationDegrees: rotationDegrees,
  );
  // detectionResult is null while all face slots are served by tracking.
  final FaceDetectionResult? detections = result.detectionResult;
  if (detections != null) {
    onDetections(detections);
  }
  for (final TrackedFaceMesh face in result.faces) {
    onFaceMesh(face.trackId, face.mesh); // trackId is stable across frames
  }
}
```

### Background Isolate

`FaceMeshIsolatePipeline` runs the pipeline in a worker isolate. The
factory runs inside the worker, so the processors it creates live there.

```dart
// A top-level or static function, as with Isolate.spawn.
Future<FaceMeshInferencePipeline> createPipeline(FaceMeshModel model) async =>
    FaceMeshInferencePipeline(
      detector: await FaceDetectorProcessor.create(),
      mesh: await FaceMeshProcessor.create(model: model),
    );

final isolatePipeline = await FaceMeshIsolatePipeline.spawn(
  createPipeline,
  FaceMeshModel.v2,
);

Future<void> onCameraFrame(FaceMeshNv21Image frame) async {
  // Unlike the synchronous call, requests queue up in the worker.
  // Drop the frame while it is busy.
  if (isolatePipeline.isBusy) return;
  final FaceMeshInferenceResult result = await isolatePipeline.process(
    frame,
    rotationDegrees: rotationDegrees,
  );
  onMeshResult(result.meshResult);
}
```

Use it like the pipeline. The only difference is that its methods return
`Future`s.

To run inference off the UI isolate, use `FaceMeshIsolatePipeline` rather
than passing a processor or pipeline to another isolate (for example with
`Isolate.run`). The copy shares the original's native resources, and
closing the original releases them for the copy as well.

### Close Resources

These are all the objects that need closing.

```dart
pipeline.close(); // closes the detector and mesh it was given
await isolatePipeline.close();
blendshapesProcessor.close();
interpreter.close(); // TfliteInterpreter
```

The processors release their native context on garbage collection if
`close()` is skipped, but with no guarantee of when. Close them explicitly.
Unlike the processors, `FaceMeshIsolatePipeline` is never released by
garbage collection, so `close()` is required.

### Mesh Landmark Tracking

Tracking is on by default. The detector runs only to acquire or re-acquire
a face, and tracked frames report `detectionResult` as null. On face loss
the detector re-acquires on the next frame (`isTracking` reports the
state). Tracking also resets when rotation, mirroring, frame size, or the
frame type (NV21 or RGBA) changes. After other source switches it recovers
within a frame or two, or right away with `resetTracking()`. Pass
`enableLandmarkTracking: false` to run the detector on every frame.

For multi-face behavior, see [Multi-Face Inference](#multi-face-inference).

### Geometry and Measurements

`FaceMeshResult` includes helpers for 2D distances and estimated 3D face
geometry.

```dart
final pixelDistance = meshResult.distancePixels(33, 263);

// Native solve, one per frame. Pass the camera's vertical FOV for better
// centimeter estimates (default 63°).
final geometry = meshResult.estimateGeometry();
final pose = geometry.headPose; // yawDegrees, pitchDegrees, rollDegrees
final eyeDistanceCm = geometry.distanceCm(33, 263);
final faceWidthCm = geometry.measurements.faceWidth.valueCm;
```

Centimeter values are estimates and vary by device. The preset
measurements and their landmark indices are listed in
[doc/GEOMETRY_MEASUREMENTS.md](doc/GEOMETRY_MEASUREMENTS.md). To look up
landmark indices visually, use
https://cornpip.github.io/mediapipe_landmark_viewer/

### Face Blendshapes

Blendshapes are 52 ARKit-style expression coefficients (jaw open, eye blink,
smile, etc.), useful for avatars, AR filters, and expression detection.
Requires a mesh that returns 478 landmarks (`FaceMeshResult.hasIris`).

```dart
final blendshapesProcessor = await FaceBlendshapesProcessor.create();

// FaceBlendshapes with values in [0, 1]. Null when the frame had no face.
final blendshapes = blendshapesProcessor.process(meshResult);
if (blendshapes != null) {
  final left = blendshapes[FaceBlendshape.mouthSmileLeft];
  final right = blendshapes[FaceBlendshape.mouthSmileRight];
  if ((left + right) / 2 > 0.5) {
    // smiling
  }
}
```

### Using an External Face Detector

The bundled detector is optional. If you already use another face detector
(e.g. ML Kit), pass its face box to `FaceMeshProcessor.process(...)` and skip
`FaceDetectorProcessor` entirely.

```dart
final box = FaceMeshBox.fromLTWH(
  left: face.left, top: face.top, width: face.width, height: face.height,
);
final meshResult = faceMeshProcessor.process(
  image,
  box: box,
  // The image is the raw camera buffer, so pass the rotation the detector
  // applied to it. The box is already in that rotated frame.
  rotationDegrees: rotationDegrees,
);
```

### Running Other TFLite Models

`TfliteInterpreter` runs any TensorFlow Lite model on the runtime this package
bundles, so an app does not need a second TFLite plugin for its other models.

```dart
import 'package:mediapipe_face_mesh/tflite_interpreter.dart';

final interpreter = TfliteInterpreter.fromBuffer(modelBytes);
// or TfliteInterpreter.fromFile(path)

print(interpreter.inputs); // name, type, shape of each input

// Nested lists shaped like the tensors. The output is filled in place.
final output = [List<double>.filled(2, 0)]; // shape [1, 2]
interpreter.run(input, output);

interpreter.close();
```

For several inputs or outputs, use
`runForMultipleInputs([a, b], {0: out0, 1: out1})`.

Flat typed data skips the list conversion, which matters for large inputs
such as images:

```dart
interpreter.setInput(0, pixels); // Float32List, row-major
interpreter.invoke();
final Float32List scores = interpreter.output(0);
```

- The runtime includes the TFLite builtin operators and the MediaPipe
  custom operators. A model that needs other operators fails to load.
- Delegates are `FaceMeshDelegate.xnnpack` (default) and
  `FaceMeshDelegate.cpu`, as in [Delegates](#delegates). There is no GPU
  delegate.
- A nested list with another element count resizes that input to the
  list's shape. `resizeInput` does the same explicitly.
- `outputData` returns a typed list of the tensor's own type (`Int32List`
  for int32, `Uint8List` for uint8). `TfliteTensorInfo.quantization` holds
  the scale and zero point of a quantized tensor.
- `fromBuffer` copies the model bytes, so the list can be discarded
  afterwards.
- Native failures, such as a model that cannot be loaded, throw
  `TfliteException`.

All calls are synchronous, so a large model can drop frames on the UI
isolate. To avoid that, create the interpreter on a separate isolate and use
it only there.

### Overlay Painters

Two `CustomPainter`s draw results on a preview. Each takes the same
`rotationDegrees` and `mirrorHorizontal` used for the preview. Both have
`fromInference(FaceMeshInferenceResult)` and
`fromMultiInference(FaceMeshMultiInferenceResult)` constructors that take
the pipeline result as is.

- `FaceMeshPainter` (`face_mesh_painter.dart`): landmarks, mesh edges, iris.
- `FaceDetectionPainter` (`face_detection_painter.dart`): detector boxes
  and the ROI the mesh ran on, with an optional label per face.

### 3D Head

`gnm_head.dart` gives GNM, Google's 3D head model, as data: a head with
eyeballs, teeth and tongue, texture coordinates and 68 expressions, in
canonical face space (centimeters, the face looking along +z, y up). The
package does not draw it. This library is experimental and its API may
change in a minor release.

The average head is built in and needs no download:

```dart
import 'package:mediapipe_face_mesh/gnm_head.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

final GnmHeadRig rig = GnmHeadRig.average(); // The skin. Other parts by name.
final GnmMesh mesh = rig.neutral; // positions, triangles, triangleUvs
final Float32List moved = Float32List(mesh.positions.length);

// Each frame, with `blendshapes` from FaceBlendshapesProcessor:
final FaceMeshGeometry geometry = meshResult.estimateGeometry();
rig.shape(blendshapes, into: moved); // the face as it is now
final Float32List inPicture =
    GnmHeadView.fromGeometry(geometry).project(moved);
```

`inPicture` holds x and y from 0 to 1 and the distance from the camera in
centimeters for each vertex.

A head of the person in front of the camera is made from five photos. It
needs two files, 56 MB in all, that are downloaded once. The files are not
in the package. They are kept in the `gnm-data-v5` release of this repository on
GitHub, which is not changed once published. `glr_edge_xxs.tflite` is GNM's
published landmark model and `gnm_fit.bin` is made by
`tool/make_gnm_head_data.py`. The app needs network access to fetch them.
An app that serves the files itself passes
`sources: GnmHeadSources.under(address)`.

```dart
final GnmHeadFiles files = await GnmHeadFiles.download();
final GnmLandmarker landmarker =
    GnmLandmarker.fromFile(files.landmarkModelPath);

// For each of GnmHeadScan.steps, on a frame GnmHeadScan.offer accepts:
final GnmImage photo = gnmUprightImage(frame, rotationDegrees);
final GnmLandmarks found = landmarker.detect(photo)!;
photos.add(
  GnmPhotoLandmarks(found.points, found.pixelSigmas, photo.width, photo.height),
);

final ByteData fitData = await files.readFitData();
final GnmHead head = await fitGnmHeadInBackground(fitData, photos);
final GnmHeadExpressions expressions = GnmHeadExpressions.parse(fitData);
final GnmHeadRig rig = GnmHeadRig(head, expressions: expressions);
```

That rig is GNM's whole head, 17,821 vertices and 35,324 triangles. Pass
`parts` for some of it. `GnmHeadTracker` finds the head in each frame from
the face mesh points, after `calibrate` has seen one frame with GNM's
landmarks, and `GnmHeadView.fromPose` is its view.

The blendshapes have nothing for the tongue. GNM's landmarks do:

```dart
final GnmLandmarks? found = landmarker.detectIn(
  gnmUprightImage(frame, rotationDegrees),
  gnmHeadRegion(head, pose, width: width, height: height),
);
final GnmTongueFit? tongue = found == null
    ? null
    : fitGnmTongue(head, expressions, found, width: width, height: height);

final Float64List weights = gnmExpressionWeights(blendshapes);
tongue?.writeInto(weights);
rig.shapeBy(weights, into: moved); // leftEye and rightEye turn the eyes
```

`detectIn` runs the landmark model once where the tracker says the head
is. `detect` searches the picture and runs it several times. Either is
far slower than the rest, so run it on the frames that need it.

What is estimated:

- The fit is this package's own, lighter than GNM's fitter. Its test
  compares it with a Python version of the same method, and the tracker's
  with a known pose. Both need the fit data and are skipped without it.
- Expressions: MediaPipe's 52 blendshapes and GNM's 68 expressions are
  different sets, matched by hand in `gnmExpressionSources`.
- Gaze: `GnmEyeGaze.of` takes a blendshape score of 1 as 30 degrees
  sideways and 25 up or down, which are round figures.
- Tongue: the test of `fitGnmTongue` uses landmarks made from the head
  itself. It has not been tested on photos, so its accuracy on a real
  tongue is not known.
- The built-in average head is smaller than GNM's. See
  `GnmHeadRig.average`.

Shaping and projecting the whole head takes well under a millisecond.
The landmark model is the slow part, about 80 ms a run on a Galaxy S23+
in a debug build.

The example's 3D Head demo scans a head, tracks it and draws it on a
canvas.

## Example app

A demo app lives in the `example/` directory at the root of this
repository. It has one demo per feature: Mesh, Expressions, Measure and
3D Head. The 3D Head demo can scan the person's head.

## License

BSD 3-Clause ([LICENSE](LICENSE)) for this package's own source code. The
bundled TensorFlow Lite runtimes and MediaPipe models are Apache-2.0 and stay
under their own license. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the attributions, the
model sources, and the modifications made to the runtime binaries, and
[LICENSE-APACHE-2.0.txt](LICENSE-APACHE-2.0.txt) for the license text.

Your app does not need to add anything. The package ships a `NOTICES` file, so
`showLicensePage()` lists the bundled components automatically.

This project is not affiliated with or endorsed by Google LLC.
