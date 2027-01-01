import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../demo_controller.dart';

/// The head scan of the 3D Head demo: fetches the GNM files, walks through the
/// scan, makes the head and then follows it in the camera picture.
class HeadScanController extends ChangeNotifier {
  HeadScanController(this.demo) {
    demo.onFrameResult = _onFrame;
    unawaited(_findFiles());
  }

  final DemoController demo;

  /// Another place to fetch the two GNM files from than the package's own,
  /// set when building, for example
  /// `--dart-define=GNM_HEAD_BASE_URL=http://127.0.0.1:8791/`.
  static const String baseUrl = String.fromEnvironment('GNM_HEAD_BASE_URL');

  static final GnmHeadSources _sources = baseUrl.isEmpty
      ? GnmHeadSources.pinned()
      : GnmHeadSources.under(Uri.parse(baseUrl));

  /// Whether this demo is the one on screen. It does nothing otherwise.
  bool active = false;

  GnmHeadFiles? _files;
  GnmLandmarker? _landmarker;
  bool get hasFiles => _landmarker != null;

  /// 0 to 1 while the files download, else null.
  double? downloadProgress;

  /// The last thing that went wrong, to show in the panel.
  String? error;

  GnmHeadScan? scan;
  final Map<String, GnmPhotoLandmarks> _photos = <String, GnmPhotoLandmarks>{};
  bool isFitting = false;

  /// The scanned head, in the form [HeadPainter] draws.
  GnmHeadRig? head;

  /// Follows the scanned head from frame to frame.
  GnmHeadTracker? _tracker;
  double _nextCalibration = 0;

  /// Whether the scanned head is used in place of the average one.
  bool useScannedHead = true;

  /// Where the scanned head is in the current frame. Null while it is not
  /// placed: before the scan, before the tracker has seen a front view, or
  /// when there is no face.
  final ValueNotifier<GnmHeadView?> view = ValueNotifier<GnmHeadView?>(null);

  final Stopwatch _clock = Stopwatch()..start();

  void change(VoidCallback apply) {
    apply();
    notifyListeners();
  }

  Future<void> _findFiles() async {
    final GnmHeadFiles? files = await GnmHeadFiles.cached(sources: _sources);
    if (files != null) {
      _open(files);
    }
  }

  Future<void> download() async {
    if (downloadProgress != null) {
      return;
    }
    change(() {
      downloadProgress = 0;
      error = null;
    });
    try {
      final GnmHeadFiles files = await GnmHeadFiles.download(
        sources: _sources,
        onProgress: (int received, int total) {
          final double next = received / total;
          // A step of one percent, not every chunk.
          if (next - (downloadProgress ?? 0) >= 0.01 || next >= 1) {
            change(() => downloadProgress = next);
          }
        },
      );
      _open(files);
    } on GnmHeadDownloadException catch (e) {
      error = e.message;
    } finally {
      change(() => downloadProgress = null);
    }
  }

  void _open(GnmHeadFiles files) {
    try {
      _landmarker = GnmLandmarker.fromFile(files.landmarkModelPath);
      _files = files;
    } on Object catch (e) {
      error = '$e';
    }
    notifyListeners();
  }

  void startScan() {
    change(() {
      scan = GnmHeadScan();
      _photos.clear();
      error = null;
      view.value = null;
    });
  }

  void cancelScan() => change(() => scan = null);

  void _onFrame(FaceMeshFrame frame, int rotationDegrees) {
    if (!active || _landmarker == null) {
      return;
    }
    final FaceMeshResult? mesh = demo.meshResult;
    final FaceMeshGeometry? geometry = demo.geometry;
    // With Input mirror on the face mesh points are of the flipped picture,
    // and the photos GNM's model reads are not.
    if (mesh == null ||
        geometry == null ||
        demo.isMultiFaceActive ||
        demo.inputMirror) {
      scan?.faceLost();
      _tracker?.lost();
      view.value = null;
      return;
    }
    final GnmHeadScan? current = scan;
    if (current != null && !current.isDone) {
      _scanFrame(current, frame, rotationDegrees, mesh, geometry);
      return;
    }
    _track(frame, rotationDegrees, mesh, geometry);
  }

  /// The face mesh points as x, y in pixels of the upright picture.
  Float32List _meshPixels(FaceMeshResult result, int width, int height) {
    final Float32List mesh = Float32List(result.landmarks.length * 2);
    for (int i = 0; i < result.landmarks.length; i++) {
      mesh[i * 2] = result.landmarks[i].x * width;
      mesh[i * 2 + 1] = result.landmarks[i].y * height;
    }
    return mesh;
  }

  /// GNM's landmarks where the face mesh says the face is, and by the
  /// model's own search when that finds nothing.
  GnmLandmarks? _landmarks(GnmImage picture, Float32List mesh) {
    final GnmRegion? region = gnmFaceMeshRegion(mesh);
    final GnmLandmarks? found = region == null
        ? null
        : _landmarker!.detectIn(picture, region, refinements: 1);
    return found ?? _landmarker!.detect(picture);
  }

  void _scanFrame(
    GnmHeadScan scan,
    FaceMeshFrame frame,
    int rotationDegrees,
    FaceMeshResult mesh,
    FaceMeshGeometry geometry,
  ) {
    final bool wasInPose = scan.inPose;
    final GnmHeadScanStep? step = scan.offer(
      pitch: geometry.headPose.pitchDegrees,
      yaw: geometry.headPose.yawDegrees,
      time: _clock.elapsedMicroseconds / 1e6,
    );
    if (step == null) {
      if (scan.inPose != wasInPose) {
        notifyListeners();
      }
      return;
    }
    // The photo for this step. Finding GNM's landmarks in it takes a
    // moment, during which the preview stands still.
    final GnmImage picture = gnmUprightImage(frame, rotationDegrees);
    final GnmLandmarks? dense = _landmarks(
      picture,
      _meshPixels(mesh, picture.width, picture.height),
    );
    if (dense == null) {
      change(() {
        this.scan = GnmHeadScan();
        _photos.clear();
        error = 'Could not read that photo. Starting over.';
      });
      return;
    }
    _photos[step.name] = GnmPhotoLandmarks(
      dense.points,
      dense.pixelSigmas,
      picture.width,
      picture.height,
    );
    notifyListeners();
    if (scan.isDone) {
      unawaited(_fit());
    }
  }

  Future<void> _fit() async {
    final GnmHeadFiles? files = _files;
    if (files == null || isFitting) {
      return;
    }
    change(() => isFitting = true);
    try {
      final ByteData model = await files.readFitData();
      final GnmHead fitted = await fitGnmHeadInBackground(
        model,
        <GnmPhotoLandmarks>[
          for (final GnmHeadScanStep step in GnmHeadScan.steps)
            _photos[step.name]!,
        ],
      );
      // The outer skin, merged: the canvas sorts and draws every triangle
      // each frame, and has no depth buffer for the parts inside.
      head = GnmHeadRig(
        fitted,
        expressions: GnmHeadExpressions.parse(model),
        parts: const <GnmHeadPart>{GnmHeadPart.skin},
        mergeCellCm: 0.8,
      );
      _tracker = GnmHeadTracker(fitted);
      _nextCalibration = 0;
      scan = null;
    } on Object catch (e) {
      error = 'Could not make the head: $e';
      scan = null;
    } finally {
      change(() => isFitting = false);
    }
  }

  void _track(
    FaceMeshFrame frame,
    int rotationDegrees,
    FaceMeshResult result,
    FaceMeshGeometry geometry,
  ) {
    final GnmHeadTracker? tracker = _tracker;
    if (tracker == null || !useScannedHead) {
      view.value = null;
      return;
    }
    final (int width, int height) = gnmUprightSize(frame, rotationDegrees);
    final Float32List mesh = _meshPixels(result, width, height);
    if (!tracker.isCalibrated) {
      // Once per head, on a frame that looks at the camera: GNM's own
      // landmarks say where the head is, and the tracker learns from that
      // which place on the head each face mesh point is.
      final double now = _clock.elapsedMicroseconds / 1e6;
      if (now < _nextCalibration ||
          geometry.headPose.yawDegrees.abs() > 12 ||
          geometry.headPose.pitchDegrees.abs() > 12) {
        return;
      }
      _nextCalibration = now + 2;
      final GnmLandmarks? dense = _landmarks(
        gnmUprightImage(frame, rotationDegrees),
        mesh,
      );
      if (dense == null ||
          !tracker.calibrate(dense, mesh, width: width, height: height)) {
        return;
      }
      notifyListeners();
    }
    final GnmHeadPose? pose = tracker.track(mesh, width: width, height: height);
    view.value = pose == null
        ? null
        : GnmHeadView.fromPose(pose, width: width, height: height);
  }

  bool get isCalibrated => _tracker?.isCalibrated ?? false;

  @override
  void dispose() {
    demo.onFrameResult = null;
    _landmarker?.close();
    view.dispose();
    super.dispose();
  }
}
