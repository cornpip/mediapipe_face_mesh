import 'dart:async';

import 'package:flutter/widgets.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import 'inference_config.dart';
import 'sources/frame_source.dart';
import 'utils/result_text.dart';

/// Camera, pipeline and result state shared by every demo screen.
///
/// The screens only read it and call its methods, so switching between them
/// keeps the camera and the models running.
class DemoController extends ChangeNotifier with WidgetsBindingObserver {
  DemoController(this.frameSource) {
    WidgetsBinding.instance.addObserver(this);
    _frameSource.onFrame = _handleSourceFrame;
    _frameSource.addListener(_onFrameSourceChanged);
    _initialize();
  }

  final DemoFrameSource frameSource;

  DemoFrameSource get _frameSource => frameSource;

  bool _disposed = false;

  /// False once [dispose] ran. Results and camera callbacks can land after.
  bool get mounted => !_disposed;

  /// Applies [fn] and tells the screens, unless already disposed.
  void update(VoidCallback fn) {
    fn();
    if (mounted) {
      notifyListeners();
    }
  }

  String? errorMessage;
  bool isInitializing = true;
  bool isCameraActive = false;
  bool isCameraBusy = false;
  bool isChangingCamera = false;

  /// Whether frames are handed to the pipeline. On after the camera starts;
  /// the Stop Detect button turns it off.
  bool isDetectionActive = false;

  /// Whether the mesh runs on detected faces. A preference that survives
  /// camera stops.
  bool isMeshActive = true;

  /// Run the pipeline in a worker isolate (FaceMeshIsolatePipeline) instead
  /// of on the UI isolate. On by default. Rebuilt whenever a model changes.
  bool runInIsolate = true;
  FaceMeshIsolatePipeline? _isolatePipeline;
  int _isolateGeneration = 0;
  static const Duration _inferenceFpsUpdateInterval = Duration(
    milliseconds: 200,
  );
  double inferenceFps = 0;
  DateTime? _lastInferenceTime;
  DateTime? _lastInferenceFpsUpdateTime;

  /// Last single-face pipeline result. Null in multi-face mode.
  FaceMeshInferenceResult? inference;

  /// Last multi-face pipeline result. Null in single-face mode.
  FaceMeshMultiInferenceResult? multiInference;

  /// Per-track overlay labels for the multi-face ROI boxes. Computed when
  /// the result arrives, since each runs the blendshapes post-processor.
  Map<int, String> multiFaceLabels = const <int, String>{};

  String? movementLabel;

  /// Blendshape coefficients of the current single-face result, or null
  /// when the mesh has no iris landmarks or no face.
  FaceBlendshapes? blendshapes;

  /// Geometry of the current single-face result: metric landmarks, head
  /// pose and measurements. One native solve per result.
  FaceMeshGeometry? geometry;

  /// The current single-face mesh result, or null.
  FaceMeshResult? get meshResult => isMeshActive ? inference?.meshResult : null;

  FaceBlendshapesProcessor? _blendshapesProcessor;
  late FaceDetectorProcessor _faceDetectorProcessor;
  late FaceMeshProcessor _faceMeshProcessor;
  late FaceMeshInferencePipeline _faceMeshInferencePipeline;

  /// False until _initialize built the processors. The camera stays off and
  /// dispose skips them when it failed.
  bool isPipelineReady = false;

  /// Rotation of the last frame handed to inference. Null until the first
  /// frame after _resetInference, which marks a new input source.
  int? _lastInferenceRotation;
  FaceDetectionModel detectionModel = FaceDetectionModel.shortRange;
  MeshMode meshMode = MeshMode.faceMeshV2;
  bool isMultiFaceActive = false;

  /// Display-only rotation (0/90/180/270) of the composited preview and
  /// overlays; inference is unaffected, so the mesh stays on the face.
  int userRotationDegrees = 0;

  /// Display-only horizontal flip of the composited preview and overlays
  /// (selfie-view toggle); inference is unaffected.
  bool userMirror = false;

  /// Display-only vertical flip of the composited preview and overlays;
  /// inference is unaffected.
  bool userFlipVertical = false;

  /// Input-side rotation (0/90/180/270) added to the source's rotation
  /// compensation and passed to the pipeline as `rotationDegrees`. Results
  /// come back in the rotated coordinate space and are drawn as-is, so the
  /// mesh visibly rotates. On a correctly oriented source a non-zero value
  /// also makes the model see a sideways face, so detection dropping out is
  /// expected (the control exists to fix wrongly oriented feeds).
  int inputRotationDegrees = 0;

  /// Input-side mirror passed to the pipeline as `mirrorHorizontal`:
  /// landmark x comes back flipped (selfie coordinate system) and is drawn
  /// as-is, so the mesh visibly mirrors.
  bool inputMirror = false;

  void _onFrameSourceChanged() {
    if (mounted) {
      update(() {});
    }
  }

  Future<void> _initialize() async {
    FaceDetectorProcessor? detector;
    FaceMeshProcessor? mesh;
    try {
      detector = await createFaceDetectorProcessor(detectionModel);
      mesh = await createFaceMeshProcessor(
        model: meshMode.model,
        iris: meshMode.enableIris,
      );
      // Create the blendshapes processor once (it loads the model), then run it
      // on each mesh result below (the mesh must include iris landmarks).
      _blendshapesProcessor = await FaceBlendshapesProcessor.create(
        delegate: preferredDelegate,
      );
      _faceDetectorProcessor = detector;
      _faceMeshProcessor = mesh;
      _faceMeshInferencePipeline = FaceMeshInferencePipeline(
        detector: detector,
        mesh: mesh,
        landmarkSmoothing: landmarkSmoothing,
      );
      isPipelineReady = true;
      // Spawns the worker when isolate mode is on, so Start Cam has one.
      await _restartIsolatePipeline();
    } catch (error) {
      errorMessage = '$error';
      if (!isPipelineReady) {
        detector?.close();
        mesh?.close();
      }
    } finally {
      update(() => isInitializing = false);
    }
  }

  Future<void> changeDetectionModel(FaceDetectionModel value) async {
    if (value == detectionModel) {
      return;
    }
    final previousSelection = detectionModel;
    update(() {
      detectionModel = value;
      errorMessage = null;
    });

    try {
      final newFaceDetectorProcessor = await createFaceDetectorProcessor(
        detectionModel,
      );
      _resetInference();
      _clearDetections();
      final oldProcessor = _faceDetectorProcessor;
      _faceDetectorProcessor = newFaceDetectorProcessor;
      _faceMeshInferencePipeline = FaceMeshInferencePipeline(
        detector: newFaceDetectorProcessor,
        mesh: _faceMeshProcessor,
        landmarkSmoothing: landmarkSmoothing,
      );
      oldProcessor.close();
      unawaited(_restartIsolatePipeline());
    } catch (error) {
      update(() {
        detectionModel = previousSelection;
        errorMessage = '$error';
      });
    }
  }

  IsolatePipelineArgs _currentIsolateArgs() =>
      (detectionModel: detectionModel, meshMode: meshMode);

  /// Closes the current worker, if any, and spawns one for the current
  /// models. No-op unless isolate mode is on.
  Future<void> _restartIsolatePipeline() async {
    final FaceMeshIsolatePipeline? old = _isolatePipeline;
    _isolatePipeline = null;
    await old?.close();
    if (!runInIsolate) {
      return;
    }
    final int generation = ++_isolateGeneration;
    final IsolatePipelineArgs args = _currentIsolateArgs();
    try {
      final FaceMeshIsolatePipeline pipeline =
          await FaceMeshIsolatePipeline.spawn(createPipelineInWorker, args);
      if (generation != _isolateGeneration || !runInIsolate || !mounted) {
        await pipeline.close();
        return;
      }
      _isolatePipeline = pipeline;
    } catch (error, stackTrace) {
      debugPrint('Isolate spawn error: $error\n$stackTrace');
      if (mounted) {
        update(() => errorMessage = 'Isolate spawn error: $error');
      }
    }
  }

  Future<void> toggleRunInIsolate() async {
    _resetInference();
    _clearDetections();
    update(() => runInIsolate = !runInIsolate);
    await _restartIsolatePipeline();
  }

  Future<bool> _startFrameSource() async {
    _clearInferenceFps();
    _resetInference();
    _clearDetections();
    _frameSource.lastError = null;
    final bool started = await _frameSource.start();
    if (!started) {
      errorMessage = _frameSource.lastError ?? 'Failed to start the camera.';
    }
    if (mounted) {
      update(() {});
    }
    return started;
  }

  void _updateInferenceFps(DateTime timestamp) {
    final prev = _lastInferenceTime;
    _lastInferenceTime = timestamp;
    if (prev == null) {
      return;
    }
    final elapsed = timestamp.difference(prev).inMicroseconds;
    if (elapsed <= 0) {
      return;
    }
    final fps = 1000000.0 / elapsed;
    final lastUpdate = _lastInferenceFpsUpdateTime;
    if (lastUpdate != null &&
        timestamp.difference(lastUpdate) < _inferenceFpsUpdateInterval) {
      return;
    }
    _lastInferenceFpsUpdateTime = timestamp;
    update(() => inferenceFps = fps);
  }

  void _clearInferenceFps() {
    _lastInferenceTime = null;
    _lastInferenceFpsUpdateTime = null;
    inferenceFps = 0;
  }

  void _clearDetections() {
    inference = null;
    multiInference = null;
    multiFaceLabels = const <int, String>{};
  }

  void _clearMesh() {
    movementLabel = null;
    blendshapes = null;
    geometry = null;
  }

  /// Marks the next frame as the first from a new input source (camera
  /// switch, restart, mode change). Inference then drops its tracked face
  /// before that frame.
  void _resetInference() {
    _lastInferenceRotation = null;
  }

  /// Called after each single-face result with the frame it came from and
  /// how far that frame was turned to stand upright. [meshResult] and
  /// [geometry] are that frame's.
  void Function(FaceMeshFrame frame, int rotationDegrees)? onFrameResult;

  /// True on the first frame after _resetInference. The caller resets
  /// pipeline tracking on that frame.
  bool _noteInputRotation(int rotationDegrees) {
    final bool firstFrame = _lastInferenceRotation == null;
    _lastInferenceRotation = rotationDegrees;
    return firstFrame;
  }

  void _handleInferenceResult(FaceMeshInferenceResult result) {
    if (_lastInferenceRotation == null || !_isDetectionStageActive()) {
      return;
    }
    _updateInferenceFps(DateTime.now());

    update(() {
      inference = result;
      multiInference = null;
      multiFaceLabels = const <int, String>{};
    });
    _applyMeshStage(result.meshResult);
  }

  void _handleMultiInferenceResult(FaceMeshMultiInferenceResult result) {
    if (_lastInferenceRotation == null || !_isDetectionStageActive()) {
      return;
    }
    _updateInferenceFps(DateTime.now());

    // The movement label runs the blendshapes post-processor per face, same
    // as the single-face movement chip.
    final Map<int, String> labels = <int, String>{
      for (final TrackedFaceMesh face in result.faces)
        face.trackId: switch (_resolveMovementLabel(face.mesh)) {
          null => '#${face.trackId}',
          final String movement => '#${face.trackId} $movement',
        },
    };

    update(() {
      inference = null;
      multiInference = result;
      multiFaceLabels = labels;
      _clearMesh(); // single-face chips stay off in multi mode
    });
  }

  void _handleInferenceError(Object error) {
    debugPrint('Inference error: $error');
    update(() => errorMessage ??= '$error');
  }

  void _applyMeshStage(FaceMeshResult? result) {
    final FaceMeshResult? meshResult = isMeshActive ? result : null;
    final FaceBlendshapes? shapes = _blendshapesOf(meshResult);
    final bool hasMesh =
        meshResult != null && meshResult.landmarks.length >= 468;
    FaceMeshGeometry? solved;
    if (hasMesh) {
      try {
        solved = meshResult.estimateGeometry();
      } on Object {
        solved = null;
      }
    }
    update(() {
      blendshapes = shapes;
      geometry = solved;
      movementLabel = shapes == null ? null : detectMovement(shapes);
    });
  }

  /// Runs the blendshapes post-processor. Null when blendshapes are
  /// unavailable.
  FaceBlendshapes? _blendshapesOf(FaceMeshResult? result) {
    final FaceBlendshapesProcessor? processor = _blendshapesProcessor;
    // Blendshapes need the 478-landmark (iris) result; skip in base mesh mode.
    // Both the iris and attention modes provide it.
    if (result == null || processor == null || !result.hasIris) {
      return null;
    }
    return processor.process(result); // null when no face in this frame
  }

  /// Maps the blendshape coefficients to a coarse facial movement label.
  /// Null when blendshapes are unavailable.
  String? _resolveMovementLabel(FaceMeshResult? result) {
    final FaceBlendshapes? shapes = _blendshapesOf(result);
    return shapes == null ? null : detectMovement(shapes);
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // Desktop windows report inactive whenever they lose focus; only mobile
    // camera sources need the release/reacquire dance.
    if (!_frameSource.supportsLifecyclePause || !_frameSource.isReady) {
      return;
    }

    if (state == AppLifecycleState.inactive) {
      void reset() {
        isCameraActive = false;
        isDetectionActive = false;
        _clearMesh();
        _resetInference();
        _clearDetections();
        _clearInferenceFps();
      }

      update(reset);
      _frameSource.stop();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    WidgetsBinding.instance.removeObserver(this);
    _frameSource.onFrame = null;
    _frameSource.removeListener(_onFrameSourceChanged);
    _frameSource.dispose();
    _resetInference();
    if (isPipelineReady) {
      _faceMeshInferencePipeline.close();
    }
    _blendshapesProcessor?.close();
    _isolatePipeline?.close();
    super.dispose();
  }

  Future<void> toggleCamera() async {
    if (isCameraBusy) {
      return;
    }
    if (isCameraActive) {
      await _stopCamera();
    } else {
      await _startCamera();
    }
  }

  Future<void> _startCamera() async {
    if (isCameraBusy || isCameraActive) {
      return;
    }
    if (mounted) {
      update(() {
        isCameraBusy = true;
        errorMessage = null;
        isDetectionActive = false;
        _clearMesh();
        _resetInference();
        _clearDetections();
      });
    }
    try {
      final initialized = await _startFrameSource();
      update(() => isCameraActive = initialized);
      if (initialized) {
        await _startDetection();
      }
    } finally {
      update(() => isCameraBusy = false);
    }
  }

  Future<void> _stopCamera() async {
    void reset() {
      isCameraActive = false;
      isDetectionActive = false;
      _clearMesh();
      _resetInference();
      _clearInferenceFps();
      _clearDetections();
    }

    if (!isCameraActive) {
      update(reset);
      return;
    }
    update(() {
      isCameraBusy = true;
      reset();
    });

    try {
      await _frameSource.stop();
    } catch (error) {
      errorMessage ??= '$error';
    } finally {
      update(() => isCameraBusy = false);
    }
  }

  Future<void> switchCamera() async {
    if (!_frameSource.canSwitch ||
        isChangingCamera ||
        isCameraBusy ||
        !isCameraActive) {
      return;
    }

    update(() => isChangingCamera = true);

    _resetInference();
    _clearDetections();
    _clearInferenceFps();

    try {
      final initialized = await _frameSource.switchSource();
      if (!initialized) {
        errorMessage ??= _frameSource.lastError;
        update(() => isCameraActive = false);
      }
    } finally {
      update(() => isChangingCamera = false);
    }
  }

  void _handleSourceFrame(DemoFrame frame) {
    // One request in flight. Requests queue in the worker, so a frame that
    // arrives while one is pending is dropped. The synchronous mode needs
    // no gate. Its call returns before this callback does.
    if (_isolatePipeline?.isBusy ?? false) {
      return;
    }
    if (!_frameSource.isReady || !isCameraActive || !isDetectionActive) {
      return;
    }
    try {
      _pushFrameToDetectionStage(frame);
    } catch (error) {
      update(() => errorMessage ??= '$error');
    }
  }

  bool _isDetectionStageActive() {
    return mounted && isCameraActive && isDetectionActive;
  }

  void _pushFrameToDetectionStage(DemoFrame frame) {
    final rotationCompensation = _frameSource.rotationCompensationDegrees;
    if (rotationCompensation == null) {
      return;
    }
    final int effectiveRotation =
        (rotationCompensation + inputRotationDegrees) % 360;
    final FaceMeshFrame? input = frame.nv21 ?? frame.image;
    if (input == null) {
      return;
    }
    if (runInIsolate) {
      unawaited(
        _pushFrameToIsolate(
          input,
          rotationDegrees: effectiveRotation,
          mirrorHorizontal: inputMirror,
        ),
      );
      return;
    }
    if (_noteInputRotation(effectiveRotation)) {
      _faceMeshInferencePipeline.resetTracking();
    }
    try {
      if (isMultiFaceActive) {
        _handleMultiInferenceResult(
          _faceMeshInferencePipeline.processMultiFace(
            input,
            maxMeshFaces: maxMeshFaces,
            runMesh: isMeshActive,
            rotationDegrees: effectiveRotation,
            mirrorHorizontal: inputMirror,
          ),
        );
      } else {
        _handleInferenceResult(
          _faceMeshInferencePipeline.process(
            input,
            runMesh: isMeshActive,
            rotationDegrees: effectiveRotation,
            mirrorHorizontal: inputMirror,
          ),
        );
        onFrameResult?.call(input, effectiveRotation);
      }
    } catch (error) {
      _handleInferenceError(error);
    }
  }

  /// Same as the synchronous path, but the result arrives later. One
  /// request in flight (see _handleSourceFrame), stale replies dropped.
  Future<void> _pushFrameToIsolate(
    FaceMeshFrame input, {
    required int rotationDegrees,
    required bool mirrorHorizontal,
  }) async {
    final FaceMeshIsolatePipeline? pipeline = _isolatePipeline;
    if (pipeline == null) {
      return;
    }
    if (pipeline.isClosed) {
      // The worker exited. The error that killed it was already reported.
      _isolatePipeline = null;
      return;
    }
    // Replies from a worker that was replaced meanwhile are dropped.
    bool isCurrent() => identical(pipeline, _isolatePipeline);

    try {
      if (_noteInputRotation(rotationDegrees)) {
        await pipeline.resetTracking();
      }
      if (isMultiFaceActive) {
        final FaceMeshMultiInferenceResult result = await pipeline
            .processMultiFace(
              input,
              maxMeshFaces: maxMeshFaces,
              runMesh: isMeshActive,
              rotationDegrees: rotationDegrees,
              mirrorHorizontal: mirrorHorizontal,
            );
        if (isCurrent()) {
          _handleMultiInferenceResult(result);
        }
      } else {
        final FaceMeshInferenceResult result = await pipeline.process(
          input,
          runMesh: isMeshActive,
          rotationDegrees: rotationDegrees,
          mirrorHorizontal: mirrorHorizontal,
        );
        if (isCurrent()) {
          _handleInferenceResult(result);
          onFrameResult?.call(input, rotationDegrees);
        }
      }
    } catch (error) {
      if (isCurrent()) {
        _handleInferenceError(error);
      }
    }
  }

  Future<void> toggleDetection() async {
    if (!_frameSource.isReady || isCameraBusy) {
      return;
    }
    if (isDetectionActive) {
      update(() {
        isDetectionActive = false;
        _clearMesh();
        _resetInference();
        _clearDetections();
      });
      return;
    }
    await _startDetection();
  }

  Future<void> _startDetection() async {
    try {
      await _frameSource.ensureFrames();
      update(() {
        isDetectionActive = true;
        _clearDetections();
      });
    } catch (error) {
      update(() => errorMessage = 'Detection start error: $error');
    }
  }

  void toggleMesh() {
    if (isCameraBusy) {
      return;
    }
    update(() {
      isMeshActive = !isMeshActive;
      _clearMesh();
    });
  }

  Future<void> changeMeshMode(MeshMode mode) async {
    if (isCameraBusy || mode == meshMode) return;
    final previous = meshMode;
    update(() => meshMode = mode);
    try {
      await _replaceFaceMeshProcessor(model: mode.model, iris: mode.enableIris);
    } catch (error) {
      update(() {
        meshMode = previous;
        errorMessage = 'Mesh model change error: $error';
      });
    }
  }

  /// The same pipeline serves both flows.
  void toggleMultiFace() {
    if (isCameraBusy) return;
    _resetInference();
    _clearMesh();
    _clearDetections();
    update(() => isMultiFaceActive = !isMultiFaceActive);
  }

  /// Swaps the mesh processor and rebuilds the pipeline.
  Future<void> _replaceFaceMeshProcessor({
    required FaceMeshModel model,
    required bool iris,
  }) async {
    final newProcessor = await createFaceMeshProcessor(
      model: model,
      iris: iris,
    );
    _resetInference();
    _clearMesh();
    _clearDetections();
    final oldProcessor = _faceMeshProcessor;
    _faceMeshProcessor = newProcessor;
    _faceMeshInferencePipeline = FaceMeshInferencePipeline(
      detector: _faceDetectorProcessor,
      mesh: _faceMeshProcessor,
      landmarkSmoothing: landmarkSmoothing,
    );
    oldProcessor.close();
    unawaited(_restartIsolatePipeline());
  }
}
