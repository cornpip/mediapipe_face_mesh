import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';
import 'package:mediapipe_face_mesh/face_detection_painter.dart';
import 'package:mediapipe_face_mesh/face_mesh_painter.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../sources/frame_source.dart';

/// The camera preview with the result overlays and info chips.
///
/// Results are drawn as-is (no compensation for the Image process options),
/// so an input-side rotation or mirror is visible on screen: the mesh draws
/// where the transformed coordinates say it is. The display-only rotation
/// and flips apply to the composited preview and overlays as one layer, so
/// they cannot drift apart.
class PreviewView extends StatelessWidget {
  const PreviewView({
    super.key,
    required this.frameSource,
    required this.isCameraAvailable,
    required this.inference,
    required this.multiInference,
    required this.multiFaceLabels,
    required this.movementLabel,
    required this.inferenceFps,
    required this.showMesh,
    required this.isMultiFace,
    required this.maxMeshFaces,
    required this.rotationDegrees,
    required this.mirror,
    required this.flipVertical,
    required this.onSwitchCamera,
    this.overlay,
    this.badge,
    this.showBoxes = true,
  });

  /// Shown in the top left corner of the preview, like the chips. Unlike
  /// [overlay] it is not part of the picture, so it is never cropped.
  final Widget? badge;

  /// Whether the detection and tracking boxes are drawn.
  final bool showBoxes;

  /// Drawn over the camera picture in the same upright box as the mesh, so
  /// a demo can add its own layer. It rotates and flips with the preview.
  final Widget? overlay;

  final DemoFrameSource frameSource;
  final bool isCameraAvailable;

  /// Last single-face result. Null in multi-face mode.
  final FaceMeshInferenceResult? inference;

  /// Last multi-face result. Null in single-face mode.
  final FaceMeshMultiInferenceResult? multiInference;

  /// Label per track id for the multi-face ROI boxes.
  final Map<int, String> multiFaceLabels;

  /// Label for the single-face ROI box.
  final String? movementLabel;
  final double inferenceFps;
  final bool showMesh;
  final bool isMultiFace;
  final int maxMeshFaces;

  /// Display-only rotation (0/90/180/270), mirror, and vertical flip.
  final int rotationDegrees;
  final bool mirror;
  final bool flipVertical;

  /// Null disables the switch button. The button is hidden when the source
  /// cannot switch.
  final VoidCallback? onSwitchCamera;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (BuildContext context, BoxConstraints constraints) =>
          _build(context, constraints),
    );
  }

  Widget _build(BuildContext context, BoxConstraints constraints) {
    final double displayAspectRatio = frameSource.displayAspectRatio;
    // The largest box of the preview's shape that fits the room given, on a
    // tall phone as on a wide desktop window.
    final Size screen = MediaQuery.of(context).size;
    final double maxWidth = constraints.hasBoundedWidth
        ? constraints.maxWidth
        : screen.width;
    final double maxHeight = constraints.hasBoundedHeight
        ? constraints.maxHeight
        : screen.height * 0.55;
    final double displayWidth = math.max(
      1,
      math.min(maxWidth, maxHeight * displayAspectRatio),
    );
    // Inner SizedBox keeps the camera's native ratio so it renders correctly.
    final double nativeHeight = displayWidth / frameSource.nativeAspectRatio;
    final bool mirrorResults = frameSource.mirrorHorizontal;
    final String fpsText =
        'Infer: ${inferenceFps > 0 ? inferenceFps.toStringAsFixed(1) : '--'} fps';

    return SizedBox(
      width: displayWidth,
      child: AspectRatio(
        aspectRatio: displayAspectRatio,
        child: Stack(
          fit: StackFit.expand,
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(16),
              child: Transform.flip(
                flipX: mirror,
                flipY: flipVertical,
                child: RotatedBox(
                  quarterTurns: rotationDegrees ~/ 90,
                  child: FittedBox(
                    fit: BoxFit.cover,
                    child: SizedBox(
                      width: displayWidth,
                      height: nativeHeight,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          if (isCameraAvailable)
                            frameSource.buildPreview()
                          else
                            Container(
                              color: Theme.of(context)
                                  .colorScheme
                                  .surfaceContainerHighest,
                              alignment: Alignment.center,
                              child: Column(
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Icon(
                                    Icons.videocam_off_outlined,
                                    size: 40,
                                    color: Theme.of(context)
                                        .colorScheme
                                        .onSurfaceVariant,
                                  ),
                                  const SizedBox(height: 8),
                                  Text(
                                    'Camera is off',
                                    style: TextStyle(
                                      color: Theme.of(context)
                                          .colorScheme
                                          .onSurfaceVariant,
                                    ),
                                  ),
                                ],
                              ),
                            ),
                          // Detector frames draw the detector's ROI,
                          // tracked frames the ROI the mesh used.
                          if (isCameraAvailable &&
                              showBoxes &&
                              inference != null)
                            RepaintBoundary(
                              child: CustomPaint(
                                painter: FaceDetectionPainter.fromInference(
                                  inference!,
                                  label: movementLabel,
                                  mirrorHorizontal: mirrorResults,
                                  showConfidence: false,
                                  showFaceBox: false,
                                ),
                              ),
                            ),
                          if (isCameraAvailable &&
                              showBoxes &&
                              multiInference != null)
                            RepaintBoundary(
                              child: CustomPaint(
                                painter:
                                    FaceDetectionPainter.fromMultiInference(
                                      multiInference!,
                                      labelOf: (TrackedFaceMesh face) =>
                                          multiFaceLabels[face.trackId] ??
                                          '#${face.trackId}',
                                      mirrorHorizontal: mirrorResults,
                                      showConfidence: false,
                                      showFaceBox: false,
                                      // Tracked faces carry their own ROI.
                                      // Detector ROIs only matter while the
                                      // mesh is off.
                                      showRoiBox: !showMesh,
                                    ),
                              ),
                            ),
                          if (isCameraAvailable &&
                              showMesh &&
                              inference?.meshResult != null)
                            RepaintBoundary(
                              child: IgnorePointer(
                                child: CustomPaint(
                                  painter: FaceMeshPainter.fromInference(
                                    inference!,
                                    irisDotRadius: 2,
                                    scaleWithFace: true,
                                    mirrorHorizontal: mirrorResults,
                                  ),
                                ),
                              ),
                            ),
                          if (isCameraAvailable &&
                              showMesh &&
                              (multiInference?.faces.isNotEmpty ?? false))
                            RepaintBoundary(
                              child: IgnorePointer(
                                child: CustomPaint(
                                  painter: FaceMeshPainter.fromMultiInference(
                                    multiInference!,
                                    irisDotRadius: 2,
                                    scaleWithFace: true,
                                    mirrorHorizontal: mirrorResults,
                                  ),
                                ),
                              ),
                            ),
                          if (isCameraAvailable && overlay != null)
                            RepaintBoundary(
                              child: IgnorePointer(child: overlay),
                            ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
            // Chips outside the clip so they're always visible.
            if (isCameraAvailable)
              Positioned(top: 12, right: 12, child: _InfoChip(fpsText)),
            if (badge != null && isCameraAvailable)
              Positioned(top: 12, left: 12, child: badge!),
            if (isCameraAvailable)
              Positioned(
                bottom: 12,
                left: 12,
                child: _InfoChip(_trackingChipText()),
              ),
            if (isCameraAvailable && frameSource.canSwitch)
              Positioned(
                bottom: 12,
                right: 12,
                child: Material(
                  color: Colors.black54,
                  shape: const CircleBorder(),
                  child: IconButton(
                    icon: const Icon(Icons.cameraswitch, color: Colors.white),
                    tooltip: 'Switch camera',
                    onPressed: onSwitchCamera,
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  String _trackingChipText() {
    final int trackedFaces = multiInference?.faces.length ?? 0;
    if (isMultiFace && trackedFaces > 0) {
      return 'Tracking $trackedFaces/$maxMeshFaces';
    }
    if (!isMultiFace && inference?.detectorRan == false) {
      return 'Tracking';
    }
    final FaceDetectionResult? detections =
        inference?.detectionResult ?? multiInference?.detectionResult;
    return 'Faces: ${detections?.detections.length ?? 0}';
  }
}

class _InfoChip extends StatelessWidget {
  const _InfoChip(this.text);

  final String text;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 5),
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Text(
        text,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 12,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}
