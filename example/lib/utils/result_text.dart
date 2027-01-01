import 'dart:math' as math;

import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

/// Maps the 52 blendshape coefficients to a coarse facial movement label.
///
/// Thresholds are illustrative starting points; tune per camera and lighting.
String detectMovement(FaceBlendshapes blendshapes) {
  double v(FaceBlendshape shape) => blendshapes[shape];
  final double smile =
      (v(FaceBlendshape.mouthSmileLeft) + v(FaceBlendshape.mouthSmileRight)) /
      2;
  final double blink = math.max(
    v(FaceBlendshape.eyeBlinkLeft),
    v(FaceBlendshape.eyeBlinkRight),
  );

  if (blink > 0.45) {
    return 'Blink';
  }
  if (v(FaceBlendshape.jawOpen) > 0.35) {
    return 'Mouth open';
  }
  if (smile > 0.4) {
    return 'Smile';
  }
  return 'Neutral';
}
