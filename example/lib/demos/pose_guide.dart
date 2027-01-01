import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import 'package:mediapipe_face_mesh/gnm_head.dart';

/// A small drawing of a head in the pose a scan step asks for, with an arrow
/// for the direction to turn.
///
/// It is drawn as a mirror shows it, like the front camera preview under
/// it: turning to your left moves the drawn face to the left of the screen.
class PoseGuide extends StatelessWidget {
  const PoseGuide({
    super.key,
    required this.step,
    required this.color,
    this.size = 112,
  });

  final GnmHeadScanStep step;
  final Color color;
  final double size;

  @override
  Widget build(BuildContext context) => CustomPaint(
    size: Size.square(size),
    painter: _PoseGuidePainter(
      yaw: (step.yawMin + step.yawMax) / 2,
      pitch: (step.pitchMin + step.pitchMax) / 2,
      color: color,
    ),
  );
}

class _PoseGuidePainter extends CustomPainter {
  _PoseGuidePainter({
    required this.yaw,
    required this.pitch,
    required this.color,
  });

  /// The asked pose in degrees. Positive yaw is the person's left, positive
  /// pitch is chin down.
  final double yaw;
  final double pitch;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final double unit = size.shortestSide;
    final Offset center = size.center(Offset.zero);
    final Paint line = Paint()
      ..color = color
      ..style = PaintingStyle.stroke
      ..strokeWidth = unit * 0.035
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round;
    final Paint fill = Paint()..color = color;

    // How far the features slide across the head, as a share of its radius.
    // Exaggerated so a 30 degree turn reads clearly at this size.
    final double slideX = -math.sin(yaw * math.pi / 180) * 1.1;
    final double slideY = math.sin(pitch * math.pi / 180) * 2.2;

    final double headWidth = unit * 0.2;
    final double headHeight = unit * 0.26;
    canvas.drawOval(
      Rect.fromCenter(
        center: center,
        width: headWidth * 2,
        height: headHeight * 2,
      ),
      line,
    );

    final Offset face = center.translate(
      slideX * headWidth * 0.55,
      slideY * headHeight * 0.45,
    );
    // Turning sideways brings the eyes closer together on screen.
    final double eyeGap = headWidth * 0.42 * math.cos(yaw * math.pi / 180);
    final double eyeY = face.dy - headHeight * 0.15;
    canvas.drawCircle(Offset(face.dx - eyeGap, eyeY), unit * 0.025, fill);
    canvas.drawCircle(Offset(face.dx + eyeGap, eyeY), unit * 0.025, fill);
    // The nose sticks out, so it slides further than the eyes.
    final Offset noseTip = Offset(
      face.dx + slideX * headWidth * 0.3,
      face.dy + headHeight * 0.2 + slideY * headHeight * 0.1,
    );
    canvas.drawLine(Offset(face.dx, eyeY + headHeight * 0.08), noseTip, line);
    canvas.drawLine(
      Offset(face.dx - eyeGap * 0.6, face.dy + headHeight * 0.48),
      Offset(face.dx + eyeGap * 0.6, face.dy + headHeight * 0.48),
      line,
    );

    final Offset direction = Offset(slideX.sign, slideY.sign);
    if (direction == Offset.zero) {
      return;
    }
    // An arrow outside the head, pointing the way to turn.
    final Offset along = direction / direction.distance;
    final double reach = along.dx != 0 ? headWidth : headHeight;
    final Offset tail = center + along * (reach + unit * 0.05);
    final Offset tip = center + along * (reach + unit * 0.19);
    final Offset across = Offset(-along.dy, along.dx) * (unit * 0.06);
    canvas.drawLine(tail, tip, line);
    canvas.drawPath(
      Path()
        ..moveTo(tip.dx, tip.dy)
        ..lineTo(
          (tip - along * (unit * 0.08) + across).dx,
          (tip - along * (unit * 0.08) + across).dy,
        )
        ..moveTo(tip.dx, tip.dy)
        ..lineTo(
          (tip - along * (unit * 0.08) - across).dx,
          (tip - along * (unit * 0.08) - across).dy,
        ),
      line,
    );
  }

  @override
  bool shouldRepaint(_PoseGuidePainter old) =>
      old.yaw != yaw || old.pitch != pitch || old.color != color;
}
