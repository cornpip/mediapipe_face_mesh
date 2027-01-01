import 'package:material_ui/material_ui.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../demo_controller.dart';
import 'demo.dart';
import 'panel_parts.dart';

/// Head pose and face distances from `estimateGeometry`.
class MeasurePanel extends StatelessWidget {
  const MeasurePanel({super.key, required this.controller});

  final DemoController controller;

  @override
  Widget build(BuildContext context) {
    final FaceMeshGeometry? geometry = controller.geometry;
    final List<Widget> rows;
    if (controller.isMultiFaceActive) {
      rows = const [
        PanelHint('Turn off Multi-face mesh to see one face in detail.'),
      ];
    } else if (geometry == null) {
      rows = const [PanelHint('No face yet.')];
    } else {
      final FaceMeshHeadPose pose = geometry.headPose;
      final FaceMeshMeasurements m = geometry.measurements;
      String cm(FaceMeshMeasurement value) =>
          '${value.valueCm.toStringAsFixed(1)} cm';
      rows = [
        _Angle(name: 'Yaw', degrees: pose.yawDegrees),
        _Angle(name: 'Pitch', degrees: pose.pitchDegrees),
        _Angle(name: 'Roll', degrees: pose.rollDegrees),
        const SizedBox(height: 6),
        PanelRow('Face width', cm(m.faceWidth)),
        PanelRow('Face height', cm(m.faceHeight)),
        PanelRow('Eyes, outer corners', cm(m.eyeOuterDistance)),
        PanelRow('Eyes, inner corners', cm(m.eyeInnerDistance)),
        if (controller.meshResult case final FaceMeshResult mesh)
          PanelRow(
            'Eyes, inner corners, in the picture',
            '${mesh.distancePixels(133, 362).toStringAsFixed(0)} px',
          ),
        if (m.interpupillaryDistance != null)
          PanelRow('Pupils', cm(m.interpupillaryDistance!)),
        PanelRow('Mouth width', cm(m.mouthWidth)),
        PanelRow('Nose width', cm(m.noseWidth)),
        const PanelHint(
          'Distances assume an average face size, so they are estimates.',
        ),
      ];
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        PanelHeading(Demo.measure.label, Demo.measure.summary),
        ...rows,
      ],
    );
  }
}

/// An angle as a marker on a line from -60 to 60 degrees.
class _Angle extends StatelessWidget {
  const _Angle({required this.name, required this.degrees});

  final String name;
  final double degrees;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 5),
      child: Row(
        children: [
          SizedBox(
            width: 48,
            child: Text(
              name,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          Expanded(
            child: SizedBox(
              height: 16,
              child: CustomPaint(
                painter: _AnglePainter(
                  degrees,
                  theme.colorScheme.outlineVariant,
                  theme.colorScheme.primary,
                ),
              ),
            ),
          ),
          SizedBox(
            width: 48,
            child: Text(
              '${degrees.toStringAsFixed(0)}°',
              textAlign: TextAlign.end,
              style: theme.textTheme.bodyMedium?.copyWith(
                fontFeatures: const [FontFeature.tabularFigures()],
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _AnglePainter extends CustomPainter {
  _AnglePainter(this.degrees, this.line, this.marker);

  final double degrees;
  final Color line;
  final Color marker;

  @override
  void paint(Canvas canvas, Size size) {
    final double y = size.height / 2;
    final Paint track = Paint()
      ..color = line
      ..strokeWidth = 2
      ..strokeCap = StrokeCap.round;
    canvas.drawLine(Offset(0, y), Offset(size.width, y), track);
    canvas.drawLine(
      Offset(size.width / 2, y - 4),
      Offset(size.width / 2, y + 4),
      track,
    );
    final double x =
        size.width / 2 + (degrees.clamp(-60, 60) / 60) * size.width / 2;
    canvas.drawCircle(Offset(x, y), 5, Paint()..color = marker);
  }

  @override
  bool shouldRepaint(_AnglePainter old) =>
      old.degrees != degrees || old.line != line || old.marker != marker;
}
