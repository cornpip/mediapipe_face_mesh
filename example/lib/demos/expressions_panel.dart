import 'package:material_ui/material_ui.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../demo_controller.dart';
import 'demo.dart';
import 'panel_parts.dart';

/// A bar per blendshape coefficient of the current face.
class ExpressionsPanel extends StatelessWidget {
  const ExpressionsPanel({super.key, required this.controller});

  final DemoController controller;

  @override
  Widget build(BuildContext context) {
    final FaceBlendshapes? shapes = controller.blendshapes;
    final List<Widget> rows;
    if (controller.isMultiFaceActive) {
      rows = const [
        PanelHint('Turn off Multi-face mesh to see one face in detail.'),
      ];
    } else if (shapes == null) {
      rows = [
        PanelHint(
          controller.meshResult != null && !controller.meshResult!.hasIris
              ? 'Blendshapes need a 478 landmark mesh. Pick another mesh '
                    'model in the settings.'
              : 'No face yet.',
        ),
      ];
    } else {
      rows = [
        PanelRow('Movement', controller.movementLabel ?? '--'),
        const SizedBox(height: 4),
        LayoutBuilder(
          builder: (BuildContext context, BoxConstraints constraints) {
            // Two columns where there is room, as on a tablet.
            final int columns = constraints.maxWidth >= 560 ? 2 : 1;
            final List<FaceBlendshape> all = <FaceBlendshape>[
              for (final FaceBlendshape shape in FaceBlendshape.values)
                if (shape != FaceBlendshape.neutral) shape,
            ];
            final int perColumn = (all.length / columns).ceil();
            return Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                for (int c = 0; c < columns; c++)
                  Expanded(
                    child: Column(
                      children: [
                        for (final FaceBlendshape shape
                            in all.skip(c * perColumn).take(perColumn))
                          _ShapeBar(name: shape.name, value: shapes[shape]),
                      ],
                    ),
                  ),
              ],
            );
          },
        ),
        const SizedBox(height: 12),
      ];
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        PanelHeading(Demo.expressions.label, Demo.expressions.summary),
        ...rows,
      ],
    );
  }
}

class _ShapeBar extends StatelessWidget {
  const _ShapeBar({required this.name, required this.value});

  final String name;
  final double value;

  @override
  Widget build(BuildContext context) {
    final ThemeData theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 3),
      child: Row(
        children: [
          SizedBox(
            width: 132,
            child: Text(
              name,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          Expanded(
            child: ClipRRect(
              borderRadius: BorderRadius.circular(3),
              child: LinearProgressIndicator(
                value: value.clamp(0, 1).toDouble(),
                minHeight: 6,
              ),
            ),
          ),
          SizedBox(
            width: 38,
            child: Text(
              value.toStringAsFixed(2),
              textAlign: TextAlign.end,
              style: theme.textTheme.bodySmall?.copyWith(
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
