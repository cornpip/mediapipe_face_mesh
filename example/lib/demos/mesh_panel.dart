import 'package:material_ui/material_ui.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../demo_controller.dart';
import '../inference_config.dart';
import '../widgets/option_tiles.dart';
import 'demo.dart';
import 'panel_parts.dart';

/// What the pipeline found in the current frame, and the two switches that
/// change what it looks for.
class MeshPanel extends StatelessWidget {
  const MeshPanel({super.key, required this.controller});

  final DemoController controller;

  @override
  Widget build(BuildContext context) {
    final FaceMeshResult? mesh = controller.meshResult;
    final int detected =
        (controller.inference?.detectionResult ??
                controller.multiInference?.detectionResult)
            ?.detections
            .length ??
        0;
    final int tracked = controller.isMultiFaceActive
        ? controller.multiInference?.faces.length ?? 0
        : (mesh == null ? 0 : 1);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        PanelHeading(Demo.mesh.label, Demo.mesh.summary),
        PanelRow(
          'Faces',
          controller.isMultiFaceActive
              ? '$tracked of $maxMeshFaces tracked'
              : (tracked > 0 ? 'tracking 1' : '$detected detected'),
        ),
        PanelRow(
          'Landmarks',
          controller.isMultiFaceActive
              ? (tracked > 0
                    ? '${controller.multiInference!.faces.first.mesh.landmarks.length} per face'
                    : '--')
              : (mesh == null ? '--' : '${mesh.landmarks.length}'),
        ),
        PanelRow('Movement', controller.movementLabel ?? '--'),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 12),
          child: Column(
            children: [
              SwitchTile(
                label: 'Face mesh',
                value: controller.isMeshActive,
                onChanged: controller.isCameraBusy
                    ? null
                    : (_) => controller.toggleMesh(),
              ),
              const SizedBox(height: 8),
              // Runs the mesh on every detected face instead of one.
              SwitchTile(
                label: 'Multi-face mesh',
                value: controller.isMultiFaceActive,
                onChanged: controller.isCameraBusy
                    ? null
                    : (_) => controller.toggleMultiFace(),
              ),
            ],
          ),
        ),
      ],
    );
  }
}
