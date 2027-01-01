import 'package:material_ui/material_ui.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../demo_controller.dart';
import '../inference_config.dart';
import 'option_tiles.dart';
import 'source_selectors.dart';

/// Models, pipeline and camera options, shared by every demo.
class SettingsPanel extends StatelessWidget {
  const SettingsPanel({super.key, required this.controller});

  final DemoController controller;

  @override
  Widget build(BuildContext context) {
    final bool busy = controller.isCameraBusy;
    return Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        SourceSelectors(frameSource: controller.frameSource, enabled: !busy),
        OptionsPanel(
          title: 'Models',
          initiallyExpanded: true,
          children: [
            LabeledDropdown<FaceDetectionModel>(
              label: 'Detection Model',
              value: controller.detectionModel,
              isExpanded: true,
              items: const [
                DropdownMenuItem<FaceDetectionModel>(
                  value: FaceDetectionModel.shortRange,
                  child: Text('Short-range'),
                ),
                DropdownMenuItem<FaceDetectionModel>(
                  value: FaceDetectionModel.fullRange,
                  child: Text('Full-range (dense)'),
                ),
                DropdownMenuItem<FaceDetectionModel>(
                  value: FaceDetectionModel.fullRangeSparse,
                  child: Text('Full-range (sparse)'),
                ),
              ],
              onChanged: (FaceDetectionModel? value) {
                if (value != null && value != controller.detectionModel) {
                  controller.changeDetectionModel(value);
                }
              },
            ),
            const SizedBox(height: 8),
            LabeledDropdown<MeshMode>(
              label: 'Mesh Model',
              value: controller.meshMode,
              isExpanded: true,
              items: [
                for (final MeshMode mode in MeshMode.values)
                  DropdownMenuItem<MeshMode>(
                    value: mode,
                    child: Text(mode.label, overflow: TextOverflow.ellipsis),
                  ),
              ],
              onChanged: busy
                  ? null
                  : (MeshMode? value) {
                      if (value != null) {
                        controller.changeMeshMode(value);
                      }
                    },
            ),
            const SizedBox(height: 8),
            SwitchTile(
              label: 'Run inference in isolate',
              value: controller.runInIsolate,
              onChanged: busy ? null : (_) => controller.toggleRunInIsolate(),
            ),
          ],
        ),
        // Display-side transforms.
        OptionsPanel(
          title: 'Preview',
          children: [
            RotationTile(
              label: 'Rotate preview',
              tooltip: 'Rotate the preview by 90°',
              degrees: controller.userRotationDegrees,
              onRotate: () => controller.update(
                () => controller.userRotationDegrees =
                    (controller.userRotationDegrees + 90) % 360,
              ),
            ),
            const SizedBox(height: 8),
            SwitchTile(
              label: 'Mirror preview',
              value: controller.userMirror,
              onChanged: (_) => controller.update(
                () => controller.userMirror = !controller.userMirror,
              ),
            ),
            const SizedBox(height: 8),
            SwitchTile(
              label: 'Flip vertical preview',
              value: controller.userFlipVertical,
              onChanged: (_) => controller.update(
                () =>
                    controller.userFlipVertical = !controller.userFlipVertical,
              ),
            ),
          ],
        ),
        // Input-side transforms: unlike the display-only Preview options,
        // these change what the processor receives and the coordinate space
        // of its results. The demo draws results as-is, so the effect is
        // visible.
        OptionsPanel(
          title: 'Pipeline input',
          children: [
            RotationTile(
              label: 'Rotate input',
              tooltip: 'Rotate the pipeline input by 90°',
              degrees: controller.inputRotationDegrees,
              onRotate: busy
                  ? null
                  : () => controller.update(
                      () => controller.inputRotationDegrees =
                          (controller.inputRotationDegrees + 90) % 360,
                    ),
            ),
            const SizedBox(height: 8),
            SwitchTile(
              label: 'Mirror input',
              value: controller.inputMirror,
              onChanged: busy
                  ? null
                  : (_) => controller.update(
                      () => controller.inputMirror = !controller.inputMirror,
                    ),
            ),
          ],
        ),
        const SizedBox(height: 12),
      ],
    );
  }
}
