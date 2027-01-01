import 'package:material_ui/material_ui.dart';

/// Camera and detection toggles, pinned below the preview.
///
/// Starting the camera also starts detection. Pausing detection keeps the
/// camera running and stops handing frames to the pipeline. A null callback
/// disables its button.
class ControlBar extends StatelessWidget {
  const ControlBar({
    super.key,
    required this.isCameraActive,
    required this.isDetectionActive,
    required this.onToggleCamera,
    required this.onToggleDetection,
  });

  final bool isCameraActive;
  final bool isDetectionActive;
  final VoidCallback? onToggleCamera;
  final VoidCallback? onToggleDetection;

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
      child: Row(
        children: [
          Expanded(
            child: isCameraActive
                ? OutlinedButton.icon(
                    onPressed: onToggleCamera,
                    icon: const Icon(Icons.videocam_off_outlined),
                    label: const Text('Stop camera'),
                  )
                : FilledButton.icon(
                    onPressed: onToggleCamera,
                    icon: const Icon(Icons.videocam),
                    label: const Text('Start camera'),
                  ),
          ),
          const SizedBox(width: 8),
          Expanded(
            child: FilledButton.tonalIcon(
              onPressed: onToggleDetection,
              icon: Icon(isDetectionActive ? Icons.pause : Icons.play_arrow),
              label: Text(isDetectionActive ? 'Pause detect' : 'Detect'),
            ),
          ),
        ],
      ),
    );
  }
}
