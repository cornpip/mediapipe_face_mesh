import 'dart:typed_data';

import 'package:material_ui/material_ui.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

import '../demo_controller.dart';
import '../widgets/option_tiles.dart';
import 'head_painter.dart';
import 'head_props.dart';
import 'demo.dart';
import 'head_scan_controller.dart';
import 'panel_parts.dart';
import 'pose_guide.dart';

/// What the 3D head demo draws. Kept by the page so it survives a demo
/// switch.
class HeadOptions {
  bool hat = false;
  bool glasses = false;

  /// On from the start: the head is what this demo is about. The props
  /// only show one use of it.
  bool showHead = true;

  /// How solid the head is drawn while [showHead] is on.
  double headOpacity = 0.55;

  final DrawMesh _glasses = roundGlasses();
  GnmHeadRig? _rig;
  DrawMesh? _hat;
  Float32List _normals = Float32List(0);
  Float32List _moved = Float32List(0);

  /// The props that are switched on, the hat sized to [rig]'s still head.
  List<DrawMesh> propsFor(GnmHeadRig rig) {
    _use(rig);
    return <DrawMesh>[if (hat) _hat!, if (glasses) _glasses];
  }

  /// [rig]'s head with the face [blendshapes] describes, written into a
  /// list that is kept from frame to frame.
  DrawMesh headFor(GnmHeadRig rig, FaceBlendshapes? blendshapes) {
    _use(rig);
    return DrawMesh.ofHead(
      rig.neutral,
      normals: _normals,
      positions: blendshapes == null
          ? null
          : rig.shape(blendshapes, into: _moved),
    );
  }

  void _use(GnmHeadRig rig) {
    if (identical(_rig, rig)) {
      return;
    }
    _rig = rig;
    _hat = topHat(rig.neutral.positions);
    _normals = rig.neutral.vertexNormals();
    _moved = Float32List(rig.neutral.positions.length);
  }
}

/// The layer the 3D head demo draws over the camera picture: the person's
/// scanned head where there is one, else the average head, with the props
/// on it.
class HeadOverlay extends StatelessWidget {
  const HeadOverlay({
    super.key,
    required this.controller,
    required this.scan,
    required this.options,
    required this.mirrorHorizontal,
  });

  final DemoController controller;
  final HeadScanController scan;
  final HeadOptions options;
  final bool mirrorHorizontal;

  @override
  Widget build(BuildContext context) {
    if (scan.scan != null || scan.isFitting) {
      // Nothing on the face while its photos are taken.
      return const SizedBox.shrink();
    }
    final GnmHeadRig? scanned = scan.useScannedHead ? scan.head : null;
    final GnmHeadView? scannedView = scanned == null ? null : scan.view.value;
    final GnmHeadRig rig;
    final GnmHeadView view;
    if (scanned != null && scannedView != null) {
      rig = scanned;
      view = scannedView;
    } else {
      final geometry = controller.geometry;
      if (geometry == null) {
        return const SizedBox.shrink();
      }
      rig = GnmHeadRig.average();
      view = GnmHeadView.fromGeometry(geometry);
    }
    return CustomPaint(
      painter: HeadPainter(
        view: view,
        props: options.propsFor(rig),
        occluder: options.headFor(rig, controller.blendshapes),
        occluderOpacity: options.showHead ? options.headOpacity : 0,
        mirrorHorizontal: mirrorHorizontal,
      ),
    );
  }
}

/// The pose the scan asks for, as a small drawing for a corner of the
/// preview. It turns to the theme's color once the head is in the pose.
class HeadScanBadge extends StatelessWidget {
  const HeadScanBadge({super.key, required this.scan});

  final GnmHeadScan scan;

  @override
  Widget build(BuildContext context) {
    final GnmHeadScanStep? step = scan.current;
    if (step == null) {
      return const SizedBox.shrink();
    }
    return DecoratedBox(
      decoration: BoxDecoration(
        color: Colors.black54,
        borderRadius: BorderRadius.circular(14),
      ),
      child: Padding(
        padding: const EdgeInsets.all(6),
        child: PoseGuide(
          step: step,
          size: 64,
          color: scan.inPose
              ? Theme.of(context).colorScheme.primary
              : Colors.white,
        ),
      ),
    );
  }
}

/// Switches for the 3D head demo, and the scan that replaces the average head
/// with the person's own.
class HeadPanel extends StatelessWidget {
  const HeadPanel({
    super.key,
    required this.controller,
    required this.scan,
    required this.options,
    required this.onChanged,
  });

  final DemoController controller;
  final HeadScanController scan;
  final HeadOptions options;
  final VoidCallback onChanged;

  @override
  Widget build(BuildContext context) {
    final bool scanning = scan.scan != null || scan.isFitting;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        PanelHeading(Demo.head.label, Demo.head.summary),
        if (controller.isMultiFaceActive || !controller.isMeshActive)
          const PanelHint(
            'Turn Face mesh on and Multi-face mesh off for this demo.',
          )
        else if (scanning)
          ..._scanning(context)
        else ...[
          if (controller.geometry == null) const PanelHint('No face yet.'),
          _tiles(<Widget>[
            _tile('Hat', options.hat, (bool v) => options.hat = v),
            _tile('Glasses', options.glasses, (bool v) => options.glasses = v),
            _tile(
              'Show the head',
              options.showHead,
              (bool v) => options.showHead = v,
            ),
            if (options.showHead)
              Row(
                children: [
                  const Padding(
                    padding: EdgeInsets.only(left: 12),
                    child: Text('Opacity'),
                  ),
                  Expanded(
                    child: Slider(
                      value: options.headOpacity,
                      min: 0.1,
                      onChanged: (double v) {
                        options.headOpacity = v;
                        onChanged();
                      },
                    ),
                  ),
                ],
              ),
          ]),
          const Divider(height: 24),
          const _SectionTitle('Your head'),
          if (scan.error != null) PanelHint(scan.error!),
          if (controller.inputMirror)
            const PanelHint('Turn Input mirror off to scan or use your head.'),
          ..._yourHead(context),
        ],
      ],
    );
  }

  Widget _tile(String label, bool value, void Function(bool) set) => Padding(
    padding: const EdgeInsets.only(bottom: 8),
    child: SwitchTile(
      label: label,
      value: value,
      onChanged: (bool next) {
        set(next);
        onChanged();
      },
    ),
  );

  Widget _tiles(List<Widget> children) => Padding(
    padding: const EdgeInsets.fromLTRB(16, 4, 16, 0),
    child: Column(children: children),
  );

  List<Widget> _scanning(BuildContext context) {
    if (scan.isFitting) {
      return const [
        PanelHint('Making your head. This takes a few seconds.'),
        Padding(
          padding: EdgeInsets.fromLTRB(16, 8, 16, 8),
          child: LinearProgressIndicator(),
        ),
      ];
    }
    final GnmHeadScan current = scan.scan!;
    final GnmHeadScanStep? step = current.current;
    return [
      if (scan.error != null) PanelHint(scan.error!),
      Padding(
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 4),
        child: Text(
          step == null
              ? 'All photos taken'
              : 'Photo ${current.taken + 1} of ${GnmHeadScan.steps.length}',
          style: Theme.of(context).textTheme.labelLarge,
        ),
      ),
      if (step != null)
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 0, 16, 4),
          child: Text(
            current.inPose ? 'Hold still' : step.instruction,
            style: Theme.of(context).textTheme.titleMedium,
          ),
        ),
      Padding(
        padding: const EdgeInsets.fromLTRB(16, 4, 16, 8),
        child: LinearProgressIndicator(
          value: current.taken / GnmHeadScan.steps.length,
        ),
      ),
      if (!controller.isCameraActive || controller.meshResult == null)
        const PanelHint('Start the camera and face it.'),
      Padding(
        padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
        child: OutlinedButton(
          onPressed: scan.cancelScan,
          child: const Text('Cancel'),
        ),
      ),
    ];
  }

  List<Widget> _yourHead(BuildContext context) {
    if (!scan.hasFiles) {
      final double? progress = scan.downloadProgress;
      return [
        const PanelHint(
          'This is an average head. A scan uses your own. It '
          'needs two GNM files, 56 MB in all, downloaded once.',
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
          child: progress == null
              ? FilledButton.tonalIcon(
                  onPressed: scan.download,
                  icon: const Icon(Icons.download),
                  label: const Text('Download'),
                )
              : Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    LinearProgressIndicator(value: progress),
                    const SizedBox(height: 8),
                    Text('${(progress * 100).round()} %'),
                  ],
                ),
        ),
      ];
    }
    final bool scanned = scan.head != null;
    return [
      if (!scanned)
        const PanelHint(
          'This is an average head. A scan takes five photos as '
          'you turn your head and makes a 3D head of you on this device.',
        )
      else ...[
        _tiles(<Widget>[
          Padding(
            padding: const EdgeInsets.only(bottom: 8),
            child: SwitchTile(
              label: 'Use my scanned head',
              value: scan.useScannedHead,
              onChanged: (bool v) => scan.change(() => scan.useScannedHead = v),
            ),
          ),
        ]),
        if (scan.useScannedHead && !scan.isCalibrated)
          const PanelHint(
            'Look straight at the camera to place your head. Until then '
            'the average head is used.',
          ),
      ],
      Padding(
        padding: const EdgeInsets.fromLTRB(16, 8, 16, 8),
        child: FilledButton.tonalIcon(
          onPressed: scan.startScan,
          icon: const Icon(Icons.view_in_ar),
          label: Text(scanned ? 'Scan again' : 'Scan my head'),
        ),
      ),
    ];
  }
}

class _SectionTitle extends StatelessWidget {
  const _SectionTitle(this.text);

  final String text;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.fromLTRB(16, 0, 16, 4),
    child: Text(text, style: Theme.of(context).textTheme.titleSmall),
  );
}
