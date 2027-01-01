import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'demo_controller.dart';
import 'demos/head_panel.dart';
import 'demos/demo.dart';
import 'demos/expressions_panel.dart';
import 'demos/head_scan_controller.dart';
import 'demos/measure_panel.dart';
import 'demos/mesh_panel.dart';
import 'inference_config.dart';
import 'sources/camera_frame_source.dart';
import 'sources/frame_source.dart';
import 'sources/uvc_frame_source.dart';
import 'widgets/control_bar.dart';
import 'widgets/error_banner.dart';
import 'widgets/preview_view.dart';
import 'widgets/settings_panel.dart';

void main() async {
  WidgetsFlutterBinding.ensureInitialized();
  // Desktop frames come from a USB (UVC) camera; the camera plugin has no
  // image stream there and orientation control only exists on mobile
  // embedders.
  if (Platform.isWindows || Platform.isMacOS || Platform.isLinux) {
    runApp(MyApp(frameSource: UvcFrameSource()));
    return;
  }
  // A phone stays upright. A tablet may ignore this and lie on its side:
  // the camera source and the layout follow whatever they get.
  await SystemChrome.setPreferredOrientations([DeviceOrientation.portraitUp]);
  final List<CameraDescription> cameras = await availableCameras();
  runApp(MyApp(frameSource: CameraFrameSource(cameras)));
}

class MyApp extends StatelessWidget {
  const MyApp({super.key, required this.frameSource});

  final DemoFrameSource frameSource;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'MediaPipe Face Mesh',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: const Color(0xFF4DB6AC),
          brightness: Brightness.dark,
        ),
        useMaterial3: true,
      ),
      home: DemoPage(frameSource: frameSource),
    );
  }
}

/// The one page of the app: the preview, the demo picked at the bottom (or
/// on the side rail of a wide window), and the settings.
class DemoPage extends StatefulWidget {
  const DemoPage({super.key, required this.frameSource});

  final DemoFrameSource frameSource;

  @override
  State<DemoPage> createState() => _DemoPageState();
}

class _DemoPageState extends State<DemoPage> {
  late final DemoController _controller = DemoController(widget.frameSource);
  Demo _demo = Demo.mesh;
  final HeadOptions _headOptions = HeadOptions();
  late final HeadScanController _headScan = HeadScanController(_controller);

  void _select(int index) => setState(() {
    _demo = Demo.values[index];
    _headScan.active = _demo == Demo.head;
  });

  @override
  void dispose() {
    _headScan.dispose();
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: Listenable.merge(<Listenable>[
        _controller,
        _headScan,
        _headScan.view,
      ]),
      builder: (BuildContext context, Widget? child) => LayoutBuilder(
        builder: (BuildContext context, BoxConstraints constraints) {
          // A side rail and a side panel where the window is wide and not
          // tall: a desktop window or a tablet on its side.
          final bool wide =
              constraints.maxWidth >= 900 &&
              constraints.maxWidth > constraints.maxHeight * 1.1;
          return wide ? _buildWide(context) : _buildNarrow(context);
        },
      ),
    );
  }

  Widget _buildNarrow(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('mediapipe_face_mesh'),
        centerTitle: false,
        actions: [
          IconButton(
            icon: const Icon(Icons.tune),
            tooltip: 'Settings',
            onPressed: _controller.isInitializing ? null : _openSettings,
          ),
        ],
      ),
      bottomNavigationBar: NavigationBar(
        height: 64,
        selectedIndex: _demo.index,
        onDestinationSelected: _select,
        destinations: [
          for (final Demo demo in Demo.values)
            NavigationDestination(icon: Icon(demo.icon), label: demo.label),
        ],
      ),
      body: SafeArea(
        child: _controller.isInitializing
            ? const Center(child: CircularProgressIndicator())
            : LayoutBuilder(
                builder: (BuildContext context, BoxConstraints constraints) {
                  // The panel takes about a third, and leaves the preview
                  // the rest, on a short phone as on a tall tablet.
                  final double panelHeight = (constraints.maxHeight * 0.3)
                      .clamp(120.0, 340.0);
                  return Column(
                    children: [
                      _buildError(),
                      Expanded(
                        child: Padding(
                          padding: const EdgeInsets.fromLTRB(12, 8, 12, 0),
                          child: Center(child: _buildPreview()),
                        ),
                      ),
                      _buildControls(),
                      SizedBox(
                        height: panelHeight,
                        child: _PanelSurface(
                          child: SingleChildScrollView(child: _buildPanel()),
                        ),
                      ),
                    ],
                  );
                },
              ),
      ),
    );
  }

  Widget _buildWide(BuildContext context) {
    return Scaffold(
      body: SafeArea(
        child: _controller.isInitializing
            ? const Center(child: CircularProgressIndicator())
            : Row(
                children: [
                  NavigationRail(
                    selectedIndex: _demo.index,
                    labelType: NavigationRailLabelType.all,
                    onDestinationSelected: _select,
                    destinations: [
                      for (final Demo demo in Demo.values)
                        NavigationRailDestination(
                          icon: Icon(demo.icon),
                          label: Text(demo.label),
                        ),
                    ],
                  ),
                  Expanded(
                    child: Column(
                      children: [
                        _buildError(),
                        Expanded(
                          child: Padding(
                            padding: const EdgeInsets.fromLTRB(12, 12, 12, 0),
                            child: Center(child: _buildPreview()),
                          ),
                        ),
                        ConstrainedBox(
                          constraints: const BoxConstraints(maxWidth: 520),
                          child: _buildControls(),
                        ),
                      ],
                    ),
                  ),
                  SizedBox(
                    width: 380,
                    height: double.infinity,
                    child: _PanelSurface(
                      child: SingleChildScrollView(
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            _buildPanel(),
                            const Divider(height: 24),
                            SettingsPanel(controller: _controller),
                          ],
                        ),
                      ),
                    ),
                  ),
                ],
              ),
      ),
    );
  }

  Widget _buildError() {
    final String? message = _controller.errorMessage;
    if (message == null) {
      return const SizedBox.shrink();
    }
    return ErrorBanner(
      message: message,
      onDismiss: () =>
          _controller.update(() => _controller.errorMessage = null),
    );
  }

  Widget _buildPreview() {
    final DemoFrameSource source = _controller.frameSource;
    final bool canSwitchCamera =
        !_controller.isChangingCamera &&
        !_controller.isCameraBusy &&
        source.isReady;
    return PreviewView(
      frameSource: source,
      isCameraAvailable: _controller.isCameraActive && source.isReady,
      inference: _controller.inference,
      multiInference: _controller.multiInference,
      multiFaceLabels: _controller.multiFaceLabels,
      movementLabel: _controller.movementLabel,
      // The Measure panel shows the same numbers in full.
      inferenceFps: _controller.inferenceFps,
      // The 3D Head demo draws on the face itself, so the mesh lines and boxes
      // step aside.
      showMesh: _controller.isMeshActive && _demo != Demo.head,
      showBoxes: _demo != Demo.head,
      overlay: _demo == Demo.head && !_controller.isMultiFaceActive
          ? HeadOverlay(
              controller: _controller,
              scan: _headScan,
              options: _headOptions,
              mirrorHorizontal: source.mirrorHorizontal,
            )
          : null,
      badge: _demo == Demo.head && _headScan.scan != null
          ? HeadScanBadge(scan: _headScan.scan!)
          : null,
      isMultiFace: _controller.isMultiFaceActive,
      maxMeshFaces: maxMeshFaces,
      rotationDegrees: _controller.userRotationDegrees,
      mirror: _controller.userMirror,
      flipVertical: _controller.userFlipVertical,
      onSwitchCamera: canSwitchCamera ? _controller.switchCamera : null,
    );
  }

  Widget _buildControls() {
    final DemoFrameSource source = _controller.frameSource;
    final bool canToggleDetect =
        _controller.isCameraActive &&
        !_controller.isCameraBusy &&
        source.isReady;
    return ControlBar(
      isCameraActive: _controller.isCameraActive,
      isDetectionActive: _controller.isDetectionActive,
      onToggleCamera: _controller.isCameraBusy || !_controller.isPipelineReady
          ? null
          : _controller.toggleCamera,
      onToggleDetection: canToggleDetect ? _controller.toggleDetection : null,
    );
  }

  Widget _buildPanel() => switch (_demo) {
    Demo.mesh => MeshPanel(controller: _controller),
    Demo.expressions => ExpressionsPanel(controller: _controller),
    Demo.measure => MeasurePanel(controller: _controller),
    Demo.head => HeadPanel(
      controller: _controller,
      scan: _headScan,
      options: _headOptions,
      onChanged: () => setState(() {}),
    ),
  };

  void _openSettings() {
    showModalBottomSheet<void>(
      context: context,
      isScrollControlled: true,
      showDragHandle: true,
      builder: (BuildContext context) => DraggableScrollableSheet(
        expand: false,
        initialChildSize: 0.6,
        maxChildSize: 0.92,
        builder: (BuildContext context, ScrollController scroll) =>
            ListenableBuilder(
              listenable: _controller,
              builder: (BuildContext context, Widget? child) =>
                  SingleChildScrollView(
                    controller: scroll,
                    child: SettingsPanel(controller: _controller),
                  ),
            ),
      ),
    );
  }
}

/// The background of the demo panel, set off from the preview.
class _PanelSurface extends StatelessWidget {
  const _PanelSurface({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    return Material(
      color: Theme.of(context).colorScheme.surfaceContainerLow,
      child: child,
    );
  }
}
