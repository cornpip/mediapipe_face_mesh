import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';
import 'package:mediapipe_face_mesh/tflite_interpreter.dart';

/// Inference time of the bundled models with the cpu and xnnpack delegates.
/// Only `invoke` is timed, on zero-filled inputs, so the numbers compare
/// runtimes and delegates, not the processing pipeline.

const int kThreads = 4;
const int kWarmup = 10;
const int kRuns = 50;

/// Every model and delegate is measured twice and the second round is
/// reported. The first round absorbs one-time costs such as clock ramp-up.
const int kRounds = 2;

const Map<String, String> kModels = <String, String>{
  'v1': 'mediapipe_face_mesh.tflite',
  'attention': 'face_landmark_with_attention.tflite',
  'v2': 'face_mesh_v2.tflite',
  'detector short range': 'face_detection_short_range.tflite',
};

const List<FaceMeshDelegate> kDelegates = <FaceMeshDelegate>[
  FaceMeshDelegate.cpu,
  FaceMeshDelegate.xnnpack,
];

double _msPerInvoke(Uint8List model, FaceMeshDelegate delegate) {
  final TfliteInterpreter interpreter = TfliteInterpreter.fromBuffer(
    model,
    threads: kThreads,
    delegate: delegate,
    allowDelegateFallback: false,
  );
  try {
    expect(interpreter.activeDelegate, delegate);
    final List<TfliteTensorInfo> inputs = interpreter.inputs;
    for (int i = 0; i < inputs.length; i++) {
      interpreter.setInputBytes(i, Uint8List(inputs[i].byteSize));
    }
    for (int i = 0; i < kWarmup; i++) {
      interpreter.invoke();
    }
    final Stopwatch stopwatch = Stopwatch()..start();
    for (int i = 0; i < kRuns; i++) {
      interpreter.invoke();
    }
    stopwatch.stop();
    return stopwatch.elapsedMicroseconds / 1000.0 / kRuns;
  } finally {
    interpreter.close();
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  test('ms per invoke, cpu and xnnpack', () async {
    final StringBuffer table = StringBuffer()
      ..writeln('| model | cpu | xnnpack |')
      ..writeln('| --- | --- | --- |');
    for (final MapEntry<String, String> entry in kModels.entries) {
      final ByteData data = await rootBundle.load(
        'packages/mediapipe_face_mesh/assets/models/${entry.value}',
      );
      final Uint8List model = data.buffer.asUint8List(
        data.offsetInBytes,
        data.lengthInBytes,
      );
      final Map<FaceMeshDelegate, double> ms = <FaceMeshDelegate, double>{};
      for (int round = 0; round < kRounds; round++) {
        for (final FaceMeshDelegate delegate in kDelegates) {
          ms[delegate] = _msPerInvoke(model, delegate);
        }
      }
      table.writeln(
        '| ${entry.key} '
        '| ${ms[FaceMeshDelegate.cpu]!.toStringAsFixed(2)} '
        '| ${ms[FaceMeshDelegate.xnnpack]!.toStringAsFixed(2)} |',
      );
    }
    // ignore: avoid_print
    print(
      'DELEGATE_SPEED threads=$kThreads warmup=$kWarmup runs=$kRuns\n$table',
    );
  });
}
