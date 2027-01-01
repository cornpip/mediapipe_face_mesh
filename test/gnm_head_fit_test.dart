import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';
import 'package:mediapipe_face_mesh/src/gnm/head_fit.dart' show fitGnmHeadTuned;

/// Checks the fit against a Python version of the same method on the same
/// landmarks.
///
/// Both inputs are made on a PC and are not in git: the model data by
/// tool/make_gnm_head_data.py, the landmarks and the expected result by
/// that Python version. Without them the test is skipped.
void main() {
  final File modelFile = File('.dart_tool/gnm_head/gnm_fit.bin');
  final File checkFile = File('.dart_tool/gnm_head/light_fit_check.json');
  final bool ready = modelFile.existsSync() && checkFile.existsSync();

  test('fits the same head as the Python reference', () {
    final Uint8List bytes = modelFile.readAsBytesSync();
    final GnmFitData model = GnmFitData.parse(ByteData.sublistView(bytes));
    final Map<String, dynamic> check =
        jsonDecode(checkFile.readAsStringSync()) as Map<String, dynamic>;
    final List<dynamic> sizes = check['sizes'] as List<dynamic>;
    final List<GnmPhotoLandmarks> photos = <GnmPhotoLandmarks>[
      for (int k = 0; k < sizes.length; k++)
        GnmPhotoLandmarks(
          Float32List.fromList(
            ((check['points'] as List<dynamic>)[k] as List<dynamic>)
                .cast<num>()
                .map((num v) => v.toDouble())
                .toList(),
          ),
          Float32List.fromList(
            ((check['sigmas'] as List<dynamic>)[k] as List<dynamic>)
                .cast<num>()
                .map((num v) => v.toDouble())
                .toList(),
          ),
          (sizes[k] as List<dynamic>)[0] as int,
          (sizes[k] as List<dynamic>)[1] as int,
        ),
    ];

    final Stopwatch watch = Stopwatch()..start();
    final GnmHead head = fitGnmHeadTuned(
      model,
      photos,
      // ignore: avoid_print
      onTiming: (String phase, int ms) => print('  $phase $ms ms'),
    );
    // ignore: avoid_print
    print(
      'fit in ${watch.elapsedMilliseconds} ms, '
      'reprojection ${head.reprojection.toStringAsFixed(2)} px',
    );

    final List<double> expected = (check['identity'] as List<dynamic>)
        .cast<num>()
        .map((num v) => v.toDouble())
        .toList();
    expect(head.identity.length, expected.length);
    double worst = 0;
    for (int i = 0; i < expected.length; i++) {
      final double difference = (head.identity[i] - expected[i]).abs();
      if (difference > worst) {
        worst = difference;
      }
    }
    // ignore: avoid_print
    print('largest identity difference $worst');
    expect(worst, lessThan(0.01));
    expect(head.reprojection, lessThan(2));
    expect(head.vertices.length, model.vertices.length);
  }, skip: ready ? false : 'needs the PC-made model data and check file');
}
