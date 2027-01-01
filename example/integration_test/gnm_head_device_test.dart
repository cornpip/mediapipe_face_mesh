import 'dart:io';
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';

/// Runs the GNM head on a device: download, landmarks, fit, and what each
/// per-frame step costs there.
///
/// Needs an address that serves the two GNM files and a photo of one face
/// named `portrait.jpg`:
///
///     flutter test integration_test/gnm_head_device_test.dart \
///       --dart-define=GNM_HEAD_BASE_URL=http://127.0.0.1:8791/
///
/// Without the address the test is skipped.
void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const String baseUrl = String.fromEnvironment('GNM_HEAD_BASE_URL');

  void report(String line) {
    // ignore: avoid_print
    print('GNM_DEVICE $line');
  }

  double millisecondsEach(int times, void Function() run) {
    final Stopwatch watch = Stopwatch()..start();
    for (int i = 0; i < times; i++) {
      run();
    }
    return watch.elapsedMicroseconds / 1000 / times;
  }

  test('a head from one photo, on this device', () async {
    final Uri base = Uri.parse(baseUrl);
    final Directory directory = Directory.systemTemp.createTempSync('gnm');
    addTearDown(() => directory.deleteSync(recursive: true));

    final Stopwatch watch = Stopwatch()..start();
    final GnmHeadFiles files = await GnmHeadFiles.download(
      sources: GnmHeadSources.under(base),
      directory: directory,
    );
    report('download and hash check ${watch.elapsedMilliseconds} ms');
    expect(
      await GnmHeadFiles.cached(
        sources: GnmHeadSources.under(base),
        directory: directory,
      ),
      isNotNull,
    );

    // The photo, as upright RGBA.
    final HttpClient client = HttpClient();
    final HttpClientResponse response = await (await client.getUrl(
      base.resolve('portrait.jpg'),
    )).close();
    final BytesBuilder bytes = BytesBuilder(copy: false);
    await response.forEach(bytes.add);
    client.close();
    final ui.Codec codec = await ui.instantiateImageCodec(bytes.takeBytes());
    final ui.Image picture = (await codec.getNextFrame()).image;
    final GnmImage photo = GnmImage(
      (await picture.toByteData())!.buffer.asUint8List(),
      picture.width,
      picture.height,
    );
    report('photo ${photo.width} x ${photo.height}');

    final GnmLandmarker landmarker = GnmLandmarker.fromFile(
      files.landmarkModelPath,
    );
    addTearDown(landmarker.close);
    watch.reset();
    final GnmLandmarks? found = landmarker.detect(photo);
    final int detectMs = watch.elapsedMilliseconds;
    expect(found, isNotNull);
    expect(found!.count, 729);
    report('detect $detectMs ms in ${found.passes} runs of the model');

    final ByteData fitData = await files.readFitData();
    watch.reset();
    final GnmHead head = await fitGnmHeadInBackground(
      fitData,
      <GnmPhotoLandmarks>[
        GnmPhotoLandmarks(
          found.points,
          found.pixelSigmas,
          photo.width,
          photo.height,
        ),
      ],
    );
    report(
      'fit ${watch.elapsedMilliseconds} ms, landmarks off by '
      '${head.reprojection.toStringAsFixed(2)} px',
    );
    expect(head.reprojection, lessThan(photo.width * 0.02));

    final GnmHeadExpressions expressions = GnmHeadExpressions.parse(fitData);
    final GnmTongueFit? tongue = fitGnmTongue(
      head,
      expressions,
      found,
      width: photo.width,
      height: photo.height,
    );
    expect(tongue, isNotNull);
    report(
      'tongue out ${tongue!.out.toStringAsFixed(2)} jaw '
      '${tongue.jawDrop.toStringAsFixed(2)}, off by '
      '${tongue.error.toStringAsFixed(1)} px',
    );
    report(
      'fitGnmTongue ${millisecondsEach(20, () => fitGnmTongue(head, expressions, found, width: photo.width, height: photo.height)).toStringAsFixed(2)} ms',
    );

    // One run of the model where the pose says the head is.
    final GnmRegion region = gnmHeadRegion(
      head,
      tongue.pose,
      width: photo.width,
      height: photo.height,
    );
    GnmLandmarks? once;
    final double onceMs = millisecondsEach(5, () {
      once = landmarker.detectIn(photo, region);
    });
    expect(once, isNotNull);
    final List<double> apart = <double>[
      for (int i = 0; i < 729; i++)
        (Offset(once!.points[i * 2], once!.points[i * 2 + 1]) -
                Offset(found.points[i * 2], found.points[i * 2 + 1]))
            .distance,
    ]..sort();
    report(
      'detectIn ${onceMs.toStringAsFixed(0)} ms, its landmarks '
      '${apart[364].toStringAsFixed(2)} px from detect at the median and '
      '${apart[692].toStringAsFixed(2)} px at the 95th percentile',
    );
    expect(apart[364], lessThan(photo.width * 0.02));

    // The per-frame steps on the whole head.
    final GnmHeadRig rig = GnmHeadRig(head, expressions: expressions);
    final Float32List moved = Float32List(rig.neutral.positions.length);
    final Float32List projected = Float32List(moved.length);
    final Float32List normals = Float32List(moved.length);
    final Float64List weights = Float64List(gnmExpressionNames.length)
      ..[gnmExpressionNames.indexOf('jaw_drop')] = 0.5;
    final GnmHeadView view = GnmHeadView.fromPose(
      tongue.pose,
      width: photo.width,
      height: photo.height,
    );
    report(
      'shapeBy ${millisecondsEach(100, () => rig.shapeBy(weights, into: moved)).toStringAsFixed(2)} ms, '
      'project ${millisecondsEach(100, () => view.project(moved, into: projected)).toStringAsFixed(2)} ms, '
      'vertexNormals ${millisecondsEach(100, () => rig.neutral.vertexNormals(positions: moved, into: normals)).toStringAsFixed(2)} ms '
      '(${moved.length ~/ 3} vertices)',
    );
    // The head is in the picture.
    int inside = 0;
    for (int i = 0; i < projected.length; i += 3) {
      if (projected[i] > 0 && projected[i] < 1 && projected[i + 2] > 0) {
        inside++;
      }
    }
    expect(inside, greaterThan(projected.length ~/ 3 ~/ 2));
  }, skip: baseUrl.isEmpty ? 'needs GNM_HEAD_BASE_URL' : false);
}
