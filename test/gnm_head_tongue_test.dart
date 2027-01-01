import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';

/// Needs the GNM fit data, which is made on a PC and is not in git. Without
/// it the tests are skipped.
void main() {
  final File modelFile = File('.dart_tool/gnm_head/gnm_fit.bin');
  final Object skip = modelFile.existsSync() ? false : 'needs the fit data';
  const int width = 720, height = 960;

  late GnmHead head;
  late GnmHeadExpressions expressions;
  setUpAll(() {
    if (!modelFile.existsSync()) {
      return;
    }
    final ByteData data = ByteData.sublistView(modelFile.readAsBytesSync());
    final GnmFitData model = GnmFitData.parse(data);
    expressions = GnmHeadExpressions.parse(data);
    head = GnmHead(
      Float64List(model.identityCount),
      model.vertices,
      model.joints,
      0,
      model.triangles,
      model.landmark,
      model.landmarkVertex,
      vertexParts: model.vertexParts,
    );
  });

  Float64List rotationOf(double yaw, double pitch) {
    final double cp = math.cos(pitch), sp = math.sin(pitch);
    final double cy = math.cos(yaw), sy = math.sin(yaw);
    // The head's y is up and its face is toward +z. The camera's y is down
    // and it looks along +z.
    final List<double> flip = <double>[1, 0, 0, 0, -1, 0, 0, 0, -1];
    final List<double> turn = <double>[
      cy, 0, sy, //
      sp * sy, cp, -sp * cy,
      -cp * sy, sp, cp * cy,
    ];
    final Float64List out = Float64List(9);
    for (int i = 0; i < 3; i++) {
      for (int j = 0; j < 3; j++) {
        for (int k = 0; k < 3; k++) {
          out[i * 3 + j] += flip[i * 3 + k] * turn[k * 3 + j];
        }
      }
    }
    return out;
  }

  /// The 729 landmarks of the head with [strengths] of [GnmTongueFit.names],
  /// seen at [pose].
  GnmLandmarks seen(GnmHeadPose pose, List<double> strengths) {
    final Float32List points = Float32List(gnmLandmarkVertices.length * 2);
    final int count = expressions.vertexCount;
    for (int i = 0; i < gnmLandmarkVertices.length; i++) {
      final int v = gnmLandmarkVertices[i];
      final List<double> p = <double>[
        head.vertices[v * 3],
        head.vertices[v * 3 + 1],
        head.vertices[v * 3 + 2],
      ];
      for (int j = 0; j < strengths.length; j++) {
        final int e = GnmTongueFit.indices[j];
        for (int axis = 0; axis < 3; axis++) {
          p[axis] +=
              strengths[j] *
              expressions.scale[e] *
              expressions.offsets[(e * count + v) * 3 + axis];
        }
      }
      final Float64List r = pose.rotation, t = pose.translation;
      final double z = r[6] * p[0] + r[7] * p[1] + r[8] * p[2] + t[2];
      points[i * 2] =
          pose.focal * (r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + t[0]) / z +
          width / 2;
      points[i * 2 + 1] =
          pose.focal * (r[3] * p[0] + r[4] * p[1] + r[5] * p[2] + t[1]) / z +
          height / 2;
    }
    return GnmLandmarks(points, Float32List(points.length ~/ 2), 400, 1);
  }

  test('finds a tongue it was shown', () {
    final List<List<double>> cases = <List<double>>[
      // jaw, out, left, right, up, down
      <double>[0.1, 0, 0, 0, 0, 0],
      <double>[0.6, 0.8, 0, 0, 0, 0.5],
      <double>[0.5, 0.7, 0.6, 0, 0.3, 0],
      <double>[0.9, 1, 0, 0.5, 0, 1],
    ];
    for (final (double yaw, double pitch) in <(double, double)>[
      (0, 0),
      (0.3, -0.15),
    ]) {
      final GnmHeadPose pose = GnmHeadPose(
        rotationOf(yaw, pitch),
        Float64List.fromList(<double>[0.01, 0.27, 0.5]),
        960,
        0,
      );
      for (final List<double> truth in cases) {
        // The pose is found here too, from the rigid landmarks.
        final GnmTongueFit fit = fitGnmTongue(
          head,
          expressions,
          seen(pose, truth),
          width: width,
          height: height,
        )!;
        final List<double> found = <double>[
          fit.jawDrop, fit.out, fit.left, fit.right, fit.up, fit.down, //
        ];
        // ignore: avoid_print
        print(
          'yaw $yaw: truth $truth found '
          '${found.map((double v) => v.toStringAsFixed(2)).toList()} '
          'error ${fit.error.toStringAsFixed(2)} px',
        );
        expect(fit.error, lessThan(0.01));
        for (int i = 0; i < 6; i++) {
          expect(found[i], closeTo(truth[i], 0.001), reason: '$truth at $i');
        }
        final Float64List weights = Float64List(68);
        fit.writeInto(weights);
        expect(weights[gnmExpressionNames.indexOf('tongue_out')], fit.out);
        expect(weights[gnmExpressionNames.indexOf('jaw_drop')], 0);
      }
    }
  }, skip: skip);

  test('the head region is the square around the landmarks', () {
    final GnmHeadPose pose = GnmHeadPose(
      rotationOf(0.3, -0.15),
      Float64List.fromList(<double>[0.01, 0.27, 0.5]),
      960,
      0,
    );
    final Float32List points = seen(pose, <double>[]).points;
    double left = double.infinity, top = double.infinity;
    double right = -double.infinity, bottom = -double.infinity;
    for (int i = 0; i < points.length; i += 2) {
      left = math.min(left, points[i]);
      right = math.max(right, points[i]);
      top = math.min(top, points[i + 1]);
      bottom = math.max(bottom, points[i + 1]);
    }
    final GnmRegion roi = gnmHeadRegion(
      head,
      pose,
      width: width,
      height: height,
    );
    // ignore: avoid_print
    print(
      'head region: left ${roi.left.toStringAsFixed(1)} top '
      '${roi.top.toStringAsFixed(1)} side ${roi.side.toStringAsFixed(1)}',
    );
    expect(roi.side, closeTo(math.max(right - left, bottom - top) * 1.2, 0.01));
    expect(roi.left + roi.side / 2, closeTo((left + right) / 2, 0.01));
    expect(roi.top + roi.side / 2, closeTo((top + bottom) / 2, 0.01));
  }, skip: skip);

  test('the region of a face mesh is its box, larger and a little lower', () {
    // A box 100 wide and 200 high, from (50, 100) to (150, 300).
    final GnmRegion roi = gnmFaceMeshRegion(
      Float32List.fromList(<double>[50, 100, 150, 300, 100, double.nan]),
    )!;
    expect(roi.side, closeTo(200 * 1.75 * 1.2, 1e-9));
    expect(roi.left + roi.side / 2, closeTo(100, 1e-9));
    expect(roi.top + roi.side / 2, closeTo(200 + 200 * 0.05, 1e-9));
    expect(gnmFaceMeshRegion(Float32List(0)), isNull);
    expect(gnmFaceMeshRegion(Float32List.fromList(<double>[5, 5])), isNull);
  });
}
