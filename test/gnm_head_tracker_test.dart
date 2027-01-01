import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';

/// Poses the average head in front of a camera, makes the landmarks both
/// models would see, and checks the tracker finds the pose again.
///
/// Needs the model data tool/make_gnm_head_data.py makes, which is not
/// in git. Without it the test is skipped.
void main() {
  final File modelFile = File('.dart_tool/gnm_head/gnm_fit.bin');
  const int width = 480, height = 720;

  Float64List rotationOf(double pitch, double yaw) {
    // Facing the camera, then turned.
    final double cp = math.cos(pitch), sp = math.sin(pitch);
    final double cy = math.cos(yaw), sy = math.sin(yaw);
    final List<double> turn = <double>[
      cy,
      0,
      sy,
      sp * sy,
      cp,
      -sp * cy,
      -cp * sy,
      sp,
      cp * cy,
    ];
    const List<double> face = <double>[1, 0, 0, 0, -1, 0, 0, 0, -1];
    final Float64List out = Float64List(9);
    for (int p = 0; p < 3; p++) {
      for (int q = 0; q < 3; q++) {
        for (int m = 0; m < 3; m++) {
          out[p * 3 + q] += turn[p * 3 + m] * face[m * 3 + q];
        }
      }
    }
    return out;
  }

  test('finds a posed head again', () {
    final Uint8List bytes = modelFile.readAsBytesSync();
    final GnmFitData model = GnmFitData.parse(ByteData.sublistView(bytes));
    final GnmHead head = GnmHead(
      Float64List(model.identityCount),
      model.vertices,
      model.joints,
      0,
      model.triangles,
      model.landmark,
      model.landmarkVertex,
    );
    final GnmHeadTracker tracker = GnmHeadTracker(head);
    final double focal = math.max(width, height).toDouble();

    List<double> project(Float64List r, List<double> t, int vertex) {
      final double x = head.vertices[vertex * 3],
          y = head.vertices[vertex * 3 + 1];
      final double z = head.vertices[vertex * 3 + 2];
      final double d = r[6] * x + r[7] * y + r[8] * z + t[2];
      return <double>[
        focal * (r[0] * x + r[1] * y + r[2] * z + t[0]) / d + width / 2,
        focal * (r[3] * x + r[4] * y + r[5] * z + t[1]) / d + height / 2,
      ];
    }

    // Stand-ins for the face mesh points: vertices on the front of the
    // face, which is toward +z.
    final math.Random random = math.Random(1);
    final List<int> meshVertices = <int>[];
    while (meshVertices.length < 468) {
      final int v = random.nextInt(head.vertices.length ~/ 3);
      if (head.vertices[v * 3 + 2] > 0.07 && head.vertices[v * 3 + 1] > 0.2) {
        meshVertices.add(v);
      }
    }
    Float32List meshAt(Float64List r, List<double> t) {
      final Float32List out = Float32List(478 * 2);
      for (int i = 0; i < meshVertices.length; i++) {
        final List<double> p = project(r, t, meshVertices[i]);
        out[i * 2] = p[0];
        out[i * 2 + 1] = p[1];
      }
      return out;
    }

    final Float64List front = rotationOf(0.05, -0.04);
    final List<double> frontShift = <double>[0.01, 0.27, 0.55];
    final Float32List dense = Float32List(729 * 2);
    for (int i = 0; i < head.landmark.length; i++) {
      final List<double> p = project(front, frontShift, head.landmarkVertex[i]);
      dense[head.landmark[i] * 2] = p[0];
      dense[head.landmark[i] * 2 + 1] = p[1];
    }
    expect(
      tracker.calibrate(
        GnmLandmarks(dense, Float32List(729), 400, 1),
        meshAt(front, frontShift),
        width: width,
        height: height,
      ),
      isTrue,
    );

    // Turn and move the head a little each frame, as a person would.
    for (int frame = 1; frame <= 20; frame++) {
      final Float64List r = rotationOf(
        0.05 + frame * 0.012,
        -0.04 + frame * 0.02,
      );
      final List<double> t = <double>[
        0.01 + frame * 0.002,
        0.27,
        0.55 + frame * 0.004,
      ];
      final GnmHeadPose? pose = tracker.track(
        meshAt(r, t),
        width: width,
        height: height,
      );
      expect(pose, isNotNull);
      double worst = 0;
      for (int i = 0; i < 9; i++) {
        worst = math.max(worst, (pose!.rotation[i] - r[i]).abs());
      }
      for (int i = 0; i < 3; i++) {
        worst = math.max(worst, (pose!.translation[i] - t[i]).abs());
      }
      expect(worst, lessThan(0.01), reason: 'frame $frame');
    }
  }, skip: modelFile.existsSync() ? false : 'needs the PC-made model data');
}
