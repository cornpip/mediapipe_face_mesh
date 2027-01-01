import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';

/// Prints what each per-frame step costs. Nothing is checked: the figures
/// are for this machine.
///
/// Needs the model data tool/make_gnm_head_data.py makes, which is not in
/// git. Without it the test is skipped.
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

  test('time per frame', () {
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

    // What one frame costs, after a warm-up. Printed, not checked: the
    // figures are for this machine and the test runner's JIT.
    double time(String what, int runs, void Function(int run) body) {
      for (int i = 0; i < runs ~/ 4 + 1; i++) {
        body(i);
      }
      final Stopwatch watch = Stopwatch()..start();
      for (int i = 0; i < runs; i++) {
        body(i);
      }
      final double ms = watch.elapsedMicroseconds / 1000 / runs;
      // ignore: avoid_print
      print('${what.padRight(46)} ${ms.toStringAsFixed(3)} ms');
      return ms;
    }

    final List<Float32List> frames = <Float32List>[
      for (int frame = 1; frame <= 20; frame++)
        meshAt(rotationOf(0.05 + frame * 0.012, -0.04 + frame * 0.02), <double>[
          0.01 + frame * 0.002,
          0.27,
          0.55 + frame * 0.004,
        ]),
    ];
    time('GnmHeadTracker.track', 200, (int run) {
      final int at = run % 38;
      tracker.track(
        frames[at < 20 ? at : 38 - at],
        width: width,
        height: height,
      );
    });

    final GnmHeadExpressions expressions = GnmHeadExpressions.parse(
      ByteData.sublistView(bytes),
    );
    final GnmHead whole = GnmHead(
      Float64List(model.identityCount),
      model.vertices,
      model.joints,
      0,
      model.triangles,
      model.landmark,
      model.landmarkVertex,
      triangleUvs: model.triangleUvs,
      vertexParts: model.vertexParts,
    );
    late GnmHeadRig full, merged;
    time('GnmHeadRig(), whole head (once per scan)', 3, (int run) {
      full = GnmHeadRig(whole, expressions: expressions);
    });
    time('GnmHeadRig(), skin merged at 0.8 cm (once)', 3, (int run) {
      merged = GnmHeadRig(
        whole,
        expressions: expressions,
        parts: const <GnmHeadPart>{GnmHeadPart.skin},
        mergeCellCm: 0.8,
      );
    });
    // A lively face: a third of the expressions on, and both eyes turned.
    final List<double> weights = <double>[
      for (int e = 0; e < 68; e++) e % 3 == 0 ? 0.6 : 0.0,
    ];
    const GnmEyeGaze gaze = GnmEyeGaze(0.2, 0.1);
    for (final (String name, GnmHeadRig rig) in <(String, GnmHeadRig)>[
      ('whole head, 17,821 vertices', full),
      ('merged skin', merged),
      ('built-in skin', GnmHeadRig.average()),
    ]) {
      final int count = rig.neutral.positions.length;
      final Float32List into = Float32List(count);
      time('shapeBy, $name', 300, (int run) {
        rig.shapeBy(weights, leftEye: gaze, rightEye: gaze, into: into);
      });
      final GnmHeadView view = GnmHeadView.fromPose(
        GnmHeadPose(front, Float64List.fromList(frontShift), focal, 0),
        width: width,
        height: height,
      );
      final Float32List seen = Float32List(count);
      time('project, $name', 300, (int run) {
        view.project(into, into: seen);
      });
      final Float32List normals = Float32List(count);
      time('vertexNormals, $name', 100, (int run) {
        rig.neutral.vertexNormals(positions: into, into: normals);
      });
    }
  }, skip: modelFile.existsSync() ? false : 'needs the PC-made model data');
}
