import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';

/// Needs the GNM fit data, which is made on a PC and is not in git. Without
/// it the tests are skipped.
void main() {
  final File modelFile = File('.dart_tool/gnm_head/gnm_fit.bin');
  final Object skip = modelFile.existsSync() ? false : 'needs the fit data';

  GnmHead averageHead() {
    final GnmFitData model = GnmFitData.parse(
      ByteData.sublistView(modelFile.readAsBytesSync()),
    );
    return GnmHead(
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
  }

  test('the head drawn through a view lands where its pose puts it', () {
    final GnmHead head = averageHead();
    const int width = 480, height = 720;
    // Facing the camera, half a meter away and a little off center.
    final GnmHeadPose pose = GnmHeadPose(
      Float64List.fromList(<double>[1, 0, 0, 0, -1, 0, 0, 0, -1]),
      Float64List.fromList(<double>[0.03, -0.02, 0.5]),
      720,
      0,
    );
    final GnmMesh mesh = GnmHeadRig(head).neutral;
    final Float32List seen = GnmHeadView.fromPose(
      pose,
      width: width,
      height: height,
    ).project(mesh.positions);
    double worst = 0;
    for (int v = 0; v < head.vertices.length ~/ 3; v++) {
      final double x = head.vertices[v * 3], y = head.vertices[v * 3 + 1];
      final double z = head.vertices[v * 3 + 2];
      final double depth = -z + 0.5;
      final double px = 720 * (x + 0.03) / depth + width / 2;
      final double py = 720 * (-y - 0.02) / depth + height / 2;
      final double dx = seen[v * 3] * width - px;
      final double dy = seen[v * 3 + 1] * height - py;
      if (dx.abs() > worst) worst = dx.abs();
      if (dy.abs() > worst) worst = dy.abs();
      expect(seen[v * 3 + 2], closeTo(depth * 100, 0.01));
    }
    // In pixels. The positions are float32.
    expect(worst, lessThan(0.01));
  }, skip: skip);

  test('the whole head is the default', () {
    final GnmMesh mesh = GnmHeadRig(averageHead()).neutral;
    expect(mesh.positions.length ~/ 3, 17821);
    expect(mesh.triangles.length ~/ 3, 35324);
  }, skip: skip);

  test('merging makes the skin smaller, and it stays the same shape', () {
    final GnmHead head = averageHead();
    final GnmMesh full = GnmHeadRig(
      head,
      parts: const <GnmHeadPart>{GnmHeadPart.skin},
    ).neutral;
    final GnmMesh small = GnmHeadRig(
      head,
      parts: const <GnmHeadPart>{GnmHeadPart.skin},
      mergeCellCm: 0.8,
    ).neutral;
    expect(full.positions.length ~/ 3, 17821);
    // The outer skin: no eyes, teeth, tongue, mouth or socket insides.
    expect(full.triangles.length ~/ 3, 22636);
    expect(small.positions.length ~/ 3, inInclusiveRange(3000, 5500));
    expect(small.triangles.length ~/ 3, lessThan(11000));

    List<double> bounds(Float32List p) {
      final List<double> out = <double>[
        double.infinity, double.infinity, double.infinity, //
        -double.infinity, -double.infinity, -double.infinity,
      ];
      for (int i = 0; i < p.length; i++) {
        final int axis = i % 3;
        if (p[i] < out[axis]) out[axis] = p[i];
        if (p[i] > out[axis + 3]) out[axis + 3] = p[i];
      }
      return out;
    }

    final List<double> a = bounds(full.positions), b = bounds(small.positions);
    for (int i = 0; i < 6; i++) {
      // Within one cell.
      expect(b[i], closeTo(a[i], 1.1));
    }
  }, skip: skip);

  test('every triangle has texture coordinates', () {
    for (final GnmMesh mesh in <GnmMesh>[
      GnmHeadRig.average().neutral,
      GnmHeadRig(averageHead(), mergeCellCm: 0.8).neutral,
      GnmHeadRig(averageHead()).neutral,
    ]) {
      final Float32List uvs = mesh.triangleUvs!;
      expect(uvs.length, mesh.triangles.length * 2);
      expect(uvs.every((double v) => v >= 0 && v <= 1), isTrue);
    }
    // The nose tip is in the middle of GNM's texture, left to right.
    final GnmMesh mesh = GnmHeadRig.average().neutral;
    int nose = 0;
    for (int i = 0; i < mesh.positions.length; i += 3) {
      if (mesh.positions[i + 2] > mesh.positions[nose * 3 + 2]) {
        nose = i ~/ 3;
      }
    }
    final int corner = mesh.triangles.indexOf(nose);
    expect(mesh.triangleUvs![corner * 2], closeTo(0.5, 0.05));
  }, skip: skip);

  test('the parts are the whole head, each once', () {
    final GnmHead head = averageHead();
    int triangles = 0;
    for (final GnmHeadPart part in GnmHeadPart.values) {
      final GnmMesh mesh = GnmHeadRig(head, parts: <GnmHeadPart>{part}).neutral;
      // The head's own vertex numbers.
      expect(mesh.positions.length ~/ 3, 17821);
      expect(mesh.triangles, isNotEmpty);
      triangles += mesh.triangles.length ~/ 3;
      // The average head has the same parts, at the same place.
      if (part != GnmHeadPart.skin) {
        final GnmMesh average = GnmHeadRig.average(part: part).neutral;
        expect(average.triangles.length, mesh.triangles.length);
        final int first = mesh.triangles[0] * 3;
        final int same = average.triangles[0] * 3;
        for (int axis = 0; axis < 3; axis++) {
          expect(
            average.positions[same + axis],
            closeTo(mesh.positions[first + axis], 0.02),
          );
        }
      }
    }
    expect(triangles, 35324);
  }, skip: skip);

  test('an open jaw moves the lower teeth and tongue, not the upper', () {
    final GnmHeadExpressions expressions = GnmHeadExpressions.parse(
      ByteData.sublistView(modelFile.readAsBytesSync()),
    );
    final List<double> open = <double>[
      for (int e = 0; e < 68; e++) gnmExpressionNames[e] == 'jaw_drop' ? 1 : 0,
    ];
    double moved(GnmHeadPart part) {
      final GnmHeadRig mesh = GnmHeadRig(
        averageHead(),
        expressions: expressions,
        parts: <GnmHeadPart>{part},
      );
      final Float32List still = mesh.neutral.positions;
      final Float32List shaped = mesh.shapeBy(open);
      double most = 0;
      for (final int vertex in mesh.neutral.triangles) {
        final double down = still[vertex * 3 + 1] - shaped[vertex * 3 + 1];
        if (down > most) most = down;
      }
      return most;
    }

    // Centimeters.
    expect(moved(GnmHeadPart.lowerTeeth), greaterThan(1));
    expect(moved(GnmHeadPart.tongue), greaterThan(0.5));
    expect(moved(GnmHeadPart.upperTeeth), lessThan(0.05));
  }, skip: skip);

  test('a gaze to the left turns the front of the eyeball left', () {
    final GnmHeadRig mesh = GnmHeadRig(
      averageHead(),
      expressions: GnmHeadExpressions.parse(
        ByteData.sublistView(modelFile.readAsBytesSync()),
      ),
      parts: const <GnmHeadPart>{GnmHeadPart.leftEye},
    );
    final Float32List still = mesh.neutral.positions;
    final Float32List turned = mesh.shapeBy(
      List<double>.filled(68, 0),
      leftEye: const GnmEyeGaze(0.3, 0),
    );
    // The point of the eyeball nearest the camera, and the farthest.
    int front = mesh.neutral.triangles.first;
    int back = front;
    for (final int vertex in mesh.neutral.triangles) {
      if (still[vertex * 3 + 2] > still[front * 3 + 2]) front = vertex;
      if (still[vertex * 3 + 2] < still[back * 3 + 2]) back = vertex;
    }
    // Centimeters. The person's left is +x.
    expect(turned[front * 3], greaterThan(still[front * 3] + 0.2));
    expect(turned[back * 3], lessThan(still[back * 3] - 0.2));
    expect(turned[front * 3 + 1], closeTo(still[front * 3 + 1], 0.05));
    // The left eye is on the person's left.
    expect(still[front * 3], greaterThan(0));
    // The built-in eyeball turns the same way.
    final GnmHeadRig built = GnmHeadRig.average(part: GnmHeadPart.leftEye);
    final Float32List builtTurned = built.shapeBy(
      List<double>.filled(68, 0),
      leftEye: const GnmEyeGaze(0.3, 0),
    );
    int builtFront = 0;
    final Float32List builtStill = built.neutral.positions;
    for (int v = 0; v < builtStill.length ~/ 3; v++) {
      if (builtStill[v * 3 + 2] > builtStill[builtFront * 3 + 2]) {
        builtFront = v;
      }
    }
    expect(builtStill[builtFront * 3], greaterThan(0));
    expect(
      builtTurned[builtFront * 3],
      greaterThan(builtStill[builtFront * 3] + 0.2),
    );
  }, skip: skip);

  test('an open jaw lowers the chin and leaves the skull', () {
    final ByteData data = ByteData.sublistView(modelFile.readAsBytesSync());
    final GnmHeadExpressions expressions = GnmHeadExpressions.parse(data);
    expect(expressions.count, 68);
    final GnmHeadRig mesh = GnmHeadRig(
      averageHead(),
      expressions: expressions,
      parts: const <GnmHeadPart>{GnmHeadPart.skin},
      mergeCellCm: 0.8,
    );
    expect(mesh.hasExpressions, isTrue);
    // jaw_drop is the 25th OpenXR expression.
    final Float32List open = mesh.shapeBy(<double>[
      for (int e = 0; e < 68; e++) e == 24 ? 1.0 : 0.0,
    ]);
    final Float32List still = mesh.neutral.positions;
    expect(open.length, still.length);
    // The chin is the lowest point at the front of the face above the
    // neck, the crown the highest point. Centimeters, y up.
    int chin = 0, crown = 0;
    for (int i = 0; i < still.length; i += 3) {
      if (still[i + 1] > still[crown + 1]) {
        crown = i;
      }
      if (still[i + 2] > 3 &&
          still[i].abs() < 1 &&
          (still[chin + 2] <= 3 || still[i + 1] < still[chin + 1])) {
        chin = i;
      }
    }
    expect(open[chin + 1], lessThan(still[chin + 1] - 1));
    expect(open[crown + 1], closeTo(still[crown + 1], 0.01));
  }, skip: skip);

  test('a shape is written into the list given, and the still head kept', () {
    final GnmHeadRig rig = GnmHeadRig.average();
    final Float32List before = Float32List.fromList(rig.neutral.positions);
    final Float32List buffer = Float32List(before.length);
    final List<double> open = <double>[
      for (int e = 0; e < 68; e++) gnmExpressionNames[e] == 'jaw_drop' ? 1 : 0,
    ];
    expect(identical(rig.shapeBy(open, into: buffer), buffer), isTrue);
    expect(rig.neutral.positions, before);
    expect(buffer, isNot(before));
    // A second shape starts from the still head again, not from the first.
    rig.shapeBy(List<double>.filled(68, 0), into: buffer);
    expect(buffer, before);
    expect(
      () => rig.shapeBy(open, into: rig.neutral.positions),
      throwsArgumentError,
    );
  });

  test('the built-in head opens its jaw like the fitted one', () {
    final List<double> open = <double>[
      for (int e = 0; e < 68; e++) gnmExpressionNames[e] == 'jaw_drop' ? 1 : 0,
    ];
    final GnmHeadExpressions expressions = GnmHeadExpressions.parse(
      ByteData.sublistView(modelFile.readAsBytesSync()),
    );
    for (final GnmHeadPart part in <GnmHeadPart>[
      GnmHeadPart.lowerTeeth,
      GnmHeadPart.tongue,
    ]) {
      final GnmHeadRig built = GnmHeadRig.average(part: part);
      final GnmHeadRig fitted = GnmHeadRig(
        averageHead(),
        expressions: expressions,
        parts: <GnmHeadPart>{part},
      );
      final Float32List a = built.shapeBy(open);
      final Float32List b = fitted.shapeBy(open);
      // The same triangles in the same order, so corner for corner.
      double worst = 0;
      for (int i = 0; i < built.neutral.triangles.length; i++) {
        final int va = built.neutral.triangles[i] * 3;
        final int vb = fitted.neutral.triangles[i] * 3;
        for (int axis = 0; axis < 3; axis++) {
          final double d = (a[va + axis] - b[vb + axis]).abs();
          if (d > worst) worst = d;
        }
      }
      // Centimeters: rounding of positions and of 8-bit shifts.
      expect(worst, lessThan(0.05), reason: '$part');
    }
  }, skip: skip);
}
