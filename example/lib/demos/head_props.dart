import 'dart:math' as math;
import 'dart:typed_data';

import 'head_painter.dart';

/// Builds a mesh from rings of points joined to each other.
class _Builder {
  final List<double> positions = <double>[];
  final List<int> colors = <int>[];
  final List<int> triangles = <int>[];

  int add(double x, double y, double z, int color) {
    positions.addAll(<double>[x, y, z]);
    colors.add(color);
    return colors.length - 1;
  }

  /// Joins two rings of [count] points that start at [lower] and [upper].
  void join(int lower, int upper, int count, {bool closed = true}) {
    final int last = closed ? count : count - 1;
    for (int s = 0; s < last; s++) {
      final int next = (s + 1) % count;
      triangles.addAll(<int>[lower + s, upper + s, upper + next]);
      triangles.addAll(<int>[lower + s, upper + next, lower + next]);
    }
  }

  DrawMesh build({bool doubleSided = false}) => DrawMesh(
    positions: Float32List.fromList(positions),
    triangles: Uint16List.fromList(triangles),
    colors: Int32List.fromList(colors),
    doubleSided: doubleSided,
  );
}

/// A top hat for the head whose points are [headPositions]: its band sits around the head a few centimeters
/// below the crown, a little wider than the scalp to leave room for hair.
DrawMesh topHat(Float32List headPositions) {
  final Float32List v = headPositions;
  double top = double.negativeInfinity;
  for (int i = 1; i < v.length; i += 3) {
    top = math.max(top, v[i]);
  }
  // The scalp's outline where the band goes.
  final double bandY = top - 4.5;
  double minX = double.infinity, maxX = double.negativeInfinity;
  double minZ = double.infinity, maxZ = double.negativeInfinity;
  for (int i = 0; i < v.length; i += 3) {
    if ((v[i + 1] - bandY).abs() < 1.2) {
      minX = math.min(minX, v[i]);
      maxX = math.max(maxX, v[i]);
      minZ = math.min(minZ, v[i + 2]);
      maxZ = math.max(maxZ, v[i + 2]);
    }
  }
  const double room = 1.1;
  final double centerX = (minX + maxX) / 2, centerZ = (minZ + maxZ) / 2;
  final double radiusX = (maxX - minX) / 2 * room;
  final double radiusZ = (maxZ - minZ) / 2 * room;

  const int segments = 40;
  const double crownHeight = 13;
  const double brimWidth = 5.5;
  const int felt = 0x2b2f3a;
  const int band = 0x9c2f3a;
  final _Builder b = _Builder();

  int ring(double y, double scale, int color) {
    final int first = b.colors.length;
    for (int s = 0; s < segments; s++) {
      final double angle = 2 * math.pi * s / segments;
      b.add(
        centerX + radiusX * scale * math.cos(angle),
        y,
        centerZ + radiusZ * scale * math.sin(angle),
        color,
      );
    }
    return first;
  }

  // The crown's side, with a band around its foot.
  int previous = ring(bandY, 1, band);
  for (int r = 1; r <= 6; r++) {
    final int current = ring(
      bandY + crownHeight * r / 6,
      1,
      r == 1 ? band : felt,
    );
    b.join(previous, current, segments);
    previous = current;
  }
  // Its lid, as rings closing on the middle.
  int lid = ring(bandY + crownHeight, 1, felt);
  for (int r = 1; r <= 3; r++) {
    final int current = ring(bandY + crownHeight, 1 - r / 3.2, felt);
    b.join(lid, current, segments);
    lid = current;
  }
  // The brim, flat.
  final double outer = 1 + brimWidth / math.max(radiusX, radiusZ);
  int brim = ring(bandY, 1, felt);
  for (int r = 1; r <= 4; r++) {
    final int current = ring(bandY, 1 + (outer - 1) * r / 4, felt);
    b.join(brim, current, segments);
    brim = current;
  }
  return b.build(doubleSided: true);
}

/// A pair of glasses on the canonical face: two rims in front of the eyes,
/// a bridge, and temples that run back past the ears, where the head hides
/// them.
DrawMesh roundGlasses() {
  const int frame = 0x1d1d22;
  // From the canonical face model: the eyes are about 3.2 cm either side
  // of the middle, 3 cm above the nose tip, and the rims sit 1 cm in front.
  const double eyeX = 3.2, eyeY = 2.9, rimZ = 6.6;
  const double rimRadiusX = 2.5, rimRadiusY = 2.0, thickness = 0.28;
  const int segments = 28;
  final _Builder b = _Builder();

  // A band of the given half-width around an ellipse, facing the camera.
  void rim(double centerX) {
    final int inner = b.colors.length;
    for (int s = 0; s < segments; s++) {
      final double a = 2 * math.pi * s / segments;
      b.add(
        centerX + (rimRadiusX - thickness) * math.cos(a),
        eyeY + (rimRadiusY - thickness) * math.sin(a),
        rimZ,
        frame,
      );
    }
    final int outer = b.colors.length;
    for (int s = 0; s < segments; s++) {
      final double a = 2 * math.pi * s / segments;
      b.add(
        centerX + (rimRadiusX + thickness) * math.cos(a),
        eyeY + (rimRadiusY + thickness) * math.sin(a),
        rimZ,
        frame,
      );
    }
    b.join(inner, outer, segments);
  }

  // A flat strip between two points, [height] high.
  void strip(List<double> from, List<double> to, double height) {
    final int a = b.add(from[0], from[1] - height, from[2], frame);
    b.add(to[0], to[1] - height, to[2], frame);
    final int c = b.add(from[0], from[1] + height, from[2], frame);
    b.add(to[0], to[1] + height, to[2], frame);
    b.join(a, c, 2, closed: false);
  }

  rim(-eyeX);
  rim(eyeX);
  strip(
    <double>[-eyeX + rimRadiusX, eyeY + 0.4, rimZ],
    <double>[eyeX - rimRadiusX, eyeY + 0.4, rimZ],
    thickness,
  );
  for (final double side in <double>[-1, 1]) {
    final double hinge = side * (eyeX + rimRadiusX + thickness);
    // Out to the temple, then straight back past the ear.
    strip(
      <double>[hinge, eyeY + 0.6, rimZ],
      <double>[side * 7.4, eyeY + 0.6, rimZ - 2.5],
      thickness,
    );
    strip(
      <double>[side * 7.4, eyeY + 0.6, rimZ - 2.5],
      <double>[side * 7.6, eyeY + 0.2, rimZ - 13],
      thickness,
    );
  }
  return b.build(doubleSided: true);
}
