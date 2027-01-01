import 'package:meta/meta.dart';
import 'dart:math' as math;
import 'dart:typed_data';

import 'dense_landmarks.dart';
import 'expression_map.dart';
import 'head_fit.dart';
import 'head_mesh.dart';
import 'head_tracker.dart';

/// The tongue and jaw of one picture, as strengths of GNM's expressions.
@experimental
class GnmTongueFit {
  GnmTongueFit._(this._values, this.pose, this.error);

  /// The expressions [fitGnmTongue] solves for.
  static const List<String> names = <String>[
    'jaw_drop',
    'tongue_out',
    'tongue_left',
    'tongue_right',
    'tongue_up',
    'tongue_down',
  ];

  /// Where each of [names] is in `gnmExpressionNames`.
  static final List<int> indices = <int>[
    for (final String name in names) gnmExpressionNames.indexOf(name),
  ];

  final Float64List _values;

  /// The head's pose the fit was made in.
  final GnmHeadPose pose;

  /// Mean distance in pixels between the landmarks of the tongue and lower
  /// teeth and where the fitted head puts them.
  final double error;

  /// How far the jaw is open, from 0 to 1.
  double get jawDrop => _values[0];

  /// How far the tongue is out, from 0 to 1.
  double get out => _values[1];

  /// How far the tongue is to the person's left, from 0 to 1.
  double get left => _values[2];

  /// How far the tongue is to the person's right, from 0 to 1.
  double get right => _values[3];

  /// How far the tongue is raised, from 0 to 1.
  double get up => _values[4];

  /// How far the tongue is lowered, from 0 to 1.
  double get down => _values[5];

  /// Writes the tongue's five strengths into [weights], the 68 of
  /// `gnmExpressionWeights`, for `GnmHeadRig.shapeBy`. With [jaw] the jaw's
  /// too, in place of what the blendshapes gave.
  void writeInto(List<double> weights, {bool jaw = false}) {
    for (int i = jaw ? 0 : 1; i < _values.length; i++) {
      weights[indices[i]] = _values[i];
    }
  }
}

/// Finds how far the tongue is out, and which way, from GNM's landmarks.
///
/// MediaPipe's blendshapes say nothing about the tongue. GNM's landmarks
/// do: 66 of the 729 are on it. This moves [head]'s tongue and jaw with
/// GNM's own expressions until those landmarks and the ones on the lower
/// teeth are where [dense] has them in a picture of [width] by [height]
/// pixels.
///
/// [pose] is the head's pose in that picture. Without it the pose is
/// solved here from the landmarks that an open jaw does not move. Returns
/// null when the head could not be placed.
///
/// What to expect of it:
///
/// * The landmark model guesses where a tongue inside a closed mouth is,
///   and is as sure of that guess as of a tongue it sees. A result near
///   zero means the tongue is not out, not that it was seen.
/// * One picture has no depth. Straight at the camera, a tongue pushed
///   forward and a tongue pointed down look alike, so [GnmTongueFit.out] and
///   [GnmTongueFit.down] are less sure each alone than together.
/// * It needs the landmark model run on the frame, with
///   [GnmLandmarker.detectIn] or [GnmLandmarker.detect], which costs
///   far more than this fit.
@experimental
GnmTongueFit? fitGnmTongue(
  GnmHead head,
  GnmHeadExpressions expressions,
  GnmLandmarks dense, {
  required int width,
  required int height,
  GnmHeadPose? pose,
}) {
  final Uint8List? parts = head.vertexParts;
  if (parts == null) {
    throw ArgumentError.value(head, 'head', 'has no vertexParts');
  }
  if (GnmTongueFit.indices.any((int e) => e < 0 || e >= expressions.count)) {
    return null;
  }
  final GnmHeadPose? placed =
      pose ?? _stillPose(head, expressions, dense, width, height);
  if (placed == null) {
    return null;
  }

  // The landmarks on the tongue and the lower teeth. The teeth say how far
  // the jaw is open, which moves the tongue too.
  final List<int> landmarks = <int>[];
  for (int i = 0; i < gnmLandmarkVertices.length && i < dense.count; i++) {
    final int part = parts[gnmLandmarkVertices[i]];
    if (part == GnmHeadPart.tongue.index ||
        part == GnmHeadPart.lowerTeeth.index) {
      landmarks.add(i);
    }
  }
  final int n = landmarks.length;
  const int k = 6;
  final List<int> which = GnmTongueFit.indices;
  if (n < k) {
    return null;
  }

  // Where each landmark is at rest, and how each expression moves it, in
  // the head's own meters.
  final int vertexCount = expressions.vertexCount;
  final Float64List rest = Float64List(n * 3);
  final Float64List moves = Float64List(n * k * 3);
  for (int i = 0; i < n; i++) {
    final int vertex = gnmLandmarkVertices[landmarks[i]];
    for (int axis = 0; axis < 3; axis++) {
      rest[i * 3 + axis] = head.vertices[vertex * 3 + axis];
      for (int j = 0; j < k; j++) {
        moves[(i * k + j) * 3 + axis] =
            expressions.scale[which[j]] *
            expressions.offsets[(which[j] * vertexCount + vertex) * 3 + axis];
      }
    }
  }

  final Float64List r = placed.rotation, t = placed.translation;
  final double focal = placed.focal;
  final double cx = width / 2, cy = height / 2;
  final Float64List w = Float64List(k);
  final Float64List h = Float64List(k * k);
  final Float64List g = Float64List(k);
  final Float64List jx = Float64List(k), jy = Float64List(k);
  // Far-off landmarks count for less, at this many pixels.
  final double robust = math.max(3, dense.cropSide * 0.02);
  double error = double.infinity;

  double pass({required bool build}) {
    if (build) {
      h.fillRange(0, h.length, 0);
      g.fillRange(0, k, 0);
    }
    double sum = 0;
    for (int i = 0; i < n; i++) {
      double sx = rest[i * 3], sy = rest[i * 3 + 1], sz = rest[i * 3 + 2];
      for (int j = 0; j < k; j++) {
        final int at = (i * k + j) * 3;
        sx += w[j] * moves[at];
        sy += w[j] * moves[at + 1];
        sz += w[j] * moves[at + 2];
      }
      final double x = r[0] * sx + r[1] * sy + r[2] * sz + t[0];
      final double y = r[3] * sx + r[4] * sy + r[5] * sz + t[1];
      final double z = r[6] * sx + r[7] * sy + r[8] * sz + t[2];
      final double dx = focal * x / z + cx - dense.points[landmarks[i] * 2];
      final double dy = focal * y / z + cy - dense.points[landmarks[i] * 2 + 1];
      final double distance = math.sqrt(dx * dx + dy * dy);
      sum += distance;
      if (!build) {
        continue;
      }
      final double scaled = distance / robust;
      final double weight = 1 / (1 + scaled * scaled);
      for (int j = 0; j < k; j++) {
        final int at = (i * k + j) * 3;
        final double mx =
            r[0] * moves[at] + r[1] * moves[at + 1] + r[2] * moves[at + 2];
        final double my =
            r[3] * moves[at] + r[4] * moves[at + 1] + r[5] * moves[at + 2];
        final double mz =
            r[6] * moves[at] + r[7] * moves[at + 1] + r[8] * moves[at + 2];
        jx[j] = focal * (mx * z - x * mz) / (z * z);
        jy[j] = focal * (my * z - y * mz) / (z * z);
      }
      for (int a = 0; a < k; a++) {
        g[a] -= weight * (jx[a] * dx + jy[a] * dy);
        for (int b = 0; b < k; b++) {
          h[a * k + b] += weight * (jx[a] * jx[b] + jy[a] * jy[b]);
        }
      }
    }
    return sum / n;
  }

  final Float64List system = Float64List(k * k);
  final Float64List step = Float64List(k);
  final List<bool> held = List<bool>.filled(k, false);
  for (int iteration = 0; iteration < 12; iteration++) {
    error = pass(build: true);
    // A strength stays within 0 to 1. One that is at an end and pushed
    // further out is held there while the others are solved.
    for (int a = 0; a < k; a++) {
      held[a] = (w[a] <= 0 && g[a] < 0) || (w[a] >= 1 && g[a] > 0);
    }
    double largest = 0;
    for (int a = 0; a < k; a++) {
      largest = math.max(largest, h[a * k + a]);
    }
    for (int a = 0; a < k; a++) {
      for (int b = 0; b < k; b++) {
        system[a * k + b] = held[a] || held[b]
            ? (a == b ? 1 : 0)
            : h[a * k + b];
      }
      // A little damping, which also keeps a strength the picture says
      // nothing about where it is.
      system[a * k + a] += largest * 1e-4 + 1e-9;
      step[a] = held[a] ? 0 : g[a];
    }
    if (!_solve(system, step, k)) {
      break;
    }
    double moved = 0;
    for (int a = 0; a < k; a++) {
      final double next = (w[a] + step[a]).clamp(0.0, 1.0);
      moved = math.max(moved, (next - w[a]).abs());
      w[a] = next;
    }
    if (moved < 1e-4) {
      break;
    }
  }
  error = pass(build: false);
  // A landmark at the camera or a pose that is not a number ends here.
  if (!error.isFinite || w.any((double value) => !value.isFinite)) {
    return null;
  }
  return GnmTongueFit._(w, placed, error);
}

/// The head's pose from the landmarks that stay where they are when the
/// jaw opens. The landmarks [GnmHead.landmark] names turn with the head
/// alone, but an open jaw still pulls the skin under some of them, by
/// enough to tilt the pose and with it the tongue.
GnmHeadPose? _stillPose(
  GnmHead head,
  GnmHeadExpressions expressions,
  GnmLandmarks dense,
  int width,
  int height,
) {
  final int jaw = GnmTongueFit.indices[0];
  final int vertexCount = expressions.vertexCount;
  // A tenth of a millimeter, in steps of the jaw's expression.
  final double still = 0.0001 / expressions.scale[jaw];
  final List<int> kept = <int>[];
  for (int i = 0; i < head.landmark.length; i++) {
    final int at = (jaw * vertexCount + head.landmarkVertex[i]) * 3;
    if (expressions.offsets[at].abs() <= still &&
        expressions.offsets[at + 1].abs() <= still &&
        expressions.offsets[at + 2].abs() <= still) {
      kept.add(i);
    }
  }
  if (kept.length < 12) {
    return null;
  }
  final int n = kept.length;
  final Float64List model = Float64List(n * 3);
  final Float64List image = Float64List(n * 2);
  for (int i = 0; i < n; i++) {
    final int vertex = head.landmarkVertex[kept[i]] * 3;
    model[i * 3] = head.vertices[vertex];
    model[i * 3 + 1] = head.vertices[vertex + 1];
    model[i * 3 + 2] = head.vertices[vertex + 2];
    image[i * 2] = dense.points[head.landmark[kept[i]] * 2];
    image[i * 2 + 1] = dense.points[head.landmark[kept[i]] * 2 + 1];
  }
  final GnmHeadPose pose = solveHeadPose(
    model,
    image,
    width: width,
    height: height,
    steps: 25,
    robustPixels: math.max(4, dense.cropSide * 0.02),
  );
  return pose.error.isFinite ? pose : null;
}

/// Solves the [n] by [n] system [a] x = [b] in place, leaving x in [b].
bool _solve(Float64List a, Float64List b, int n) {
  for (int column = 0; column < n; column++) {
    int pivot = column;
    for (int row = column + 1; row < n; row++) {
      if (a[row * n + column].abs() > a[pivot * n + column].abs()) {
        pivot = row;
      }
    }
    if (a[pivot * n + column].abs() < 1e-18) {
      return false;
    }
    if (pivot != column) {
      for (int j = 0; j < n; j++) {
        final double swap = a[column * n + j];
        a[column * n + j] = a[pivot * n + j];
        a[pivot * n + j] = swap;
      }
      final double swap = b[column];
      b[column] = b[pivot];
      b[pivot] = swap;
    }
    for (int row = column + 1; row < n; row++) {
      final double factor = a[row * n + column] / a[column * n + column];
      if (factor == 0) {
        continue;
      }
      for (int j = column; j < n; j++) {
        a[row * n + j] -= factor * a[column * n + j];
      }
      b[row] -= factor * b[column];
    }
  }
  for (int row = n - 1; row >= 0; row--) {
    double value = b[row];
    for (int j = row + 1; j < n; j++) {
      value -= a[row * n + j] * b[j];
    }
    b[row] = value / a[row * n + row];
  }
  return true;
}
