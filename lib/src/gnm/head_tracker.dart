import 'package:meta/meta.dart';
import 'dart:math' as math;
import 'dart:typed_data';

import 'dense_landmarks.dart';
import 'expression_map.dart';
import 'head_fit.dart';

/// Where a head is in a camera picture: a point `p` of the head, in meters,
/// is at `rotation * p + translation` in front of the camera, with x to the
/// right of the picture, y down and z away from the camera.
@experimental
class GnmHeadPose {
  /// Creates a pose.
  GnmHeadPose(this.rotation, this.translation, this.focal, this.error);

  /// Row-major 3x3.
  final Float64List rotation;

  /// Where the head's origin is in front of the camera, in meters.
  final Float64List translation;

  /// The camera's focal length in pixels of the picture.
  final double focal;

  /// Typical distance in pixels between the picture's points and the head's.
  final double error;
}

/// Finds a head's pose from points on it and where they are in a picture:
/// damped Gauss-Newton on a rotation and a shift, with far-off points
/// counting for less. [model] is x, y, z per point, [image] x, y in pixels.
/// Starts from [start], or from a head facing the camera.
GnmHeadPose solveHeadPose(
  Float64List model,
  Float64List image, {
  required int width,
  required int height,
  GnmHeadPose? start,
  int steps = 12,
  double robustPixels = 4,
}) {
  final int n = image.length ~/ 2;
  // The camera the fit assumed: GNM's default.
  final double focal = math.max(width, height).toDouble();
  final double cx = width / 2, cy = height / 2;
  final Float64List r;
  final Float64List t;
  if (start != null) {
    r = Float64List.fromList(start.rotation);
    t = Float64List.fromList(start.translation);
  } else {
    // Facing the camera, as far away as its size in the picture says.
    final Float64List low = Float64List(5)..fillRange(0, 5, double.infinity);
    final Float64List high = Float64List(5)
      ..fillRange(0, 5, double.negativeInfinity);
    final Float64List mean = Float64List(5);
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < 5; j++) {
        final double v = j < 3 ? model[i * 3 + j] : image[i * 2 + j - 3];
        low[j] = math.min(low[j], v);
        high[j] = math.max(high[j], v);
        mean[j] += v / n;
      }
    }
    final double extent = math.max(
      high[0] - low[0],
      math.max(high[1] - low[1], high[2] - low[2]),
    );
    final double span = math.max(high[3] - low[3], high[4] - low[4]);
    final double depth = focal * extent / math.max(span, 1);
    r = Float64List.fromList(<double>[1, 0, 0, 0, -1, 0, 0, 0, -1]);
    t = Float64List.fromList(<double>[
      (mean[3] - cx) / focal * depth - mean[0],
      (mean[4] - cy) / focal * depth + mean[1],
      depth + mean[2],
    ]);
  }

  final Float64List h = Float64List(36);
  final Float64List g = Float64List(6);
  final Float64List j0 = Float64List(6);
  final Float64List j1 = Float64List(6);
  double error = double.infinity;
  for (int step = 0; step <= steps; step++) {
    h.fillRange(0, 36, 0);
    g.fillRange(0, 6, 0);
    double weightSum = 0, errorSum = 0;
    for (int i = 0; i < n; i++) {
      final double sx = model[i * 3], sy = model[i * 3 + 1];
      final double sz = model[i * 3 + 2];
      final double rx = r[0] * sx + r[1] * sy + r[2] * sz;
      final double ry = r[3] * sx + r[4] * sy + r[5] * sz;
      final double rz = r[6] * sx + r[7] * sy + r[8] * sz;
      final double x = rx + t[0], y = ry + t[1], z = rz + t[2];
      if (z < 1e-3) {
        continue;
      }
      final double dx = focal * x / z + cx - image[i * 2];
      final double dy = focal * y / z + cy - image[i * 2 + 1];
      final double distance = math.sqrt(dx * dx + dy * dy);
      // Cauchy: a point `robustPixels` off counts half.
      final double scaled = distance / robustPixels;
      final double w = 1 / (1 + scaled * scaled);
      weightSum += w;
      errorSum += w * distance;
      final double a = focal / z;
      final double bx = -focal * x / (z * z);
      final double by = -focal * y / (z * z);
      // A small turn `w` moves the point by `w x r`.
      j0[0] = bx * ry;
      j0[1] = a * rz - bx * rx;
      j0[2] = -a * ry;
      j0[3] = a;
      j0[4] = 0;
      j0[5] = bx;
      j1[0] = -a * rz + by * ry;
      j1[1] = -by * rx;
      j1[2] = a * rx;
      j1[3] = 0;
      j1[4] = a;
      j1[5] = by;
      for (int p = 0; p < 6; p++) {
        g[p] -= w * (j0[p] * dx + j1[p] * dy);
        for (int q = p; q < 6; q++) {
          h[p * 6 + q] += w * (j0[p] * j0[q] + j1[p] * j1[q]);
        }
      }
    }
    error = weightSum > 0 ? errorSum / weightSum : double.infinity;
    if (step == steps || !_solve6(h, g)) {
      break;
    }
    final Float64List turn = _rodrigues(g[0], g[1], g[2]);
    final Float64List turned = Float64List(9);
    for (int p = 0; p < 3; p++) {
      for (int q = 0; q < 3; q++) {
        turned[p * 3 + q] =
            turn[p * 3] * r[q] +
            turn[p * 3 + 1] * r[3 + q] +
            turn[p * 3 + 2] * r[6 + q];
      }
    }
    r.setAll(0, turned);
    t[0] += g[3];
    t[1] += g[4];
    t[2] += g[5];
  }
  return GnmHeadPose(r, t, focal, error);
}

/// Follows a fitted head through the camera's frames, using the face mesh
/// points the tracker already makes for every frame.
///
/// Those points are not GNM's, so [calibrate] first learns which place on
/// this head each of them is, from one frame where GNM's own landmarks say
/// exactly where the head is. After that [track] needs only the mesh points.
///
/// The mesh points must be of the picture as [gnmUprightImage] gives it, so
/// from a face mesh run without `mirrorHorizontal`.
@experimental
class GnmHeadTracker {
  /// Creates a tracker for [head]. Call [calibrate] before [track].
  GnmHeadTracker(this.head);

  /// The head being tracked.
  final GnmHead head;

  /// x, y, z on the head for each mesh point used, and which point it is.
  Float64List? _anchors;
  Int32List? _meshIndex;
  GnmHeadPose? _last;

  /// Whether [calibrate] has succeeded.
  bool get isCalibrated => _anchors != null;

  /// How many of MediaPipe's points are on the face itself, not the irises.
  static const int _meshPoints = 468;

  /// Learns the mesh points' places on the head. [dense] are GNM's landmarks
  /// in a picture, [mesh] the face mesh points of the same picture as x, y
  /// in pixels. Returns false when the head could not be placed.
  bool calibrate(
    GnmLandmarks dense,
    Float32List mesh, {
    required int width,
    required int height,
  }) {
    final int n = head.landmark.length;
    final Float64List model = Float64List(n * 3);
    final Float64List image = Float64List(n * 2);
    for (int i = 0; i < n; i++) {
      final int vertex = head.landmarkVertex[i] * 3;
      model[i * 3] = head.vertices[vertex];
      model[i * 3 + 1] = head.vertices[vertex + 1];
      model[i * 3 + 2] = head.vertices[vertex + 2];
      image[i * 2] = dense.points[head.landmark[i] * 2];
      image[i * 2 + 1] = dense.points[head.landmark[i] * 2 + 1];
    }
    final double unit = _unit(width, height);
    final GnmHeadPose pose = solveHeadPose(
      model,
      image,
      width: width,
      height: height,
      steps: 25,
      robustPixels: 4 * unit,
    );
    if (!(pose.error < 6 * unit)) {
      return false;
    }

    // Each mesh point is the head vertex drawn nearest to it, and among
    // those about as near, the one closest to the camera: the far side of
    // the head and the inside of the mouth project there too.
    final int vertexCount = head.vertices.length ~/ 3;
    final Float32List px = Float32List(vertexCount);
    final Float32List py = Float32List(vertexCount);
    final Float32List pz = Float32List(vertexCount);
    final Float64List r = pose.rotation, t = pose.translation;
    for (int v = 0; v < vertexCount; v++) {
      final double x = head.vertices[v * 3], y = head.vertices[v * 3 + 1];
      final double z = head.vertices[v * 3 + 2];
      final double depth = r[6] * x + r[7] * y + r[8] * z + t[2];
      pz[v] = depth;
      px[v] =
          pose.focal * (r[0] * x + r[1] * y + r[2] * z + t[0]) / depth +
          width / 2;
      py[v] =
          pose.focal * (r[3] * x + r[4] * y + r[5] * z + t[1]) / depth +
          height / 2;
    }
    final List<int> points = <int>[];
    final List<int> vertices = <int>[];
    for (int m = 0; m < _meshPoints && m * 2 + 1 < mesh.length; m++) {
      final double mx = mesh[m * 2], my = mesh[m * 2 + 1];
      double nearest = double.infinity;
      for (int v = 0; v < vertexCount; v++) {
        final double dx = px[v] - mx, dy = py[v] - my;
        final double d = dx * dx + dy * dy;
        if (d < nearest) {
          nearest = d;
        }
      }
      final double reach = math.max(nearest * 2.25, 4 * unit * unit);
      int best = -1;
      for (int v = 0; v < vertexCount; v++) {
        final double dx = px[v] - mx, dy = py[v] - my;
        if (dx * dx + dy * dy <= reach && (best < 0 || pz[v] < pz[best])) {
          best = v;
        }
      }
      // A mesh point off the head's outline has nothing under it.
      if (best >= 0 && nearest < 36 * unit * unit) {
        points.add(m);
        vertices.add(best);
      }
    }

    // Keep the upper face. The jaw and lips move with every word, and the
    // head should not follow them. The nose tip is the vertex nearest the
    // camera's side of the head: the face looks along +z.
    double noseY = 0, noseZ = double.negativeInfinity;
    for (final int v in vertices) {
      if (head.vertices[v * 3 + 2] > noseZ) {
        noseZ = head.vertices[v * 3 + 2];
        noseY = head.vertices[v * 3 + 1];
      }
    }
    final List<int> kept = <int>[
      for (int i = 0; i < vertices.length; i++)
        if (head.vertices[vertices[i] * 3 + 1] > noseY - 0.012) i,
    ];
    if (kept.length < 40) {
      return false;
    }
    final Float64List anchors = Float64List(kept.length * 3);
    final Int32List meshIndex = Int32List(kept.length);
    for (int i = 0; i < kept.length; i++) {
      final int v = vertices[kept[i]] * 3;
      anchors[i * 3] = head.vertices[v];
      anchors[i * 3 + 1] = head.vertices[v + 1];
      anchors[i * 3 + 2] = head.vertices[v + 2];
      meshIndex[i] = points[kept[i]];
    }
    _anchors = anchors;
    _meshIndex = meshIndex;
    _last = pose;
    return true;
  }

  /// Where the head is in a frame whose face mesh points are [mesh], x, y in
  /// pixels. Null before [calibrate], or when the head cannot be placed.
  GnmHeadPose? track(
    Float32List mesh, {
    required int width,
    required int height,
  }) {
    final Float64List? anchors = _anchors;
    final Int32List? meshIndex = _meshIndex;
    if (anchors == null || meshIndex == null) {
      return null;
    }
    if (meshIndex.isNotEmpty && mesh.length < meshIndex.last * 2 + 2) {
      throw ArgumentError.value(
        mesh,
        'mesh',
        'has fewer points than calibrate saw',
      );
    }
    final double unit = _unit(width, height);
    final Float64List image = Float64List(meshIndex.length * 2);
    for (int i = 0; i < meshIndex.length; i++) {
      image[i * 2] = mesh[meshIndex[i] * 2];
      image[i * 2 + 1] = mesh[meshIndex[i] * 2 + 1];
    }
    GnmHeadPose pose = solveHeadPose(
      anchors,
      image,
      width: width,
      height: height,
      start: _last,
      steps: 4,
      robustPixels: 4 * unit,
    );
    if (!(pose.error < 15 * unit)) {
      // Lost it, as after the face left the picture. Start over.
      pose = solveHeadPose(
        anchors,
        image,
        width: width,
        height: height,
        steps: 20,
        robustPixels: 4 * unit,
      );
    }
    if (!(pose.error < 15 * unit)) {
      _last = null;
      return null;
    }
    _last = pose;
    return pose;
  }

  /// Forgets the last pose, as when the face leaves the picture.
  void lost() => _last = null;

  /// How large this picture is next to one 720 pixels on its long side,
  /// which the distances above were chosen on. A face fills a larger
  /// picture with more pixels, and the same miss is then more of them.
  static double _unit(int width, int height) => math.max(width, height) / 720;
}

/// Solves the symmetric system `h x = g` in place in [g], with a little
/// damping. [h] holds its upper triangle. False when it cannot be solved.
bool _solve6(Float64List h, Float64List g) {
  for (int p = 0; p < 6; p++) {
    h[p * 7] *= 1 + 1e-3;
    for (int q = 0; q < p; q++) {
      h[p * 6 + q] = h[q * 6 + p];
    }
  }
  for (int j = 0; j < 6; j++) {
    double diagonal = h[j * 7];
    for (int k = 0; k < j; k++) {
      diagonal -= h[j * 6 + k] * h[j * 6 + k];
    }
    if (!(diagonal > 0)) {
      return false;
    }
    diagonal = math.sqrt(diagonal);
    h[j * 7] = diagonal;
    for (int i = j + 1; i < 6; i++) {
      double v = h[i * 6 + j];
      for (int k = 0; k < j; k++) {
        v -= h[i * 6 + k] * h[j * 6 + k];
      }
      h[i * 6 + j] = v / diagonal;
    }
  }
  for (int i = 0; i < 6; i++) {
    double v = g[i];
    for (int k = 0; k < i; k++) {
      v -= h[i * 6 + k] * g[k];
    }
    g[i] = v / h[i * 7];
  }
  for (int i = 5; i >= 0; i--) {
    double v = g[i];
    for (int k = i + 1; k < 6; k++) {
      v -= h[k * 6 + i] * g[k];
    }
    g[i] = v / h[i * 7];
  }
  return true;
}

/// The rotation matrix of an axis-angle vector.
Float64List _rodrigues(double x, double y, double z) {
  final double angle = math.sqrt(x * x + y * y + z * z);
  if (angle < 1e-12) {
    return Float64List.fromList(<double>[1, 0, 0, 0, 1, 0, 0, 0, 1]);
  }
  final double kx = x / angle, ky = y / angle, kz = z / angle;
  final double s = math.sin(angle), c = 1 - math.cos(angle);
  return Float64List.fromList(<double>[
    1 + c * (-ky * ky - kz * kz),
    -s * kz + c * kx * ky,
    s * ky + c * kx * kz,
    s * kz + c * kx * ky,
    1 + c * (-kx * kx - kz * kz),
    -s * kx + c * ky * kz,
    -s * ky + c * kx * kz,
    s * kx + c * ky * kz,
    1 + c * (-kx * kx - ky * ky),
  ]);
}

/// The square of a picture that holds the head whose face mesh points are
/// [mesh], x, y in pixels. It is what [GnmLandmarker.detectIn] takes, so
/// that a face the face mesh has already found is not searched for again by
/// [GnmLandmarker.detect].
///
/// The face mesh covers the face and GNM's landmarks the whole head, so the
/// square is the box of the mesh points made larger and moved down a
/// little. It is less exact than [gnmHeadRegion]. One of
/// [GnmLandmarker.detectIn]'s `refinements` makes up for that. Null when
/// [mesh] holds no point.
///
/// The points must be of the picture as [gnmUprightImage] gives it, so
/// from a face mesh run without `mirrorHorizontal`.
@experimental
GnmRegion? gnmFaceMeshRegion(Float32List mesh) {
  double left = double.infinity, top = double.infinity;
  double right = double.negativeInfinity, bottom = double.negativeInfinity;
  for (int i = 0; i + 1 < mesh.length; i += 2) {
    final double x = mesh[i], y = mesh[i + 1];
    if (!x.isFinite || !y.isFinite) {
      continue;
    }
    left = math.min(left, x);
    right = math.max(right, x);
    top = math.min(top, y);
    bottom = math.max(bottom, y);
  }
  final double size = math.max(right - left, bottom - top);
  if (!size.isFinite || !(size > 0)) {
    return null;
  }
  final double half = size * _headPerFaceMesh / 2;
  final double x = (left + right) / 2;
  final double y = (top + bottom) / 2 + size * _headBelowFaceMesh;
  return GnmRegion.around(x - half, y - half, x + half, y + half);
}

/// The box of GNM's landmarks against the box of the face mesh points: how
/// many times its size, and how far below its middle, in that size.
const double _headPerFaceMesh = 1.75;
const double _headBelowFaceMesh = 0.05;

/// The square of a [width] by [height] picture that holds [head] at [pose],
/// with the room around it the landmark model wants. It is what
/// [GnmLandmarker.detectIn] takes, so that a head a tracker has already
/// placed costs one run of the model, not the several of
/// [GnmLandmarker.detect].
///
/// The square is [GnmRegion.around] the box of the head's 729 landmarks, which is
/// how the model's own search ends. It may reach outside the picture. For a
/// pose that puts the head behind the camera it is the whole picture.
@experimental
GnmRegion gnmHeadRegion(
  GnmHead head,
  GnmHeadPose pose, {
  required int width,
  required int height,
}) {
  final Float64List r = pose.rotation, t = pose.translation;
  final Float32List v = head.vertices;
  double left = double.infinity, top = double.infinity;
  double right = double.negativeInfinity, bottom = double.negativeInfinity;
  for (final int vertex in gnmLandmarkVertices) {
    final double x = v[vertex * 3], y = v[vertex * 3 + 1];
    final double z = v[vertex * 3 + 2];
    final double depth = r[6] * x + r[7] * y + r[8] * z + t[2];
    if (!(depth > 0)) {
      continue;
    }
    final double px =
        pose.focal * (r[0] * x + r[1] * y + r[2] * z + t[0]) / depth +
        width / 2;
    final double py =
        pose.focal * (r[3] * x + r[4] * y + r[5] * z + t[1]) / depth +
        height / 2;
    left = math.min(left, px);
    right = math.max(right, px);
    top = math.min(top, py);
    bottom = math.max(bottom, py);
  }
  if (!(right - left).isFinite || !(bottom - top).isFinite) {
    return GnmRegion.ofImage(width, height);
  }
  return GnmRegion.around(left, top, right, bottom);
}
