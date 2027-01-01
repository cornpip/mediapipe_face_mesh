import 'package:meta/meta.dart';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

/// GNM's landmarks in one scan photo, as the fit needs them.
@experimental
class GnmPhotoLandmarks {
  /// Creates the landmarks of one scan photo.
  GnmPhotoLandmarks(this.points, this.sigmas, this.width, this.height);

  /// x, y of each of the 729 landmarks, in pixels of the photo.
  final Float32List points;

  /// How unsure the model is of each landmark, in pixels of the photo.
  final Float32List sigmas;

  /// Width of the photo in pixels.
  final int width;

  /// Height of the photo in pixels.
  final int height;
}

/// A head fitted to a scan.
@experimental
class GnmHead {
  /// Creates a fitted head. [fitGnmHead] makes these.
  GnmHead(
    this.identity,
    this.vertices,
    this.joints,
    this.reprojection,
    this.triangles,
    this.landmark,
    this.landmarkVertex, {
    this.triangleUvs,
    this.vertexParts,
  });

  /// GNM's identity numbers.
  final Float64List identity;

  /// x, y, z of every vertex of the head without expression, in meters.
  final Float32List vertices;

  /// x, y, z of the neck, head, left eye and right eye joints.
  final Float32List joints;

  /// Mean distance in pixels between the scan's landmarks and the head's.
  final double reprojection;

  /// Three vertex numbers per triangle of the head's surface.
  final Uint16List triangles;

  /// Texture coordinates in GNM's layout: u, v for each corner of each
  /// triangle, in the order of [triangles], from 0 to 1 with v growing
  /// upward.
  final Float32List? triangleUvs;

  /// Which part of the head each vertex is: the index of a `GnmHeadPart`.
  final Uint8List? vertexParts;

  /// Which of GNM's 729 landmarks sit rigidly on the head, and the vertex
  /// each one is. Enough to find where this head is in a new photo.
  final Int32List landmark;

  /// The vertex each entry of [landmark] is.
  final Int32List landmarkVertex;
}

/// Fits a head on another isolate, so the camera preview keeps running.
/// [model] is the bytes of the file `GnmHeadFiles` names as `fitDataPath`.
@experimental
Future<GnmHead> fitGnmHeadInBackground(
  ByteData model,
  List<GnmPhotoLandmarks> photos,
) => Isolate.run(() => fitGnmHead(GnmFitData.parse(model), photos));

/// The parts of GNM's head model the fit needs, read from the file
/// `GnmHeadFiles` names as `fitDataPath`.
@experimental
class GnmFitData {
  GnmFitData._(
    this.landmark,
    this.landmarkVertex,
    this.triangles,
    this.template,
    this.basis,
    this.identityCount,
    this.expressionCount,
    this.vertices,
    this.joints,
    this.jointIdentity,
    this.identityScale,
    this.identityAll,
    this.triangleUvs,
    this.vertexParts,
  );

  /// Reads the fit data. Throws [FormatException] when [data] is not it.
  factory GnmFitData.parse(ByteData data) {
    checkFitData(data);
    final int n = data.getInt32(8, Endian.little);
    final int identities = data.getInt32(12, Endian.little);
    final int expressions = data.getInt32(16, Endian.little);
    final int vertexCount = data.getInt32(20, Endian.little);
    final int jointCount = data.getInt32(24, Endian.little);
    final int triangleCount = data.getInt32(28, Endian.little);
    int offset = 32;
    Int32List ints(int count) {
      final Int32List out = Int32List(count);
      for (int i = 0; i < count; i++, offset += 4) {
        out[i] = data.getInt32(offset, Endian.little);
      }
      return out;
    }

    Float32List floats(int count) {
      final Float32List out = Float32List(count);
      for (int i = 0; i < count; i++, offset += 4) {
        out[i] = data.getFloat32(offset, Endian.little);
      }
      return out;
    }

    final Int32List landmark = ints(n);
    final Int32List landmarkVertex = ints(n);
    final Float32List template = floats(n * 3);
    final Float32List identity = floats(identities * n * 3);
    final Float32List expression = floats(expressions * n * 3);
    // The file is one block per number. The fit walks it per landmark, so
    // store it that way: basis[(n * 3 + axis) * count + number].
    final int count = identities + expressions;
    final Float64List basis = Float64List(n * 3 * count);
    for (int a = 0; a < identities; a++) {
      for (int i = 0; i < n * 3; i++) {
        basis[i * count + a] = identity[a * n * 3 + i];
      }
    }
    for (int a = 0; a < expressions; a++) {
      for (int i = 0; i < n * 3; i++) {
        basis[i * count + identities + a] = expression[a * n * 3 + i];
      }
    }
    final Float32List vertices = floats(vertexCount * 3);
    final Float32List joints = floats(jointCount * 3);
    final Float32List jointIdentity = floats(identities * jointCount * 3);
    final Float32List identityScale = floats(identities);
    final Int8List identityAll = data.buffer.asInt8List(
      data.offsetInBytes + offset,
      identities * vertexCount * 3,
    );
    offset += identityAll.length;
    final Uint16List triangles = Uint16List(triangleCount * 3);
    for (int i = 0; i < triangles.length; i++, offset += 2) {
      triangles[i] = data.getUint16(offset, Endian.little);
    }
    // Past the OpenXR expressions, which GnmHeadExpressions reads.
    final int openXr = data.getInt32(offset, Endian.little);
    offset += 4 + openXr * 4 + openXr * vertexCount * 3;
    final Float32List triangleUvs = Float32List(triangleCount * 6);
    for (int i = 0; i < triangleUvs.length; i++, offset += 2) {
      triangleUvs[i] = data.getUint16(offset, Endian.little) / 65535;
    }
    final Uint8List vertexParts = Uint8List.fromList(
      data.buffer.asUint8List(data.offsetInBytes + offset, vertexCount),
    );
    return GnmFitData._(
      landmark,
      landmarkVertex,
      triangles,
      template,
      basis,
      identities,
      expressions,
      vertices,
      joints,
      jointIdentity,
      identityScale,
      identityAll,
      triangleUvs,
      vertexParts,
    );
  }

  /// Which of the 729 landmarks the fit uses.
  @internal
  final Int32List landmark;

  /// The head vertex of each of them.
  @internal
  final Int32List landmarkVertex;

  /// Three vertex numbers per triangle of the head's surface.
  @internal
  final Uint16List triangles;

  /// The average head at those landmarks.
  @internal
  final Float32List template;

  /// How each identity number, then each expression number, moves them.
  @internal
  final Float64List basis;

  /// How many identity numbers the model has.
  @internal
  final int identityCount;

  /// How many expression numbers the model has.
  @internal
  final int expressionCount;

  /// x, y, z of every vertex of the average head, in meters.
  @internal
  final Float32List vertices;

  /// x, y, z of the average head's joints.
  @internal
  final Float32List joints;

  /// How each identity number moves each joint.
  @internal
  final Float32List jointIdentity;

  /// How far each identity number usually ranges.
  @internal
  final Float32List identityScale;

  /// How each identity number moves every vertex, quantized.
  @internal
  final Int8List identityAll;

  /// u, v for each corner of each triangle, from 0 to 1 with v growing
  /// upward.
  @internal
  final Float32List triangleUvs;

  /// Which part of the head each vertex is: the index of a `GnmHeadPart`.
  @internal
  final Uint8List vertexParts;

  /// How many of GNM's landmarks the fit uses.
  @internal
  int get landmarkCount => landmark.length;
}

/// Checks that [data] is version 5 of the fit data and as long as its own
/// counts say, and returns where its OpenXR expressions start. Throws
/// [FormatException] otherwise, so that reading it cannot run past its end.
int checkFitData(ByteData data) {
  const FormatException wrong = FormatException(
    'Not version 5 of the GNM fit data.',
  );
  if (data.lengthInBytes < 32 ||
      data.getUint32(0, Endian.little) != 0x464d4e47 ||
      data.getInt32(4, Endian.little) != 5) {
    throw wrong;
  }
  final List<int> counts = <int>[
    for (int i = 8; i < 32; i += 4) data.getInt32(i, Endian.little),
  ];
  // No count is near this in a real file, and it keeps the sums below in
  // range.
  if (counts.any((int c) => c < 0 || c > 1 << 20)) {
    throw wrong;
  }
  final [int n, int identities, int expressions, int v, int joints, int t] =
      counts;
  final int openXr =
      32 +
      n * 8 +
      n * 12 +
      identities * n * 12 +
      expressions * n * 12 +
      v * 12 +
      joints * 12 +
      identities * joints * 12 +
      identities * 4 +
      identities * v * 3 +
      t * 6;
  if (data.lengthInBytes < openXr + 4) {
    throw const FormatException('The GNM fit data is cut short.');
  }
  final int x = data.getInt32(openXr, Endian.little);
  if (x < 0 ||
      x > 1 << 20 ||
      data.lengthInBytes < openXr + 4 + x * 4 + x * v * 3 + t * 12 + v) {
    throw const FormatException('The GNM fit data is cut short.');
  }
  return openXr;
}

/// Fits one head shape to several photos of the same person.
///
/// Per photo it finds where the head is and its expression. The shape is
/// shared. It alternates between the poses and a least squares solve for
/// the shape and expressions. Takes a few seconds: run it off the UI
/// isolate.
@experimental
GnmHead fitGnmHead(GnmFitData model, List<GnmPhotoLandmarks> photos) =>
    fitGnmHeadTuned(model, photos);

/// [fitGnmHead] with its settings open, for the package's own tests.
GnmHead fitGnmHeadTuned(
  GnmFitData model,
  List<GnmPhotoLandmarks> photos, {
  int rounds = 4,
  double identityRidge = 1,
  double expressionRidge = 30,
  void Function(String phase, int milliseconds)? onTiming,
}) {
  if (photos.isEmpty) {
    throw ArgumentError.value(photos, 'photos', 'is empty');
  }
  final Stopwatch watch = Stopwatch()..start();
  int poseTime = 0, gramTime = 0, eliminateTime = 0;
  final int n = model.landmarkCount;
  final int identities = model.identityCount;
  final int expressions = model.expressionCount;
  final int count = identities + expressions;
  final int photoCount = photos.length;

  // What each photo saw, and how much to trust each landmark.
  final List<Float64List> points = <Float64List>[];
  final List<Float64List> roots = <Float64List>[];
  final List<double> allWeights = <double>[];
  for (final GnmPhotoLandmarks photo in photos) {
    final Float64List p = Float64List(n * 2);
    final Float64List w = Float64List(n);
    for (int i = 0; i < n; i++) {
      final int source = model.landmark[i];
      p[i * 2] = photo.points[source * 2];
      p[i * 2 + 1] = photo.points[source * 2 + 1];
      final double sigma = math.max(photo.sigmas[source], 1e-3);
      w[i] = 0.5 / (sigma * sigma);
    }
    points.add(p);
    roots.add(w);
    allWeights.addAll(w);
  }
  allWeights.sort();
  final double median = allWeights.length.isOdd
      ? allWeights[allWeights.length ~/ 2]
      : (allWeights[allWeights.length ~/ 2 - 1] +
                allWeights[allWeights.length ~/ 2]) /
            2;
  for (final Float64List w in roots) {
    for (int i = 0; i < n; i++) {
      w[i] = math.sqrt(w[i] / median);
    }
  }

  // GNM's default camera, and a first guess at where each head is: facing
  // the camera, as far away as its size in the photo says.
  final Float64List identity = Float64List(identities);
  final List<Float64List> expression = <Float64List>[
    for (int k = 0; k < photoCount; k++) Float64List(expressions),
  ];
  final List<Float64List> rotation = <Float64List>[];
  final List<Float64List> translation = <Float64List>[];
  final List<double> focal = <double>[];
  final Float64List low = Float64List(3)..fillRange(0, 3, double.infinity);
  final Float64List high = Float64List(3)
    ..fillRange(0, 3, double.negativeInfinity);
  final Float64List middle = Float64List(3);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < 3; j++) {
      final double v = model.template[i * 3 + j];
      low[j] = math.min(low[j], v);
      high[j] = math.max(high[j], v);
      middle[j] += v / n;
    }
  }
  final double extent = math.max(
    high[0] - low[0],
    math.max(high[1] - low[1], high[2] - low[2]),
  );
  for (int k = 0; k < photoCount; k++) {
    final double f = math.max(photos[k].width, photos[k].height).toDouble();
    focal.add(f);
    final Float64List p = points[k];
    double minX = double.infinity, maxX = -double.infinity;
    double minY = double.infinity, maxY = -double.infinity;
    double meanX = 0, meanY = 0;
    for (int i = 0; i < n; i++) {
      minX = math.min(minX, p[i * 2]);
      maxX = math.max(maxX, p[i * 2]);
      minY = math.min(minY, p[i * 2 + 1]);
      maxY = math.max(maxY, p[i * 2 + 1]);
      meanX += p[i * 2] / n;
      meanY += p[i * 2 + 1] / n;
    }
    final double depth = f * extent / math.max(maxX - minX, maxY - minY);
    // Image y points down and the camera looks at the face.
    rotation.add(Float64List.fromList(<double>[1, 0, 0, 0, -1, 0, 0, 0, -1]));
    translation.add(
      Float64List.fromList(<double>[
        (meanX - photos[k].width / 2) / f * depth - middle[0],
        (meanY - photos[k].height / 2) / f * depth + middle[1],
        depth + middle[2],
      ]),
    );
  }

  final Float64List shape = Float64List(n * 3);
  final Float64List camera = Float64List(n * 3);
  final Float64List residual = Float64List(n * 2);
  final Float64List coefficients = Float64List(count);

  /// The head of photo [k] before it is posed, into [shape].
  void shapeOf(int k) {
    coefficients.setAll(0, identity);
    coefficients.setAll(identities, expression[k]);
    for (int i = 0; i < n * 3; i++) {
      double v = model.template[i];
      final int base = i * count;
      for (int a = 0; a < count; a++) {
        v += coefficients[a] * model.basis[base + a];
      }
      shape[i] = v;
    }
  }

  /// Poses [shape] into [camera] and fills [residual], weighted. Returns the
  /// mean unweighted distance in pixels.
  double project(int k) {
    final Float64List r = rotation[k];
    final Float64List t = translation[k];
    final double f = focal[k];
    final double cx = photos[k].width / 2;
    final double cy = photos[k].height / 2;
    double error = 0;
    for (int i = 0; i < n; i++) {
      final double sx = shape[i * 3], sy = shape[i * 3 + 1];
      final double sz = shape[i * 3 + 2];
      final double x = r[0] * sx + r[1] * sy + r[2] * sz + t[0];
      final double y = r[3] * sx + r[4] * sy + r[5] * sz + t[1];
      final double z = r[6] * sx + r[7] * sy + r[8] * sz + t[2];
      camera[i * 3] = x;
      camera[i * 3 + 1] = y;
      camera[i * 3 + 2] = z;
      final double dx = f * x / z + cx - points[k][i * 2];
      final double dy = f * y / z + cy - points[k][i * 2 + 1];
      error += math.sqrt(dx * dx + dy * dy) / n;
      residual[i * 2] = dx * roots[k][i];
      residual[i * 2 + 1] = dy * roots[k][i];
    }
    return error;
  }

  final Float64List gram = Float64List(count * count);
  final Float64List gradient = Float64List(count);
  final Float64List row = Float64List(count);
  final Float64List hessian = Float64List(identities * identities);
  final Float64List identityGradient = Float64List(identities);
  final Float64List hcc = Float64List(expressions * expressions);
  // Per photo: Hcc^-1 [Hac^T | gc], one column after another.
  final List<Float64List> solved = <Float64List>[
    for (int k = 0; k < photoCount; k++)
      Float64List(expressions * (identities + 1)),
  ];
  final Float64List column = Float64List(expressions);
  double reprojection = 0;

  for (int round = 0; round < rounds; round++) {
    // 1. Where each head is, its shape held: damped Gauss-Newton on the six
    //    numbers of a rotation and a shift.
    watch.reset();
    for (int k = 0; k < photoCount; k++) {
      shapeOf(k);
      for (int step = 0; step < (round == 0 ? 10 : 3); step++) {
        project(k);
        final Float64List h = Float64List(36);
        final Float64List g = Float64List(6);
        final Float64List j0 = Float64List(6);
        final Float64List j1 = Float64List(6);
        final Float64List t = translation[k];
        final double f = focal[k];
        for (int i = 0; i < n; i++) {
          final double x = camera[i * 3], y = camera[i * 3 + 1];
          final double z = camera[i * 3 + 2];
          final double rx = x - t[0], ry = y - t[1], rz = z - t[2];
          final double w = roots[k][i];
          final double a = f / z * w;
          final double bx = -f * x / (z * z) * w;
          final double by = -f * y / (z * z) * w;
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
          final double r0 = residual[i * 2], r1 = residual[i * 2 + 1];
          for (int p = 0; p < 6; p++) {
            g[p] -= j0[p] * r0 + j1[p] * r1;
            for (int q = 0; q < 6; q++) {
              h[p * 6 + q] += j0[p] * j0[q] + j1[p] * j1[q];
            }
          }
        }
        for (int p = 0; p < 6; p++) {
          h[p * 7] *= 1 + 1e-3;
        }
        _cholesky(h, 6);
        _choleskySolve(h, 6, g);
        final Float64List turn = _rodrigues(g[0], g[1], g[2]);
        final Float64List r = rotation[k];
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
    }

    // 2. The shape, the heads held where they are. With the projection
    //    made linear this is least squares in the identity and each photo's
    //    expression. Each expression is eliminated first, which leaves one
    //    small system for the shared identity.
    poseTime += watch.elapsedMilliseconds;
    hessian.fillRange(0, hessian.length, 0);
    for (int a = 0; a < identities; a++) {
      hessian[a * identities + a] = identityRidge;
      identityGradient[a] = -identityRidge * identity[a];
    }
    for (int k = 0; k < photoCount; k++) {
      watch.reset();
      shapeOf(k);
      project(k);
      gram.fillRange(0, gram.length, 0);
      gradient.fillRange(0, count, 0);
      final Float64List r = rotation[k];
      final double f = focal[k];
      for (int i = 0; i < n; i++) {
        final double x = camera[i * 3], y = camera[i * 3 + 1];
        final double z = camera[i * 3 + 2];
        final double w = roots[k][i];
        final double a = f / z * w;
        final int base = i * 3 * count;
        for (int axis = 0; axis < 2; axis++) {
          final double b = -f * (axis == 0 ? x : y) / (z * z) * w;
          // One row of d(pixel)/d(shape point), through the rotation.
          final double m0 = a * r[axis * 3] + b * r[6];
          final double m1 = a * r[axis * 3 + 1] + b * r[7];
          final double m2 = a * r[axis * 3 + 2] + b * r[8];
          _addRow(
            gram,
            gradient,
            row,
            model.basis,
            base,
            count,
            m0,
            m1,
            m2,
            residual[i * 2 + axis],
          );
        }
      }

      gramTime += watch.elapsedMilliseconds;
      watch.reset();

      // Hcc = C^T C + ridge, then Hcc^-1 [Hac^T | gc].
      for (int c = 0; c < expressions; c++) {
        for (int d = c; d < expressions; d++) {
          final double v = gram[(identities + c) * count + identities + d];
          hcc[c * expressions + d] = v;
          hcc[d * expressions + c] = v;
        }
        hcc[c * expressions + c] += expressionRidge;
      }
      _cholesky(hcc, expressions);
      final Float64List out = solved[k];
      for (int a = 0; a <= identities; a++) {
        for (int c = 0; c < expressions; c++) {
          column[c] = a < identities
              ? gram[a * count + identities + c]
              : gradient[identities + c] - expressionRidge * expression[k][c];
        }
        _choleskySolve(hcc, expressions, column);
        out.setAll(a * expressions, column);
      }
      // H += A^T A - Hac Hcc^-1 Hac^T, g += ga - Hac Hcc^-1 gc.
      for (int a = 0; a < identities; a++) {
        final int hac = a * count + identities;
        for (int b = a; b < identities; b++) {
          hessian[a * identities + b] +=
              gram[a * count + b] -
              _dot(gram, hac, out, b * expressions, expressions);
        }
        identityGradient[a] +=
            gradient[a] -
            _dot(gram, hac, out, identities * expressions, expressions);
      }
      eliminateTime += watch.elapsedMilliseconds;
    }
    for (int a = 0; a < identities; a++) {
      for (int b = 0; b < a; b++) {
        hessian[a * identities + b] = hessian[b * identities + a];
      }
    }
    _cholesky(hessian, identities);
    _choleskySolve(hessian, identities, identityGradient);
    for (int a = 0; a < identities; a++) {
      identity[a] += identityGradient[a];
    }
    reprojection = 0;
    for (int k = 0; k < photoCount; k++) {
      final Float64List out = solved[k];
      for (int c = 0; c < expressions; c++) {
        double change = out[identities * expressions + c];
        for (int a = 0; a < identities; a++) {
          change -= out[a * expressions + c] * identityGradient[a];
        }
        expression[k][c] += change;
      }
      shapeOf(k);
      reprojection += project(k) / photoCount;
    }
  }

  onTiming?.call('pose', poseTime);
  onTiming?.call('normal equations', gramTime);
  onTiming?.call('elimination', eliminateTime);

  // The whole head with that identity.
  final int vertexValues = model.vertices.length;
  final Float32List vertices = Float32List.fromList(model.vertices);
  final Float64List sum = Float64List(vertexValues);
  for (int a = 0; a < identities; a++) {
    final double weight = identity[a] * model.identityScale[a];
    final int base = a * vertexValues;
    for (int i = 0; i < vertexValues; i++) {
      sum[i] += weight * model.identityAll[base + i];
    }
  }
  for (int i = 0; i < vertexValues; i++) {
    vertices[i] += sum[i];
  }
  final int jointValues = model.joints.length;
  final Float32List joints = Float32List.fromList(model.joints);
  for (int a = 0; a < identities; a++) {
    for (int i = 0; i < jointValues; i++) {
      joints[i] += identity[a] * model.jointIdentity[a * jointValues + i];
    }
  }
  return GnmHead(
    identity,
    vertices,
    joints,
    reprojection,
    model.triangles,
    model.landmark,
    model.landmarkVertex,
    triangleUvs: model.triangleUvs,
    vertexParts: model.vertexParts,
  );
}

/// Adds one landmark coordinate to the normal equations: its row of the
/// Jacobian is `m . basis`, [gram] gets the row's outer product (upper
/// triangle) and [gradient] loses the row times [residual].
void _addRow(
  Float64List gram,
  Float64List gradient,
  Float64List row,
  Float64List basis,
  int base,
  int count,
  double m0,
  double m1,
  double m2,
  double residual,
) {
  final int base1 = base + count;
  final int base2 = base1 + count;
  for (int c = 0; c < count; c++) {
    final double v =
        m0 * basis[base + c] + m1 * basis[base1 + c] + m2 * basis[base2 + c];
    row[c] = v;
    gradient[c] -= v * residual;
  }
  for (int c = 0; c < count; c++) {
    final double v = row[c];
    final int at = c * count;
    for (int d = c; d < count; d++) {
      gram[at + d] += v * row[d];
    }
  }
}

double _dot(Float64List a, int aStart, Float64List b, int bStart, int n) {
  double sum = 0;
  for (int i = 0; i < n; i++) {
    sum += a[aStart + i] * b[bStart + i];
  }
  return sum;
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

/// Replaces the lower triangle of the symmetric positive matrix [a] with its
/// Cholesky factor.
void _cholesky(Float64List a, int n) {
  for (int j = 0; j < n; j++) {
    final int rowJ = j * n;
    double diagonal = a[rowJ + j] - _dot(a, rowJ, a, rowJ, j);
    if (!(diagonal > 0)) {
      throw StateError('The fit is not solvable with these landmarks.');
    }
    diagonal = math.sqrt(diagonal);
    a[rowJ + j] = diagonal;
    for (int i = j + 1; i < n; i++) {
      final int rowI = i * n;
      a[rowI + j] = (a[rowI + j] - _dot(a, rowI, a, rowJ, j)) / diagonal;
    }
  }
}

/// Solves `A x = b` in place in [b], given [l] from [_cholesky].
void _choleskySolve(Float64List l, int n, Float64List b) {
  for (int i = 0; i < n; i++) {
    final int row = i * n;
    double v = b[i];
    for (int k = 0; k < i; k++) {
      v -= l[row + k] * b[k];
    }
    b[i] = v / l[row + i];
  }
  for (int i = n - 1; i >= 0; i--) {
    double v = b[i];
    for (int k = i + 1; k < n; k++) {
      v -= l[k * n + i] * b[k];
    }
    b[i] = v / l[i * n + i];
  }
}
