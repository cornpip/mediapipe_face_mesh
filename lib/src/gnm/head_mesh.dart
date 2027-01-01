import 'package:meta/meta.dart';
import 'dart:convert';
import 'dart:math' as math;
import 'dart:typed_data';

import '../../mediapipe_face_mesh.dart';
import 'average_head_data.dart';
import 'expression_map.dart';
import 'head_fit.dart';
import 'head_tracker.dart';

/// A triangle mesh of GNM's head in canonical face space: centimeters, the
/// face looking along +z, y up, the person's left at +x.
@experimental
class GnmMesh {
  /// Creates a mesh. [positions] holds x, y, z per vertex, [triangles]
  /// three vertex indices per triangle, counter-clockwise seen from
  /// outside. [triangleUvs] is optional.
  GnmMesh({
    required this.positions,
    required this.triangles,
    this.triangleUvs,
  }) {
    if (positions.length % 3 != 0 || triangles.length % 3 != 0) {
      throw ArgumentError('positions and triangles hold three values each');
    }
    if (triangleUvs != null && triangleUvs!.length != triangles.length * 2) {
      throw ArgumentError.value(
        triangleUvs,
        'triangleUvs',
        'needs u, v per triangle corner',
      );
    }
  }

  /// x, y, z per vertex, in centimeters.
  final Float32List positions;

  /// Three vertex indices per triangle.
  final Uint16List triangles;

  /// Texture coordinates: u, v for each corner of each triangle, in the
  /// order of [triangles], from 0 to 1 with v growing upward. Per corner
  /// and not per vertex, because a vertex on a seam of the texture has
  /// more than one. Null when the mesh has none.
  final Float32List? triangleUvs;

  /// A unit normal per vertex, for this mesh's triangles with its vertices
  /// at [positions], which defaults to the mesh's own. Computed on each
  /// call. Pass [into] to reuse a list of the same length.
  Float32List vertexNormals({Float32List? positions, Float32List? into}) {
    final Float32List p = positions ?? this.positions;
    final Float32List normals = into ?? Float32List(p.length);
    if (normals.length != p.length) {
      throw ArgumentError.value(into, 'into', 'needs ${p.length} values');
    }
    if (into != null) {
      normals.fillRange(0, normals.length, 0);
    }
    final Uint16List t = triangles;
    for (int i = 0; i + 2 < t.length; i += 3) {
      final int a = t[i] * 3, b = t[i + 1] * 3, c = t[i + 2] * 3;
      final double ux = p[b] - p[a];
      final double uy = p[b + 1] - p[a + 1];
      final double uz = p[b + 2] - p[a + 2];
      final double vx = p[c] - p[a];
      final double vy = p[c + 1] - p[a + 1];
      final double vz = p[c + 2] - p[a + 2];
      final double nx = uy * vz - uz * vy;
      final double ny = uz * vx - ux * vz;
      final double nz = ux * vy - uy * vx;
      normals[a] += nx;
      normals[a + 1] += ny;
      normals[a + 2] += nz;
      normals[b] += nx;
      normals[b + 1] += ny;
      normals[b + 2] += nz;
      normals[c] += nx;
      normals[c + 1] += ny;
      normals[c + 2] += nz;
    }
    for (int i = 0; i < normals.length; i += 3) {
      final double length = math.sqrt(
        normals[i] * normals[i] +
            normals[i + 1] * normals[i + 1] +
            normals[i + 2] * normals[i + 2],
      );
      if (length > 0) {
        normals[i] /= length;
        normals[i + 1] /= length;
        normals[i + 2] /= length;
      }
    }
    return normals;
  }
}

/// The parts GNM's head is made of.
@experimental
enum GnmHeadPart {
  /// The skin that shows: face, ears, scalp and neck.
  skin,

  /// The skin behind the lips and inside the eye sockets.
  skinInside,

  /// The left eyeball.
  leftEye,

  /// The right eyeball.
  rightEye,

  /// The upper teeth and gums.
  upperTeeth,

  /// The lower teeth and gums.
  lowerTeeth,

  /// The tongue.
  tongue,
}

/// How far an eye is turned from looking straight ahead.
@experimental
class GnmEyeGaze {
  /// A gaze turned [yaw] radians toward the person's left and [pitch]
  /// radians upward.
  const GnmEyeGaze(this.yaw, this.pitch);

  /// The gaze of the person's left or right eye in [blendshapes].
  ///
  /// An estimate: the blendshapes score how far an eye looks in, out, up
  /// and down from 0 to 1, not an angle. The scores are taken as shares of
  /// [maxYaw] and [maxPitch], which are round figures for how far eyes
  /// turn and were not measured.
  factory GnmEyeGaze.of(FaceBlendshapes blendshapes, {required bool left}) {
    final double toLeft = left
        ? blendshapes[FaceBlendshape.eyeLookOutLeft] -
              blendshapes[FaceBlendshape.eyeLookInLeft]
        : blendshapes[FaceBlendshape.eyeLookInRight] -
              blendshapes[FaceBlendshape.eyeLookOutRight];
    final double up = left
        ? blendshapes[FaceBlendshape.eyeLookUpLeft] -
              blendshapes[FaceBlendshape.eyeLookDownLeft]
        : blendshapes[FaceBlendshape.eyeLookUpRight] -
              blendshapes[FaceBlendshape.eyeLookDownRight];
    return GnmEyeGaze(toLeft * maxYaw, up * maxPitch);
  }

  /// How far an eye turns sideways at a score of 1, in radians.
  static const double maxYaw = 30 * math.pi / 180;

  /// How far an eye turns up or down at a score of 1, in radians.
  static const double maxPitch = 25 * math.pi / 180;

  /// Radians toward the person's left, +x in canonical face space.
  final double yaw;

  /// Radians upward.
  final double pitch;

  /// Turns the [points] of [positions] (x, y, z per point, in canonical
  /// face space) by this gaze around the eyeball's center.
  void turn(
    Float32List positions,
    List<int> points,
    double centerX,
    double centerY,
    double centerZ,
  ) {
    final double cp = math.cos(pitch), sp = math.sin(pitch);
    final double cy = math.cos(yaw), sy = math.sin(yaw);
    for (int i = 0; i < points.length; i++) {
      final int at = points[i] * 3;
      final double x = positions[at] - centerX;
      final double y = positions[at + 1] - centerY;
      final double z = positions[at + 2] - centerZ;
      // Up first, then sideways.
      final double y1 = y * cp + z * sp;
      final double z1 = -y * sp + z * cp;
      positions[at] = centerX + x * cy + z1 * sy;
      positions[at + 1] = centerY + y1;
      positions[at + 2] = centerZ - x * sy + z1 * cy;
    }
  }
}

/// Where the head is in a picture: takes points of canonical face space to
/// the picture.
@experimental
class GnmHeadView {
  /// A view from a pinhole camera.
  ///
  /// [matrix] is a row-major 3x4 transform from canonical face space, in
  /// centimeters, to the camera's space, where x points to the right of the
  /// picture, y down and z away from the camera. [focalLength], [width] and
  /// [height] are in the same unit, such as pixels of the picture.
  /// [depthScale] turns the camera's unit of length into centimeters.
  GnmHeadView.pinhole({
    required List<double> matrix,
    required double focalLength,
    required double width,
    required double height,
    this.depthScale = 1,
  }) : matrix = Float64List.fromList(matrix),
       _fx = focalLength / width,
       _fy = focalLength / height {
    if (matrix.length != 12) {
      throw ArgumentError.value(matrix.length, 'matrix', 'must hold 3x4');
    }
  }

  /// The view MediaPipe's face geometry gives: the head sits where the
  /// face mesh says the canonical face is. For the average head, which has
  /// no pose of its own.
  factory GnmHeadView.fromGeometry(FaceMeshGeometry geometry) {
    final List<double> m = geometry.poseTransformMatrix;
    // The geometry's camera looks along -z with y up.
    return GnmHeadView.pinhole(
      matrix: <double>[
        m[0], m[1], m[2], m[3],
        -m[4], -m[5], -m[6], -m[7],
        -m[8], -m[9], -m[10], -m[11], //
      ],
      focalLength:
          1 / (2 * math.tan(geometry.verticalFovDegrees * math.pi / 360)),
      width: geometry.imageAspectRatio,
      height: 1,
    );
  }

  /// The view of a head that [GnmHeadTracker] placed at [pose] in a picture
  /// of [width] by [height] pixels.
  factory GnmHeadView.fromPose(
    GnmHeadPose pose, {
    required int width,
    required int height,
  }) {
    // Canonical centimeters back to the head's own meters, then the pose.
    const List<double> s = gnmToCanonicalRotation;
    const List<double> shift = gnmToCanonicalShift;
    final Float64List r = pose.rotation;
    final List<double> matrix = List<double>.filled(12, 0);
    for (int row = 0; row < 3; row++) {
      double moved = pose.translation[row];
      for (int column = 0; column < 3; column++) {
        double value = 0;
        for (int k = 0; k < 3; k++) {
          // The inverse of a rotation is its transpose.
          value += r[row * 3 + k] * s[column * 3 + k];
        }
        value /= gnmToCanonicalScale;
        matrix[row * 4 + column] = value;
        moved -= value * shift[column];
      }
      matrix[row * 4 + 3] = moved;
    }
    return GnmHeadView.pinhole(
      matrix: matrix,
      focalLength: pose.focal,
      width: width.toDouble(),
      height: height.toDouble(),
      depthScale: 100,
    );
  }

  /// The row-major 3x4 transform from canonical face space to the camera's
  /// space: x to the right of the picture, y down, z away from the camera.
  final Float64List matrix;

  /// What turns the camera's unit of length into centimeters.
  final double depthScale;

  final double _fx;
  final double _fy;

  /// Where each of [pointsCm] (x, y, z per point) is: x and y in the picture
  /// from 0 to 1 from its top left, then the distance from the camera in
  /// centimeters. Pass [into] to reuse a list of the same length.
  ///
  /// A point at the camera or behind it has a distance of 0 or less, and
  /// its x and y then mean nothing.
  Float32List project(List<double> pointsCm, {Float32List? into}) {
    final Float32List out = into ?? Float32List(pointsCm.length);
    if (out.length != pointsCm.length) {
      throw ArgumentError.value(
        into,
        'into',
        'needs ${pointsCm.length} values',
      );
    }
    final Float64List m = matrix;
    for (int i = 0; i + 2 < pointsCm.length; i += 3) {
      final double x = pointsCm[i], y = pointsCm[i + 1], z = pointsCm[i + 2];
      final double depth = m[8] * x + m[9] * y + m[10] * z + m[11];
      out[i] = 0.5 + _fx * (m[0] * x + m[1] * y + m[2] * z + m[3]) / depth;
      out[i + 1] = 0.5 + _fy * (m[4] * x + m[5] * y + m[6] * z + m[7]) / depth;
      out[i + 2] = depth * depthScale;
    }
    return out;
  }
}

/// How GNM's 68 OpenXR expressions move the head, read from the file
/// `GnmHeadFiles` names as `fitDataPath`.
@experimental
class GnmHeadExpressions {
  GnmHeadExpressions._(this.vertexCount, this.scale, this.offsets);

  /// Reads the expressions from the fit data. Throws [FormatException]
  /// when [data] is not it.
  factory GnmHeadExpressions.parse(ByteData data) {
    int offset = checkFitData(data);
    final int vertices = data.getInt32(20, Endian.little);
    final int count = data.getInt32(offset, Endian.little);
    offset += 4;
    final Float32List scale = Float32List(count);
    for (int i = 0; i < count; i++, offset += 4) {
      scale[i] = data.getFloat32(offset, Endian.little);
    }
    return GnmHeadExpressions._(
      vertices,
      scale,
      Int8List.fromList(
        data.buffer.asInt8List(
          data.offsetInBytes + offset,
          count * vertices * 3,
        ),
      ),
    );
  }

  /// How many vertices the head has.
  final int vertexCount;

  /// What one step of [offsets] is for each expression, in meters.
  final Float32List scale;

  /// x, y, z per vertex for each expression, in steps of its [scale].
  /// Stored as 8 bits a value, so a shift is off by up to half a step:
  /// about 0.1 mm for the widest, the open jaw.
  final Int8List offsets;

  /// How many expressions there are.
  int get count => scale.length;
}

/// How strong each of GNM's 68 OpenXR expressions is for [blendshapes], from
/// 0 to 1 in the order of `gnmExpressionNames`.
///
/// An estimate: MediaPipe's 52 blendshapes and GNM's 68 expressions are
/// different sets, matched by hand in `gnmExpressionSources`. Pass [into]
/// to reuse a list of 68.
@experimental
Float64List gnmExpressionWeights(
  FaceBlendshapes blendshapes, {
  Float64List? into,
}) {
  final Float64List weights = into ?? Float64List(gnmExpressionSources.length);
  if (weights.length != gnmExpressionSources.length) {
    throw ArgumentError.value(
      into,
      'into',
      'needs ${gnmExpressionSources.length} values',
    );
  }
  for (int e = 0; e < weights.length; e++) {
    double weight = 0;
    for (final (FaceBlendshape shape, double share)
        in gnmExpressionSources[e]) {
      weight += blendshapes[shape] * share;
    }
    weights[e] = weight < 0 ? 0 : (weight > 1 ? 1 : weight);
  }
  return weights;
}

/// A head that moves its face: a [neutral] mesh, and where its vertices go
/// for an expression and a gaze.
///
/// [GnmHeadRig.new] makes one of a person's [GnmHead], with every part
/// at GNM's own detail unless told otherwise. [GnmHeadRig.average] is the
/// average head built into the package, which needs no download.
@experimental
class GnmHeadRig {
  GnmHeadRig._(
    this.neutral,
    this._points,
    this._shifts,
    this._eyePoints,
    this._eyeCenters,
  );

  /// The rig of [head]'s [parts], all of them by default. With
  /// [expressions], [shape] moves the face.
  ///
  /// At the default [mergeCellCm] of 0 the mesh is GNM's own: 17,821
  /// vertices under the head's own numbers, whichever parts are asked for,
  /// and the triangles of those parts. Above 0, vertices of one part that
  /// are closer than this many centimeters and face the same way become
  /// one, at their mean. That gives up accuracy for a mesh that is cheap
  /// to draw: at 0.8 the outer skin goes from 11,460 vertices to about
  /// 4,000 and its surface moves by up to a few millimeters.
  factory GnmHeadRig(
    GnmHead head, {
    GnmHeadExpressions? expressions,
    Set<GnmHeadPart>? parts,
    double mergeCellCm = 0,
  }) {
    final Set<GnmHeadPart> chosen = parts ?? GnmHeadPart.values.toSet();
    final Float32List source = head.vertices;
    final Float32List positions = Float32List(source.length);
    const List<double> r = gnmToCanonicalRotation;
    const List<double> t = gnmToCanonicalShift;
    for (int i = 0; i < source.length; i += 3) {
      final double x = source[i], y = source[i + 1], z = source[i + 2];
      for (int row = 0; row < 3; row++) {
        positions[i + row] =
            gnmToCanonicalScale *
                (r[row * 3] * x + r[row * 3 + 1] * y + r[row * 3 + 2] * z) +
            t[row];
      }
    }
    final int count = positions.length ~/ 3;
    final Uint16List all = head.triangles;

    final Uint8List? vertexParts = head.vertexParts;
    if (vertexParts == null) {
      throw ArgumentError.value(head, 'head', 'has no vertexParts');
    }
    // A triangle of the skin is inside when any of its corners is.
    bool wanted(int a, int b, int c) {
      int part = vertexParts[a];
      if (part <= 1 && (vertexParts[b] == 1 || vertexParts[c] == 1)) {
        part = 1;
      }
      return chosen.contains(GnmHeadPart.values[part]);
    }

    // Each triangle that is kept keeps its texture coordinates.
    final Float32List? allUvs = head.triangleUvs;
    final List<int> kept = <int>[];
    final List<double> keptUvs = <double>[];
    for (int i = 0; i + 2 < all.length; i += 3) {
      if (wanted(all[i], all[i + 1], all[i + 2])) {
        kept.addAll(<int>[all[i], all[i + 1], all[i + 2]]);
        if (allUvs != null) {
          keptUvs.addAll(allUvs.sublist(i * 2, i * 2 + 6));
        }
      }
    }
    final Float64List eyeCenters = _eyeCentersOf(head);
    if (mergeCellCm <= 0) {
      final Int32List same = Int32List(count);
      for (int v = 0; v < count; v++) {
        same[v] = v;
      }
      final (List<Uint16List>?, List<Float32List>?) moves = _movesOf(
        expressions,
        same,
        null,
        count,
      );
      return GnmHeadRig._(
        GnmMesh(
          positions: positions,
          triangles: Uint16List.fromList(kept),
          triangleUvs: allUvs == null ? null : Float32List.fromList(keptUvs),
        ),
        moves.$1,
        moves.$2,
        _eyesOf(vertexParts, same),
        eyeCenters,
      );
    }

    // Which way each vertex faces, so the two sides of something thin, such
    // as a lip and the inside of the mouth behind it, are not merged.
    final Float32List facing = GnmMesh(
      positions: positions,
      triangles: Uint16List.fromList(kept),
    ).vertexNormals();

    // One vertex per grid cell, direction and part, at the mean of those in
    // it.
    final Map<int, int> cellIndex = <int, int>{};
    final Int32List merged = Int32List(count)..fillRange(0, count, -1);
    final List<double> sums = <double>[];
    final List<int> sizes = <int>[];
    for (final int v in kept) {
      if (merged[v] >= 0) {
        continue;
      }
      final int cx = (positions[v * 3] / mergeCellCm).floor() + 512;
      final int cy = (positions[v * 3 + 1] / mergeCellCm).floor() + 512;
      final int cz = (positions[v * 3 + 2] / mergeCellCm).floor() + 512;
      if ((cx | cy | cz) & ~1023 != 0) {
        // Past the 1024 cells a side the key below has room for.
        throw ArgumentError.value(
          mergeCellCm,
          'mergeCellCm',
          'is too small for this head',
        );
      }
      final int side =
          (facing[v * 3] > 0 ? 4 : 0) |
          (facing[v * 3 + 1] > 0 ? 2 : 0) |
          (facing[v * 3 + 2] > 0 ? 1 : 0);
      final int key =
          ((((((cx << 10) | cy) << 10) | cz) << 3 | side) << 3) |
          vertexParts[v];
      final int index = cellIndex.putIfAbsent(key, () {
        sums.addAll(const <double>[0, 0, 0]);
        sizes.add(0);
        return sizes.length - 1;
      });
      merged[v] = index;
      sums[index * 3] += positions[v * 3];
      sums[index * 3 + 1] += positions[v * 3 + 1];
      sums[index * 3 + 2] += positions[v * 3 + 2];
      sizes[index]++;
    }
    final Float32List points = Float32List(sizes.length * 3);
    for (int i = 0; i < sizes.length; i++) {
      points[i * 3] = sums[i * 3] / sizes[i];
      points[i * 3 + 1] = sums[i * 3 + 1] / sizes[i];
      points[i * 3 + 2] = sums[i * 3 + 2] / sizes[i];
    }
    // The triangles that still have three corners, each once.
    final Set<int> seen = <int>{};
    final List<int> triangles = <int>[];
    final List<double> uvs = <double>[];
    for (int i = 0; i < kept.length; i += 3) {
      final int a = merged[kept[i]], b = merged[kept[i + 1]];
      final int c = merged[kept[i + 2]];
      if (a == b || b == c || a == c) {
        continue;
      }
      final List<int> sorted = <int>[a, b, c]..sort();
      if (seen.add((sorted[0] << 32) | (sorted[1] << 16) | sorted[2])) {
        triangles.addAll(<int>[a, b, c]);
        if (allUvs != null) {
          uvs.addAll(keptUvs.sublist(i * 2, i * 2 + 6));
        }
      }
    }
    final (List<Uint16List>?, List<Float32List>?) moves = _movesOf(
      expressions,
      merged,
      sizes,
      sizes.length,
    );
    return GnmHeadRig._(
      GnmMesh(
        positions: points,
        triangles: Uint16List.fromList(triangles),
        triangleUvs: allUvs == null ? null : Float32List.fromList(uvs),
      ),
      moves.$1,
      moves.$2,
      _eyesOf(vertexParts, merged),
      eyeCenters,
    );
  }

  /// One [part] of the average head that is built into the package, with
  /// its expressions. Made once and kept.
  ///
  /// The average of GNM's head, one size for everyone, so it sits a little
  /// loose or tight on a small or large head. It is stored smaller than
  /// GNM publishes it:
  ///
  /// * [GnmHeadPart.skin] is cut a little below the chin and merged from
  ///   11,460 vertices to about 3,700, in cells of 0.8 cm. For the skin at
  ///   full detail, fit a head and use [GnmHeadRig.new].
  /// * The other parts have every vertex and triangle of GNM's.
  /// * Positions are rounded to 0.01 cm, and an expression's shift of a
  ///   vertex is 8 bits a value and is left out below 0.01 cm.
  ///
  /// The rig is shared by every caller: do not write into its [neutral].
  factory GnmHeadRig.average({GnmHeadPart part = GnmHeadPart.skin}) =>
      _average.putIfAbsent(part, () => _averageRig(part));

  static final Map<GnmHeadPart, GnmHeadRig> _average =
      <GnmHeadPart, GnmHeadRig>{};

  static GnmHeadRig _averageRig(GnmHeadPart part) {
    final List<Uint16List> points = <Uint16List>[];
    final List<Float32List> shifts = <Float32List>[];
    // One expression: a count, then an index and three steps per point.
    int readMoves(ByteData data, int offset, double step) {
      final int count = data.getUint16(offset, Endian.little);
      offset += 2;
      final Uint16List index = Uint16List(count);
      final Float32List shift = Float32List(count * 3);
      for (int i = 0; i < count; i++, offset += 5) {
        index[i] = data.getUint16(offset, Endian.little);
        shift[i * 3] = data.getInt8(offset + 2) * step;
        shift[i * 3 + 1] = data.getInt8(offset + 3) * step;
        shift[i * 3 + 2] = data.getInt8(offset + 4) * step;
      }
      points.add(index);
      shifts.add(shift);
      return offset;
    }

    Float32List unit(ByteData data, int offset, int count) {
      final Float32List out = Float32List(count);
      for (int i = 0; i < count; i++) {
        out[i] = data.getUint16(offset + i * 2, Endian.little) / 65535;
      }
      return out;
    }

    if (part == GnmHeadPart.skin) {
      final ByteData moves = ByteData.sublistView(
        base64.decode(averageHeadExpressions),
      );
      int offset = 0;
      for (final double step in averageHeadExpressionSteps) {
        offset = readMoves(moves, offset, step);
      }
      final ByteData uvs = ByteData.sublistView(
        base64.decode(averageHeadTriangleUvs),
      );
      final Float32List positions = Float32List(
        averageHeadPointsCentiCm.length,
      );
      for (int i = 0; i < positions.length; i++) {
        positions[i] = averageHeadPointsCentiCm[i] / 100;
      }
      return GnmHeadRig._(
        GnmMesh(
          positions: positions,
          triangles: Uint16List.fromList(averageHeadTriangles),
          triangleUvs: unit(uvs, 0, uvs.lengthInBytes ~/ 2),
        ),
        points,
        shifts,
        const <List<int>>[<int>[], <int>[]],
        Float64List(6),
      );
    }

    final ByteData data = ByteData.sublistView(
      base64.decode(averageHeadParts[part.index]),
    );
    final int pointCount = data.getUint16(0, Endian.little);
    final int triangleCount = data.getUint16(2, Endian.little);
    int offset = 4;
    final Float32List positions = Float32List(pointCount * 3);
    for (int i = 0; i < positions.length; i++, offset += 2) {
      positions[i] = data.getInt16(offset, Endian.little) / 100;
    }
    final Uint16List triangles = Uint16List(triangleCount * 3);
    for (int i = 0; i < triangles.length; i++, offset += 2) {
      triangles[i] = data.getUint16(offset, Endian.little);
    }
    final Float32List uvs = unit(data, offset, triangleCount * 6);
    offset += triangleCount * 12;
    while (offset < data.lengthInBytes) {
      final double step = data.getFloat32(offset, Endian.little);
      offset = readMoves(data, offset + 4, step);
    }
    // An eyeball turns around its middle.
    final List<List<int>> eyes = <List<int>>[<int>[], <int>[]];
    final Float64List centers = Float64List(6);
    if (part == GnmHeadPart.leftEye || part == GnmHeadPart.rightEye) {
      final int eye = part == GnmHeadPart.leftEye ? 0 : 1;
      eyes[eye] = List<int>.generate(pointCount, (int i) => i);
      for (int i = 0; i < positions.length; i++) {
        centers[eye * 3 + i % 3] += positions[i] / pointCount;
      }
    }
    return GnmHeadRig._(
      GnmMesh(positions: positions, triangles: triangles, triangleUvs: uvs),
      points,
      shifts,
      eyes,
      centers,
    );
  }

  /// The points of the left and of the right eyeball.
  static List<List<int>> _eyesOf(Uint8List vertexParts, Int32List points) {
    final List<Set<int>> eyes = <Set<int>>[<int>{}, <int>{}];
    for (int v = 0; v < vertexParts.length && v < points.length; v++) {
      final int part = vertexParts[v];
      if (points[v] >= 0 &&
          (part == GnmHeadPart.leftEye.index ||
              part == GnmHeadPart.rightEye.index)) {
        eyes[part - GnmHeadPart.leftEye.index].add(points[v]);
      }
    }
    return <List<int>>[eyes[0].toList(), eyes[1].toList()];
  }

  /// The eye joints in canonical face space: x, y, z of the left, then of
  /// the right.
  static Float64List _eyeCentersOf(GnmHead head) {
    const List<double> r = gnmToCanonicalRotation;
    const List<double> t = gnmToCanonicalShift;
    final Float64List out = Float64List(6);
    for (int eye = 0; eye < 2; eye++) {
      final int at = (2 + eye) * 3;
      final double x = head.joints[at], y = head.joints[at + 1];
      final double z = head.joints[at + 2];
      for (int row = 0; row < 3; row++) {
        out[eye * 3 + row] =
            gnmToCanonicalScale *
                (r[row * 3] * x + r[row * 3 + 1] * y + r[row * 3 + 2] * z) +
            t[row];
      }
    }
    return out;
  }

  /// For each expression, the points it moves and by how much, in
  /// centimeters of canonical face space: x, y, z per point.
  static (List<Uint16List>?, List<Float32List>?) _movesOf(
    GnmHeadExpressions? expressions,
    Int32List merged,
    List<int>? sizes,
    int points,
  ) {
    if (expressions == null) {
      return (null, null);
    }
    const List<double> r = gnmToCanonicalRotation;
    final int count = expressions.vertexCount;
    final Int8List offsets = expressions.offsets;
    final Float32List shift = Float32List(points * 3);
    final Uint8List moved = Uint8List(points);
    final List<Uint16List> indexOut = <Uint16List>[];
    final List<Float32List> shiftOut = <Float32List>[];
    for (int e = 0; e < expressions.count; e++) {
      shift.fillRange(0, shift.length, 0);
      moved.fillRange(0, points, 0);
      int movedCount = 0;
      final double scale = expressions.scale[e] * gnmToCanonicalScale;
      final int from = e * count * 3;
      for (int v = 0; v < count && v < merged.length; v++) {
        final int point = merged[v];
        if (point < 0) {
          continue;
        }
        final int x = offsets[from + v * 3];
        final int y = offsets[from + v * 3 + 1];
        final int z = offsets[from + v * 3 + 2];
        if (x == 0 && y == 0 && z == 0) {
          continue;
        }
        if (moved[point] == 0) {
          moved[point] = 1;
          movedCount++;
        }
        final double share = scale / (sizes == null ? 1 : sizes[point]);
        for (int row = 0; row < 3; row++) {
          shift[point * 3 + row] +=
              share *
              (r[row * 3] * x + r[row * 3 + 1] * y + r[row * 3 + 2] * z);
        }
      }
      final Uint16List index = Uint16List(movedCount);
      final Float32List values = Float32List(movedCount * 3);
      int at = 0;
      for (int point = 0; point < points; point++) {
        if (moved[point] != 0) {
          index[at] = point;
          values[at * 3] = shift[point * 3];
          values[at * 3 + 1] = shift[point * 3 + 1];
          values[at * 3 + 2] = shift[point * 3 + 2];
          at++;
        }
      }
      indexOut.add(index);
      shiftOut.add(values);
    }
    return (indexOut, shiftOut);
  }

  /// The head with a still face.
  final GnmMesh neutral;

  final List<Uint16List>? _points;
  final List<Float32List>? _shifts;
  final List<List<int>> _eyePoints;
  final Float64List _eyeCenters;
  final Float64List _weights = Float64List(gnmExpressionSources.length);

  /// Whether [shape] can move the face.
  bool get hasExpressions => _points != null;

  /// Where [neutral]'s vertices are with the face [blendshapes] describes:
  /// x, y, z per vertex in the order of [neutral], which keeps its
  /// triangles and texture coordinates. The eyeballs turn with the gaze.
  ///
  /// Pass [into] to write to a list of the same length as
  /// `neutral.positions` and allocate nothing. It must not be that list
  /// itself.
  ///
  /// An estimate in two places: see [gnmExpressionWeights] and
  /// [GnmEyeGaze.of].
  Float32List shape(FaceBlendshapes blendshapes, {Float32List? into}) =>
      shapeBy(
        gnmExpressionWeights(blendshapes, into: _weights),
        leftEye: GnmEyeGaze.of(blendshapes, left: true),
        rightEye: GnmEyeGaze.of(blendshapes, left: false),
        into: into,
      );

  /// Where [neutral]'s vertices are with GNM's OpenXR expressions at
  /// [weights], one from 0 to 1 for each in the order of
  /// `gnmExpressionNames`, and the eyeballs turned by [leftEye] and
  /// [rightEye]. See [shape].
  Float32List shapeBy(
    List<double> weights, {
    GnmEyeGaze? leftEye,
    GnmEyeGaze? rightEye,
    Float32List? into,
  }) {
    final Float32List still = neutral.positions;
    if (identical(into, still)) {
      throw ArgumentError.value(into, 'into', 'is the neutral mesh itself');
    }
    final Float32List positions = into ?? Float32List(still.length);
    positions.setAll(0, still);
    final List<Uint16List>? points = _points;
    final List<Float32List>? shifts = _shifts;
    if (points != null && shifts != null) {
      for (int e = 0; e < weights.length && e < points.length; e++) {
        double weight = weights[e];
        if (weight <= 0) {
          continue;
        }
        if (weight > 1) {
          weight = 1;
        }
        final Uint16List index = points[e];
        final Float32List shift = shifts[e];
        for (int i = 0; i < index.length; i++) {
          final int at = index[i] * 3;
          positions[at] += weight * shift[i * 3];
          positions[at + 1] += weight * shift[i * 3 + 1];
          positions[at + 2] += weight * shift[i * 3 + 2];
        }
      }
    }
    final Float64List c = _eyeCenters;
    if (leftEye != null && _eyePoints[0].isNotEmpty) {
      leftEye.turn(positions, _eyePoints[0], c[0], c[1], c[2]);
    }
    if (rightEye != null && _eyePoints[1].isNotEmpty) {
      rightEye.turn(positions, _eyePoints[1], c[3], c[4], c[5]);
    }
    return positions;
  }
}
