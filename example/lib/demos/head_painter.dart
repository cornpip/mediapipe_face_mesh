import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:material_ui/material_ui.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';

/// A mesh the example draws, in canonical face space: the package's head
/// with a color, or a prop made here.
class DrawMesh {
  /// [colors] holds 0xRRGGBB per vertex. Without it the mesh is [color]
  /// all over. Without [normals] they are worked out from the triangles.
  DrawMesh({
    required this.positions,
    required this.triangles,
    Int32List? colors,
    int color = 0xB0B0B0,
    Float32List? normals,
    this.doubleSided = false,
  }) : colors =
           colors ??
           (Int32List(positions.length ~/ 3)
             ..fillRange(0, positions.length ~/ 3, color)),
       normals =
           normals ??
           GnmMesh(positions: positions, triangles: triangles).vertexNormals();

  /// The package's [mesh] in one [color], with its vertices at [positions]
  /// when the face has moved. The normals are the still head's, which is
  /// near enough for shading and saves working them out every frame.
  DrawMesh.ofHead(
    GnmMesh mesh, {
    required Float32List normals,
    Float32List? positions,
    int color = 0xE1AA8C,
  }) : this(
         positions: positions ?? mesh.positions,
         triangles: mesh.triangles,
         color: color,
         normals: normals,
       );

  final Float32List positions;
  final Uint16List triangles;
  final Int32List colors;
  final Float32List normals;

  /// Whether both sides of each triangle show, as for a thin sheet.
  final bool doubleSided;
}

/// The direction toward a light at the camera, a little above and to one
/// side, in canonical face space.
(double, double, double) _light(GnmHeadView view) {
  final Float64List m = view.matrix;
  const double lx = 0.25, ly = -0.35, lz = -0.9;
  final double scale = math.sqrt(m[0] * m[0] + m[4] * m[4] + m[8] * m[8]);
  return (
    (m[0] * lx + m[4] * ly + m[8] * lz) / scale,
    (m[1] * lx + m[5] * ly + m[9] * lz) / scale,
    (m[2] * lx + m[6] * ly + m[10] * lz) / scale,
  );
}

/// Draws the head and the [props] on it where the head is in the picture.
///
/// Size the canvas like the picture, as with `FaceMeshPainter`. The
/// [occluder] is the head. With `occluderOpacity` at 0 it is not drawn and
/// only hides the parts of the props behind it. Pass null to draw the props
/// whole.
///
/// A canvas has no depth buffer. Triangles are sorted far to near, which is
/// right for props that do not pass through each other.
class HeadPainter extends CustomPainter {
  /// Creates a painter for one face.
  HeadPainter({
    required this.view,
    required this.props,
    required this.occluder,
    this.mirrorHorizontal = false,
    this.occluderOpacity = 0,
    this.opacity = 1,
  });

  /// Where the head is.
  final GnmHeadView view;

  /// What to draw.
  final List<DrawMesh> props;

  /// The head that hides the props behind it, or null.
  final DrawMesh? occluder;

  /// Whether the preview shows the picture flipped left to right.
  final bool mirrorHorizontal;

  /// Above 0 the occluder itself is drawn this solid, to see where it is.
  final double occluderOpacity;

  /// How solid the props are drawn.
  final double opacity;

  @override
  void paint(Canvas canvas, Size size) {
    final List<_Projected> meshes = <_Projected>[
      if (occluder != null) _project(occluder!, size, isOccluder: true),
      for (final DrawMesh prop in props)
        _project(prop, size, isOccluder: false),
    ];
    // Every visible triangle of every mesh, far ones first.
    final List<int> order = <int>[];
    final List<double> far = <double>[];
    final List<int> meshOf = <int>[];
    final List<int> triangleOf = <int>[];
    for (int m = 0; m < meshes.length; m++) {
      final _Projected mesh = meshes[m];
      final Uint16List t = mesh.mesh.triangles;
      final double facing = mirrorHorizontal ? -1 : 1;
      for (int i = 0; i < t.length; i += 3) {
        final int a = t[i], b = t[i + 1], c = t[i + 2];
        final double da = mesh.depth[a], db = mesh.depth[b];
        final double dc = mesh.depth[c];
        if (da < 1 || db < 1 || dc < 1) {
          continue;
        }
        if (!mesh.mesh.doubleSided) {
          final double ux = mesh.xy[b * 2] - mesh.xy[a * 2];
          final double uy = mesh.xy[b * 2 + 1] - mesh.xy[a * 2 + 1];
          final double vx = mesh.xy[c * 2] - mesh.xy[a * 2];
          final double vy = mesh.xy[c * 2 + 1] - mesh.xy[a * 2 + 1];
          // Counter-clockwise from outside, and the canvas's y points down.
          if ((ux * vy - uy * vx) * facing >= 0) {
            continue;
          }
        }
        order.add(far.length);
        far.add(da + db + dc);
        meshOf.add(m);
        triangleOf.add(i);
      }
    }
    order.sort((int p, int q) => far[q].compareTo(far[p]));

    // All meshes share one buffer of points, so a layer is one draw call
    // however the meshes' triangles interleave by distance. The head's
    // points are transparent where it only hides: drawn with
    // [BlendMode.src], a triangle then replaces what is under it, a
    // prop's with its color and the head's with nothing.
    int pointCount = 0;
    final List<int> firstPoint = <int>[];
    for (final _Projected mesh in meshes) {
      firstPoint.add(pointCount);
      pointCount += mesh.depth.length;
    }
    if (pointCount == 0 || pointCount > 0xffff || order.isEmpty) {
      // Past what 16-bit indices reach, nothing is drawn. A mesh this size
      // is for another renderer.
      return;
    }
    final Float32List xy = Float32List(pointCount * 2);
    for (int m = 0; m < meshes.length; m++) {
      xy.setAll(firstPoint[m] * 2, meshes[m].xy);
    }
    final Rect bounds = Offset.zero & size;

    void drawLayer({required bool headOnly, required double alpha}) {
      final Int32List colors = Int32List(pointCount);
      int triangleCount = 0;
      for (int m = 0; m < meshes.length; m++) {
        final _Projected mesh = meshes[m];
        if (headOnly != mesh.isOccluder && headOnly) {
          continue;
        }
        if (headOnly || !mesh.isOccluder) {
          colors.setAll(firstPoint[m], mesh.colors);
        }
      }
      final Uint16List indices = Uint16List(order.length * 3);
      for (final int entry in order) {
        final int m = meshOf[entry];
        final _Projected mesh = meshes[m];
        if (headOnly && !mesh.isOccluder) {
          continue;
        }
        final int source = triangleOf[entry];
        final int first = firstPoint[m];
        final int at = triangleCount * 3;
        indices[at] = first + mesh.mesh.triangles[source];
        indices[at + 1] = first + mesh.mesh.triangles[source + 1];
        indices[at + 2] = first + mesh.mesh.triangles[source + 2];
        triangleCount++;
      }
      if (triangleCount == 0) {
        return;
      }
      canvas.saveLayer(
        bounds,
        Paint()..color = Color.fromRGBO(0, 0, 0, alpha.clamp(0, 1)),
      );
      canvas.drawVertices(
        ui.Vertices.raw(
          ui.VertexMode.triangles,
          xy,
          colors: colors,
          indices: Uint16List.sublistView(indices, 0, triangleCount * 3),
        ),
        BlendMode.dst,
        Paint()..blendMode = BlendMode.src,
      );
      canvas.restore();
    }

    if (occluderOpacity > 0 && occluder != null) {
      drawLayer(headOnly: true, alpha: occluderOpacity);
    }
    if (props.isNotEmpty && opacity > 0) {
      // The props in their own layer, with the head's triangles erasing
      // what they cover, in depth order.
      drawLayer(headOnly: false, alpha: opacity);
    }
  }

  _Projected _project(DrawMesh mesh, Size size, {required bool isOccluder}) {
    final Float32List projected = view.project(mesh.positions);
    final int count = mesh.positions.length ~/ 3;
    final Float32List xy = Float32List(count * 2);
    final Float32List depth = Float32List(count);
    final Int32List colors = Int32List(count);
    // The light in the mesh's own frame, so each normal needs one dot
    // product.
    final (double mx, double my, double mz) = _light(view);
    for (int v = 0; v < count; v++) {
      final double x = projected[v * 3] * size.width;
      xy[v * 2] = mirrorHorizontal ? size.width - x : x;
      xy[v * 2 + 1] = projected[v * 3 + 1] * size.height;
      depth[v] = projected[v * 3 + 2];
      final double lit =
          mesh.normals[v * 3] * mx +
          mesh.normals[v * 3 + 1] * my +
          mesh.normals[v * 3 + 2] * mz;
      final double shade =
          0.35 + 0.65 * (mesh.doubleSided ? lit.abs() : math.max(0, lit));
      final int color = mesh.colors[v];
      colors[v] =
          0xff000000 |
          (((color >> 16 & 0xff) * shade).round() << 16) |
          (((color >> 8 & 0xff) * shade).round() << 8) |
          ((color & 0xff) * shade).round();
    }
    return _Projected(mesh, xy, depth, colors, isOccluder);
  }

  // The head's points are written in place each frame, so the same lists
  // can hold a new picture.
  @override
  bool shouldRepaint(HeadPainter old) => true;
}

class _Projected {
  _Projected(this.mesh, this.xy, this.depth, this.colors, this.isOccluder);

  final DrawMesh mesh;
  final Float32List xy;
  final Float32List depth;
  final Int32List colors;
  final bool isOccluder;
}
