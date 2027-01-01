import 'package:meta/meta.dart';
import 'dart:typed_data';

import '../../mediapipe_face_mesh.dart';

/// An upright picture as tightly packed RGBA bytes.
@experimental
class GnmImage {
  /// Wraps [pixels], which holds four bytes per pixel, row by row.
  GnmImage(this.pixels, this.width, this.height);

  /// Red, green, blue and alpha of each pixel, row by row.
  final Uint8List pixels;

  /// Width in pixels.
  final int width;

  /// Height in pixels.
  final int height;
}

/// Width and height of [frame] once it stands upright.
@experimental
(int, int) gnmUprightSize(FaceMeshFrame frame, int rotationDegrees) {
  final (int width, int height) = switch (frame) {
    FaceMeshNv21Image() => (frame.width, frame.height),
    FaceMeshImage() => (frame.width, frame.height),
  };
  return (rotationDegrees ~/ 90).isOdd ? (height, width) : (width, height);
}

/// Copies [frame] into an upright RGBA picture.
///
/// [rotationDegrees] is how far the frame must be turned clockwise to stand
/// upright, the same value the tracker gets. The copy is not mirrored, so it
/// shows the person as the camera sees them.
@experimental
GnmImage gnmUprightImage(FaceMeshFrame frame, int rotationDegrees) {
  final int turns = (rotationDegrees ~/ 90) % 4;
  final int width;
  final int height;
  final int Function(int x, int y) sourceRgb;
  switch (frame) {
    case FaceMeshNv21Image():
      width = frame.width;
      height = frame.height;
      sourceRgb = (int x, int y) => _nv21Pixel(frame, x, y);
    case FaceMeshImage():
      width = frame.width;
      height = frame.height;
      final bool bgra = frame.pixelFormat == FaceMeshPixelFormat.bgra;
      sourceRgb = (int x, int y) {
        final int i = y * frame.bytesPerRow + x * 4;
        final Uint8List p = frame.pixels;
        return bgra
            ? (p[i + 2] << 16) | (p[i + 1] << 8) | p[i]
            : (p[i] << 16) | (p[i + 1] << 8) | p[i + 2];
      };
  }

  final bool quarter = turns.isOdd;
  final int outWidth = quarter ? height : width;
  final int outHeight = quarter ? width : height;
  final Uint8List out = Uint8List(outWidth * outHeight * 4);
  int o = 0;
  for (int y = 0; y < outHeight; y++) {
    for (int x = 0; x < outWidth; x++) {
      // Where this upright pixel sits in the unturned frame.
      final int sx;
      final int sy;
      switch (turns) {
        case 1:
          sx = y;
          sy = height - 1 - x;
        case 2:
          sx = width - 1 - x;
          sy = height - 1 - y;
        case 3:
          sx = width - 1 - y;
          sy = x;
        default:
          sx = x;
          sy = y;
      }
      final int rgb = sourceRgb(sx, sy);
      out[o++] = rgb >> 16;
      out[o++] = (rgb >> 8) & 0xff;
      out[o++] = rgb & 0xff;
      out[o++] = 0xff;
    }
  }
  return GnmImage(out, outWidth, outHeight);
}

/// One NV21 pixel as 0xRRGGBB, with the BT.601 full-range conversion Android
/// cameras use.
int _nv21Pixel(FaceMeshNv21Image frame, int x, int y) {
  final int luma = frame.yPlane[y * frame.yBytesPerRow + x];
  final int chroma = (y >> 1) * frame.vuBytesPerRow + (x & ~1);
  final int v = frame.vuPlane[chroma] - 128;
  final int u = frame.vuPlane[chroma + 1] - 128;
  final int r = (luma + 1.402 * v).round().clamp(0, 255);
  final int g = (luma - 0.344136 * u - 0.714136 * v).round().clamp(0, 255);
  final int b = (luma + 1.772 * u).round().clamp(0, 255);
  return (r << 16) | (g << 8) | b;
}
