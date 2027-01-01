import 'package:meta/meta.dart';
import 'dart:math' as math;
import 'dart:typed_data';

import '../../tflite_interpreter.dart';

import 'frame_image.dart';

/// The 729 GNM landmarks of one photo.
@experimental
class GnmLandmarks {
  /// Creates the landmarks of one photo.
  GnmLandmarks(this.points, this.sigmas, this.cropSide, this.passes);

  /// x, y for each landmark, in pixels of the photo.
  final Float32List points;

  /// How unsure the model is of each landmark, as a fraction of the crop it
  /// looked at. The fit trusts a landmark less the larger this is.
  final Float32List sigmas;

  /// Side, in pixels of the photo, of the crop the model last looked at.
  final double cropSide;

  /// [sigmas] in pixels of the photo.
  Float32List get pixelSigmas {
    final Float32List out = Float32List(sigmas.length);
    for (int i = 0; i < out.length; i++) {
      out[i] = sigmas[i] * cropSide;
    }
    return out;
  }

  /// How many times the model ran.
  final int passes;

  /// How many landmarks there are.
  int get count => sigmas.length;
}

/// A square region of a photo that the model looks at. It may reach outside
/// the photo, where it reads as black.
@experimental
class GnmRegion {
  /// Creates a region from its top left corner and side, in pixels.
  const GnmRegion(this.left, this.top, this.side);

  /// Left edge, in pixels of the photo.
  final double left;

  /// Top edge, in pixels of the photo.
  final double top;

  /// Side length, in pixels of the photo.
  final double side;

  /// The square the model first looks at: the whole photo, centered.
  factory GnmRegion.ofImage(int width, int height) =>
      GnmRegion.around(0, 0, width.toDouble(), height.toDouble(), expansion: 0);

  /// The square around a box, grown on every side by [expansion] of its size.
  factory GnmRegion.around(
    double left,
    double top,
    double right,
    double bottom, {
    double expansion = GnmLandmarker.expansion,
  }) {
    final double side = math.max(right - left, bottom - top) * (1 + expansion);
    return GnmRegion(
      (left + right - side) / 2,
      (top + bottom - side) / 2,
      side,
    );
  }
}

/// Runs GNM's small landmark model (GLR `edge_xxs`) the way GNM's own
/// pipeline does: there is no separate face detector. The model first looks
/// at the whole photo, then at the box its own landmarks span, and so on
/// until the box settles.
@experimental
class GnmLandmarker {
  GnmLandmarker._(this._interpreter, this._points, this._variances);

  /// Side of the square the model reads.
  static const int size = 448;

  /// How far past its landmarks' box the model wants to see.
  static const double expansion = 0.2;

  /// Most looks at the photo while the box settles. This and the two
  /// below are GNM's `IterativeDetector` defaults.
  static const int detectorPasses = 3;

  /// How much two successive boxes must overlap to count as settled.
  static const double convergenceIou = 0.95;

  /// Passes after the first one on the detected box.
  static const int refinementPasses = 2;

  final TfliteInterpreter _interpreter;

  /// Which outputs hold the points and their variances.
  final int _points;
  final int _variances;
  final Uint8List _input = Uint8List(size * size * 3);

  /// Opens the landmark model at [path], the file `GnmHeadFiles` names as
  /// `landmarkModelPath`. Throws [TfliteException] when it cannot be read
  /// and [StateError] when it is another model.
  factory GnmLandmarker.fromFile(String path, {int threads = 4}) {
    final TfliteInterpreter interpreter = TfliteInterpreter.fromFile(
      path,
      threads: threads,
    );
    int? points;
    int? variances;
    final List<TfliteTensorInfo> outputs = interpreter.outputs;
    for (int i = 0; i < outputs.length; i++) {
      final List<int> shape = outputs[i].shape;
      if (shape.isNotEmpty && shape.last == 2) {
        points = i;
      } else {
        variances = i;
      }
    }
    if (points == null || variances == null) {
      interpreter.close();
      throw StateError('$path is not the GNM landmark model.');
    }
    return GnmLandmarker._(interpreter, points, variances);
  }

  /// Releases the model.
  void close() => _interpreter.close();

  /// The landmarks of the one face in [image], or null when the model finds
  /// none.
  GnmLandmarks? detect(GnmImage image) {
    int passes = 0;
    GnmRegion roi = GnmRegion.ofImage(image.width, image.height);
    _Box? box;
    for (int step = 0; step < detectorPasses; step++) {
      final GnmLandmarks prediction = _predict(image, roi);
      passes++;
      final _Box? current = _Box.around(prediction.points, image);
      if (current == null) {
        return null;
      }
      final bool settled = box != null && box.iou(current) >= convergenceIou;
      box = current;
      if (settled) {
        break;
      }
      roi = current.roi;
    }

    GnmLandmarks prediction = _predict(image, box!.roi);
    passes++;
    for (int step = 0; step < refinementPasses; step++) {
      final _Box? refined = _Box.around(prediction.points, image);
      if (refined == null) {
        break;
      }
      prediction = _predict(image, refined.roi);
      passes++;
    }
    return GnmLandmarks(
      prediction.points,
      prediction.sigmas,
      prediction.cropSide,
      passes,
    );
  }

  /// The landmarks from one look at [roi] of [image], for a head whose
  /// place is already known, as from the face mesh or a tracker. [detect]
  /// finds the place itself and runs the model several times for it. This
  /// runs it once, and once more for each of [refinements], each time on
  /// the box of the landmarks it has just found.
  ///
  /// [roi] should hold the whole head with some room around it, as
  /// [GnmRegion.around] the head's landmarks does. Null when what the model
  /// finds there is not a face in the photo. A refinement that finds none
  /// is left out, and the landmarks before it are returned.
  GnmLandmarks? detectIn(GnmImage image, GnmRegion roi, {int refinements = 0}) {
    GnmLandmarks prediction = _predict(image, roi);
    _Box? box = _Box.around(prediction.points, image);
    if (box == null) {
      return null;
    }
    int passes = 1;
    for (int step = 0; step < refinements; step++) {
      final GnmLandmarks refined = _predict(image, box!.roi);
      passes++;
      box = _Box.around(refined.points, image);
      if (box == null) {
        break;
      }
      prediction = refined;
    }
    return GnmLandmarks(
      prediction.points,
      prediction.sigmas,
      prediction.cropSide,
      passes,
    );
  }

  GnmLandmarks _predict(GnmImage image, GnmRegion roi) {
    cropInto(_input, image, roi);
    _interpreter.setInput(0, _input);
    _interpreter.invoke();
    final Float32List raw = _interpreter.outputData(_points) as Float32List;
    final Float32List variances =
        _interpreter.outputData(_variances) as Float32List;
    final double scale = roi.side / size;
    for (int i = 0; i < raw.length; i += 2) {
      raw[i] = roi.left + raw[i] * scale;
      raw[i + 1] = roi.top + raw[i + 1] * scale;
    }
    final Float32List sigmas = Float32List(variances.length);
    for (int i = 0; i < sigmas.length; i++) {
      sigmas[i] = math.sqrt(math.max(variances[i], 0)) / size;
    }
    return GnmLandmarks(raw, sigmas, roi.side, 1);
  }
}

/// Fills [out] (RGB, [GnmLandmarker.size] squared) with [roi] of [image].
///
/// Matches GNM's OpenCV crop: output pixel (u, v) reads the photo at
/// `roi.left + u * step`, bilinear, black outside the photo. A crop that
/// shrinks the photo a lot averages several samples per pixel so it does not
/// alias.
void cropInto(Uint8List out, GnmImage image, GnmRegion roi) {
  const int size = GnmLandmarker.size;
  final double step = roi.side / size;
  final int taps = math.max(1, (step / 2).ceil());
  final Uint8List source = image.pixels;
  final int width = image.width;
  final int height = image.height;
  final double weight = 1 / (taps * taps);

  int o = 0;
  for (int v = 0; v < size; v++) {
    for (int u = 0; u < size; u++) {
      double r = 0;
      double g = 0;
      double b = 0;
      for (int ty = 0; ty < taps; ty++) {
        final double y = roi.top + (v + (ty + 0.5) / taps - 0.5) * step;
        final int y0 = y.floor();
        final double fy = y - y0;
        for (int tx = 0; tx < taps; tx++) {
          final double x = roi.left + (u + (tx + 0.5) / taps - 0.5) * step;
          final int x0 = x.floor();
          final double fx = x - x0;
          for (int corner = 0; corner < 4; corner++) {
            final int px = x0 + (corner & 1);
            final int py = y0 + (corner >> 1);
            if (px < 0 || py < 0 || px >= width || py >= height) {
              continue;
            }
            final double w =
                ((corner & 1) == 0 ? 1 - fx : fx) *
                ((corner >> 1) == 0 ? 1 - fy : fy);
            final int i = (py * width + px) * 4;
            r += source[i] * w;
            g += source[i + 1] * w;
            b += source[i + 2] * w;
          }
        }
      }
      out[o++] = (r * weight).round().clamp(0, 255);
      out[o++] = (g * weight).round().clamp(0, 255);
      out[o++] = (b * weight).round().clamp(0, 255);
    }
  }
}

/// The tight box around a set of landmarks.
class _Box {
  const _Box(this.left, this.top, this.right, this.bottom);

  final double left;
  final double top;
  final double right;
  final double bottom;

  /// Null when the landmarks are not a face in the photo: not finite,
  /// collapsed to a point, or entirely outside it.
  static _Box? around(Float32List points, GnmImage image) {
    double left = double.infinity;
    double top = double.infinity;
    double right = double.negativeInfinity;
    double bottom = double.negativeInfinity;
    for (int i = 0; i < points.length; i += 2) {
      final double x = points[i];
      final double y = points[i + 1];
      if (!x.isFinite || !y.isFinite) {
        return null;
      }
      left = math.min(left, x);
      right = math.max(right, x);
      top = math.min(top, y);
      bottom = math.max(bottom, y);
    }
    if (!(right - left >= 1) ||
        !(bottom - top >= 1) ||
        right <= 0 ||
        bottom <= 0 ||
        left >= image.width ||
        top >= image.height) {
      return null;
    }
    return _Box(left, top, right, bottom);
  }

  GnmRegion get roi => GnmRegion.around(left, top, right, bottom);

  double iou(_Box other) {
    final double w = math.min(right, other.right) - math.max(left, other.left);
    final double h = math.min(bottom, other.bottom) - math.max(top, other.top);
    if (w <= 0 || h <= 0) {
      return 0;
    }
    final double both = w * h;
    final double either =
        (right - left) * (bottom - top) +
        (other.right - other.left) * (other.bottom - other.top) -
        both;
    return both / either;
  }
}
