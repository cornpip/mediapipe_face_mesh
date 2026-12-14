part of 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';

Future<String> _materializeMeshModel(FaceMeshModel model) async {
  return _materializeAsset(model.assetKey);
}

Future<String> _materializeDetectorModel(FaceDetectionModel model) async {
  return _materializeAsset(model.assetKey);
}

Future<String> _materializeIrisModel() async {
  return _materializeAsset(_defaultIrisModelAsset);
}

Future<String> _materializeBlendshapesModel() async {
  return _materializeAsset(_defaultBlendshapesModelAsset);
}

/// Set in a FaceMeshIsolatePipeline worker. The worker cannot use
/// `rootBundle`, so it asks the isolate that spawned it to cache each model
/// and send back the path.
SendPort? _assetRelayPort;

/// Returns the path of the cache file for the bundled model asset [key].
Future<String> _materializeAsset(String key) async {
  final SendPort? relay = _assetRelayPort;
  if (relay == null) {
    return _cacheAsset(key);
  }
  final ReceivePort reply = ReceivePort();
  relay.send(_AssetRequest(key, reply.sendPort));
  final _AssetReply response = await reply.first as _AssetReply;
  final Object? error = response.error;
  if (error != null) {
    Error.throwWithStackTrace(
      error,
      StackTrace.fromString(response.stackTrace ?? ''),
    );
  }
  return response.path!;
}

Future<String> _cacheAsset(String key) => cacheModelFile(
  key.substring(key.lastIndexOf('/') + 1),
  () => rootBundle.load(key),
);

class _AssetRequest {
  const _AssetRequest(this.key, this.reply);

  final String key;
  final SendPort reply;
}

class _AssetReply {
  const _AssetReply({this.path, this.error, this.stackTrace});

  final String? path;
  final Object? error;
  final String? stackTrace;
}

NormalizedRect _normalizedRectFromBox(
  FaceMeshBox box, {
  required int imageWidth,
  required int imageHeight,
  required double scale,
  bool makeSquare = true,
}) {
  if (imageWidth <= 0 || imageHeight <= 0) {
    throw ArgumentError('Invalid image size: ${imageWidth}x$imageHeight');
  }
  if (!(scale > 0)) {
    throw ArgumentError('scale must be > 0.');
  }
  if (!(box.right > box.left) || !(box.bottom > box.top)) {
    throw ArgumentError('Invalid box: left/top must be < right/bottom.');
  }

  final double clampedLeft = box.left
      .clamp(0.0, imageWidth.toDouble())
      .toDouble();
  final double clampedTop = box.top
      .clamp(0.0, imageHeight.toDouble())
      .toDouble();
  final double clampedRight = box.right
      .clamp(0.0, imageWidth.toDouble())
      .toDouble();
  final double clampedBottom = box.bottom
      .clamp(0.0, imageHeight.toDouble())
      .toDouble();

  final double centerX = (clampedLeft + clampedRight) * 0.5;
  final double centerY = (clampedTop + clampedBottom) * 0.5;

  double width = (clampedRight - clampedLeft).abs();
  double height = (clampedBottom - clampedTop).abs();

  if (makeSquare) {
    final double size = width > height ? width : height;
    width = size;
    height = size;
  }

  width *= scale;
  height *= scale;

  return NormalizedRect(
    xCenter: centerX / imageWidth,
    yCenter: centerY / imageHeight,
    width: width / imageWidth,
    height: height / imageHeight,
    rotation: 0,
  );
}
