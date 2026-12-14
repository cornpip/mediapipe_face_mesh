import 'dart:io';
import 'dart:typed_data';

/// Hash and size of each bundled model, keyed by its file name.
///
/// The hash goes into the cache file name, so a changed model never reuses
/// the file of an older one. The size tells a complete cache file from a
/// truncated one without reading the asset. `test/model_cache_test.dart`
/// checks both against `assets/models`, so update them when a model changes.
const Map<String, ({String hash, int size})> bundledModels = {
  'face_blendshapes.tflite': (hash: '38e30eb9822ba3b7', size: 955312),
  'face_detection_full_range.tflite': (hash: 'b05bf26665c61aa3', size: 1083786),
  'face_detection_full_range_sparse.tflite': (
    hash: '40e7e24f128d1e87',
    size: 676746,
  ),
  'face_detection_short_range.tflite': (hash: '8e58a6e54b8fcee6', size: 229032),
  'face_landmark_with_attention.tflite': (
    hash: '79c4c13db91f2bb7',
    size: 2495952,
  ),
  'face_mesh_v2.tflite': (hash: 'edf7ec208c8d772a', size: 2553590),
  'iris_landmark.tflite': (hash: '554a076a447a75f3', size: 2640568),
  'mediapipe_face_mesh.tflite': (hash: 'ebb5856924430d6f', size: 1242398),
};

/// Where the bundled models are cached, so that native code can open them
/// from a file.
Directory get modelCacheDirectory =>
    Directory('${Directory.systemTemp.path}/mediapipe_face_mesh_cache');

/// The cache file name for the bundled model [fileName], such as
/// `face_mesh_v2-edf7ec208c8d772a.tflite`.
String modelCacheFileName(String fileName) {
  final ({String hash, int size})? model = bundledModels[fileName];
  if (model == null) {
    throw ArgumentError.value(fileName, 'fileName', 'is not a bundled model');
  }
  final int dot = fileName.lastIndexOf('.');
  return '${fileName.substring(0, dot)}-${model.hash}${fileName.substring(dot)}';
}

final Map<String, Future<String>> _pending = <String, Future<String>>{};

/// Returns the path of the cache file for the bundled model [fileName].
///
/// A cache file of the recorded size is used as is, and [load] is not
/// called. Otherwise [load] reads the model and the file is written. Calls
/// for the same file that overlap share one check and one write, so a file
/// is never rewritten while another caller may already be opening it.
Future<String> cacheModelFile(
  String fileName,
  Future<ByteData> Function() load, {
  Directory? directory,
}) {
  final Directory dir = directory ?? modelCacheDirectory;
  final String path = '${dir.path}/${modelCacheFileName(fileName)}';
  final Future<String>? pending = _pending[path];
  if (pending != null) {
    return pending;
  }
  final Future<String> result = _ensure(
    dir,
    File(path),
    bundledModels[fileName]!.size,
    fileName,
    load,
  );
  _pending[path] = result;
  // A block body, so that the callback returns nothing for whenComplete to
  // wait on.
  result.whenComplete(() {
    _pending.remove(path);
  }).ignore();
  return result;
}

Future<String> _ensure(
  Directory dir,
  File file,
  int size,
  String fileName,
  Future<ByteData> Function() load,
) async {
  if (await _isComplete(file, size)) {
    return file.path;
  }
  final ByteData data = await load();
  if (data.lengthInBytes != size) {
    throw StateError(
      '$fileName is ${data.lengthInBytes} bytes, but $size bytes are '
      'recorded for it in bundledModels.',
    );
  }
  await dir.create(recursive: true);
  await file.writeAsBytes(Uint8List.sublistView(data), flush: true);
  return file.path;
}

Future<bool> _isComplete(File file, int size) async {
  try {
    return await file.length() == size;
  } on FileSystemException {
    return false;
  }
}
