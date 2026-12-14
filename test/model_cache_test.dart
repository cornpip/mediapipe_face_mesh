import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mediapipe_face_mesh/src/model_cache.dart';

/// 64-bit FNV-1a, the hash recorded in [bundledModels].
String fnv1a64(Uint8List bytes) {
  int hash = 0xcbf29ce484222325;
  for (final int byte in bytes) {
    hash = (hash ^ byte) * 0x100000001b3;
  }
  // Dart ints are signed, so print the two 32-bit halves.
  String half(int value) => value.toRadixString(16).padLeft(8, '0');
  return half(hash >>> 32) + half(hash & 0xffffffff);
}

void main() {
  test('records the hash and size of every bundled model', () {
    final List<File> models = Directory('assets/models')
        .listSync()
        .whereType<File>()
        .where((File file) => file.path.endsWith('.tflite'))
        .toList();
    expect(models, isNotEmpty);
    final Map<String, ({String hash, int size})> actual = {
      for (final File file in models)
        file.uri.pathSegments.last: (
          hash: fnv1a64(file.readAsBytesSync()),
          size: file.lengthSync(),
        ),
    };
    final String entries = [
      for (final MapEntry<String, ({String hash, int size})> entry
          in actual.entries.toList()..sort((a, b) => a.key.compareTo(b.key)))
        "  '${entry.key}': (hash: '${entry.value.hash}', "
            'size: ${entry.value.size}),',
    ].join('\n');
    expect(
      bundledModels,
      actual,
      reason:
          'Replace the entries of bundledModels in lib/src/model_cache.dart '
          'with\n$entries\n',
    );
  });

  test('puts the model hash in the cache file name', () {
    expect(
      modelCacheFileName('face_mesh_v2.tflite'),
      'face_mesh_v2-edf7ec208c8d772a.tflite',
    );
    expect(() => modelCacheFileName('other.tflite'), throwsArgumentError);
  });

  group('cacheModelFile', () {
    const String name = 'face_detection_short_range.tflite';
    final int size = bundledModels[name]!.size;
    late Directory dir;
    late int loads;

    Future<ByteData> load() async {
      loads++;
      return ByteData(size);
    }

    setUp(() {
      dir = Directory.systemTemp.createTempSync('model_cache_test');
      loads = 0;
    });
    tearDown(() => dir.deleteSync(recursive: true));

    test('writes a missing file, then uses it without loading', () async {
      final String path = await cacheModelFile(name, load, directory: dir);
      expect(path, endsWith(modelCacheFileName(name)));
      expect(File(path).lengthSync(), size);
      expect(loads, 1);

      expect(await cacheModelFile(name, load, directory: dir), path);
      expect(loads, 1);
    });

    test('rewrites a truncated file', () async {
      final File file = File('${dir.path}/${modelCacheFileName(name)}')
        ..writeAsBytesSync(Uint8List(size ~/ 2));

      await cacheModelFile(name, load, directory: dir);
      expect(file.lengthSync(), size);
      expect(loads, 1);
    });

    test('shares one load and write among overlapping calls', () async {
      final List<String> paths = await Future.wait([
        for (int i = 0; i < 8; i++) cacheModelFile(name, load, directory: dir),
      ]);
      expect(paths.toSet(), hasLength(1));
      expect(loads, 1);
      expect(dir.listSync(), hasLength(1));
    });

    test('rejects a model whose size does not match the record', () async {
      await expectLater(
        cacheModelFile(name, () async => ByteData(1), directory: dir),
        throwsStateError,
      );
      expect(dir.listSync(), isEmpty);
    });
  });
}
