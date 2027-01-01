import 'package:meta/meta.dart';
import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import '../model_cache.dart';

/// Where one of the two GNM files is downloaded from, and what it must be.
@experimental
class GnmHeadFileSource {
  /// Creates a source. [hash] is the file's 64-bit FNV-1a as 16 hex digits.
  const GnmHeadFileSource({
    required this.url,
    required this.size,
    required this.hash,
  });

  /// Where the file is.
  final Uri url;

  /// Its size in bytes.
  final int size;

  /// Its 64-bit FNV-1a hash as 16 hex digits.
  final String hash;
}

/// Where the two files a GNM head needs are downloaded from.
///
/// They are too large to ship in the package: the landmark model is 33 MB
/// and the fit data 22 MB. Neither is of use without the other, so they
/// are downloaded together.
@experimental
class GnmHeadSources {
  /// Creates the sources from one for each file.
  const GnmHeadSources({required this.landmarkModel, required this.fitData});

  /// The pinned files where the package keeps them: a release of its
  /// repository on GitHub that is not changed once published.
  factory GnmHeadSources.pinned() => GnmHeadSources.under(
    Uri.parse(
      'https://github.com/cornpip/mediapipe_face_mesh/releases/download/'
      'gnm-data-v5/',
    ),
  );

  /// The pinned files `glr_edge_xxs.tflite` and `gnm_fit.bin` under [base],
  /// which ends with a slash, for an app that serves them itself.
  factory GnmHeadSources.under(Uri base) => GnmHeadSources(
    landmarkModel: GnmHeadFileSource(
      url: base.resolve('glr_edge_xxs.tflite'),
      size: 33359088,
      hash: '56a8879feb243925',
    ),
    fitData: GnmHeadFileSource(
      url: base.resolve('gnm_fit.bin'),
      size: 22450192,
      hash: 'ee6658898a950f79',
    ),
  );

  /// GNM's small landmark model, `glr_edge_xxs.tflite`.
  final GnmHeadFileSource landmarkModel;

  /// The parts of GNM's head model the fit needs.
  final GnmHeadFileSource fitData;
}

/// The two files a GNM head needs, on this device.
@experimental
class GnmHeadFiles {
  /// Names two files that are already on this device.
  const GnmHeadFiles({
    required this.landmarkModelPath,
    required this.fitDataPath,
  });

  /// The landmark model, for `GnmLandmarker.fromFile`.
  final String landmarkModelPath;

  /// The fit data, for `GnmFitData.parse` and `fitGnmHeadInBackground`.
  final String fitDataPath;

  /// The fit data's bytes.
  Future<ByteData> readFitData() async =>
      ByteData.sublistView(await File(fitDataPath).readAsBytes());

  /// The files of [sources], by default [GnmHeadSources.pinned], when both
  /// are already downloaded, else null.
  ///
  /// Only their sizes are checked. [download] checks the hash before a file
  /// gets its final name.
  static Future<GnmHeadFiles?> cached({
    GnmHeadSources? sources,
    Directory? directory,
  }) async {
    sources ??= GnmHeadSources.pinned();
    final Directory dir = directory ?? gnmHeadCacheDirectory;
    final File model = _fileFor(dir, sources.landmarkModel);
    final File data = _fileFor(dir, sources.fitData);
    if (await _hasSize(model, sources.landmarkModel.size) &&
        await _hasSize(data, sources.fitData.size)) {
      return GnmHeadFiles(
        landmarkModelPath: model.path,
        fitDataPath: data.path,
      );
    }
    return null;
  }

  /// Downloads whichever of the two files is missing and returns both.
  /// They come from [sources], by default [GnmHeadSources.pinned].
  ///
  /// [onProgress] gets the bytes received so far and the total, over both
  /// files. Throws [GnmHeadDownloadException] when a download fails or a
  /// file is not the one [sources] describes. Nothing is left under a
  /// file's final name in that case.
  ///
  /// The files go to [directory], by default [gnmHeadCacheDirectory]. That
  /// is under the system's temporary directory, which Android empties when
  /// the app is updated, and then this downloads again. Pass a directory
  /// the app keeps, such as its support directory, to avoid that.
  ///
  /// A call made while another is fetching the same files into the same
  /// directory waits for that one and gets its result. Its [onProgress] is
  /// not called. A server that sends nothing for [timeout] fails the
  /// download.
  static Future<GnmHeadFiles> download({
    GnmHeadSources? sources,
    Directory? directory,
    void Function(int received, int total)? onProgress,
    Duration timeout = const Duration(seconds: 30),
  }) {
    sources ??= GnmHeadSources.pinned();
    final Directory dir = directory ?? gnmHeadCacheDirectory;
    final String key =
        '${dir.absolute.path}|${sources.landmarkModel.hash}|'
        '${sources.fitData.hash}';
    return _running[key] ??= _download(sources, dir, onProgress, timeout)
        .whenComplete(() {
          // Not an arrow: remove returns the future, and whenComplete would
          // then wait for it, which is this one.
          _running.remove(key);
        });
  }

  static final Map<String, Future<GnmHeadFiles>> _running =
      <String, Future<GnmHeadFiles>>{};

  static Future<GnmHeadFiles> _download(
    GnmHeadSources sources,
    Directory dir,
    void Function(int received, int total)? onProgress,
    Duration timeout,
  ) async {
    try {
      await dir.create(recursive: true);
    } on FileSystemException catch (error) {
      throw GnmHeadDownloadException('${dir.path} could not be made: $error');
    }
    final List<GnmHeadFileSource> all = <GnmHeadFileSource>[
      sources.landmarkModel,
      sources.fitData,
    ];
    final int total = all.fold(
      0,
      (int sum, GnmHeadFileSource s) => sum + s.size,
    );
    int done = 0;
    final HttpClient client = HttpClient()..connectionTimeout = timeout;
    try {
      for (final GnmHeadFileSource source in all) {
        final File file = _fileFor(dir, source);
        if (!await _hasSize(file, source.size)) {
          final int before = done;
          await _fetch(client, source, file, timeout, (int received) {
            onProgress?.call(before + received, total);
          });
        }
        done += source.size;
        onProgress?.call(done, total);
      }
    } finally {
      client.close(force: true);
    }
    return GnmHeadFiles(
      landmarkModelPath: _fileFor(dir, sources.landmarkModel).path,
      fitDataPath: _fileFor(dir, sources.fitData).path,
    );
  }
}

/// A GNM file could not be downloaded, or was not the expected file.
@experimental
class GnmHeadDownloadException implements Exception {
  /// Creates the exception.
  GnmHeadDownloadException(this.message);

  /// What went wrong.
  final String message;

  @override
  String toString() => 'GnmHeadDownloadException: $message';
}

/// Where [GnmHeadFiles.download] keeps the files by default.
@experimental
Directory get gnmHeadCacheDirectory =>
    Directory('${modelCacheDirectory.path}/gnm_head');

File _fileFor(Directory dir, GnmHeadFileSource source) {
  final String name = source.url.pathSegments.isEmpty
      ? 'file'
      : source.url.pathSegments.last;
  final int dot = name.lastIndexOf('.');
  final String stem = dot <= 0 ? name : name.substring(0, dot);
  final String extension = dot <= 0 ? '' : name.substring(dot);
  return File('${dir.path}/$stem-${source.hash}$extension');
}

Future<bool> _hasSize(File file, int size) async {
  try {
    return await file.length() == size;
  } on FileSystemException {
    return false;
  }
}

Future<void> _fetch(
  HttpClient client,
  GnmHeadFileSource source,
  File file,
  Duration timeout,
  void Function(int received) onReceived,
) async {
  final File part = File('${file.path}.part');
  IOSink? sink;
  try {
    final HttpClientRequest request = await client.getUrl(source.url);
    final HttpClientResponse response = await request.close().timeout(timeout);
    if (response.statusCode != HttpStatus.ok) {
      await response.drain<void>();
      throw GnmHeadDownloadException(
        '${source.url} answered ${response.statusCode}.',
      );
    }
    sink = part.openWrite();
    final FnvHash hash = FnvHash();
    int received = 0;
    await for (final List<int> chunk in response.timeout(timeout)) {
      hash.add(chunk);
      sink.add(chunk);
      received += chunk.length;
      if (received > source.size) {
        break;
      }
      onReceived(received);
    }
    await sink.close();
    sink = null;
    if (received != source.size || hash.hex != source.hash) {
      throw GnmHeadDownloadException(
        '${source.url} is not the expected file '
        '($received bytes, hash ${hash.hex}).',
      );
    }
    await part.rename(file.path);
  } on GnmHeadDownloadException {
    rethrow;
  } on Exception catch (error) {
    throw GnmHeadDownloadException('${source.url} could not be read: $error');
  } finally {
    try {
      await sink?.close();
      if (await part.exists()) {
        await part.delete();
      }
    } on FileSystemException {
      // The part file stays. The next download writes over it.
    }
  }
}

/// 64-bit FNV-1a over the bytes added so far, the hash the package records
/// for its model files.
class FnvHash {
  // Two 32-bit halves, so the product wraps at 64 bits without relying on
  // how the platform's integers overflow.
  int _high = 0xcbf29ce4;
  int _low = 0x84222325;

  /// Adds [bytes].
  void add(List<int> bytes) {
    int high = _high, low = _low;
    for (int i = 0; i < bytes.length; i++) {
      low ^= bytes[i];
      // Times the prime 0x100000001b3, which is 2^40 + 0x1b3.
      final int lowProduct = low * 0x1b3;
      high = (high * 0x1b3 + (lowProduct >>> 32) + (low << 8)) & 0xffffffff;
      low = lowProduct & 0xffffffff;
    }
    _high = high;
    _low = low;
  }

  /// The hash as 16 hex digits.
  String get hex =>
      _high.toRadixString(16).padLeft(8, '0') +
      _low.toRadixString(16).padLeft(8, '0');
}
