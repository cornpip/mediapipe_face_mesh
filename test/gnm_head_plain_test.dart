import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:mediapipe_face_mesh/gnm_head.dart';
import 'package:mediapipe_face_mesh/mediapipe_face_mesh.dart';
import 'package:mediapipe_face_mesh/src/gnm/dense_landmarks.dart' show cropInto;
import 'package:mediapipe_face_mesh/src/gnm/gnm_files.dart' show FnvHash;
import 'package:mediapipe_face_mesh/src/gnm/head_tracker.dart'
    show solveHeadPose;

/// The parts of `gnm_head.dart` that need none of GNM's files.
void main() {
  String hashOf(List<int> bytes) => (FnvHash()..add(bytes)).hex;

  test('the hash is 64-bit FNV-1a', () {
    expect(hashOf(<int>[]), 'cbf29ce484222325');
    expect(hashOf('a'.codeUnits), 'af63dc4c8601ec8c');
    expect(hashOf('foobar'.codeUnits), '85944171f73967e8');
    // In pieces it is the same hash.
    expect(
      (FnvHash()
            ..add('foo'.codeUnits)
            ..add('bar'.codeUnits))
          .hex,
      '85944171f73967e8',
    );
  });

  group('download', () {
    late HttpServer server;
    late Directory directory;
    final Uint8List model = Uint8List.fromList(
      List<int>.generate(70000, (int i) => i * 7 % 256),
    );
    final Uint8List data = Uint8List.fromList(
      List<int>.generate(30000, (int i) => i * 13 % 256),
    );
    int requests = 0;

    setUp(() async {
      requests = 0;
      directory = Directory.systemTemp.createTempSync('gnm_head_test');
      server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      server.listen((HttpRequest request) async {
        requests++;
        final String path = request.uri.path;
        if (path == '/stall/model.tflite') {
          // Answers, then sends nothing.
          request.response.contentLength = model.length;
          request.response.add(model.sublist(0, 10));
          await request.response.flush();
          return;
        }
        if (path.startsWith('/none/')) {
          request.response.statusCode = HttpStatus.notFound;
        } else if (path.endsWith('model.tflite')) {
          request.response.add(model);
        } else if (path.endsWith('fit.bin')) {
          request.response.add(data);
        } else {
          request.response.statusCode = HttpStatus.notFound;
        }
        await request.response.close();
      });
    });

    tearDown(() async {
      await server.close(force: true);
      directory.deleteSync(recursive: true);
    });

    GnmHeadSources sources({String folder = '', String? dataHash}) {
      final Uri base = Uri.parse('http://127.0.0.1:${server.port}/$folder');
      return GnmHeadSources(
        landmarkModel: GnmHeadFileSource(
          url: base.resolve('model.tflite'),
          size: model.length,
          hash: hashOf(model),
        ),
        fitData: GnmHeadFileSource(
          url: base.resolve('fit.bin'),
          size: data.length,
          hash: dataHash ?? hashOf(data),
        ),
      );
    }

    test('fetches both files once and finds them again', () async {
      expect(
        await GnmHeadFiles.cached(sources: sources(), directory: directory),
        isNull,
      );
      final List<int> progress = <int>[];
      final GnmHeadFiles files = await GnmHeadFiles.download(
        sources: sources(),
        directory: directory,
        onProgress: (int received, int total) {
          expect(total, model.length + data.length);
          progress.add(received);
        },
      );
      expect(File(files.landmarkModelPath).readAsBytesSync(), model);
      expect((await files.readFitData()).buffer.asUint8List(), data);
      expect(progress.last, model.length + data.length);
      expect(requests, 2);

      final GnmHeadFiles? again = await GnmHeadFiles.cached(
        sources: sources(),
        directory: directory,
      );
      expect(again!.fitDataPath, files.fitDataPath);
      await GnmHeadFiles.download(sources: sources(), directory: directory);
      expect(requests, 2);
    });

    test('two calls at once share one download', () async {
      final List<GnmHeadFiles> both = await Future.wait(<Future<GnmHeadFiles>>[
        GnmHeadFiles.download(sources: sources(), directory: directory),
        GnmHeadFiles.download(sources: sources(), directory: directory),
      ]);
      expect(both[0].fitDataPath, both[1].fitDataPath);
      expect(requests, 2);
    });

    test('a file with another hash is refused and not kept', () async {
      final GnmHeadSources wrong = sources(dataHash: '0000000000000000');
      await expectLater(
        GnmHeadFiles.download(sources: wrong, directory: directory),
        throwsA(isA<GnmHeadDownloadException>()),
      );
      expect(
        await GnmHeadFiles.cached(sources: wrong, directory: directory),
        isNull,
      );
      expect(
        directory.listSync().where(
          (FileSystemEntity f) => f.path.endsWith('.part'),
        ),
        isEmpty,
      );
    });

    test('a missing file and a stalled server both fail', () async {
      await expectLater(
        GnmHeadFiles.download(
          sources: sources(folder: 'none/x/'),
          directory: directory,
        ),
        throwsA(isA<GnmHeadDownloadException>()),
      );
      await expectLater(
        GnmHeadFiles.download(
          sources: sources(folder: 'stall/'),
          directory: directory,
          timeout: const Duration(milliseconds: 300),
        ),
        throwsA(isA<GnmHeadDownloadException>()),
      );
    });
  });

  test('a frame is turned upright', () {
    // Two pixels side by side: red, then green.
    final FaceMeshImage frame = FaceMeshImage(
      pixels: Uint8List.fromList(<int>[255, 0, 0, 255, 0, 255, 0, 255]),
      width: 2,
      height: 1,
    );
    expect(gnmUprightSize(frame, 0), (2, 1));
    expect(gnmUprightSize(frame, 90), (1, 2));
    final GnmImage same = gnmUprightImage(frame, 0);
    expect(same.pixels.sublist(0, 3), <int>[255, 0, 0]);
    // A quarter turn clockwise puts the left pixel on top.
    final GnmImage turned = gnmUprightImage(frame, 90);
    expect((turned.width, turned.height), (1, 2));
    expect(turned.pixels.sublist(0, 3), <int>[255, 0, 0]);
    expect(turned.pixels.sublist(4, 7), <int>[0, 255, 0]);
    // Half a turn swaps them.
    expect(gnmUprightImage(frame, 180).pixels.sublist(0, 3), <int>[0, 255, 0]);

    final FaceMeshImage bgra = FaceMeshImage(
      pixels: Uint8List.fromList(<int>[255, 0, 0, 255, 0, 255, 0, 255]),
      width: 2,
      height: 1,
      pixelFormat: FaceMeshPixelFormat.bgra,
    );
    expect(gnmUprightImage(bgra, 0).pixels.sublist(0, 3), <int>[0, 0, 255]);
  });

  test('a crop of the whole picture is the picture, and black outside', () {
    const int size = GnmLandmarker.size;
    final Uint8List pixels = Uint8List(size * size * 4);
    for (int i = 0; i < size * size; i++) {
      pixels[i * 4] = i % 251;
      pixels[i * 4 + 1] = i % 241;
      pixels[i * 4 + 2] = i % 239;
      pixels[i * 4 + 3] = 255;
    }
    final GnmImage image = GnmImage(pixels, size, size);
    final Uint8List out = Uint8List(size * size * 3);
    cropInto(out, image, GnmRegion.ofImage(size, size));
    for (final int i in <int>[0, 1, size + 5, size * size - 1]) {
      expect(out.sublist(i * 3, i * 3 + 3), pixels.sublist(i * 4, i * 4 + 3));
    }
    cropInto(out, image, const GnmRegion(5000, 5000, 448));
    expect(out.every((int v) => v == 0), isTrue);
  });

  test('a region around a box is a square with room on every side', () {
    final GnmRegion roi = GnmRegion.around(100, 200, 300, 300);
    expect(roi.side, closeTo(240, 1e-9));
    expect(roi.left, closeTo(80, 1e-9));
    expect(roi.top, closeTo(130, 1e-9));
  });

  test('the scan takes each pose once it is held', () {
    final GnmHeadScan scan = GnmHeadScan();
    double time = 0;
    GnmHeadScanStep? hold(double yaw, double pitch) {
      GnmHeadScanStep? taken;
      for (int i = 0; i < 3 && taken == null; i++) {
        taken = scan.offer(pitch: pitch, yaw: yaw, time: time);
        time += 10;
      }
      return taken;
    }

    // The camera sees the level head a little turned. Later poses count
    // from there.
    expect(hold(3, 5)!.name, 'front');
    expect(scan.taken, 1);
    // Still facing front is not the next pose.
    expect(hold(3, 5), isNull);
    expect(scan.inPose, isFalse);
    expect(hold(33, 5)!.name, 'left');
    expect(hold(-27, 5)!.name, 'right');
    expect(hold(3, -12)!.name, 'up');
    expect(scan.isDone, isFalse);
    expect(hold(3, 22)!.name, 'down');
    expect(scan.isDone, isTrue);
    expect(scan.current, isNull);
    expect(hold(3, 5), isNull);
  });

  test('a pose is found again from the points it made', () {
    final math.Random random = math.Random(7);
    const int n = 40, width = 480, height = 720;
    final Float64List model = Float64List.fromList(<double>[
      for (int i = 0; i < n * 3; i++) (random.nextDouble() - 0.5) * 0.16,
    ]);
    // Facing the camera, turned a little about the vertical axis.
    const double yaw = 0.25;
    final Float64List r = Float64List.fromList(<double>[
      math.cos(yaw), 0, math.sin(yaw), //
      0, -1, 0,
      math.sin(yaw), 0, -math.cos(yaw),
    ]);
    final Float64List t = Float64List.fromList(<double>[0.02, -0.03, 0.55]);
    const double focal = 720;
    final Float64List image = Float64List(n * 2);
    for (int i = 0; i < n; i++) {
      final double x = model[i * 3], y = model[i * 3 + 1], z = model[i * 3 + 2];
      final double depth = r[6] * x + r[7] * y + r[8] * z + t[2];
      image[i * 2] =
          focal * (r[0] * x + r[1] * y + r[2] * z + t[0]) / depth + width / 2;
      image[i * 2 + 1] =
          focal * (r[3] * x + r[4] * y + r[5] * z + t[1]) / depth + height / 2;
    }
    final GnmHeadPose pose = solveHeadPose(
      model,
      image,
      width: width,
      height: height,
      steps: 30,
    );
    expect(pose.error, lessThan(0.01));
    expect(pose.focal, focal);
    for (int i = 0; i < 3; i++) {
      expect(pose.translation[i], closeTo(t[i], 1e-4));
    }
    for (int i = 0; i < 9; i++) {
      expect(pose.rotation[i], closeTo(r[i], 1e-4));
    }
  });

  group('fit data', () {
    /// The smallest file of the layout: one of everything, three vertices.
    Uint8List tiny() {
      const int n = 1, ids = 1, exps = 1, v = 3, joints = 1, t = 1, x = 1;
      final BytesBuilder out = BytesBuilder();
      void i32(int value) => out.add(
        (ByteData(4)..setInt32(0, value, Endian.little)).buffer.asUint8List(),
      );
      void f32(int count) => out.add(Uint8List(count * 4));
      out.add('GNMF'.codeUnits);
      for (final int value in <int>[5, n, ids, exps, v, joints, t]) {
        i32(value);
      }
      i32(0); // landmark
      i32(2); // landmarkVertex
      f32(n * 3 + ids * n * 3 + exps * n * 3 + v * 3 + joints * 3);
      f32(ids * joints * 3 + ids);
      out.add(Uint8List(ids * v * 3)); // identityAll
      out.add(<int>[0, 0, 1, 0, 2, 0]); // one triangle
      i32(x);
      out.add(
        (ByteData(4)..setFloat32(0, 0.5, Endian.little)).buffer.asUint8List(),
      );
      out.add(Uint8List(x * v * 3));
      out.add(Uint8List(t * 12)); // uvs
      out.add(<int>[0, 0, 6]); // parts
      return out.toBytes();
    }

    test('a whole file is read', () {
      final ByteData data = ByteData.sublistView(tiny());
      final GnmFitData model = GnmFitData.parse(data);
      expect(model.landmarkCount, 1);
      expect(model.identityCount, 1);
      expect(model.triangles, <int>[0, 1, 2]);
      expect(model.vertexParts, <int>[0, 0, 6]);
      final GnmHeadExpressions expressions = GnmHeadExpressions.parse(data);
      expect(expressions.count, 1);
      expect(expressions.vertexCount, 3);
      expect(expressions.scale[0], 0.5);
    });

    test('a cut or foreign file is a FormatException', () {
      final Uint8List whole = tiny();
      for (final int length in <int>[0, 10, 40, whole.length - 1]) {
        final ByteData cut = ByteData.sublistView(whole, 0, length);
        expect(() => GnmFitData.parse(cut), throwsFormatException);
        expect(() => GnmHeadExpressions.parse(cut), throwsFormatException);
      }
      final Uint8List other = Uint8List.fromList(whole)..[0] = 0x58;
      expect(
        () => GnmFitData.parse(ByteData.sublistView(other)),
        throwsFormatException,
      );
      // A count far past the file's length.
      final Uint8List huge = Uint8List.fromList(whole);
      ByteData.sublistView(huge).setInt32(20, 1 << 19, Endian.little);
      expect(
        () => GnmFitData.parse(ByteData.sublistView(huge)),
        throwsFormatException,
      );
    });
  });

  group('the built-in head', () {
    test('has every part, with texture coordinates', () {
      for (final GnmHeadPart part in GnmHeadPart.values) {
        final GnmMesh mesh = GnmHeadRig.average(part: part).neutral;
        expect(mesh.positions, isNotEmpty, reason: part.name);
        expect(mesh.triangles.length % 3, 0);
        expect(mesh.triangleUvs!.length, mesh.triangles.length * 2);
        final int count = mesh.positions.length ~/ 3;
        expect(mesh.triangles.every((int i) => i < count), isTrue);
      }
    });

    test('has unit normals that point out of the skin', () {
      final GnmMesh mesh = GnmHeadRig.average().neutral;
      final Float32List normals = mesh.vertexNormals();
      double outward = 0;
      for (int v = 0; v < normals.length; v += 3) {
        final double length = math.sqrt(
          normals[v] * normals[v] +
              normals[v + 1] * normals[v + 1] +
              normals[v + 2] * normals[v + 2],
        );
        expect(length, closeTo(1, 1e-3));
        // The head's middle is near the origin of canonical face space.
        outward +=
            normals[v] * mesh.positions[v] +
            normals[v + 2] * (mesh.positions[v + 2] + 5);
      }
      expect(outward, greaterThan(0));
    });

    test('refuses a list of another length', () {
      final GnmMesh mesh = GnmHeadRig.average().neutral;
      expect(
        () => mesh.vertexNormals(into: Float32List(3)),
        throwsArgumentError,
      );
      final GnmHeadView view = GnmHeadView.pinhole(
        matrix: Float64List.fromList(<double>[
          1, 0, 0, 0, //
          0, 1, 0, 0,
          0, 0, 1, 50,
        ]),
        focalLength: 600,
        width: 600,
        height: 800,
      );
      expect(
        () => view.project(mesh.positions, into: Float32List(3)),
        throwsArgumentError,
      );
      // A point on the camera's axis is in the middle of the picture.
      final Float32List middle = view.project(<double>[0, 0, 0]);
      expect(middle[0], closeTo(0.5, 1e-6));
      expect(middle[1], closeTo(0.5, 1e-6));
      expect(middle[2], closeTo(50, 1e-4));
    });
  });
}
