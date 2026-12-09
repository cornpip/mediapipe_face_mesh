# Bundled TensorFlow Lite runtime: Linux arm64

How `linux/blobs/arm64/libmpfm_tensorflowlite_c.so` is built.

Linux follows the Windows recipe in `../windows/`. It uses TensorFlow
Lite's CMake build on the same sources:

- the TensorFlow commit the MediaPipe workspace pins, with the MediaPipe
  patches that touch C++ sources applied
- the XNNPACK commit the MediaPipe workspace pins, passed as an override
- `create_op_resolver.cc` from `../apple/`, which replaces the default
  `tflite::CreateOpResolver()` so the MediaPipe custom operators are
  registered
- the empty `logging.h` stub from `../windows/stub/`

`CMakeLists.txt` in this directory wraps TensorFlow Lite's own CMake file.
It does not modify the TensorFlow tree. It differs from the Windows one
only where the compiler and linker differ. The comments in it say why each
adjustment is there.

The remaining dependencies (Abseil, Eigen, FlatBuffers, ruy, pthreadpool,
cpuinfo, and so on) are the versions TensorFlow's CMake modules fetch. They
are not the ones the MediaPipe workspace pins.

Only arm64 is built. `linux/CMakeLists.txt` stops the plugin build on any
other architecture.

## Requirements

- An arm64 Linux machine. A Raspberry Pi 5 with 8 GB of RAM on Debian 13
  was used.
- GCC and G++. GCC 14.2.0 was used.
- CMake and Ninja. CMake 3.31.6 and Ninja 1.12.1 were used.
- `git`, `curl`, `tar`, `patch`, and `strip`.

## Get the sources

In an empty directory:

```
MP=e2f6a19ba4de1d21780d7e73bc101ce0d9b3306e
TF=fad6b3cf5a7d51a437bd01ee929853bc8554b618

git init mediapipe && cd mediapipe
git remote add origin https://github.com/google-ai-edge/mediapipe.git
git fetch --depth 1 origin $MP
git checkout FETCH_HEAD
cd ..

curl -L -o tf.tar.gz https://github.com/tensorflow/tensorflow/archive/$TF.tar.gz
sha256sum tf.tar.gz   # 2b5028c480ea8029701056f8ddb80ce12ba31c9cf402183107cbb34d2db899e8
tar xzf tf.tar.gz

cd tensorflow-$TF
patch -p1 < ../mediapipe/third_party/org_tensorflow_custom_ops.diff
patch -p1 < ../mediapipe/third_party/org_tensorflow_verifier_int4.diff
```

`$MP` and `$TF` are the same commits as in `../windows/README.md`, which
says where they come from.

## Build

With `<src>` the directory from the previous step and `<repo>` this
repository:

```
cmake -S <repo>/tool/tflite_runtime/linux -B <src>/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
  -DTF_SOURCE_DIR=<src>/tensorflow-fad6b3cf5a7d51a437bd01ee929853bc8554b618 \
  -DMEDIAPIPE_SOURCE_DIR=<src>/mediapipe \
  -DOVERRIDABLE_FETCH_CONTENT_xnnpack_GIT_TAG=68167d1fefa50296f0588ec280f48c58357ca898 \
  -DOVERRIDABLE_FETCH_CONTENT_GIT_REPOSITORY_AND_TAG_TO_URL=ON \
  -DXNNPACK_ENABLE_ARM_SME=OFF -DXNNPACK_ENABLE_ARM_SME2=OFF \
  -DXNNPACK_ENABLE_KLEIDIAI=OFF

cmake --build <src>/build --target tensorflowlite_c -j2

strip --strip-unneeded -o <src>/build/libmpfm_tensorflowlite_c.so \
  <src>/build/tflite_c/libmpfm_tensorflowlite_c.so
```

| Setting | Value | Why |
| --- | --- | --- |
| Generator | Ninja | the build was run with it |
| `CMAKE_BUILD_TYPE` | `Release` | Ninja is a single-configuration generator |
| Compiler | GCC | the build was run with it |
| `OVERRIDABLE_FETCH_CONTENT_xnnpack_GIT_TAG` | `68167d1f...` | the XNNPACK commit the MediaPipe workspace pins. TensorFlow's CMake would fetch `dc69e89` otherwise |
| `OVERRIDABLE_FETCH_CONTENT_GIT_REPOSITORY_AND_TAG_TO_URL` | `ON` | downloads the dependencies as archives instead of cloning them |
| `XNNPACK_ENABLE_ARM_SME`, `_SME2`, `XNNPACK_ENABLE_KLEIDIAI` | `OFF` | the same kernel sets are off in the Android `arm64-v8a` and iOS device runtimes. They have not been tested on an SME device |
| Target | `tensorflowlite_c` | the default target also builds tools the package does not ship |
| `-j2` | 2 jobs | keeps memory use and heat down on a Raspberry Pi 5 |

`strip --strip-unneeded` removes the debug and local symbols and keeps the
exported ones. The output to ship is `<src>/build/libmpfm_tensorflowlite_c.so`.
Leave `linux/blobs/arm64/` as it is until the export comparison below has run.

## Verify

The exported functions must include every function the library being
replaced exports, the seven custom operators must be registered, and the
version must be the one the other platforms report.

```
NEW=<src>/build/libmpfm_tensorflowlite_c.so
OLD=<repo>/linux/blobs/arm64/libmpfm_tensorflowlite_c.so   # the committed one, not yet replaced
exports() {
  nm -D --defined-only "$1" | awk '{print $3}' | sort
}

comm -23 <(exports "$OLD") <(exports "$NEW")   # no output

for op in TransformTensorBilinear TransformLandmarks \
    Landmarks2TransformMatrix MaxPoolingWithArgmax2D MaxUnpooling2D \
    Convolution2DTransposeBias Resampler; do
  echo "$op $(grep -a -c "$op" "$NEW")"   # every count 1 or more
done

grep -a -o -E '2\.[0-9]+\.[0-9]+-dev0\+selfbuilt' "$NEW" | sort -u   # 2.20.0-dev0+selfbuilt

readelf -d "$NEW" | grep SONAME   # [libmpfm_tensorflowlite_c.so]
```

See `../android/README.md` for what the operator check does and does not
prove.

Now copy the library to `linux/blobs/arm64/`. The remaining steps use the file
there.

Run the layout check in `../abi_check/` against the new binary. It confirms
that the headers in `src/include` still describe the runtime's structs.

Then run the integration tests against the new library, in a desktop
session:

```
cd <repo>/bench/mine
flutter test integration_test/functional_test.dart -d linux
flutter test integration_test/interpreter_test.dart -d linux
```

## After replacing the binary

- Update `THIRD_PARTY_NOTICES.md`, including its "Source versions" table,
  and the attribution prose in `NOTICES`.
- Add the CHANGELOG bullet.
