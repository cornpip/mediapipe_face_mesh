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
It does not modify the TensorFlow tree. The comments in it say why each
adjustment from the Windows one is there.

The runtime is cross-compiled on an x86_64 machine, in the Ubuntu 22.04
image that `Dockerfile` describes. The cross compiler links against Ubuntu
22.04's arm64 glibc and libstdc++. The runtime needs glibc 2.34 or newer
and the libstdc++ of GCC 12 or newer. Ubuntu 22.04, Debian 12, and
Raspberry Pi OS bookworm have both. Building on a newer system raises that
floor. A build on Debian 13 needed glibc 2.38 and did not load on
Raspberry Pi OS bookworm.

The remaining dependencies (Abseil, Eigen, FlatBuffers, ruy, pthreadpool,
cpuinfo, and so on) are the versions TensorFlow's CMake modules fetch. They
are not the ones the MediaPipe workspace pins.

Only arm64 is built. `linux/CMakeLists.txt` stops the plugin build on any
other architecture.

## Requirements

- An x86_64 machine with Docker. Docker Desktop 28.5.1 on Windows 11 was
  used.
- The image from `Dockerfile`, which has the aarch64 cross compiler (GCC
  11.4.0), CMake 3.22.1, Ninja, `git`, `curl`, and `patch`:

  ```
  docker build -t mpfm-linux-arm64 <repo>/tool/tflite_runtime/linux
  ```

- An arm64 Linux machine for the tests at the end. A Raspberry Pi 5 was
  used.

Run every step below in the image, with a volume for the sources and the
build, and this repository mounted read-only:

```
docker run --rm -it -v mpfm-linux-src:/src -v <repo>:/repo:ro \
  -w /src mpfm-linux-arm64 bash
```

## Get the sources

In `/src`:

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

A cross build runs `flatc` on the host to generate headers, so build it
for the host first, from TensorFlow's own CMake project for it:

```
TFDIR=/src/tensorflow-fad6b3cf5a7d51a437bd01ee929853bc8554b618
cmake -S $TFDIR/tensorflow/lite/tools/cmake/native_tools/flatbuffers \
  -B /src/flatc-host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build /src/flatc-host
```

Then the runtime:

```
cmake -S /repo/tool/tflite_runtime/linux -B /src/build -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE=/repo/tool/tflite_runtime/linux/aarch64-linux-gnu.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DTF_SOURCE_DIR=$TFDIR \
  -DMEDIAPIPE_SOURCE_DIR=/src/mediapipe \
  -DOVERRIDABLE_FETCH_CONTENT_xnnpack_GIT_TAG=68167d1fefa50296f0588ec280f48c58357ca898 \
  -DOVERRIDABLE_FETCH_CONTENT_GIT_REPOSITORY_AND_TAG_TO_URL=ON \
  -DXNNPACK_ENABLE_ARM_SME=OFF -DXNNPACK_ENABLE_ARM_SME2=OFF \
  -DXNNPACK_ENABLE_KLEIDIAI=OFF \
  -DTFLITE_HOST_TOOLS_DIR=/src/flatc-host/_deps/flatbuffers-build

cmake --build /src/build --target tensorflowlite_c -j16

aarch64-linux-gnu-strip --strip-unneeded \
  -o /src/build/libmpfm_tensorflowlite_c.so \
  /src/build/tflite_c/libmpfm_tensorflowlite_c.so
```

The configure output must say
`Building for XNNPACK_TARGET_PROCESSOR: arm64`.

| Setting | Value | Why |
| --- | --- | --- |
| Generator | Ninja | the build was run with it |
| `CMAKE_BUILD_TYPE` | `Release` | Ninja is a single-configuration generator |
| `CMAKE_TOOLCHAIN_FILE` | `aarch64-linux-gnu.cmake` | selects the cross compiler and sets `CMAKE_SYSTEM_PROCESSOR`, which selects the XNNPACK kernels. Without it XNNPACK builds x86 kernels |
| `TFLITE_HOST_TOOLS_DIR` | the host `flatc` | a cross build stops at configure without it |
| `OVERRIDABLE_FETCH_CONTENT_xnnpack_GIT_TAG` | `68167d1f...` | the XNNPACK commit the MediaPipe workspace pins. TensorFlow's CMake would fetch `dc69e89` otherwise |
| `OVERRIDABLE_FETCH_CONTENT_GIT_REPOSITORY_AND_TAG_TO_URL` | `ON` | downloads the dependencies as archives instead of cloning them |
| `XNNPACK_ENABLE_ARM_SME`, `_SME2`, `XNNPACK_ENABLE_KLEIDIAI` | `OFF` | the same kernel sets are off in the Android `arm64-v8a` and iOS device runtimes. They have not been tested on an SME device |
| Target | `tensorflowlite_c` | the default target also builds tools the package does not ship |

`strip --strip-unneeded` removes the debug and local symbols and keeps the
exported ones. The output to ship is `/src/build/libmpfm_tensorflowlite_c.so`.
Leave `linux/blobs/arm64/` as it is until the export comparison below has run.

## Verify

The exported functions must include every function the library being
replaced exports, the seven custom operators must be registered, the
version must be the one the other platforms report, and the glibc and
libstdc++ versions it needs must stay at the floor above.

In the image:

```
NEW=/src/build/libmpfm_tensorflowlite_c.so
OLD=/repo/linux/blobs/arm64/libmpfm_tensorflowlite_c.so   # the committed one, not yet replaced
exports() {
  aarch64-linux-gnu-nm -D --defined-only "$1" | awk '{print $3}' | sort
}

comm -23 <(exports "$OLD") <(exports "$NEW")   # no output

for op in TransformTensorBilinear TransformLandmarks \
    Landmarks2TransformMatrix MaxPoolingWithArgmax2D MaxUnpooling2D \
    Convolution2DTransposeBias Resampler; do
  echo "$op $(grep -a -c "$op" "$NEW")"   # every count 1 or more
done

grep -a -o -E '2\.[0-9]+\.[0-9]+-dev0\+selfbuilt' "$NEW" | sort -u   # 2.20.0-dev0+selfbuilt

aarch64-linux-gnu-readelf -d "$NEW" | grep SONAME   # [libmpfm_tensorflowlite_c.so]

for v in GLIBC GLIBCXX; do
  aarch64-linux-gnu-objdump -T "$NEW" | grep -oE "${v}_[0-9.]+" | sort -uV | tail -1
done   # GLIBC_2.34 or lower, GLIBCXX_3.4.30 or lower
```

See `../android/README.md` for what the operator check does and does not
prove.

Then copy it from the volume to `linux/blobs/arm64/`, on the host:

```
docker run --rm -v mpfm-linux-src:/src -v <repo>/linux/blobs/arm64:/out \
  mpfm-linux-arm64 cp /src/build/libmpfm_tensorflowlite_c.so /out/
```

The remaining steps use the file there.

Run the layout check in `../abi_check/` against the new binary. It confirms
that the headers in `src/include` still describe the runtime's structs.

Then run the integration tests against the new library, on the arm64
machine in a desktop session:

```
cd <repo>/bench/mine
flutter test integration_test/functional_test.dart -d linux
flutter test integration_test/interpreter_test.dart -d linux
```

## After replacing the binary

- Update `THIRD_PARTY_NOTICES.md`, including its "Source versions" table,
  and the attribution prose in `NOTICES`.
- Add the CHANGELOG bullet.
