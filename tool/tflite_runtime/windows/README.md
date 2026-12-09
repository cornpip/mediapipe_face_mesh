# Bundled TensorFlow Lite runtime: Windows x64

How `windows/blobs/x64/mpfm_tensorflowlite_c.dll` and its import library
`mpfm_tensorflowlite_c.lib` are built.

The other platforms build the runtime in the MediaPipe Bazel workspace.
Windows uses TensorFlow Lite's CMake build instead, on the same sources:

- the TensorFlow commit the MediaPipe workspace pins, with the MediaPipe
  patches that touch C++ sources applied
- the XNNPACK commit the MediaPipe workspace pins, passed as an override
- `create_op_resolver.cc` from `../apple/`, which replaces the default
  `tflite::CreateOpResolver()` so the MediaPipe custom operators are
  registered

`CMakeLists.txt` in this directory wraps TensorFlow Lite's own CMake file.
It does not modify the TensorFlow tree. The comments in it say why each
adjustment is there.

The remaining dependencies (Abseil, Eigen, FlatBuffers, ruy, pthreadpool,
cpuinfo, and so on) are the versions TensorFlow's CMake modules fetch. They
are not the ones the MediaPipe workspace pins.

## Requirements

- Visual Studio 2022 Build Tools with the C++ x64 toolset. MSVC 19.44 was
  used.
- CMake and Ninja. CMake 4.1.2 was used.
- Git for Windows, for `git`, `curl`, `tar`, and `patch` in Git Bash.

## Get the sources

In Git Bash, in an empty directory with a short path:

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
tar xzf tf.tar.gz     # one symlink error for .pylintrc is harmless

cd tensorflow-$TF
patch -p1 < ../mediapipe/third_party/org_tensorflow_custom_ops.diff
patch -p1 < ../mediapipe/third_party/org_tensorflow_verifier_int4.diff
```

`$MP` is the MediaPipe commit the Android and Apple recipes use, and `$TF`
and the checksum are `_TENSORFLOW_GIT_COMMIT` and `_TENSORFLOW_SHA256` in
its `WORKSPACE`. The MediaPipe workspace applies two more patches to
TensorFlow. They only change Bazel `BUILD` files, so they are left out.

## Build

In an "x64 Native Tools Command Prompt for VS 2022", with `<src>` the
directory from the previous step and `<repo>` this repository:

```
cmake -S <repo>\tool\tflite_runtime\windows -B <src>\build -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DTF_SOURCE_DIR=<src>/tensorflow-fad6b3cf5a7d51a437bd01ee929853bc8554b618 ^
  -DMEDIAPIPE_SOURCE_DIR=<src>/mediapipe ^
  -DOVERRIDABLE_FETCH_CONTENT_xnnpack_GIT_TAG=68167d1fefa50296f0588ec280f48c58357ca898

cmake --build <src>\build --target tensorflowlite_c
```

| Setting | Value | Why |
| --- | --- | --- |
| Generator | Ninja | the build was run with it |
| `CMAKE_BUILD_TYPE` | `Release` | Ninja is a single-configuration generator |
| `OVERRIDABLE_FETCH_CONTENT_xnnpack_GIT_TAG` | `68167d1f...` | the XNNPACK commit the MediaPipe workspace pins. TensorFlow's CMake would fetch `dc69e89` otherwise |
| Target | `tensorflowlite_c` | the default target also builds tools the package does not ship |

The outputs are `<src>\build\tflite_c\mpfm_tensorflowlite_c.dll` and
`mpfm_tensorflowlite_c.lib`. Leave `windows/blobs/x64/` as it is until the
export comparison below has run. That step compares the new DLL with the
committed one.

## Verify

In Git Bash. The exported functions must include every function the DLL
being replaced exports, the seven custom operators must be registered, and
the version must be the one the other platforms report.

```
NEW=<src>/build/tflite_c/mpfm_tensorflowlite_c.dll
OLD=<repo>/windows/blobs/x64/mpfm_tensorflowlite_c.dll   # the committed one, not yet replaced
exports() {
  llvm-readobj --coff-exports "$1" | grep "Name:" | sed 's/.*Name: //' | sort
}

comm -23 <(exports "$OLD") <(exports "$NEW")   # no output

for op in TransformTensorBilinear TransformLandmarks \
    Landmarks2TransformMatrix MaxPoolingWithArgmax2D MaxUnpooling2D \
    Convolution2DTransposeBias Resampler; do
  echo "$op $(grep -a -c "$op" "$NEW")"   # every count 1 or more
done

grep -a -o -E '2\.[0-9]+\.[0-9]+-dev0\+selfbuilt' "$NEW" | sort -u   # 2.20.0-dev0+selfbuilt
```

`llvm-readobj` comes with LLVM. `dumpbin /exports` from the Visual Studio
prompt lists the same names. See `../android/README.md` for what the
operator check does and does not prove.

Now copy the DLL and the `.lib` to `windows/blobs/x64/`. The remaining steps
use the files there.

Run the layout check in `../abi_check/` against the new binary. It confirms
that the headers in `src/include` still describe the runtime's structs.

Then run the integration tests against the new DLL:

```
cd <repo>/bench/mine
flutter test integration_test/functional_test.dart -d windows
flutter test integration_test/interpreter_test.dart -d windows
flutter test integration_test/bench_test.dart -d windows
```

## After replacing the binary

- Update `THIRD_PARTY_NOTICES.md`, including its "Source versions" table,
  and the attribution prose in `NOTICES`.
- Add the CHANGELOG bullet.
