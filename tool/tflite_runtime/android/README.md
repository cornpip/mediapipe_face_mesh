# Bundled TensorFlow Lite runtime: Android

How `android/src/main/jniLibs/<abi>/libmpfm_tensorflowlite_c.so` is built
for `arm64-v8a`, `armeabi-v7a`, and `x86_64`.

The runtime is the TensorFlow Lite C API built inside the MediaPipe Bazel
workspace, with two changes from a stock build:

- `create_op_resolver.cc` (shared with the Apple recipe in `../apple/`)
  replaces the default `tflite::CreateOpResolver()` so the MediaPipe custom
  operators are registered.
- On `arm64-v8a`, XNNPACK's Arm SME, SME2, and KleidiAI kernels are compiled
  out. No crash has been seen on Android. The runtimes shipped up to 3.3.0
  had no SME kernels either, and the SME path could not be tested on an
  Android device that supports it, so it stays off until one is available.
  `../apple/README.md` explains why all three defines go together. KleidiAI
  was already off on Android, because the workspace turns the i8mm kernels
  off there and XNNPACK enables KleidiAI only with them. Only the two SME
  defines change the result.

## Requirements

- Linux (WSL works) with `bazelisk`. The workspace pins its Bazel version in
  `.bazelversion`.
- An Android SDK and NDK. NDK 28.2.13676358 (r28c) was used.
- A JDK that Bazel can find.

## Build

MediaPipe commit used: `e2f6a19ba4de1d21780d7e73bc101ce0d9b3306e`
(2026-07-13). It pins XNNPACK `68167d1` and TensorFlow `fad6b3c`.

```
git init mediapipe && cd mediapipe
git remote add origin https://github.com/google-ai-edge/mediapipe.git
git fetch --depth 1 origin e2f6a19ba4de1d21780d7e73bc101ce0d9b3306e
git checkout FETCH_HEAD

mkdir mpfm_runtime
cp <this dir>/BUILD <this dir>/../apple/create_op_resolver.cc mpfm_runtime/
```

Append these four lines to `WORKSPACE`. They are the exact settings the
shipped binaries were built with.

```
android_sdk_repository(name = "androidsdk", path = "<sdk>")
android_ndk_repository(name = "androidndk", api_level = 21, path = "<sdk>/ndk/28.2.13676358")
bind(name = "android/crosstool", actual = "@androidndk//:toolchain")
register_toolchains("@androidndk//:all")
```

| Setting | Value | Why |
| --- | --- | --- |
| NDK | 28.2.13676358 (r28c) | the version the binaries were built with |
| `api_level` | 21 | must stay at or below the plugin's `minSdk` (24) |
| `android/crosstool` | `@androidndk//:toolchain` | the `android` config in `.bazelrc` points at it |
| `register_toolchains` | `@androidndk//:all` | without it Bazel resolves a stub C++ toolchain and every compile step fails with `/bin/false` |

An `api_level` above `minSdk` lets the linker bind libc symbols that older
devices do not have, and the library then fails to load there. The runtimes
shipped up to 3.3.0 were built at API 30 and required `aligned_alloc`
(API 28).

Build once per ABI. Every build writes to the same output path, so copy
the file and run the Verify steps on it before starting the next build. The
workspace has no `x86_64` config, so that one spells out the flags.

```
T=//mpfm_runtime:libmpfm_tensorflowlite_c.so

bazelisk build -c opt --config=android_arm64 \
  --define=xnn_enable_arm_sme=false \
  --define=xnn_enable_arm_sme2=false \
  --define=xnn_enable_kleidiai=false $T

bazelisk build -c opt --config=android_arm $T

bazelisk build -c opt --config=android --cpu=x86_64 --fat_apk_cpu=x86_64 \
  --platforms=@//third_party/android:x86_64 $T
```

The output is `bazel-bin/mpfm_runtime/libmpfm_tensorflowlite_c.so`. The
target already sets the SONAME, applies TensorFlow Lite's version script so
only the C API is exported, aligns segments for 16 KB pages, and strips the
binary.

## Verify

For each ABI: the SONAME must be the file name, the exported functions must
be the same list as in the binary being replaced, and no libc import may
carry a symbol version above the plugin's `minSdk`. `NEW` is the build of
one ABI, and `OLD` is the committed binary of the same ABI. The export list
is the same on every ABI, so for an ABI that has no committed binary yet,
point `OLD` at the `arm64-v8a` one.

```
NEW=bazel-bin/mpfm_runtime/libmpfm_tensorflowlite_c.so
OLD=<repo>/android/src/main/jniLibs/<abi>/libmpfm_tensorflowlite_c.so
exports() {
  readelf --dyn-syms -W "$1" \
    | awk '$7!="UND" && $5=="GLOBAL" && $4=="FUNC"{print $8}' \
    | sed 's/@.*//' | sort -u
}

readelf -h "$NEW" | grep Machine       # the ABI you meant to build
readelf -d "$NEW" | grep SONAME        # libmpfm_tensorflowlite_c.so
diff <(exports "$OLD") <(exports "$NEW")   # no output
readelf --dyn-syms -W "$NEW" | awk '$7=="UND"' | grep '@LIBC_[O-Z]'   # no output
```

`LIBC_O` is API 26 and later letters are newer. `LIBC_N` (API 24) and
plain `LIBC` are fine.

The seven MediaPipe custom operators must be registered. They are not
exported functions, so the export comparison does not catch a build that
lost them, for example one made without `create_op_resolver.cc`.

```
for op in TransformTensorBilinear TransformLandmarks \
    Landmarks2TransformMatrix MaxPoolingWithArgmax2D MaxUnpooling2D \
    Convolution2DTransposeBias Resampler; do
  echo "$op $(grep -a -c "$op" "$NEW")"   # every count 1 or more
done
```

A build without the custom resolver prints 0 for `TransformTensorBilinear`,
`TransformLandmarks`, `Landmarks2TransformMatrix`, and `Resampler`. The
other three names are also known to the XNNPACK delegate, so they show up
either way.

For `arm64-v8a`, no SME instruction may remain. Run this on the
`arm64-v8a` build only. On another ABI it prints 0 whatever the flags were.

```
llvm-objdump -d --no-show-raw-insn --mattr=+sve,+sme,+sme2 "$NEW" \
  | grep -c -w -E 'smstart|smstop|addvl|rdsvl|fmopa|smopa|bfmopa'   # 0
```

Then build the example and confirm the APK carries the runtime for every
ABI:

```
cd <repo>/example
flutter build apk --release
unzip -l build/app/outputs/flutter-apk/app-release.apk \
  | grep libmpfm_tensorflowlite_c.so   # three lines
```

Run the layout check in `../abi_check/` against the new binary. It confirms
that the headers in `src/include` still describe the runtime's structs.

Run the bench integration test on a device or emulator of each ABI. To run
the 32-bit ARM code on a 64-bit ARM device, install with
`adb install --abi armeabi-v7a`. An Android 11 (API 30) x86 emulator image
also runs `armeabi-v7a` through its ARM translation layer.

## After replacing the binary

- Update `THIRD_PARTY_NOTICES.md`, including its "Source versions" table,
  and the attribution prose in `NOTICES`.
- Add the CHANGELOG bullet.
