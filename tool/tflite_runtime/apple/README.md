# Bundled TensorFlow Lite runtime: iOS and macOS

How the `libTensorFlowLiteC.a` of every Apple slice is built.

| Slice | File under `Frameworks/TensorFlowLiteC.xcframework/` | Architectures |
| --- | --- | --- |
| iOS device | `ios/mediapipe_face_mesh/…/ios-arm64/` | arm64 |
| iOS simulator | `ios/mediapipe_face_mesh/…/ios-arm64_x86_64-simulator/` | arm64, x86_64 |
| macOS | `macos/mediapipe_face_mesh/…/macos-arm64_x86_64/` | arm64, x86_64 |

The versions of every bundled runtime are listed under "Source versions" in
`THIRD_PARTY_NOTICES.md`.

The runtime is the TensorFlow Lite C API built inside the MediaPipe Bazel
workspace, with two changes from a stock build:

- `create_op_resolver.cc` replaces the default `tflite::CreateOpResolver()`
  so the MediaPipe custom operators are registered. This applies to every
  slice.
- On the iOS device slice, XNNPACK's Arm SME, SME2, and KleidiAI kernels are
  compiled out. iPhone 16 and 17 (A18, A19) select those kernels and one of
  them executes an SVE instruction outside streaming mode, which raises
  `EXC_BAD_INSTRUCTION`. The simulator and macOS slices are built without
  these flags and still contain the kernels.

The shipped simulator and macOS binaries were built by hand before their
steps were written down. The steps below were worked out afterwards and
checked against those binaries with Xcode 26.6. Each architecture of the
result has the same exported symbols, the same custom operators, and the
same number of SME instructions as the shipped one. The code is not
byte-identical. The shipped simulator slice also imports a slightly
different set of libc++ `std::string` functions, which points at an older
Xcode. A build from these steps passed the functional and interpreter
integration tests of `bench/mine` on macOS and on an iOS 26.5 simulator.
Both ran the arm64 half. The x86_64 halves of that build were not run.

The commands work in bash and in zsh. Run every block from the root of the
MediaPipe checkout unless it says otherwise.

## Requirements

- macOS with Xcode and `bazelisk`. The workspace pins its Bazel version in
  `.bazelversion`.
- A JDK that Bazel can find. If none is installed system-wide, point
  `JAVA_HOME` at one for the build, for example the JDK inside Android
  Studio. Without one the build stops with
  `no such package '@@rules_java~//tools/jdk'`.

## Build

MediaPipe commit used: `e2f6a19ba4de1d21780d7e73bc101ce0d9b3306e`
(2026-07-13). It pins XNNPACK `68167d1` and TensorFlow `fad6b3c`.

```
git init mediapipe && cd mediapipe
git remote add origin https://github.com/google-ai-edge/mediapipe.git
git fetch --depth 1 origin e2f6a19ba4de1d21780d7e73bc101ce0d9b3306e
git checkout FETCH_HEAD

mkdir mpfm_runtime
cp <this dir>/BUILD <this dir>/create_op_resolver.cc mpfm_runtime/
```

Build one slice at a time. The two iOS builds write to the same output
path, so pack one before starting the other.

iOS device:

```
bazelisk build -c opt --config=ios_arm64 \
  --define=xnn_enable_arm_sme=false \
  --define=xnn_enable_arm_sme2=false \
  --define=xnn_enable_kleidiai=false \
  //mpfm_runtime:TensorFlowLiteC_framework
```

iOS simulator:

```
bazelisk build -c opt --config=ios_sim_fat \
  //mpfm_runtime:TensorFlowLiteC_framework
```

macOS:

```
bazelisk build -c opt --macos_cpus=arm64,x86_64 \
  --extra_toolchains=@@apple_support~~apple_cc_configure_extension~local_config_apple_cc_toolchains//:all \
  //mpfm_runtime:TensorFlowLiteC_macos_framework
```

The output is `bazel-bin/mpfm_runtime/TensorFlowLiteC_framework.zip`, or
`TensorFlowLiteC_macos_framework.zip` for macOS. Each is a static framework
whose binary is an archive of every object file. The simulator and macOS
binaries are fat and hold both architectures.

All three defines of the device build are needed at this XNNPACK commit.
Turning off only the two SME defines and keeping KleidiAI does not compile
(`gemm-config.c: use of undeclared identifier 'XNN_ENABLE_ARM_SME'`), so
KleidiAI's NEON kernels for quantized models are lost along with its SME
ones. Revisit this when the pinned XNNPACK moves.

The macOS build needs `--extra_toolchains`. In this workspace a macOS
target otherwise resolves the generic C++ toolchain, and the analysis stops
with `Expected action_config for 'objc-fully-link' to be configured`. The
iOS configs do not need it. The label is the canonical repository name that
Bazel 7 gives the toolchains. Bazel 8 writes `+` where Bazel 7 writes `~`,
so the label changes when the workspace moves to Bazel 8.

The workspace's `.bazelrc` passes `--define=xnn_enable_avx512amx=false` to
every build that runs on macOS, so the x86_64 halves have no AVX512-AMX
kernels.

## Hide symbols and pack

Only the C API stays exported. Everything else is made local so it cannot
collide with another copy of TensorFlow Lite's internals.

Each block below starts in the root of the checkout and ends inside the
slice's output directory. Run the Verify steps there, then `cd ..` before
the next build.

iOS device:

```
unzip bazel-bin/mpfm_runtime/TensorFlowLiteC_framework.zip -d out && cd out
printf '_TfLite*\n*AcquireFlexDelegate*\n' > allowlist.txt
xcrun ld -r -arch arm64 -all_load TensorFlowLiteC.framework/TensorFlowLiteC \
  -exported_symbols_list allowlist.txt -x -o TensorFlowLiteC.o
xcrun libtool -static -o libTensorFlowLiteC.a TensorFlowLiteC.o
```

The simulator and macOS slices are packed one architecture at a time and
joined with `lipo`. Define `pack` first. Its arguments are the
architecture, the platform, the minimum OS, and the SDK name.

```
pack() {
  xcrun ld -r -arch "$1" \
    -platform_version "$2" "$3" "$(xcrun --sdk "$4" --show-sdk-version)" \
    -all_load TensorFlowLiteC.framework/TensorFlowLiteC \
    -exported_symbols_list allowlist.txt -x -o "TensorFlowLiteC-$1.o"
  xcrun libtool -static -o "$1.a" "TensorFlowLiteC-$1.o"
}
```

iOS simulator:

```
unzip bazel-bin/mpfm_runtime/TensorFlowLiteC_framework.zip -d out-sim && cd out-sim
printf '_TfLite*\n*AcquireFlexDelegate*\n' > allowlist.txt
pack arm64  ios-simulator 14.0 iphonesimulator
pack x86_64 ios-simulator 12.0 iphonesimulator
lipo -create arm64.a x86_64.a -output libTensorFlowLiteC.a
```

macOS:

```
unzip bazel-bin/mpfm_runtime/TensorFlowLiteC_macos_framework.zip -d out-mac && cd out-mac
printf '_TfLite*\n*AcquireFlexDelegate*\n' > allowlist.txt
pack arm64  macos 11.0  macosx
pack x86_64 macos 10.15 macosx
lipo -create arm64.a x86_64.a -output libTensorFlowLiteC.a
```

`-platform_version` records the platform and minimum OS in the merged
object. The linker of Xcode 26.6 leaves them out of a relocatable object
otherwise, and the shipped simulator and macOS objects carry them. The
x86_64 simulator object records them as `LC_VERSION_MIN_IPHONEOS` with
version 12.0. The other three objects get `LC_BUILD_VERSION` with a
platform and a `minos`. The
minimum OS values are the ones in the shipped binaries: the targets in
`BUILD` ask for iOS 12.0 and macOS 10.15, and the arm64 halves are raised
to the first release that runs on Apple silicon. The shipped device object
carries no platform, so its command has no `-platform_version`.

`ld` prints `arm64 function not 4-byte aligned` for KleidiAI's assembly
kernels in the arm64 halves that contain them. The warning is harmless.

## Verify

The exported symbols must be the same list as in the binary being
replaced. `NEW` is the packed archive and `OLD` is the committed one of the
same slice. The committed archives are already prefixed with `mpfm_`, so
the prefix is removed before the comparison. `exports` takes an archive and
an architecture. `lipo -thin` refuses an archive that is not fat, which is
the case for the device slice, so that archive is copied as it is. Each
call uses its own temporary file, because `diff` runs the two calls at the
same time.

```
exports() {
  local thin
  thin=$(mktemp)
  lipo -thin "$2" "$1" -output "$thin" 2>/dev/null || cp "$1" "$thin"
  nm -gU "$thin" | awk '$2=="T"{print $3}' | sed 's/^_mpfm_/_/' | sort
  rm -f "$thin"
}

NEW=libTensorFlowLiteC.a
OLD=<repo>/<ios or macos>/mediapipe_face_mesh/Frameworks/TensorFlowLiteC.xcframework/<slice>/libTensorFlowLiteC.a
for arch in $(lipo -archs "$NEW"); do
  diff <(exports "$OLD" "$arch") <(exports "$NEW" "$arch")
done
```

The loop must print nothing.

The iOS slices export 220 functions. macOS exports 223: TensorFlow builds
its NNAPI delegate C API on every platform except iOS and Windows, so the
three `TfLiteNnapiDelegate*` functions come along.

The seven MediaPipe custom operators must be registered. They are not
exported functions, so the export comparison does not catch a build that
lost them. Every count this prints must be 1 or more.

```
for op in TransformTensorBilinear TransformLandmarks \
    Landmarks2TransformMatrix MaxPoolingWithArgmax2D MaxUnpooling2D \
    Convolution2DTransposeBias Resampler; do
  echo "$op $(grep -a -c "$op" "$NEW")"
done
```

Count the SME instructions in the arm64 code. On the iOS device slice the
count must be 0.

```
lipo -thin arm64 "$NEW" -output /tmp/arm64.a 2>/dev/null || cp "$NEW" /tmp/arm64.a
xcrun llvm-objdump -d --no-show-raw-insn --mattr=+sve,+sme,+sme2 /tmp/arm64.a \
  | grep -c -w -E 'smstart|smstop|addvl|rdsvl|fmopa|smopa|bfmopa'
```

On the simulator and macOS slices the count is 1465 today, because those
slices keep the SME kernels. The archive must be thinned first, as above.
On a fat archive the same command prints a lower number.

Read the platform and minimum OS of a simulator or macOS object back with:

```
otool -l TensorFlowLiteC-<arch>.o \
  | grep -A4 -E 'LC_BUILD_VERSION|LC_VERSION_MIN'
```

Run the layout check in `../abi_check/` against the new binary. It confirms
that the headers inside the xcframework still describe the runtime's
structs.

## After replacing the binary

- Copy `libTensorFlowLiteC.a` over the one in the slice's directory of the
  xcframework.
- Run `tool/prefix_apple_tflite_symbols.sh`. A freshly built archive exports
  the original `TfLite*` names, and the plugin's headers expect the `mpfm_`
  ones.
- Re-sync `Headers/` in every xcframework slice from `src/include` if the
  TensorFlow commit changed, and keep the slices' headers identical.
- Update `THIRD_PARTY_NOTICES.md`, including its "Source versions" table,
  and the attribution prose in `NOTICES`.
- Add the CHANGELOG bullet.
