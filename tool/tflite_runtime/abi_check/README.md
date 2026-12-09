# Header and runtime layout check

`check.c` confirms that the headers the plugin compiles against describe a
bundled TensorFlow Lite runtime. Those are `src/include`, or on Apple
platforms the copies inside the xcframework. Run it whenever a runtime
binary or one of those headers changes.

The plugin shares the layout of two structs with the runtime,
`TfLiteXNNPackDelegateOptions` and `TfLiteQuantizationParams`. Everything
else crosses the boundary as an opaque pointer. A header that disagrees
with the binary about those structs still compiles. In 2.1.0 to 2.6.x the
iOS header declared the options struct as 32 bytes while the binary wrote
56, and creating the XNNPACK delegate corrupted the stack.

## What it checks

- The size the header gives the options struct equals the number of bytes
  the runtime writes into it. The program calls
  `TfLiteXNNPackDelegateOptionsDefault()` on a buffer it owns and looks for
  the last byte that changed. The struct ends in a pointer, so it has no
  tail padding and the two numbers must be equal.
- The runtime reads `flags` where the header puts it. The program sets a
  value that differs from the default, creates a delegate, and compares it
  with what `TfLiteXNNPackDelegateGetFlags()` returns.
- The runtime reads `num_threads` where the header puts it. The runtime
  creates a thread pool only when the count it reads is above 1. The
  program creates one delegate with 1 thread and one with 3, and expects
  `TfLiteXNNPackDelegateGetThreadPool()` to return null for the first and a
  pool for the second.
- `TfLiteVersion()` is `2.20.0-dev0+selfbuilt`. When the runtimes move to
  another TensorFlow commit, pass the new string with
  `-DMPFM_EXPECTED_TFLITE_VERSION` (`/D` for `cl`) or change the default
  in `check.c`.
- The header gives `TfLiteQuantizationParams` 8 bytes, with `scale` at 0
  and `zero_point` at 4.

It does not check the offset of the other option fields. The plugin sets
only `num_threads`. If it starts setting another field, add that field
here.

The `TfLiteQuantizationParams` check compares the header with fixed
numbers, not with the runtime. The runtime returns that struct by value
from a tensor, which the program cannot observe without loading a model.
`bench/mine/integration_test/interpreter_test.dart` reads the parameters
of a quantized model through the runtime and covers that path.

## Expected output

```
TfLiteVersion=2.20.0-dev0+selfbuilt pointer=8 bytes
header sizeof(TfLiteXNNPackDelegateOptions)=56
header offsets num_threads=0 flags=8
runtime writes up to byte 56 of the options struct
defaults num_threads=0 flags=0x3
runtime reports flags=0x1, set 0x1
threadpool with num_threads=1: 0, with num_threads=3: 1
header TfLiteQuantizationParams size=8 scale=0 zero_point=4
RESULT: OK
```

On `armeabi-v7a` the pointer is 4 bytes and the options struct is 32 bytes
in both lines. The exit
code is 0 on `RESULT: OK` and 1 otherwise.

## Windows

In an "x64 Native Tools Command Prompt for VS 2022", from this directory:

```
cl /nologo /utf-8 /I ..\..\..\src\include check.c ^
  ..\..\..\windows\blobs\x64\mpfm_tensorflowlite_c.lib /Fe:check.exe
copy ..\..\..\windows\blobs\x64\mpfm_tensorflowlite_c.dll .
.\check.exe
```

## Linux

On the arm64 Linux machine, from this directory:

```
gcc -O1 -I ../../../src/include check.c \
  -L ../../../linux/blobs/arm64 -l:libmpfm_tensorflowlite_c.so \
  -Wl,-rpath,"$PWD/../../../linux/blobs/arm64" -o check
./check
```

The runtime also prints
`INFO: Created TensorFlow Lite XNNPACK delegate for CPU.` on Linux.

## Android

Build once per ABI with the NDK's clang, then run on a device or emulator
of that ABI. `<ndk>` is the NDK root and `<repo>` this repository.

| ABI | `--target` |
| --- | --- |
| `arm64-v8a` | `aarch64-linux-android24` |
| `armeabi-v7a` | `armv7a-linux-androideabi24` |
| `x86_64` | `x86_64-linux-android24` |

```
<ndk>/toolchains/llvm/prebuilt/<host>/bin/clang --target=<target> -O1 \
  -I <repo>/src/include check.c \
  -L <repo>/android/src/main/jniLibs/<abi> -lmpfm_tensorflowlite_c \
  -Wl,-rpath,/data/local/tmp/mpfm -o check

adb shell mkdir -p /data/local/tmp/mpfm
adb push check <repo>/android/src/main/jniLibs/<abi>/libmpfm_tensorflowlite_c.so \
  /data/local/tmp/mpfm/
adb shell "cd /data/local/tmp/mpfm && chmod 755 check && ./check"
adb shell rm -rf /data/local/tmp/mpfm
```

The `-rpath` is what lets the program find the library. An x86 emulator
that runs `armeabi-v7a` through ARM translation ignores `LD_LIBRARY_PATH`.

In Git Bash on Windows, set `MSYS_NO_PATHCONV=1` first, or the device paths
are rewritten as Windows paths.

## Apple

The iOS and macOS runtimes export the C API under an `mpfm_` prefix, and the
plugin compiles against the header copies inside the xcframework. On Apple
platforms `check.c` includes `<TensorFlowLiteC/TensorFlowLiteC.h>`, which
applies the prefix, so the commands point `-I` at a slice's `Headers`
directory instead of `src/include`. Run them from this directory. They work
in bash and in zsh.

macOS, once per architecture. On Apple silicon the x86_64 program runs
through Rosetta.

```
SLICE=../../../macos/mediapipe_face_mesh/Frameworks/TensorFlowLiteC.xcframework/macos-arm64_x86_64
for arch in arm64 x86_64; do
  xcrun clang -arch "$arch" -O1 -I "$SLICE/Headers" check.c \
    "$SLICE/libTensorFlowLiteC.a" -lc++ \
    -framework CoreFoundation -framework Foundation -o "check-$arch"
  arch "-$arch" "./check-$arch"
done
```

iOS simulator. Boot a simulator first. `<device>` is its name or UDID.

```
SLICE=../../../ios/mediapipe_face_mesh/Frameworks/TensorFlowLiteC.xcframework/ios-arm64_x86_64-simulator
xcrun -sdk iphonesimulator clang -arch arm64 -mios-simulator-version-min=14.0 \
  -O1 -I "$SLICE/Headers" check.c "$SLICE/libTensorFlowLiteC.a" -lc++ \
  -framework CoreFoundation -framework Foundation -o check-sim
xcrun simctl spawn <device> "$PWD/check-sim"
```

The x86_64 half of the simulator slice needs an Intel Mac or a simulator
runtime that still runs x86_64 programs. The iOS 26.5 runtime on Apple
silicon does not: the program stops with
`could not use 'dyld_sim' because it is not a compatible arch`.

iOS device slice. A command-line program cannot be started on a device, so
the slice is linked into a macOS arm64 program instead. This works because
the device object carries no platform, and iOS and macOS share the arm64
calling convention and struct layout. `ld` warns
`no platform load command found ... assuming: macOS`. It checks the layout
of the slice, not that the slice runs on a device.

```
SLICE=../../../ios/mediapipe_face_mesh/Frameworks/TensorFlowLiteC.xcframework/ios-arm64
xcrun clang -arch arm64 -O1 -I "$SLICE/Headers" check.c \
  "$SLICE/libTensorFlowLiteC.a" -lc++ \
  -framework CoreFoundation -framework Foundation -o check-device
./check-device
```

The runtime also prints
`INFO: Created TensorFlow Lite XNNPACK delegate for CPU.` on Apple
platforms. The `__aarch64__` branch of `call_sret` follows the standard
AArch64 convention, which Apple platforms share for this case.

## Last run

For the runtimes built from TensorFlow `fad6b3c`.

| Runtime | Header size | Bytes written | Result | Date | Where |
| --- | --- | --- | --- | --- | --- |
| Windows x64 | 56 | 56 | OK | 2026-12-01 | Windows 11 desktop |
| Linux arm64 | 56 | 56 | OK | 2026-12-09 | Raspberry Pi 5, Debian 13 |
| Android `arm64-v8a` | 56 | 56 | OK | 2026-12-01 | Galaxy Tab S11 Ultra SM-X930 |
| Android `x86_64` | 56 | 56 | OK | 2026-12-01 | Android 17 x86_64 emulator |
| Android `armeabi-v7a` | 32 | 32 | OK | 2026-12-01 | Android 11 x86 emulator through ARM translation |
| macOS arm64 | 56 | 56 | OK | 2026-12-08 | Apple silicon Mac |
| macOS x86_64 | 56 | 56 | OK | 2026-12-08 | Apple silicon Mac through Rosetta |
| iOS simulator arm64 | 56 | 56 | OK | 2026-12-08 | iPhone 17 Pro simulator, iOS 26.5 |
| iOS simulator x86_64 | not run | | | | no x86_64 simulator runtime |
| iOS device arm64 | 56 | 56 | OK | 2026-12-08 | linked as a macOS arm64 program |

CI runs the Linux check on Ubuntu 22.04 arm64 for every pull request.
