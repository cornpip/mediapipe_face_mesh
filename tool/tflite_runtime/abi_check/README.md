# Header and runtime layout check

`check.c` confirms that the headers in `src/include` describe a bundled
TensorFlow Lite runtime. Run it whenever a runtime binary or `src/include`
changes.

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
  the last byte that changed.
- The runtime reads `num_threads` and `flags` where the header puts them.
  The program sets both, creates a delegate, and reads them back through
  `TfLiteXNNPackDelegateGetOptions()` and `TfLiteXNNPackDelegateGetFlags()`.
- `TfLiteVersion()` is the version the recipe expects.

It does not check the offset of the other option fields. The plugin sets
only `num_threads`. If it starts setting another field, add that field
here.

## Expected output

```
TfLiteVersion=2.20.0-dev0+selfbuilt pointer=8 bytes
header sizeof(TfLiteXNNPackDelegateOptions)=56
header offsets num_threads=0 flags=8
header sizeof(TfLiteQuantizationParams)=8
runtime writes up to byte 56 of the options struct
defaults num_threads=0 flags=0x3
runtime reports flags=0x1, set 0x1
runtime copy num_threads=3 threadpool=created
RESULT: OK
```

On `armeabi-v7a` the pointer is 4 bytes and both sizes are 32. The exit
code is 0 on `RESULT: OK` and 1 otherwise.

## Windows

In an "x64 Native Tools Command Prompt for VS 2022", from this directory:

```
cl /nologo /utf-8 /I ..\..\..\src\include check.c ^
  ..\..\..\windows\blobs\mpfm_tensorflowlite_c.lib /Fe:check.exe
copy ..\..\..\windows\blobs\mpfm_tensorflowlite_c.dll .
.\check.exe
```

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

Not run yet. The iOS and macOS runtimes export the C API under an `mpfm_`
prefix and compile against the header copies inside the xcframework, so
the program has to include `<TensorFlowLiteC/TensorFlowLiteC.h>` instead
of the two `tensorflow/...` headers. The `__aarch64__` branch of
`call_sret` follows the standard AArch64 convention, which Apple platforms
share for this case.

## Last run

2026-11-30, for the runtimes built from TensorFlow `fad6b3c`.

| Runtime | Header size | Bytes written | Fields | Where |
| --- | --- | --- | --- | --- |
| Windows x64 | 56 | 56 | match | Windows 11 desktop |
| Android `arm64-v8a` | 56 | 56 | match | Galaxy Tab S11 Ultra SM-X930 |
| Android `x86_64` | 56 | 56 | match | Android 17 x86_64 emulator |
| Android `armeabi-v7a` | 32 | 32 | match | Android 11 x86 emulator through ARM translation |
