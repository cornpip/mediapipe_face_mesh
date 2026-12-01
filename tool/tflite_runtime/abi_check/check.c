// Checks that the headers the plugin compiles against describe the bundled
// runtime: how many bytes the runtime writes for the options struct, whether
// the runtime reads num_threads and flags where the header puts them, and the
// version the runtime reports. The headers are src/include, or on Apple
// platforms the copies inside the xcframework.
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#if defined(__APPLE__)
#include <TensorFlowLiteC/TensorFlowLiteC.h>
#else
#include "tensorflow/lite/c/c_api.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
#endif

// The version every bundled runtime reports. Override it with
// -DMPFM_EXPECTED_TFLITE_VERSION when the runtimes move to another commit.
#ifndef MPFM_EXPECTED_TFLITE_VERSION
#define MPFM_EXPECTED_TFLITE_VERSION "2.20.0-dev0+selfbuilt"
#endif

// The options struct is returned in memory. Pass the buffer the way each
// ABI passes that hidden pointer, so the callee writes into a buffer we own.
static void call_sret(void* fn, void* buf) {
#if defined(__aarch64__)
  register void* x8 __asm__("x8") = buf;
  register void* x9 __asm__("x9") = fn;
  __asm__ volatile("blr x9"
                   : "+r"(x8), "+r"(x9)
                   :
                   : "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x10",
                     "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x30",
                     "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
                     "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16",
                     "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
                     "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory",
                     "cc");
#else
  // x86_64 (System V and Windows) and 32-bit Arm: first integer argument.
  ((void* (*)(void*))fn)(buf);
#endif
}

static int written_extent(unsigned char fill) {
  unsigned char buf[512];
  memset(buf, fill, sizeof buf);
  call_sret((void*)TfLiteXNNPackDelegateOptionsDefault, buf);
  int last = -1;
  for (int i = 0; i < (int)sizeof buf; ++i)
    if (buf[i] != fill) last = i;
  return last + 1;
}

// Creates a delegate with the given thread count and reports whether the
// runtime made a thread pool for it. The runtime makes one only when the
// count it reads is above 1. Returns -1 when no delegate was created.
static int has_threadpool(int num_threads) {
  TfLiteXNNPackDelegateOptions o = TfLiteXNNPackDelegateOptionsDefault();
  o.num_threads = num_threads;
  TfLiteDelegate* d = TfLiteXNNPackDelegateCreate(&o);
  if (!d) return -1;
  int has = TfLiteXNNPackDelegateGetThreadPool(d) != NULL;
  TfLiteXNNPackDelegateDelete(d);
  return has;
}

int main(void) {
  int fail = 0;
  printf("TfLiteVersion=%s pointer=%zu bytes\n", TfLiteVersion(), sizeof(void*));
  if (strcmp(TfLiteVersion(), MPFM_EXPECTED_TFLITE_VERSION) != 0) {
    printf("FAIL: expected version %s\n", MPFM_EXPECTED_TFLITE_VERSION);
    fail = 1;
  }
  printf("header sizeof(TfLiteXNNPackDelegateOptions)=%zu\n",
         sizeof(TfLiteXNNPackDelegateOptions));
  printf("header offsets num_threads=%zu flags=%zu\n",
         offsetof(TfLiteXNNPackDelegateOptions, num_threads),
         offsetof(TfLiteXNNPackDelegateOptions, flags));

  // The struct ends in a pointer, so it has no tail padding and the runtime
  // writes every byte of it.
  int a = written_extent(0xA5), b = written_extent(0x5A);
  int extent = a > b ? a : b;
  printf("runtime writes up to byte %d of the options struct\n", extent);
  if (extent != (int)sizeof(TfLiteXNNPackDelegateOptions)) {
    printf("FAIL: the runtime's struct is not the size the header gives\n");
    fail = 1;
  }

  // flags: the runtime returns the value it read.
  TfLiteXNNPackDelegateOptions o = TfLiteXNNPackDelegateOptionsDefault();
  printf("defaults num_threads=%d flags=0x%x\n", (int)o.num_threads,
         (unsigned)o.flags);
  o.flags = TFLITE_XNNPACK_DELEGATE_FLAG_QS8;  // differs from the default
  TfLiteDelegate* d = TfLiteXNNPackDelegateCreate(&o);
  if (!d) {
    printf("FAIL: delegate not created\n");
    return 1;
  }
  int rt_flags = TfLiteXNNPackDelegateGetFlags(d);
  TfLiteXNNPackDelegateDelete(d);
  printf("runtime reports flags=0x%x, set 0x%x\n", (unsigned)rt_flags,
         (unsigned)o.flags);
  if ((unsigned)rt_flags != (unsigned)o.flags) { printf("FAIL: flags\n"); fail = 1; }

  // num_threads: the runtime acts on the value it read. A runtime that read
  // the count from another offset would answer the same for both.
  int one = has_threadpool(1), three = has_threadpool(3);
  printf("threadpool with num_threads=1: %d, with num_threads=3: %d\n", one,
         three);
  if (one != 0 || three != 1) { printf("FAIL: num_threads\n"); fail = 1; }

  // TfLiteQuantizationParams is returned by value. This compares the header
  // with the layout the plugin relies on, not with the runtime.
  printf("header TfLiteQuantizationParams size=%zu scale=%zu zero_point=%zu\n",
         sizeof(TfLiteQuantizationParams),
         offsetof(TfLiteQuantizationParams, scale),
         offsetof(TfLiteQuantizationParams, zero_point));
  if (sizeof(TfLiteQuantizationParams) != 8 ||
      offsetof(TfLiteQuantizationParams, scale) != 0 ||
      offsetof(TfLiteQuantizationParams, zero_point) != 4) {
    printf("FAIL: TfLiteQuantizationParams\n");
    fail = 1;
  }

  printf(fail ? "RESULT: FAIL\n" : "RESULT: OK\n");
  return fail;
}
