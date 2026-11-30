// Checks that the headers the plugin compiles against describe the bundled
// runtime: struct sizes, how many bytes the runtime writes for the options
// struct, and whether the runtime reads the fields where the header puts
// them. The headers are src/include, or on Apple platforms the copies inside
// the xcframework.
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#if defined(__APPLE__)
#include <TensorFlowLiteC/TensorFlowLiteC.h>
#else
#include "tensorflow/lite/c/c_api.h"
#include "tensorflow/lite/delegates/xnnpack/xnnpack_delegate.h"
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
                     "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
                     "v17", "v18", "v19", "v20", "v21", "v22", "v23", "memory",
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

int main(void) {
  int fail = 0;
  printf("TfLiteVersion=%s pointer=%zu bytes\n", TfLiteVersion(), sizeof(void*));
  printf("header sizeof(TfLiteXNNPackDelegateOptions)=%zu\n",
         sizeof(TfLiteXNNPackDelegateOptions));
  printf("header offsets num_threads=%zu flags=%zu\n",
         offsetof(TfLiteXNNPackDelegateOptions, num_threads),
         offsetof(TfLiteXNNPackDelegateOptions, flags));
  printf("header sizeof(TfLiteQuantizationParams)=%zu\n",
         sizeof(TfLiteQuantizationParams));

  int a = written_extent(0xA5), b = written_extent(0x5A);
  int extent = a > b ? a : b;
  printf("runtime writes up to byte %d of the options struct\n", extent);
  if (extent > (int)sizeof(TfLiteXNNPackDelegateOptions)) {
    printf("FAIL: the runtime writes past the header's struct\n");
    fail = 1;
  }

  TfLiteXNNPackDelegateOptions o = TfLiteXNNPackDelegateOptionsDefault();
  printf("defaults num_threads=%d flags=0x%x\n", (int)o.num_threads,
         (unsigned)o.flags);
  o.num_threads = 3;
  o.flags = TFLITE_XNNPACK_DELEGATE_FLAG_QS8;  // differs from the default
  TfLiteDelegate* d = TfLiteXNNPackDelegateCreate(&o);
  if (!d) {
    printf("FAIL: delegate not created\n");
    return 1;
  }
  int rt_flags = TfLiteXNNPackDelegateGetFlags(d);
  const TfLiteXNNPackDelegateOptions* ro = TfLiteXNNPackDelegateGetOptions(d);
  printf("runtime reports flags=0x%x, set 0x%x\n", (unsigned)rt_flags,
         (unsigned)o.flags);
  printf("runtime copy num_threads=%d threadpool=%s\n", (int)ro->num_threads,
         TfLiteXNNPackDelegateGetThreadPool(d) ? "created" : "none");
  if ((unsigned)rt_flags != (unsigned)o.flags) { printf("FAIL: flags\n"); fail = 1; }
  if (ro->num_threads != 3) { printf("FAIL: num_threads\n"); fail = 1; }
  if (!TfLiteXNNPackDelegateGetThreadPool(d)) { printf("FAIL: threadpool\n"); fail = 1; }
  TfLiteXNNPackDelegateDelete(d);
  printf(fail ? "RESULT: FAIL\n" : "RESULT: OK\n");
  return fail;
}
