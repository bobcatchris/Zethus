// The rate of the matrix instructions as the hardware gives it: bf16 WMMA against int8 WMMA on a gfx11 card, each with eight independent
// accumulators per wave so that the instruction's own issue rate is what is timed and not the dependency chain between two of them.
//
// What it answers: the ceiling a GEMM or an attention kernel is judged against. On the RX 7900 XTX (gfx1100, 48 WGPs / 96 CUs, 2.5 GHz) the
// two read alike, 121-128 TFLOP/s and 125-128 TOPS over three runs: the int8 instruction is not faster than the bf16 one, so an int8 GEMM that
// runs at 105-107 TOPS is at about 84% of what the hardware can do and the dense flash kernel's 72 TFLOP/s (true arithmetic,
// 4 * heads * rows^2 * head_dim) is about 57%.
//
// A diagnostic, not part of the build and not a test. It takes the card, so hold the lease (python tools/ops/gpu_lease.py acquire ...) and
// release it after. From a PowerShell with the HIP SDK installed:
//
//   $root = 'C:\Program Files\AMD\ROCm\6.4'
//   & "$root\bin\clang++.exe" -x hip --offload-arch=gfx1100 -O3 -std=c++17 --rocm-path="$root" native\tools\wmma_rate_bench.hip `
//       -o Temp\wmma_rate_bench.exe -L"$root\lib" -lamdhip64
//   $env:PATH = "$root\bin;$env:PATH"; & Temp\wmma_rate_bench.exe [iterations]
//
// (The output goes under Temp\, which is where this repository keeps its scratch; nothing is written to the system drive.)
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

typedef short v16s __attribute__((ext_vector_type(16)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

#define CHECK(x)                                                                    \
  do {                                                                              \
    hipError_t e = (x);                                                             \
    if (e != hipSuccess) {                                                          \
      std::printf("%s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(e));         \
      std::exit(1);                                                                 \
    }                                                                               \
  } while (0)

__global__ void k_bf16(float* out, int iters) {
  v16s a, b;
  for (int i = 0; i < 16; ++i) {
    a[i] = static_cast<short>(0x3f80 + ((threadIdx.x + i) & 7));
    b[i] = static_cast<short>(0x3f80 + ((threadIdx.x * 3 + i) & 7));
  }
  v8f c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int it = 0; it < iters; ++it) {
    c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c0);
    c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c1);
    c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c2);
    c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c3);
    c4 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c4);
    c5 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c5);
    c6 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c6);
    c7 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c7);
  }
  v8f s = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;  // the sum keeps every accumulator alive
  float t = 0.0f;
  for (int i = 0; i < 8; ++i) t += s[i];
  out[blockIdx.x * blockDim.x + threadIdx.x] = t;
}

__global__ void k_iu8(int* out, int iters) {
  v4i a, b;
  for (int i = 0; i < 4; ++i) {
    a[i] = static_cast<int>(0x01020304u + threadIdx.x * 7u + i);
    b[i] = static_cast<int>(0x05060708u + threadIdx.x * 5u + i);
  }
  v8i c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {}, c6 = {}, c7 = {};
  for (int it = 0; it < iters; ++it) {
    c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c0, false);
    c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c1, false);
    c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c2, false);
    c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c3, false);
    c4 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c4, false);
    c5 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c5, false);
    c6 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c6, false);
    c7 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c7, false);
  }
  v8i s = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
  int t = 0;
  for (int i = 0; i < 8; ++i) t += s[i];
  out[blockIdx.x * blockDim.x + threadIdx.x] = t;
}

template <typename F>
double best_ms(F&& launch) {
  launch();  // the module's first launch and the clock ramp are not the measurement
  CHECK(hipDeviceSynchronize());
  double best = 1e30;
  for (int round = 0; round < 5; ++round) {
    const auto t0 = std::chrono::steady_clock::now();
    launch();
    CHECK(hipDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (ms < best) best = ms;
  }
  return best;
}

int main(int argc, char** argv) {
  hipDeviceProp_t prop{};
  CHECK(hipGetDeviceProperties(&prop, 0));
  // HIP reports a WGP (two CUs) as one multiprocessor on this architecture.
  std::printf("device %s, %d multiprocessors, clock %d MHz\n", prop.name, prop.multiProcessorCount, prop.clockRate / 1000);
  const int iters = argc > 1 ? std::atoi(argv[1]) : 20000;
  const int blocks = prop.multiProcessorCount * 8;
  const int threads = 256;  // eight waves of 32
  void* out = nullptr;
  CHECK(hipMalloc(&out, static_cast<size_t>(blocks) * threads * 4));
  // Eight instructions per iteration per wave; one is 16 x 16 x 16 multiply-adds = 8192 operations.
  const double waves = static_cast<double>(blocks) * threads / 32.0;
  const double total_ops = waves * iters * 8.0 * 8192.0;
  const double bf16_ms = best_ms([&] { hipLaunchKernelGGL(k_bf16, dim3(blocks), dim3(threads), 0, 0, static_cast<float*>(out), iters); });
  std::printf("bf16 wmma 16x16x16: %.2f ms -> %.1f TFLOP/s\n", bf16_ms, total_ops / (bf16_ms * 1e-3) / 1e12);
  const double iu8_ms = best_ms([&] { hipLaunchKernelGGL(k_iu8, dim3(blocks), dim3(threads), 0, 0, static_cast<int*>(out), iters); });
  std::printf("int8 wmma 16x16x16: %.2f ms -> %.1f TOPS\n", iu8_ms, total_ops / (iu8_ms * 1e-3) / 1e12);
  CHECK(hipFree(out));
  return 0;
}
