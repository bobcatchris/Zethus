// Host side of wmma_peak.hip: load the code object, run one kernel at 2, 4 and 8 blocks per WGP with fixed and with changing operands, and print the
// sustained TOPS. Needs the GPU lease (it takes the card for a second): run it through build_wmma_peak.ps1 -Run, which takes it.
//
//   wmma_peak_host.exe <wmma_peak.co> [wmma_peak_int8 | wmma_peak_int4]
#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define CHECK(call)                                                                      \
  do {                                                                                   \
    hipError_t e = (call);                                                               \
    if (e != hipSuccess) {                                                               \
      std::printf("%s failed: %s (line %d)\n", #call, hipGetErrorString(e), __LINE__);   \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

int main(int argc, char** argv) {
  const std::string path = argc > 1 ? argv[1] : "wmma_peak.co";
  const std::string kernel = argc > 2 ? argv[2] : "wmma_peak_int8";
  std::ifstream f(path, std::ios::binary);
  std::vector<char> image((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (image.empty()) {
    std::printf("cannot read %s\n", path.c_str());
    return 1;
  }
  CHECK(hipSetDevice(0));
  hipDeviceProp_t prop;
  CHECK(hipGetDeviceProperties(&prop, 0));
  // multiProcessorCount counts WGPs (two compute units each) on RDNA: 48 on the 96-CU RX 7900 XTX
  std::printf("device %s, %d WGPs, clock %.0f MHz (max), kernel %s\n", prop.name, prop.multiProcessorCount, prop.clockRate / 1000.0, kernel.c_str());
  hipModule_t module;
  CHECK(hipModuleLoadData(&module, image.data()));
  hipFunction_t fn;
  CHECK(hipModuleGetFunction(&fn, module, kernel.c_str()));
  int* out = nullptr;
  CHECK(hipMalloc(&out, 64));
  hipEvent_t e0, e1;
  CHECK(hipEventCreate(&e0));
  CHECK(hipEventCreate(&e1));
  const int wgps = prop.multiProcessorCount;
  for (int mutate = 0; mutate <= 1; ++mutate) {
    for (int blocks_per_wgp : {2, 4, 8}) {
      const int blocks = wgps * blocks_per_wgp;
      for (int pass = 0; pass < 2; ++pass) {  // the first pass is the warm-up, the second the figure
        int iterations = pass == 0 ? 20000 : 400000 / blocks_per_wgp;
        unsigned seed = 12345;
        int mut = mutate;
        void* args[] = {&out, &iterations, &seed, &mut};
        CHECK(hipEventRecord(e0, nullptr));
        CHECK(hipModuleLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
        CHECK(hipEventRecord(e1, nullptr));
        CHECK(hipEventSynchronize(e1));
        float ms = 0.f;
        CHECK(hipEventElapsedTime(&ms, e0, e1));
        const double waves = static_cast<double>(blocks) * 8.0;                                    // 256 threads = 8 wave32
        const double ops = waves * iterations * 8.0 * 16.0 * 16.0 * 16.0 * 2.0;                    // eight 16x16x16 products a loop
        if (pass == 1) std::printf("operands %-8s %d blocks per WGP: %8.1f ms  %7.1f TOPS\n", mutate ? "changing" : "fixed", blocks_per_wgp, ms, ops / (ms * 1e-3) / 1e12);
      }
    }
  }
  CHECK(hipFree(out));
  return 0;
}
