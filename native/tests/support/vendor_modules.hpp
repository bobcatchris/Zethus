// Which GPU vendor libraries are mapped into the running test process.
//
// The plugins answer their static questions (what they are, which GEMM combinations they list, what they
// accept or refuse) without opening a vendor library, so that they can be inspected while the GPU is busy
// or on a machine that has no vendor install at all. A test that claims "no GPU was touched" proves it with
// this check: neither the AMD runtime and its BLAS libraries nor NVIDIA's may be mapped afterwards.
#pragma once

#include <fstream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "zt_test.hpp"

namespace zt {

// The name of a vendor module mapped into this process, or an empty string.
inline std::string loaded_vendor_module() {
#if defined(_WIN32)
  for (const wchar_t* name : {L"amdhip64_7.dll", L"amdhip64_6.dll", L"amdhip64.dll", L"rocblas.dll", L"hipblas.dll",
                              L"cudart64_13.dll", L"cudart64_12.dll", L"cudart64_110.dll", L"cublas64_13.dll",
                              L"cublas64_12.dll", L"cublas64_11.dll", L"nvcuda.dll"}) {
    if (GetModuleHandleW(name) != nullptr) {
      std::string narrow;
      for (const wchar_t* c = name; *c != L'\0'; ++c) narrow.push_back(static_cast<char>(*c));  // ASCII names
      return narrow;
    }
  }
  return {};
#else
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    for (const char* needle : {"libamdhip64", "librocblas", "libhipblas", "libcudart", "libcublas", "libcuda.so"}) {
      if (line.find(needle) != std::string::npos) return needle;
    }
  }
  return {};
#endif
}

// Records a failure naming the module when one is mapped.
inline void expect_no_vendor_module() {
  const std::string module = loaded_vendor_module();
  if (!module.empty()) record_failure(__FILE__, __LINE__, "the vendor module " + module + " is loaded in this process");
}

}  // namespace zt
