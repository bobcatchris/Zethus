#include "zethus/cuda/vendor.hpp"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

// Newest first: a machine with two toolkits uses the newer one, and the choice is the order of the
// directories, never the process PATH.
#if defined(_WIN32)
constexpr char kPathListSeparator = ';';
constexpr const char* kCudaRuntimeNames[] = {"cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"};
constexpr const char* kCublasNames[] = {"cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"};
constexpr const char* kCublasLtNames[] = {"cublasLt64_13.dll", "cublasLt64_12.dll", "cublasLt64_11.dll"};
#else
constexpr char kPathListSeparator = ':';
constexpr const char* kCudaRuntimeNames[] = {"libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so"};
constexpr const char* kCublasNames[] = {"libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so"};
constexpr const char* kCublasLtNames[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so.11", "libcublasLt.so"};
#endif

std::mutex g_mutex;
// Deliberately leaked: the vendor runtime is not unloaded, so nothing may run its teardown from a
// static destructor at process exit.
CudaRuntime* g_cuda = nullptr;
CudaDriver* g_driver = nullptr;
CublasApi* g_cublas = nullptr;
CublasLtApi* g_cublaslt = nullptr;

void add_unique(std::vector<std::filesystem::path>& dirs, const std::filesystem::path& dir) {
  if (dir.empty() || !dir.is_absolute()) return;
  for (const auto& existing : dirs) {
    if (existing == dir) return;
  }
  dirs.push_back(dir);
}

std::string env_or_empty(const char* name) {
  const char* value = std::getenv(name);
  return value != nullptr ? std::string(value) : std::string();
}

template <std::size_t N>
Result<std::filesystem::path> find_library(const char* what, const char* const (&names)[N]) {
  const auto dirs = vendor_search_directories();
  // Directory-major: the first directory that holds any acceptable name wins, newest name first.
  for (const auto& dir : dirs) {
    for (const char* name : names) {
      std::error_code ec;
      const std::filesystem::path candidate = dir / name;
      if (std::filesystem::is_regular_file(candidate, ec)) return candidate;
    }
  }
  std::string tried;
  for (const auto& dir : dirs) {
    if (!tried.empty()) tried += "; ";
    tried += path_to_utf8(dir);
  }
  std::string wanted;
  for (const char* name : names) {
    if (!wanted.empty()) wanted += " or ";
    wanted += name;
  }
  return make_error(Errc::NotFound,
                    strf("%s (%s) was not found in: %s. Install the CUDA toolkit or point ZETHUS_BACKEND_DLL_DIRS at its "
                         "library directory.",
                         what, wanted.c_str(), tried.empty() ? "<no directories to search>" : tried.c_str()));
}

template <class Table, class Fn>
Status resolve(const Table& table, const char* symbol, Fn& out) {
  auto sym = table.library.template symbol_as<Fn>(symbol);
  if (!sym) return std::move(sym).take_error();
  out = sym.value();
  return {};
}

#define ZETHUS_RESOLVE(table, member, symbol)                                \
  do {                                                                       \
    if (Status zethus_resolved = resolve((table), symbol, (table).member);   \
        !zethus_resolved.ok()) {                                             \
      return std::move(zethus_resolved).take_error();                        \
    }                                                                        \
  } while (0)

}  // namespace

std::vector<std::filesystem::path> vendor_search_directories() {
  std::vector<std::filesystem::path> dirs;
  const std::string configured = env_or_empty("ZETHUS_BACKEND_DLL_DIRS");
  std::string_view rest(configured);
  while (!rest.empty()) {
    const std::size_t cut = rest.find(kPathListSeparator);
    const std::string_view item = rest.substr(0, cut);
    if (!item.empty()) add_unique(dirs, path_from_utf8(item));
    if (cut == std::string_view::npos) break;
    rest.remove_prefix(cut + 1);
  }
  for (const char* var : {"CUDA_PATH", "CUDA_HOME"}) {
    const std::string root = env_or_empty(var);
    if (root.empty()) continue;
#if defined(_WIN32)
    add_unique(dirs, path_from_utf8(root) / "bin" / "x64");  // CUDA 13 moved the DLLs here
    add_unique(dirs, path_from_utf8(root) / "bin");
#else
    add_unique(dirs, path_from_utf8(root) / "lib64");
    add_unique(dirs, path_from_utf8(root) / "lib");
#endif
  }
#if !defined(_WIN32)
  // The conventional install location, last. ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS=1 leaves it out: a test that
  // pins the search path at an empty directory needs the pin to hold on a machine that really has a toolkit
  // there, or the "no usable runtime" path can only ever be exercised on machines without one.
  if (env_or_empty("ZETHUS_BACKEND_NO_CONVENTIONAL_DIRS") != "1") {
    add_unique(dirs, std::filesystem::path("/usr/local/cuda/lib64"));
  }
#endif
  return dirs;
}

Result<const CudaRuntime*> load_cuda_runtime() {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_cuda != nullptr) return static_cast<const CudaRuntime*>(g_cuda);
  auto path = find_library("the CUDA runtime", kCudaRuntimeNames);
  if (!path) return std::move(path).take_error();
  auto lib = DynLib::open(path.value());
  if (!lib) return std::move(lib).take_error();
  auto table = std::make_unique<CudaRuntime>();
  table->library = std::move(lib).value();
  ZETHUS_RESOLVE(*table, get_device_count, "cudaGetDeviceCount");
  ZETHUS_RESOLVE(*table, set_device, "cudaSetDevice");
  ZETHUS_RESOLVE(*table, device_get_attribute, "cudaDeviceGetAttribute");
  // CUDA 12 exports the current layout as _v2; an older toolkit has only the unsuffixed name, whose
  // structure starts with the same name field, which is all that is read from it.
  if (Status v2 = resolve(*table, "cudaGetDeviceProperties_v2", table->get_device_properties); !v2.ok()) {
    ZETHUS_RESOLVE(*table, get_device_properties, "cudaGetDeviceProperties");
  }
  ZETHUS_RESOLVE(*table, stream_create_with_flags, "cudaStreamCreateWithFlags");
  ZETHUS_RESOLVE(*table, stream_destroy, "cudaStreamDestroy");
  ZETHUS_RESOLVE(*table, stream_synchronize, "cudaStreamSynchronize");
  ZETHUS_RESOLVE(*table, stream_wait_event, "cudaStreamWaitEvent");
  ZETHUS_RESOLVE(*table, event_create_with_flags, "cudaEventCreateWithFlags");
  ZETHUS_RESOLVE(*table, event_record, "cudaEventRecord");
  ZETHUS_RESOLVE(*table, event_synchronize, "cudaEventSynchronize");
  ZETHUS_RESOLVE(*table, event_elapsed_time, "cudaEventElapsedTime");
  ZETHUS_RESOLVE(*table, event_destroy, "cudaEventDestroy");
  ZETHUS_RESOLVE(*table, host_alloc, "cudaHostAlloc");
  ZETHUS_RESOLVE(*table, free_host, "cudaFreeHost");
  ZETHUS_RESOLVE(*table, malloc, "cudaMalloc");
  ZETHUS_RESOLVE(*table, free, "cudaFree");
  ZETHUS_RESOLVE(*table, memcpy_async, "cudaMemcpyAsync");
  ZETHUS_RESOLVE(*table, mem_get_info, "cudaMemGetInfo");
  ZETHUS_RESOLVE(*table, runtime_get_version, "cudaRuntimeGetVersion");
  ZETHUS_RESOLVE(*table, driver_get_version, "cudaDriverGetVersion");
  ZETHUS_RESOLVE(*table, get_error_name, "cudaGetErrorName");
  ZETHUS_RESOLVE(*table, get_error_string, "cudaGetErrorString");
  // The door to the driver API (see CudaDriver). A runtime without it predates CUDA 12.5, and so predates Blackwell (12.8).
  if (Status entry = resolve(*table, "cudaGetDriverEntryPointByVersion", table->get_driver_entry_point_by_version); !entry.ok()) {
    return make_error(Errc::Unsupported,
                      strf("the CUDA runtime %s does not export cudaGetDriverEntryPointByVersion (CUDA 12.5 or later): %s",
                           path_to_utf8(path.value()).c_str(), entry.error().message.c_str()));
  }
  g_cuda = table.release();
  return static_cast<const CudaRuntime*>(g_cuda);
}

Result<const CudaDriver*> load_cuda_driver() {
  auto runtime = load_cuda_runtime();
  if (!runtime) return std::move(runtime).take_error();
  const CudaRuntime& cuda = *runtime.value();
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_driver != nullptr) return static_cast<const CudaDriver*>(g_driver);
  auto table = std::make_unique<CudaDriver>();
  // Each entry is asked for at the CUDA version that introduced the signature written in vendor.hpp, so a later driver that adds a
  // versioned variant (cuModuleGetGlobal_v2 and the like) still hands out the one this plugin declared.
  struct Entry {
    const char* symbol;
    unsigned int since;
    void** slot;
  };
  const Entry entries[] = {
      {"cuModuleLoadData", 2000, reinterpret_cast<void**>(&table->module_load_data)},
      {"cuModuleUnload", 2000, reinterpret_cast<void**>(&table->module_unload)},
      {"cuModuleGetFunction", 2000, reinterpret_cast<void**>(&table->module_get_function)},
      {"cuLaunchKernel", 4000, reinterpret_cast<void**>(&table->launch_kernel)},
      {"cuFuncSetAttribute", 9000, reinterpret_cast<void**>(&table->func_set_attribute)},
      {"cuFuncGetAttribute", 2020, reinterpret_cast<void**>(&table->func_get_attribute)},
      {"cuGetErrorName", 6000, reinterpret_cast<void**>(&table->get_error_name)},
      {"cuGetErrorString", 6000, reinterpret_cast<void**>(&table->get_error_string)},
  };
  for (const Entry& entry : entries) {
    void* function = nullptr;
    cudaDriverEntryPointQueryResult found = cudaDriverEntryPointSymbolNotFound;
    if (const cudaError_t e = cuda.get_driver_entry_point_by_version(entry.symbol, &function, entry.since, cudaEnableDefault, &found);
        e != cudaSuccess) {
      return cuda_failure(cuda, e, "cudaGetDriverEntryPointByVersion");
    }
    if (found != cudaDriverEntryPointSuccess || function == nullptr) {
      Error e = make_error(Errc::NotFound, strf("the CUDA driver does not export %s (since CUDA %u): query result %d", entry.symbol,
                                                entry.since, static_cast<int>(found)));
      e.vendor_api = "cudaGetDriverEntryPointByVersion";
      return e;
    }
    *entry.slot = function;
  }
  g_driver = table.release();
  return static_cast<const CudaDriver*>(g_driver);
}

Result<const CublasApi*> load_cublas() {
  auto runtime = load_cuda_runtime();
  if (!runtime) return std::move(runtime).take_error();
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_cublas != nullptr) return static_cast<const CublasApi*>(g_cublas);
  auto path = find_library("cuBLAS", kCublasNames);
  if (!path) return std::move(path).take_error();
  auto lib = DynLib::open(path.value());
  if (!lib) return std::move(lib).take_error();
  auto table = std::make_unique<CublasApi>();
  table->library = std::move(lib).value();
  ZETHUS_RESOLVE(*table, create, "cublasCreate_v2");
  ZETHUS_RESOLVE(*table, destroy, "cublasDestroy_v2");
  ZETHUS_RESOLVE(*table, set_stream, "cublasSetStream_v2");
  ZETHUS_RESOLVE(*table, get_property, "cublasGetProperty");
  ZETHUS_RESOLVE(*table, status_name, "cublasGetStatusName");
  ZETHUS_RESOLVE(*table, status_string, "cublasGetStatusString");
  ZETHUS_RESOLVE(*table, gemm_ex, "cublasGemmEx");
  ZETHUS_RESOLVE(*table, gemm_strided_batched_ex, "cublasGemmStridedBatchedEx");
  g_cublas = table.release();
  return static_cast<const CublasApi*>(g_cublas);
}

Result<const CublasLtApi*> load_cublaslt() {
  auto runtime = load_cuda_runtime();
  if (!runtime) return std::move(runtime).take_error();
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_cublaslt != nullptr) return static_cast<const CublasLtApi*>(g_cublaslt);
  auto path = find_library("cuBLASLt", kCublasLtNames);
  if (!path) return std::move(path).take_error();
  auto lib = DynLib::open(path.value());
  if (!lib) return std::move(lib).take_error();
  auto table = std::make_unique<CublasLtApi>();
  table->library = std::move(lib).value();
  ZETHUS_RESOLVE(*table, create, "cublasLtCreate");
  ZETHUS_RESOLVE(*table, destroy, "cublasLtDestroy");
  ZETHUS_RESOLVE(*table, get_version, "cublasLtGetVersion");
  ZETHUS_RESOLVE(*table, matmul_desc_create, "cublasLtMatmulDescCreate");
  ZETHUS_RESOLVE(*table, matmul_desc_destroy, "cublasLtMatmulDescDestroy");
  ZETHUS_RESOLVE(*table, matmul_desc_set_attribute, "cublasLtMatmulDescSetAttribute");
  ZETHUS_RESOLVE(*table, layout_create, "cublasLtMatrixLayoutCreate");
  ZETHUS_RESOLVE(*table, layout_destroy, "cublasLtMatrixLayoutDestroy");
  ZETHUS_RESOLVE(*table, preference_create, "cublasLtMatmulPreferenceCreate");
  ZETHUS_RESOLVE(*table, preference_destroy, "cublasLtMatmulPreferenceDestroy");
  ZETHUS_RESOLVE(*table, preference_set_attribute, "cublasLtMatmulPreferenceSetAttribute");
  ZETHUS_RESOLVE(*table, algo_get_heuristic, "cublasLtMatmulAlgoGetHeuristic");
  ZETHUS_RESOLVE(*table, matmul, "cublasLtMatmul");
  g_cublaslt = table.release();
  return static_cast<const CublasLtApi*>(g_cublaslt);
}

Error cuda_failure(const CudaRuntime& api, cudaError_t code, const char* entry_point) {
  Error e;
  e.code = code == cudaErrorMemoryAllocation ? Errc::OutOfMemory : Errc::Device;
  const char* name = api.get_error_name != nullptr ? api.get_error_name(code) : nullptr;
  const char* text = api.get_error_string != nullptr ? api.get_error_string(code) : nullptr;
  e.message = strf("%s failed: %s (%s), cudaError_t %d", entry_point, name != nullptr ? name : "unknown",
                   text != nullptr ? text : "no description", static_cast<int>(code));
  e.vendor_api = entry_point;
  e.vendor_code = static_cast<long long>(code);
  return e;
}

Error driver_failure(const CudaDriver& api, CUresult code, const char* entry_point) {
  Error e;
  switch (code) {
    case CUDA_ERROR_OUT_OF_MEMORY: e.code = Errc::OutOfMemory; break;
    case CUDA_ERROR_NO_BINARY_FOR_GPU: e.code = Errc::Unsupported; break;
    default: e.code = Errc::Device; break;
  }
  const char* name = nullptr;
  const char* text = nullptr;
  if (api.get_error_name != nullptr) (void)api.get_error_name(code, &name);
  if (api.get_error_string != nullptr) (void)api.get_error_string(code, &text);
  e.message = strf("%s failed: %s (%s), CUresult %d", entry_point, name != nullptr ? name : "unknown",
                   text != nullptr ? text : "no description", static_cast<int>(code));
  e.vendor_api = entry_point;
  e.vendor_code = static_cast<long long>(code);
  return e;
}

Error cublas_failure(const CublasApi& api, cublasStatus_t code, const char* entry_point) {
  Error e;
  switch (code) {
    case CUBLAS_STATUS_ALLOC_FAILED: e.code = Errc::OutOfMemory; break;
    case CUBLAS_STATUS_NOT_SUPPORTED:
    case CUBLAS_STATUS_ARCH_MISMATCH: e.code = Errc::Unsupported; break;
    default: e.code = Errc::Device; break;
  }
  const char* name = api.status_name != nullptr ? api.status_name(code) : nullptr;
  const char* text = api.status_string != nullptr ? api.status_string(code) : nullptr;
  e.message = strf("%s failed: %s (%s), cublasStatus_t %d", entry_point, name != nullptr ? name : "unknown status",
                   text != nullptr ? text : "no description", static_cast<int>(code));
  e.vendor_api = entry_point;
  e.vendor_code = static_cast<long long>(code);
  return e;
}

Error cublaslt_failure(const CublasApi& api, cublasStatus_t code, const char* entry_point) { return cublas_failure(api, code, entry_point); }

std::string format_cuda_version(int version) {
  if (version <= 0) return "unknown";
  return strf("%d.%d", version / 1000, (version % 1000) / 10);
}

}  // namespace zethus::cuda
