#include "zethus/hip/vendor.hpp"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::hip {
namespace {

#if defined(_WIN32)
constexpr char kPathListSeparator = ';';
constexpr const char* kHipRuntimeNames[] = {"amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"};
constexpr const char* kRocblasNames[] = {"rocblas.dll"};
constexpr const char* kHipblasNames[] = {"hipblas.dll"};
#else
constexpr char kPathListSeparator = ':';
constexpr const char* kHipRuntimeNames[] = {"libamdhip64.so"};
constexpr const char* kRocblasNames[] = {"librocblas.so"};
constexpr const char* kHipblasNames[] = {"libhipblas.so"};
#endif

std::mutex g_mutex;
// Deliberately leaked: the vendor runtime is not unloaded, so nothing may run its teardown from a
// static destructor at process exit.
HipRuntime* g_hip = nullptr;
RocblasApi* g_rocblas = nullptr;
HipblasApi* g_hipblas = nullptr;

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
                    strf("%s (%s) was not found in: %s. Install the HIP SDK or point ZETHUS_BACKEND_DLL_DIRS at its "
                         "bin directory.",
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

// An entry point the plugin can live without: a null member means the feature is absent, and the
// caller that needs it answers Unsupported (ABI 1.27 step graphs on an older hiprt).
#define ZETHUS_RESOLVE_OPTIONAL(table, member, symbol)                       \
  do {                                                                       \
    Status zethus_resolved = resolve((table), symbol, (table).member);       \
    if (!zethus_resolved.ok()) (table).member = nullptr;                     \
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
#if defined(_WIN32)
  for (const char* var : {"HIP_PATH", "ROCM_PATH"}) {
    const std::string root = env_or_empty(var);
    if (!root.empty()) add_unique(dirs, path_from_utf8(root) / "bin");
  }
#else
  for (const char* var : {"ROCM_PATH", "HIP_PATH"}) {
    const std::string root = env_or_empty(var);
    if (!root.empty()) add_unique(dirs, path_from_utf8(root) / "lib");
  }
  // The conventional install is the fallback of a caller that named nothing, not an addition to what it named: a process
  // that sets ZETHUS_BACKEND_DLL_DIRS gets exactly those directories (and the SDK variables). hip_static_test relies on
  // it: it points the variable at an empty directory so that a context created by mistake cannot find a runtime, which
  // on a Linux machine with ROCm installed an unconditional /opt/rocm/lib would defeat.
  if (configured.empty()) add_unique(dirs, std::filesystem::path("/opt/rocm/lib"));
#endif
  return dirs;
}

Result<const HipRuntime*> load_hip_runtime() {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_hip != nullptr) return static_cast<const HipRuntime*>(g_hip);
  auto path = find_library("the HIP runtime", kHipRuntimeNames);
  if (!path) return std::move(path).take_error();
  auto lib = DynLib::open(path.value());
  if (!lib) return std::move(lib).take_error();
  auto table = std::make_unique<HipRuntime>();
  table->library = std::move(lib).value();
  ZETHUS_RESOLVE(*table, get_device_count, "hipGetDeviceCount");
  ZETHUS_RESOLVE(*table, set_device, "hipSetDevice");
  ZETHUS_RESOLVE(*table, get_device_properties, "hipGetDevicePropertiesR0600");
  ZETHUS_RESOLVE(*table, stream_create_with_flags, "hipStreamCreateWithFlags");
  ZETHUS_RESOLVE(*table, stream_destroy, "hipStreamDestroy");
  ZETHUS_RESOLVE(*table, stream_synchronize, "hipStreamSynchronize");
  // ABI 1.27: optional on the loader's contract (an old hiprt.dll has no symbols; the context checks).
  ZETHUS_RESOLVE_OPTIONAL(*table, stream_begin_capture, "hipStreamBeginCapture");
  ZETHUS_RESOLVE_OPTIONAL(*table, stream_end_capture, "hipStreamEndCapture");
  ZETHUS_RESOLVE_OPTIONAL(*table, graph_instantiate, "hipGraphInstantiateWithFlags");
  ZETHUS_RESOLVE_OPTIONAL(*table, graph_launch, "hipGraphLaunch");
  ZETHUS_RESOLVE_OPTIONAL(*table, graph_upload, "hipGraphUpload");
  ZETHUS_RESOLVE_OPTIONAL(*table, graph_destroy, "hipGraphDestroy");
  ZETHUS_RESOLVE_OPTIONAL(*table, graph_exec_destroy, "hipGraphExecDestroy");
  ZETHUS_RESOLVE(*table, malloc, "hipMalloc");
  ZETHUS_RESOLVE(*table, free, "hipFree");
  ZETHUS_RESOLVE(*table, memcpy_async, "hipMemcpyAsync");
  ZETHUS_RESOLVE(*table, host_malloc, "hipHostMalloc");
  ZETHUS_RESOLVE(*table, host_free, "hipHostFree");
  ZETHUS_RESOLVE(*table, event_create_with_flags, "hipEventCreateWithFlags");
  ZETHUS_RESOLVE(*table, event_destroy, "hipEventDestroy");
  ZETHUS_RESOLVE(*table, event_record, "hipEventRecord");
  ZETHUS_RESOLVE(*table, event_synchronize, "hipEventSynchronize");
  ZETHUS_RESOLVE(*table, event_elapsed_time, "hipEventElapsedTime");
  ZETHUS_RESOLVE(*table, stream_wait_event, "hipStreamWaitEvent");
  ZETHUS_RESOLVE(*table, mem_get_info, "hipMemGetInfo");
  ZETHUS_RESOLVE(*table, runtime_get_version, "hipRuntimeGetVersion");
  ZETHUS_RESOLVE(*table, driver_get_version, "hipDriverGetVersion");
  ZETHUS_RESOLVE(*table, get_error_name, "hipGetErrorName");
  ZETHUS_RESOLVE(*table, get_error_string, "hipGetErrorString");
  ZETHUS_RESOLVE(*table, module_load_data, "hipModuleLoadData");
  ZETHUS_RESOLVE(*table, module_get_function, "hipModuleGetFunction");
  ZETHUS_RESOLVE(*table, module_launch_kernel, "hipModuleLaunchKernel");
  ZETHUS_RESOLVE(*table, module_unload, "hipModuleUnload");
  g_hip = table.release();
  return static_cast<const HipRuntime*>(g_hip);
}

Result<const RocblasApi*> load_rocblas() {
  // rocBLAS binds to the HIP runtime by name; load that one first so both come from the same SDK.
  auto runtime = load_hip_runtime();
  if (!runtime) return std::move(runtime).take_error();
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_rocblas != nullptr) return static_cast<const RocblasApi*>(g_rocblas);
  auto path = find_library("rocBLAS", kRocblasNames);
  if (!path) return std::move(path).take_error();
  auto lib = DynLib::open(path.value());
  if (!lib) return std::move(lib).take_error();
  auto table = std::make_unique<RocblasApi>();
  table->library = std::move(lib).value();
  ZETHUS_RESOLVE(*table, create_handle, "rocblas_create_handle");
  ZETHUS_RESOLVE(*table, destroy_handle, "rocblas_destroy_handle");
  ZETHUS_RESOLVE(*table, set_stream, "rocblas_set_stream");
  (void)resolve(*table, "rocblas_set_atomics_mode", table->set_atomics_mode);  // optional: left null when the library has no such entry point
  ZETHUS_RESOLVE(*table, gemm_ex, "rocblas_gemm_ex");
  ZETHUS_RESOLVE(*table, gemm_strided_batched_ex, "rocblas_gemm_strided_batched_ex");
  ZETHUS_RESOLVE(*table, status_to_string, "rocblas_status_to_string");
  ZETHUS_RESOLVE(*table, get_version_string, "rocblas_get_version_string");
  g_rocblas = table.release();
  return static_cast<const RocblasApi*>(g_rocblas);
}

Result<const HipblasApi*> load_hipblas() {
  auto runtime = load_hip_runtime();
  if (!runtime) return std::move(runtime).take_error();
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_hipblas != nullptr) return static_cast<const HipblasApi*>(g_hipblas);
  auto path = find_library("hipBLAS", kHipblasNames);
  if (!path) return std::move(path).take_error();
  auto lib = DynLib::open(path.value());
  if (!lib) return std::move(lib).take_error();
  auto table = std::make_unique<HipblasApi>();
  table->library = std::move(lib).value();
  ZETHUS_RESOLVE(*table, create, "hipblasCreate");
  ZETHUS_RESOLVE(*table, destroy, "hipblasDestroy");
  ZETHUS_RESOLVE(*table, set_stream, "hipblasSetStream");
  (void)resolve(*table, "hipblasSetAtomicsMode", table->set_atomics_mode);  // optional, as for rocBLAS
  ZETHUS_RESOLVE(*table, gemm_ex, kHipblasGemmExSymbol);
  ZETHUS_RESOLVE(*table, gemm_strided_batched_ex, kHipblasGemmStridedBatchedExSymbol);
  ZETHUS_RESOLVE(*table, status_to_string, "hipblasStatusToString");
  g_hipblas = table.release();
  return static_cast<const HipblasApi*>(g_hipblas);
}

Error hip_failure(const HipRuntime& api, hipError_t code, const char* entry_point) {
  Error e;
  e.code = code == hipErrorOutOfMemory ? Errc::OutOfMemory : Errc::Device;
  const char* name = api.get_error_name != nullptr ? api.get_error_name(code) : nullptr;
  const char* text = api.get_error_string != nullptr ? api.get_error_string(code) : nullptr;
  e.message = strf("%s failed: %s (%s), hipError_t %d", entry_point, name != nullptr ? name : "unknown",
                   text != nullptr ? text : "no description", static_cast<int>(code));
  e.vendor_api = entry_point;
  e.vendor_code = static_cast<long long>(code);
  return e;
}

Error rocblas_failure(const RocblasApi& api, rocblas_status code, const char* entry_point) {
  Error e;
  switch (code) {
    case rocblas_status_memory_error: e.code = Errc::OutOfMemory; break;
    case rocblas_status_not_implemented: e.code = Errc::Unsupported; break;
    default: e.code = Errc::Device; break;
  }
  const char* text = api.status_to_string != nullptr ? api.status_to_string(code) : nullptr;
  e.message = strf("%s failed: %s, rocblas_status %d", entry_point, text != nullptr ? text : "unknown status",
                   static_cast<int>(code));
  e.vendor_api = entry_point;
  e.vendor_code = static_cast<long long>(code);
  return e;
}

Error hipblas_failure(const HipblasApi& api, hipblasStatus_t code, const char* entry_point) {
  Error e;
  switch (code) {
    case HIPBLAS_STATUS_ALLOC_FAILED: e.code = Errc::OutOfMemory; break;
    case HIPBLAS_STATUS_NOT_SUPPORTED: e.code = Errc::Unsupported; break;
    default: e.code = Errc::Device; break;
  }
  const char* text = api.status_to_string != nullptr ? api.status_to_string(code) : nullptr;
  e.message = strf("%s failed: %s, hipblasStatus_t %d", entry_point, text != nullptr ? text : "unknown status",
                   static_cast<int>(code));
  e.vendor_api = entry_point;
  e.vendor_code = static_cast<long long>(code);
  return e;
}

std::string format_hip_version(int version) {
  if (version <= 0) return "unknown";
  return strf("%d.%d.%d", version / 10000000, (version / 100000) % 100, version % 100000);
}

}  // namespace zethus::hip
