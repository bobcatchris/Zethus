#include "zethus/cuda/cuda_context.hpp"

#include <algorithm>
#include <cstring>
#include <string>

#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

// Far larger than cudaDeviceProp has ever been; see zethus/cuda/vendor.hpp for why the structure is not
// declared here. Its first member, char name[256], is the only thing read.
constexpr std::size_t kDevicePropBufferBytes = 16384;
constexpr std::size_t kDeviceNameBytes = 256;

}  // namespace

Result<std::unique_ptr<CudaContext>> CudaContext::create(std::int32_t device_ordinal) {
  auto runtime = load_cuda_runtime();
  if (!runtime) return std::move(runtime).take_error();
  const CudaRuntime& cuda = *runtime.value();

  int count = 0;
  if (const cudaError_t e = cuda.get_device_count(&count); e != cudaSuccess) {
    return cuda_failure(cuda, e, "cudaGetDeviceCount");
  }
  if (count <= 0) {
    Error e = make_error(Errc::Device, "the CUDA runtime reports no GPU devices");
    e.vendor_api = "cudaGetDeviceCount";
    return e;
  }
  if (device_ordinal >= count) {
    return make_error(Errc::InvalidArgument,
                      strf("device ordinal %d is out of range: the CUDA runtime reports %d device(s)",
                           static_cast<int>(device_ordinal), count));
  }
  if (const cudaError_t e = cuda.set_device(device_ordinal); e != cudaSuccess) return cuda_failure(cuda, e, "cudaSetDevice");

  std::unique_ptr<CudaContext> ctx(new CudaContext(cuda, device_ordinal));
  if (const cudaError_t e = cuda.stream_create_with_flags(&ctx->stream_, cudaStreamNonBlocking); e != cudaSuccess) {
    ctx->stream_ = nullptr;
    return cuda_failure(cuda, e, "cudaStreamCreateWithFlags");
  }
  return ctx;
}

CudaContext::~CudaContext() {
  // Best effort, in dependency order; a destructor has nobody to report to.
  if (stream_ == nullptr) return;
  (void)cuda_.set_device(ordinal_);
  (void)cuda_.stream_synchronize(stream_);  // a loaded module may not be unloaded under a kernel that is still running
  if (driver_ != nullptr) {
    for (auto& [key, image] : images_) {
      if (image.module != nullptr) (void)driver_->module_unload(image.module);
    }
  }
  if (cublas_.handle != nullptr) (void)cublas_.api->destroy(cublas_.handle);
  (void)cuda_.stream_synchronize(stream_);
  (void)cuda_.stream_destroy(stream_);
}

Status CudaContext::make_current() {
  if (const cudaError_t e = cuda_.set_device(ordinal_); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaSetDevice");
  return {};
}

Result<CublasHandle> CudaContext::cublas() {
  if (cublas_.handle != nullptr) return cublas_;
  auto api = load_cublas();
  if (!api) return std::move(api).take_error();
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  cublasHandle_t handle = nullptr;
  if (const cublasStatus_t st = api.value()->create(&handle); st != CUBLAS_STATUS_SUCCESS) {
    return cublas_failure(*api.value(), st, "cublasCreate_v2");
  }
  if (const cublasStatus_t st = api.value()->set_stream(handle, stream_); st != CUBLAS_STATUS_SUCCESS) {
    (void)api.value()->destroy(handle);
    return cublas_failure(*api.value(), st, "cublasSetStream_v2");
  }
  cublas_ = CublasHandle{api.value(), handle};
  return cublas_;
}

Result<std::string> CudaContext::architecture() {
  if (!architecture_.empty()) return architecture_;
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  int major = 0;
  int minor = 0;
  if (const cudaError_t e = cuda_.device_get_attribute(&major, cudaDevAttrComputeCapabilityMajor, ordinal_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaDeviceGetAttribute");
  }
  if (const cudaError_t e = cuda_.device_get_attribute(&minor, cudaDevAttrComputeCapabilityMinor, ordinal_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaDeviceGetAttribute");
  }
  architecture_ = strf("sm_%d%d", major, minor);
  return architecture_;
}

Result<CUmodule> CudaContext::load_device_image(std::span<const DeviceImage> images) {
  auto arch = architecture();
  if (!arch) return std::move(arch).take_error();
  const DeviceImage* match = nullptr;
  std::string built;
  for (const DeviceImage& image : images) {
    if (!built.empty()) built += ", ";
    built += image.architecture;
    if (arch.value() == image.architecture) match = &image;
  }
  if (match == nullptr) {
    // Never a different architecture's code: a cubin is native code for exactly one, the driver would refuse it, and the plugin carries no PTX
    // to compile for this one behind the caller's back. A clear message beats the driver's.
    return make_error(Errc::Unsupported,
                      images.empty()
                          ? strf("this build of zethus_backend_cuda carries no device code (it was configured against the stub headers or "
                                 "with no architecture in ZETHUS_CUDA_OFFLOAD_ARCH); the device is %s",
                                 arch.value().c_str())
                          : strf("the device code of this build of zethus_backend_cuda was compiled for %s; this device is %s. Rebuild with "
                                 "-DZETHUS_CUDA_OFFLOAD_ARCH=%s (a ;-separated list for several).",
                                 built.c_str(), arch.value().c_str(), arch.value().c_str()));
  }
  auto driver = load_cuda_driver();
  if (!driver) return std::move(driver).take_error();
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  CUmodule module = nullptr;
  if (const CUresult e = driver.value()->module_load_data(&module, match->data); e != CUDA_SUCCESS) {
    return driver_failure(*driver.value(), e, "cuModuleLoadData");
  }
  driver_ = driver.value();
  return module;
}

Result<CUfunction> CudaContext::kernel(std::span<const DeviceImage> images, const std::string& name) {
  // The list's address names the module: one list, one loaded module, however many kernels are asked for.
  const void* const key = images.data();
  auto image = images_.find(key);
  if (image == images_.end()) {
    Result<CUmodule> module = load_device_image(images);
    if (!module) return std::move(module).take_error();
    image = images_.emplace(key, LoadedImage{module.value(), {}}).first;
  }
  if (const auto known = image->second.functions.find(name); known != image->second.functions.end()) return known->second;

  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  CUfunction function = nullptr;
  if (const CUresult e = driver_->module_get_function(&function, image->second.module, name.c_str()); e != CUDA_SUCCESS) {
    Error failure = driver_failure(*driver_, e, "cuModuleGetFunction");
    failure.message = strf("the device image for %s has no kernel named '%s' (%s)", architecture_.c_str(), name.c_str(),
                           failure.message.c_str());
    if (e == CUDA_ERROR_NOT_FOUND) failure.code = Errc::Internal;  // the runner and the image disagree about a name: a bug, not a device fault
    return failure;
  }
  image->second.functions.emplace(name, function);
  return function;
}

Status CudaContext::launch(CUfunction function, std::uint32_t blocks, std::uint32_t threads, void** args) {
  return launch(function, blocks, 1, 1, threads, 0, args);
}

Status CudaContext::launch(CUfunction function, std::uint32_t blocks_x, std::uint32_t blocks_y, std::uint32_t blocks_z,
                           std::uint32_t threads, std::uint32_t shared_bytes, void** args) {
  if (driver_ == nullptr) {
    return make_error(Errc::Internal, "launch() called before any kernel was loaded: ask for the kernel through kernel() first");
  }
  if (Status current = make_current(); !current.ok()) return current;
  // A launch may take 48 KB of dynamic shared memory as it is; more is a per-function opt-in, bounded by the device.
  constexpr std::uint32_t kDefaultDynamicShared = 48u * 1024u;
  if (shared_bytes > kDefaultDynamicShared) {
    std::uint32_t& opted = dynamic_shared_[function];
    if (shared_bytes > opted) {
      if (const CUresult e = driver_->func_set_attribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                                         static_cast<int>(shared_bytes));
          e != CUDA_SUCCESS) {
        int limit = 0;
        (void)cuda_.device_get_attribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal_);
        Error failure = driver_failure(*driver_, e, "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
        failure.message += strf(": the kernel wants %u bytes of dynamic shared memory per block and the device allows %d", shared_bytes, limit);
        return failure;
      }
      opted = shared_bytes;
    }
  }
  if (const CUresult e = driver_->launch_kernel(function, blocks_x, blocks_y, blocks_z, threads, 1, 1, shared_bytes, stream_, args, nullptr);
      e != CUDA_SUCCESS) {
    return driver_failure(*driver_, e, "cuLaunchKernel");
  }
  return {};
}

Result<backend::ContextInfo> CudaContext::info() {
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  backend::ContextInfo out;

  // The name is the first member of cudaDeviceProp in every toolkit.
  alignas(16) unsigned char prop[kDevicePropBufferBytes] = {};
  if (const cudaError_t e = cuda_.get_device_properties(prop, ordinal_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaGetDeviceProperties_v2");
  }
  std::size_t name_length = 0;
  while (name_length < kDeviceNameBytes && prop[name_length] != 0) ++name_length;
  out.device_name.assign(reinterpret_cast<const char*>(prop), name_length);

  int major = 0;
  int minor = 0;
  if (const cudaError_t e = cuda_.device_get_attribute(&major, cudaDevAttrComputeCapabilityMajor, ordinal_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaDeviceGetAttribute");
  }
  if (const cudaError_t e = cuda_.device_get_attribute(&minor, cudaDevAttrComputeCapabilityMinor, ordinal_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaDeviceGetAttribute");
  }
  out.architecture = strf("sm_%d%d", major, minor);

  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (const cudaError_t e = cuda_.mem_get_info(&free_bytes, &total_bytes); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaMemGetInfo");
  }
  out.total_memory_bytes = static_cast<std::uint64_t>(total_bytes);
  out.free_memory_bytes = static_cast<std::uint64_t>(free_bytes);

  int runtime_version = 0;
  if (const cudaError_t e = cuda_.runtime_get_version(&runtime_version); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaRuntimeGetVersion");
  }
  out.runtime_version = format_cuda_version(runtime_version);

  // Library versions are reported as the libraries answer them; a library that is not installed is said so
  // rather than left out.
  std::string libs;
  if (auto blas = load_cublas(); blas) {
    int v_major = 0;
    int v_minor = 0;
    int v_patch = 0;
    const bool ok = blas.value()->get_property(MAJOR_VERSION, &v_major) == CUBLAS_STATUS_SUCCESS &&
                    blas.value()->get_property(MINOR_VERSION, &v_minor) == CUBLAS_STATUS_SUCCESS &&
                    blas.value()->get_property(PATCH_LEVEL, &v_patch) == CUBLAS_STATUS_SUCCESS;
    libs = ok ? strf("cublas %d.%d.%d", v_major, v_minor, v_patch) : std::string("cublas (version query failed)");
  } else {
    libs = "cublas unavailable";
  }
  out.library_versions = std::move(libs);
  return out;
}

Status CudaContext::synchronize() {
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.stream_synchronize(stream_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamSynchronize");
  }
  return {};
}

Result<void*> CudaContext::allocate(std::uint64_t bytes) {
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  void* ptr = nullptr;
  if (const cudaError_t e = cuda_.malloc(&ptr, static_cast<std::size_t>(bytes)); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaMalloc");
  }
  if (ptr == nullptr) {
    Error e = make_error(Errc::OutOfMemory, "cudaMalloc returned a null pointer");
    e.vendor_api = "cudaMalloc";
    return e;
  }
  count_allocated(bytes);  // ABI 1.16: a successful allocation counts; a failed one above counts nothing
  allocated_sizes_[ptr] = bytes;
  return ptr;
}

Status CudaContext::release(void* device_ptr) {
  if (Status current = make_current(); !current.ok()) return current;
  // The size is remembered next to the pointer, so the live total comes down by what went up: a caller's release needs no size, and the
  // bookkeeping cannot drift on a mismatch between the two.
  const auto size = allocated_sizes_.find(device_ptr);
  if (const cudaError_t e = cuda_.free(device_ptr); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaFree");
  if (size != allocated_sizes_.end()) {
    count_released(size->second);
    allocated_sizes_.erase(size);
  } else {
    count_released(0);  // a pointer this context did not hand out: the release is counted, the bytes cannot be
  }
  return {};
}

void CudaContext::count_allocated(std::uint64_t bytes) {
  live_bytes_ += bytes;
  peak_bytes_ = std::max(peak_bytes_, live_bytes_);
  ++allocations_;
}

void CudaContext::count_released(std::uint64_t bytes) {
  // A release the runtime accepted whose bytes were never counted would drive the total below zero; clamping is the honest answer to a
  // bookkeeping slip (and the kit refuses a live total below its own count, so a clamp cannot hide a leak).
  live_bytes_ = live_bytes_ >= bytes ? live_bytes_ - bytes : 0;
  ++frees_;
}

Result<backend::DeviceMemoryStats> CudaContext::memory_stats() {
  backend::DeviceMemoryStats stats;
  stats.live_bytes = live_bytes_;
  stats.peak_bytes = peak_bytes_;
  stats.allocations = allocations_;
  stats.frees = frees_;
  return stats;
}

Status CudaContext::upload(void* device_dst, const void* host_src, std::uint64_t bytes) {
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.memcpy_async(device_dst, host_src, static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice, stream_);
      e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaMemcpyAsync");
  }
  // The ABI keeps no host pointer after the call returns: finish the copy before returning.
  if (const cudaError_t e = cuda_.stream_synchronize(stream_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamSynchronize");
  }
  return {};
}

Status CudaContext::download(void* host_dst, const void* device_src, std::uint64_t bytes) {
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.memcpy_async(host_dst, device_src, static_cast<std::size_t>(bytes), cudaMemcpyDeviceToHost, stream_);
      e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaMemcpyAsync");
  }
  // Blocks until all earlier work on the context, the copy included, has finished.
  if (const cudaError_t e = cuda_.stream_synchronize(stream_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamSynchronize");
  }
  return {};
}

}  // namespace zethus::cuda
