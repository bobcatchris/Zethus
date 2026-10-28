#include "zethus/cuda/cuda_context.hpp"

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
  return ptr;
}

Status CudaContext::release(void* device_ptr) {
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.free(device_ptr); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaFree");
  return {};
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
