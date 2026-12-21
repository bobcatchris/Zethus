#include "zethus/cuda/cuda_context.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

#include "zethus/runtime/strutil.hpp"

namespace zethus::cuda {
namespace {

// Far larger than cudaDeviceProp has ever been; see zethus/cuda/vendor.hpp for why the structure is not
// declared here. Its first member, char name[256], is the only thing read.
constexpr std::size_t kDevicePropBufferBytes = 16384;
constexpr std::size_t kDeviceNameBytes = 256;

// Nanoseconds between two readings of the steady clock, for the copy counters' host-side waits.
std::uint64_t nanoseconds_since(std::chrono::steady_clock::time_point begun) {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begun).count());
}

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
  nvfp4_state_.reset();                     // the cuBLASLt runner's descriptors and workspace (device memory, given back through release())
  destroy_copy_path();                      // waits for every copy still in flight first (ABI 1.10: context_destroy waits for every copy)
  destroy_mark_events();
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
  const auto begun = std::chrono::steady_clock::now();
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.stream_synchronize(stream_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamSynchronize");
  }
  if (Status drained = drain_copy_stream(); !drained.ok()) return drained;  // ABI 1.10: when a synchronize returns, nothing is in flight
  // The one wait for the device the host can see whole: what stood in front of it was everything queued so far, the copies behind a
  // fence included. A synchronize that was refused is not counted.
  copy_stats_.sync_ns += nanoseconds_since(begun);
  ++copy_stats_.syncs;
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
  // ABI 1.10: a buffer freed with a copy still in flight into it waits for the copy. cudaFree synchronizes the device and so would wait
  // too, but that is the runtime's habit and not the contract, and a plugin that moved to stream-ordered frees would lose it silently.
  if (Status drained = drain_copy_stream(); !drained.ok()) return drained;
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
  const auto begun = std::chrono::steady_clock::now();
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.memcpy_async(device_dst, host_src, static_cast<std::size_t>(bytes), cudaMemcpyHostToDevice, stream_);
      e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaMemcpyAsync");
  }
  // The ABI keeps no host pointer after the call returns: finish the copy before returning.
  if (const cudaError_t e = cuda_.stream_synchronize(stream_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamSynchronize");
  }
  // The synchronous upload goes straight from the caller's memory to the driver: one submission, and the host stands in the call until
  // it has landed. A resident set's create and reload come through here; what they cost the host is this wait.
  ++copy_stats_.sync_uploads;
  copy_stats_.sync_upload_bytes += bytes;
  ++copy_stats_.submits;
  copy_stats_.submit_bytes += bytes;
  copy_stats_.sync_upload_ns += nanoseconds_since(begun);
  return {};
}

Status CudaContext::download(void* host_dst, const void* device_src, std::uint64_t bytes) {
  const auto begun = std::chrono::steady_clock::now();
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.memcpy_async(host_dst, device_src, static_cast<std::size_t>(bytes), cudaMemcpyDeviceToHost, stream_);
      e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaMemcpyAsync");
  }
  // Blocks until all earlier work on the context, the copy included, has finished.
  if (const cudaError_t e = cuda_.stream_synchronize(stream_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamSynchronize");
  }
  if (Status drained = drain_copy_stream(); !drained.ok()) return drained;  // ABI 1.10: when a download returns, nothing is in flight
  // One copy to the host, and the host's wait for it and for everything queued before it (the second place a stall is observable).
  ++copy_stats_.downloads;
  copy_stats_.download_bytes += bytes;
  copy_stats_.download_ns += nanoseconds_since(begun);
  return {};
}

// ------------------------------------------------------------------------- ABI 1.10: uploads that overlap the compute

Status CudaContext::mark(std::uint64_t token) {
  if (Status current = make_current(); !current.ok()) return current;
  MarkEvent& slot = mark_events_[token % kMarkMemory];
  if (slot.event == nullptr) {
    if (const cudaError_t e = cuda_.event_create_with_flags(&slot.event, cudaEventDisableTiming); e != cudaSuccess) {
      slot.event = nullptr;
      return cuda_failure(cuda_, e, "cudaEventCreateWithFlags");
    }
  }
  // The slot of the token 64 earlier is reused: a wait that was already queued on the old record keeps the state it was queued with (a
  // stream waits for the record that was the latest when cudaStreamWaitEvent was called).
  if (const cudaError_t e = cuda_.event_record(slot.event, stream_); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaEventRecord");
  slot.token = token;
  return {};
}

Status CudaContext::ensure_copy_path() {
  if (Status current = make_current(); !current.ok()) return current;
  if (copy_stream_ != nullptr) return {};
  // Everything or nothing: a failed first call leaves no half made ring behind.
  const auto fail = [&](cudaError_t e, const char* entry_point) {
    destroy_copy_path();
    return cuda_failure(cuda_, e, entry_point);
  };
  if (const cudaError_t e = cuda_.stream_create_with_flags(&copy_stream_, cudaStreamNonBlocking); e != cudaSuccess) {
    copy_stream_ = nullptr;
    return cuda_failure(cuda_, e, "cudaStreamCreateWithFlags");
  }
  for (StagingSlot& slot : staging_) {
    if (const cudaError_t e = cuda_.host_alloc(&slot.host, static_cast<std::size_t>(kStagingSlotBytes), cudaHostAllocDefault);
        e != cudaSuccess) {
      slot.host = nullptr;
      return fail(e, "cudaHostAlloc");
    }
    if (const cudaError_t e = cuda_.event_create_with_flags(&slot.done, cudaEventDisableTiming); e != cudaSuccess) {
      slot.done = nullptr;
      return fail(e, "cudaEventCreateWithFlags");
    }
    // The mark wait the slot may carry, timed on the device by two events around it (upload_async). Timing on (flags 0): read, not ordered by.
    for (cudaEvent_t* event : {&slot.wait_began, &slot.wait_ended}) {
      if (const cudaError_t e = cuda_.event_create_with_flags(event, 0); e != cudaSuccess) {
        *event = nullptr;
        return fail(e, "cudaEventCreateWithFlags");
      }
    }
  }
  for (cudaEvent_t* event : {&fence_event_, &tail_event_}) {
    if (const cudaError_t e = cuda_.event_create_with_flags(event, cudaEventDisableTiming); e != cudaSuccess) {
      *event = nullptr;
      return fail(e, "cudaEventCreateWithFlags");
    }
  }
  open_slot_ = 0;
  open_fill_ = 0;
  staging_open_ = false;
  waited_mark_ = 0;
  return {};
}

Status CudaContext::open_next_staging_slot() {
  if (staging_open_) {
    // Closing the slot being filled: the event goes behind every copy queued on the copy stream so far, which includes each copy that reads it.
    StagingSlot& closing = staging_[open_slot_];
    if (const cudaError_t e = cuda_.event_record(closing.done, copy_stream_); e != cudaSuccess) {
      return cuda_failure(cuda_, e, "cudaEventRecord");
    }
    closing.in_flight = true;
    open_slot_ = (open_slot_ + 1) % kStagingSlots;
  }
  StagingSlot& slot = staging_[open_slot_];
  // The DMA engine may still be reading this slot for copies queued a ring ago: the host is the one thing here that waits.
  if (slot.in_flight) {
    // The ring-reuse wait: the host standing still because the copies in flight hold every slot.
    const auto wait_begun = std::chrono::steady_clock::now();
    if (const cudaError_t e = cuda_.event_synchronize(slot.done); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaEventSynchronize");
    copy_stats_.ring_wait_ns += nanoseconds_since(wait_begun);
    ++copy_stats_.ring_waits;
    slot.in_flight = false;
    read_slot_wait(slot);  // this slot's wait pair is behind the `done` just waited for
  }
  open_fill_ = 0;
  staging_open_ = true;
  return {};
}

Status CudaContext::upload_async(void* device_dst, const void* host_src, std::uint64_t bytes, std::uint64_t after_mark) {
  if (Status s = ensure_copy_path(); !s.ok()) return s;
  // One wait on a mark covers every copy queued behind it, and a streamed block's hundred copies all name the same mark.
  if (after_mark != 0 && after_mark != waited_mark_) {
    cudaEvent_t wait_on = nullptr;
    const MarkEvent& known = mark_events_[after_mark % kMarkMemory];
    const bool remembered = known.token == after_mark && known.event != nullptr;
    if (remembered) {
      wait_on = known.event;
    } else {
      // A mark this context has forgotten stands for at least nothing: wait for everything queued on the compute stream so far, which is
      // more than it stood for and so is safe (the ABI: an older token is still honoured, and counts as 0 for the rules).
      if (const cudaError_t e = cuda_.event_record(tail_event_, stream_); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaEventRecord");
      wait_on = tail_event_;
    }
    // The wait goes into the slot being filled, between two timing events the slot keeps until its `done` has synced (read_slot_wait):
    // the first is reached when the copy stream has finished what was queued before the wait, the second when the wait is satisfied,
    // so their span is the time the stream stood still for the mark, on the device. (mark_enqueue_ns below is what queueing the wait cost
    // the CPU, which is not that.) A slot carries one wait: a second mark while one is open closes the slot first.
    if (!staging_open_ || staging_[open_slot_].wait_recorded) {
      if (Status s = open_next_staging_slot(); !s.ok()) return s;
      ++copy_stats_.slot_opens;
    }
    StagingSlot& slot = staging_[open_slot_];
    const bool timed = slot.wait_began != nullptr && slot.wait_ended != nullptr;
    if (timed) {
      if (const cudaError_t e = cuda_.event_record(slot.wait_began, copy_stream_); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaEventRecord");
    }
    const auto enqueue_begun = std::chrono::steady_clock::now();
    if (const cudaError_t e = cuda_.stream_wait_event(copy_stream_, wait_on, 0); e != cudaSuccess) {
      return cuda_failure(cuda_, e, "cudaStreamWaitEvent");
    }
    copy_stats_.mark_enqueue_ns += nanoseconds_since(enqueue_begun);
    if (timed) {
      if (const cudaError_t e = cuda_.event_record(slot.wait_ended, copy_stream_); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaEventRecord");
      slot.wait_recorded = true;
    }
    waited_mark_ = remembered ? after_mark : 0;
  }
  auto* dst = static_cast<std::byte*>(device_dst);
  const auto* src = static_cast<const std::byte*>(host_src);
  std::uint64_t done = 0;
  while (done < bytes) {
    const std::uint64_t left = bytes - done;
    std::uint64_t room = staging_open_ ? kStagingSlotBytes - open_fill_ : 0;
    // A slot with next to no room is full; a small copy that does not fit goes whole into the next slot; a large one fills what is left of
    // this slot and goes on in the next, so that every slot is full when the DMA engine gets it.
    if (!staging_open_ || room < kStagingMinRoom || (left <= kStagingWholeBelow && left > room)) {
      if (Status s = open_next_staging_slot(); !s.ok()) return s;
      ++copy_stats_.slot_opens;
      room = kStagingSlotBytes;
    }
    const std::uint64_t piece = std::min(room, left);
    auto* staged = static_cast<std::byte*>(staging_[open_slot_].host) + open_fill_;
    const auto copy_begun = std::chrono::steady_clock::now();
    std::memcpy(staged, src + done, static_cast<std::size_t>(piece));
    copy_stats_.memcpy_ns += nanoseconds_since(copy_begun);
    if (const cudaError_t e = cuda_.memcpy_async(dst + done, staged, static_cast<std::size_t>(piece), cudaMemcpyHostToDevice, copy_stream_);
        e != cudaSuccess) {
      return cuda_failure(cuda_, e, "cudaMemcpyAsync");
    }
    // Counted where the work is handed over: one submission for each copy the runtime took, split pieces one each.
    ++copy_stats_.submits;
    copy_stats_.submit_bytes += piece;
    // The next copy starts on a boundary of its own; the staged bytes of this one stay where they are until the slot is closed, read by the
    // DMA engine and waited for. The room the boundary took is no copy's bytes.
    const std::uint64_t fill = std::min(kStagingSlotBytes, (open_fill_ + piece + kStagingAlign - 1) / kStagingAlign * kStagingAlign);
    copy_stats_.pad_bytes += fill - open_fill_ - piece;
    open_fill_ = fill;
    done += piece;
  }
  ++copy_stats_.calls;
  copy_stats_.bytes += bytes;
  const auto in_flight = static_cast<std::uint32_t>(
      std::count_if(std::begin(staging_), std::end(staging_), [](const StagingSlot& slot) { return slot.in_flight; }));
  if (in_flight > copy_stats_.slots_in_flight_peak) copy_stats_.slots_in_flight_peak = in_flight;
  return {};
}

Status CudaContext::fence_uploads() {
  if (copy_stream_ == nullptr) return {};  // no asynchronous upload was ever queued
  if (Status current = make_current(); !current.ok()) return current;
  if (const cudaError_t e = cuda_.event_record(fence_event_, copy_stream_); e != cudaSuccess) return cuda_failure(cuda_, e, "cudaEventRecord");
  if (const cudaError_t e = cuda_.stream_wait_event(stream_, fence_event_, 0); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamWaitEvent");
  }
  return {};
}

Status CudaContext::drain_copy_stream() {
  if (copy_stream_ == nullptr) return {};
  if (const cudaError_t e = cuda_.stream_synchronize(copy_stream_); e != cudaSuccess) {
    return cuda_failure(cuda_, e, "cudaStreamSynchronize");
  }
  // Nothing is in flight: no slot is being read, and the one being filled starts over. The sync above also completed every recorded
  // wait pair, so they are read here before the ring is reused.
  for (StagingSlot& slot : staging_) {
    read_slot_wait(slot);
    slot.in_flight = false;
  }
  open_fill_ = 0;
  return {};
}

// The device half of a mark wait: the slot's two timing events were recorded on the copy stream around the wait, before the slot's `done`,
// so when this is reached (after a `done` has synced, a drain, or the copy stream's synchronization at destruction) both are complete and the
// reading is elapsed device time. A pair the runtime refuses is counted in stall_dropped rather than added as zero.
void CudaContext::read_slot_wait(StagingSlot& slot) noexcept {
  if (!slot.wait_recorded) return;
  slot.wait_recorded = false;
  float elapsed_ms = 0.0f;
  if (slot.wait_began != nullptr && slot.wait_ended != nullptr && cuda_.event_elapsed_time != nullptr &&
      cuda_.event_elapsed_time(&elapsed_ms, slot.wait_began, slot.wait_ended) == cudaSuccess && elapsed_ms >= 0.0f) {
    copy_stats_.mark_stall_ns += static_cast<std::uint64_t>(static_cast<double>(elapsed_ms) * 1.0e6);
    ++copy_stats_.mark_stalls;
  } else {
    ++copy_stats_.stall_dropped;
  }
}

void CudaContext::destroy_copy_path() noexcept {
  if (copy_stream_ != nullptr) (void)cuda_.stream_synchronize(copy_stream_);  // the pinned slots are freed only after the DMA is done with them
  for (StagingSlot& slot : staging_) read_slot_wait(slot);                      // the stream was synchronized above: any recorded pair is complete
  for (cudaEvent_t* event : {&fence_event_, &tail_event_}) {
    if (*event != nullptr) (void)cuda_.event_destroy(*event);
    *event = nullptr;
  }
  for (StagingSlot& slot : staging_) {
    if (slot.done != nullptr) (void)cuda_.event_destroy(slot.done);
    if (slot.wait_began != nullptr) (void)cuda_.event_destroy(slot.wait_began);
    if (slot.wait_ended != nullptr) (void)cuda_.event_destroy(slot.wait_ended);
    if (slot.host != nullptr) (void)cuda_.free_host(slot.host);
    slot = StagingSlot{};
  }
  if (copy_stream_ != nullptr) (void)cuda_.stream_destroy(copy_stream_);
  copy_stream_ = nullptr;
  open_slot_ = 0;
  open_fill_ = 0;
  staging_open_ = false;
  waited_mark_ = 0;
}

void CudaContext::destroy_mark_events() noexcept {
  for (MarkEvent& slot : mark_events_) {
    if (slot.event != nullptr) (void)cuda_.event_destroy(slot.event);
    slot = MarkEvent{};
  }
}

}  // namespace zethus::cuda
