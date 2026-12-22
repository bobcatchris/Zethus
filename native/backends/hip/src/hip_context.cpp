#include "zethus/hip/hip_context.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#include "zethus/runtime/strutil.hpp"

namespace zethus::hip {
namespace {

// A copy between pageable host memory and the device goes in pieces of this size, each one finished before the next one starts.
// The HIP runtime pins the host range of a large copy for the DMA engine and Windows books pinned host memory as shared GPU
// memory (AGENTS.md rule 4): one upload of a 256 MiB weight held 256 MiB of it for the length of the copy, a 576 MiB one held
// 288 MiB, and the memory guard's floor is 256 MiB. Measured with the runner's 100 ms timeline on hip_transfer_test: copies of up
// to 64 MiB leave the process' shared figure at its baseline, and a piece of 16 MiB moves data at about the speed of a single
// large copy (16.5 GB/s up, 19 GB/s down, against 17.5 and 17.5). The pieces are an implementation detail of the copy: the ABI
// still promises that both directions are complete when the call returns.
constexpr std::uint64_t kTransferPieceBytes = 16ULL * 1024ULL * 1024ULL;

// Nanoseconds between two readings of the steady clock, for the copy counters' host-side waits.
std::uint64_t nanoseconds_since(std::chrono::steady_clock::time_point begun) {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begun).count());
}

// gcnArchName looks like "gfx1100" or "gfx90a:sramecc+:xnack-"; the architecture is the part before ':'.
std::string architecture_of(const char* gcn_arch_name) {
  std::string name(gcn_arch_name != nullptr ? gcn_arch_name : "");
  const std::size_t colon = name.find(':');
  return colon == std::string::npos ? name : name.substr(0, colon);
}

// Whether the BLAS libraries may add partial sums with atomics (their default). A kernel that does gives a float result that depends on the order
// the work-groups finish in, which changes from run to run; the model's bfloat16 activations round every such difference into a different
// video (one float32 head GEMM of 84 rows on the real model was enough). So the plugin turns atomics off, and the results of a GEMM are the same
// bits every time it runs on the same operands; ZETHUS_GEMM_ATOMICS=allowed restores the libraries' mode, as a diagnostic (what the step
// costs, whether a difference is this one).
bool gemm_atomics_allowed() {
  const char* text = std::getenv("ZETHUS_GEMM_ATOMICS");
  return text != nullptr && std::string(text) == "allowed";
}

}  // namespace

Result<std::unique_ptr<HipContext>> HipContext::create(std::int32_t device_ordinal) {
  auto runtime = load_hip_runtime();
  if (!runtime) return std::move(runtime).take_error();
  const HipRuntime& hip = *runtime.value();

  int count = 0;
  if (const hipError_t e = hip.get_device_count(&count); e != hipSuccess) {
    return hip_failure(hip, e, "hipGetDeviceCount");
  }
  if (count <= 0) {
    Error e = make_error(Errc::Device, "the HIP runtime reports no GPU devices");
    e.vendor_api = "hipGetDeviceCount";
    return e;
  }
  if (device_ordinal >= count) {
    return make_error(Errc::InvalidArgument,
                      strf("device ordinal %d is out of range: the HIP runtime reports %d device(s)",
                           static_cast<int>(device_ordinal), count));
  }
  if (const hipError_t e = hip.set_device(device_ordinal); e != hipSuccess) return hip_failure(hip, e, "hipSetDevice");

  std::unique_ptr<HipContext> ctx(new HipContext(hip, device_ordinal));
  if (const hipError_t e = hip.stream_create_with_flags(&ctx->stream_, hipStreamNonBlocking); e != hipSuccess) {
    ctx->stream_ = nullptr;
    return hip_failure(hip, e, "hipStreamCreateWithFlags");
  }
  return ctx;
}

HipContext::~HipContext() {
  if (const char* gate = std::getenv("ZETHUS_HIP_COPY_STATS"); gate != nullptr && *gate != '\0' && std::strcmp(gate, "0") != 0) {
    report_copy_stats();
  }
  // Best effort, in dependency order; a destructor has nobody to report to.
  if (stream_ == nullptr) return;
  (void)hip_.set_device(ordinal_);
  for (auto& [id, g] : graphs_) {
    (void)id;
    if (hip_.graph_exec_destroy) (void)hip_.graph_exec_destroy(g.exec);
    if (hip_.graph_destroy) (void)hip_.graph_destroy(g.graph);
  }
  graphs_.clear();
  if (rocblas_.handle != nullptr) (void)rocblas_.api->destroy_handle(rocblas_.handle);
  if (hipblas_.handle != nullptr) (void)hipblas_.api->destroy(hipblas_.handle);
  (void)hip_.stream_synchronize(stream_);
  destroy_copy_path();  // waits for the copy stream: no copy may still be writing the buffers the adapter frees after this
  destroy_mark_events();
  for (const auto& [key, loaded] : images_) {
    (void)key;
    if (loaded.module != nullptr) (void)hip_.module_unload(loaded.module);  // the stream is idle: nothing is running its kernels
  }
  (void)hip_.stream_destroy(stream_);
}

Status HipContext::make_current() {
  if (const hipError_t e = hip_.set_device(ordinal_); e != hipSuccess) return hip_failure(hip_, e, "hipSetDevice");
  return {};
}

Result<RocblasHandle> HipContext::rocblas() {
  if (rocblas_.handle != nullptr) return rocblas_;
  auto api = load_rocblas();
  if (!api) return std::move(api).take_error();
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  rocblas_handle handle = nullptr;
  if (const rocblas_status st = api.value()->create_handle(&handle); st != rocblas_status_success) {
    return rocblas_failure(*api.value(), st, "rocblas_create_handle");
  }
  if (const rocblas_status st = api.value()->set_stream(handle, stream_); st != rocblas_status_success) {
    (void)api.value()->destroy_handle(handle);
    return rocblas_failure(*api.value(), st, "rocblas_set_stream");
  }
  if (api.value()->set_atomics_mode != nullptr) {
    const rocblas_atomics_mode mode = gemm_atomics_allowed() ? rocblas_atomics_allowed : rocblas_atomics_not_allowed;
    if (const rocblas_status st = api.value()->set_atomics_mode(handle, mode); st != rocblas_status_success) {
      (void)api.value()->destroy_handle(handle);
      return rocblas_failure(*api.value(), st, "rocblas_set_atomics_mode");
    }
  }
  rocblas_ = RocblasHandle{api.value(), handle};
  return rocblas_;
}

Result<HipblasHandle> HipContext::hipblas() {
  if (hipblas_.handle != nullptr) return hipblas_;
  auto api = load_hipblas();
  if (!api) return std::move(api).take_error();
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  hipblasHandle_t handle = nullptr;
  if (const hipblasStatus_t st = api.value()->create(&handle); st != HIPBLAS_STATUS_SUCCESS) {
    return hipblas_failure(*api.value(), st, "hipblasCreate");
  }
  if (const hipblasStatus_t st = api.value()->set_stream(handle, stream_); st != HIPBLAS_STATUS_SUCCESS) {
    (void)api.value()->destroy(handle);
    return hipblas_failure(*api.value(), st, "hipblasSetStream");
  }
  if (api.value()->set_atomics_mode != nullptr) {
    const hipblasAtomicsMode_t mode = gemm_atomics_allowed() ? HIPBLAS_ATOMICS_ALLOWED : HIPBLAS_ATOMICS_NOT_ALLOWED;
    if (const hipblasStatus_t st = api.value()->set_atomics_mode(handle, mode); st != HIPBLAS_STATUS_SUCCESS) {
      (void)api.value()->destroy(handle);
      return hipblas_failure(*api.value(), st, "hipblasSetAtomicsMode");
    }
  }
  hipblas_ = HipblasHandle{api.value(), handle};
  return hipblas_;
}

Result<hipModule_t> HipContext::load_device_image(std::span<const DeviceImage> images) {
  if (architecture_.empty()) {
    hipDeviceProp_t prop{};
    if (const hipError_t e = hip_.get_device_properties(&prop, ordinal_); e != hipSuccess) {
      return hip_failure(hip_, e, "hipGetDevicePropertiesR0600");
    }
    architecture_ = architecture_of(prop.gcnArchName);
  }
  const DeviceImage* match = nullptr;
  std::string built;
  for (const DeviceImage& image : images) {
    if (!built.empty()) built += ", ";
    built += image.architecture;
    if (architecture_ == image.architecture) match = &image;
  }
  if (match == nullptr) {
    // Never a different architecture's code: the loader would refuse it anyway, and a clear message beats its error.
    // The operation and Veda tile-order kernels are built for every architecture in ZETHUS_HIP_OFFLOAD_ARCH; the attention
    // kernels only for the ones in ZETHUS_HIP_ATTN_ARCH (they exist per matrix instruction), so a set that is built for none
    // is the attention kernels of an architecture nobody has written them for yet.
    return make_error(Errc::Unsupported,
                      strf("the plugin's device kernels of this kind are built for %s; this device is %s. Rebuild the plugin with "
                           "-DZETHUS_HIP_OFFLOAD_ARCH=%s (the attention kernels also need the architecture in "
                           "-DZETHUS_HIP_ATTN_ARCH, and exist only for the architectures they have been written for; the "
                           "operations are not run through another implementation).",
                           built.empty() ? "no architecture" : built.c_str(), architecture_.c_str(),
                           architecture_.c_str()));
  }
  hipModule_t module = nullptr;
  if (const hipError_t e = hip_.module_load_data(&module, match->data); e != hipSuccess) {
    return hip_failure(hip_, e, "hipModuleLoadData");
  }
  return module;
}

Result<hipFunction_t> HipContext::kernel(std::span<const DeviceImage> images, const std::string& name) {
  // The module is chosen by the image list the caller names, never by what this context loaded first: the operation
  // kernels and the attention kernels are separate code objects, and a block that runs an operation and then an
  // attention must find each kernel in its own image.
  const void* const key = images.data();
  if (const auto image = images_.find(key); image != images_.end()) {
    if (const auto found = image->second.kernels.find(name); found != image->second.kernels.end()) return found->second;
  }
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  auto image = images_.find(key);
  if (image == images_.end()) {
    Result<hipModule_t> module = load_device_image(images);
    if (!module) return std::move(module).take_error();
    image = images_.emplace(key, LoadedImage{module.value(), {}}).first;
  }
  hipFunction_t function = nullptr;
  if (const hipError_t e = hip_.module_get_function(&function, image->second.module, name.c_str()); e != hipSuccess) {
    Error failure = hip_failure(hip_, e, "hipModuleGetFunction");
    failure.message = strf("the device image for %s has no kernel named '%s' (%s)", architecture_.c_str(), name.c_str(),
                           failure.message.c_str());
    return failure;
  }
  image->second.kernels.emplace(name, function);
  return function;
}

Status HipContext::launch(hipFunction_t function, std::uint32_t blocks, std::uint32_t threads, void** args) {
  return launch(function, blocks, 1, 1, threads, 0, args);
}

Status HipContext::launch(hipFunction_t function, std::uint32_t blocks_x, std::uint32_t blocks_y, std::uint32_t blocks_z,
                          std::uint32_t threads, std::uint32_t shared_bytes, void** args) {
  if (Status current = make_current(); !current.ok()) return current;
  if (const hipError_t e = hip_.module_launch_kernel(function, blocks_x, blocks_y, blocks_z, threads, 1, 1, shared_bytes, stream_, args,
                                                     nullptr);
      e != hipSuccess) {
    return hip_failure(hip_, e, "hipModuleLaunchKernel");
  }
  return {};
}

Result<backend::ContextInfo> HipContext::info() {
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  backend::ContextInfo out;

  hipDeviceProp_t prop{};
  if (const hipError_t e = hip_.get_device_properties(&prop, ordinal_); e != hipSuccess) {
    return hip_failure(hip_, e, "hipGetDevicePropertiesR0600");
  }
  out.device_name = prop.name;
  out.architecture = architecture_of(prop.gcnArchName);

  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (const hipError_t e = hip_.mem_get_info(&free_bytes, &total_bytes); e != hipSuccess) {
    return hip_failure(hip_, e, "hipMemGetInfo");
  }
  out.total_memory_bytes = static_cast<std::uint64_t>(total_bytes);
  out.free_memory_bytes = static_cast<std::uint64_t>(free_bytes);

  int runtime_version = 0;
  if (const hipError_t e = hip_.runtime_get_version(&runtime_version); e != hipSuccess) {
    return hip_failure(hip_, e, "hipRuntimeGetVersion");
  }
  out.runtime_version = format_hip_version(runtime_version);

  // Library versions are reported as the libraries answer them; a library that is not installed is said
  // so rather than left out.
  std::string libs;
  if (auto blas = load_rocblas(); blas) {
    char text[64] = {};
    if (blas.value()->get_version_string(text, sizeof text) == rocblas_status_success) {
      libs += strf("rocblas %s", text);
    } else {
      libs += "rocblas (version query failed)";
    }
  } else {
    libs += "rocblas unavailable";
  }
  libs += "; ";
  if (auto hblas = load_hipblas(); hblas) {
    // hipBLAS has no run-time version query; the loaded library's own number is not available here.
    libs += strf("hipblas loaded (built against %d.%d.%d)", hipblasVersionMajor, hipblasVersionMinor, hipblasVersionPatch);
  } else {
    libs += "hipblas unavailable";
  }
  out.library_versions = std::move(libs);
  return out;
}

Status HipContext::synchronize() {
  if (capturing_) return make_error(Errc::InvalidArgument, "the context is recording a step graph; end the recording before synchronizing");
  const auto begun = std::chrono::steady_clock::now();
  if (Status current = make_current(); !current.ok()) return current;
  if (const hipError_t e = hip_.stream_synchronize(stream_); e != hipSuccess) {
    return hip_failure(hip_, e, "hipStreamSynchronize");
  }
  if (Status drained = drain_copy_stream(); !drained.ok()) return drained;
  // The one wait for the device the host can see whole: what stood in front of it was everything queued so far, the copies behind a
  // fence included. A synchronize that was refused is not counted.
  copy_stats_.sync_ns += nanoseconds_since(begun);
  ++copy_stats_.syncs;
  return {};
}

// ABI 1.27 step graph. The capture is stream-relaxed so the pinned staging ring and the module-launch
// calls record as they are; a recording context is exactly the arena contract: fixed buffers, fixed
// descriptors, and the host reads nothing from the device until the play is synchronized.
Status HipContext::graph_begin() {
  if (hip_.stream_begin_capture == nullptr || hip_.stream_end_capture == nullptr || hip_.graph_instantiate == nullptr ||
      hip_.graph_launch == nullptr) {
    return make_error(Errc::Unsupported, "the HIP runtime has no stream-capture entry points (step graphs need ROCm 5.x or later)");
  }
  if (capturing_) return make_error(Errc::InvalidArgument, "graph_begin: a recording is already open on this context");
  if (Status current = make_current(); !current.ok()) return current;
  const hipError_t e = hip_.stream_begin_capture(stream_, /*hipStreamCaptureModeRelaxed*/ 2);
  if (e != hipSuccess) return hip_failure(hip_, e, "hipStreamBeginCapture");
  capturing_ = true;
  capture_copies_ = 0;
  capture_bytes_ = 0;
  return {};
}

Status HipContext::graph_end(std::uint64_t* out_handle) {
  if (!capturing_) return make_error(Errc::InvalidArgument, "graph_end: no recording is open on this context");
  if (Status current = make_current(); !current.ok()) return current;
  capturing_ = false;
  // Whatever becomes of the recording, the copies it took were accepted by the runtime as nodes and are counted nowhere else: they are
  // graph copies from here, never submissions, and a failure below leaves it so.
  const std::uint64_t copies = capture_copies_;
  const std::uint64_t bytes = capture_bytes_;
  capture_copies_ = 0;
  capture_bytes_ = 0;
  copy_stats_.graph_copies += copies;
  hipGraph_t graph = nullptr;
  if (const hipError_t e = hip_.stream_end_capture(stream_, &graph); e != hipSuccess) {
    return hip_failure(hip_, e, "hipStreamEndCapture");
  }
  hipGraphExec_t exec = nullptr;
  if (const hipError_t e = hip_.graph_instantiate(&exec, graph, 0); e != hipSuccess) {
    (void)hip_.graph_destroy(graph);
    return hip_failure(hip_, e, "hipGraphInstantiateWithFlags");
  }
  // pre-upload the execution graph so every play is a submit, not a re-upload of the whole node list
  if (hip_.graph_upload != nullptr) (void)hip_.graph_upload(exec, stream_);
  const std::uint64_t id = graph_next_id_++;
  // A play hands the graph's recorded copies to the driver again: counted as submissions at every play.
  graphs_.emplace(id, Graph{graph, exec, copies, bytes});
  *out_handle = id;
  return {};
}

Status HipContext::graph_play(std::uint64_t handle) {
  if (Status current = make_current(); !current.ok()) return current;
  auto found = graphs_.find(handle);
  if (found == graphs_.end()) return make_error(Errc::InvalidArgument, strf("graph_play: this context holds no graph %llu",
                                                                            static_cast<unsigned long long>(handle)));
  if (const hipError_t e = hip_.graph_launch(found->second.exec, stream_); e != hipSuccess)
    return hip_failure(hip_, e, "hipGraphLaunch");
  // A play hands the graph's recorded copies to the driver again, one submission each.
  ++copy_stats_.graph_plays;
  copy_stats_.submits += found->second.copies;
  copy_stats_.submit_bytes += found->second.bytes;
  return {};
}

Status HipContext::graph_destroy(std::uint64_t handle) {
  if (Status current = make_current(); !current.ok()) return current;
  auto found = graphs_.find(handle);
  if (found == graphs_.end()) return make_error(Errc::InvalidArgument, strf("graph_destroy: this context holds no graph %llu",
                                                                            static_cast<unsigned long long>(handle)));
  (void)hip_.graph_exec_destroy(found->second.exec);
  (void)hip_.graph_destroy(found->second.graph);
  graphs_.erase(found);
  return {};
}

Result<void*> HipContext::allocate(std::uint64_t bytes) {
  if (Status current = make_current(); !current.ok()) return std::move(current).take_error();
  void* ptr = nullptr;
  if (const hipError_t e = hip_.malloc(&ptr, static_cast<std::size_t>(bytes)); e != hipSuccess) {
    return hip_failure(hip_, e, "hipMalloc");
  }
  if (ptr == nullptr) {
    Error e = make_error(Errc::OutOfMemory, "hipMalloc returned a null pointer");
    e.vendor_api = "hipMalloc";
    return e;
  }
  count_allocated(bytes);  // ABI 1.16: a successful allocation counts, a failed one above counts nothing
  allocated_sizes_[ptr] = bytes;
  return ptr;
}

Status HipContext::release(void* device_ptr) {
  if (Status current = make_current(); !current.ok()) return current;
  // The size is remembered next to the pointer, so the live total comes down by what went up: a caller's release needs no size,
  // and the bookkeeping cannot drift on a mismatch between the two.
  const auto size = allocated_sizes_.find(device_ptr);
  if (const hipError_t e = hip_.free(device_ptr); e != hipSuccess) return hip_failure(hip_, e, "hipFree");
  if (size != allocated_sizes_.end()) {
    count_released(size->second);
    allocated_sizes_.erase(size);
  } else {
    count_released(0);  // a pointer this context did not hand out: the release is counted, the bytes cannot be
  }
  return {};
}

Status HipContext::upload(void* device_dst, const void* host_src, std::uint64_t bytes) {
  const auto begun = std::chrono::steady_clock::now();
  // The synchronous upload, overlapped: stage the source through the pinned ring on the copy
  // stream (the host bytes are read into pinned slots before this returns, so the caller may
  // reuse or free them at once - the ABI's buffer_upload contract), ordered behind everything
  // queued so far, and fenced so everything queued after waits for the copy. The host never
  // blocks on the DMA itself; the previous form synchronized the whole stream after every
  // 16 MiB piece and starved the compute engine between pieces.
  //
  // The ordering behind prior work is the tail wait below, NOT a mark: this entry point has no
  // caller token (token 0 is the null mark, and upload_async rightly skips its wait for it).
  // Passing 0 here - as the first overlapped form did - let the DMA overwrite device_dst while
  // compute-stream kernels queued earlier were still reading it: the dit2d stream and modulation
  // buffers are re-uploaded into the same allocation every step, so their readers raced the copy
  // and Krea came out as noise while Qwen21, whose per-step downloads drain the stream by
  // accident, survived. The tail wait costs nothing the mark wait did not: the wait sits on the
  // copy stream, the host keeps staging.
  if (Status current = make_current(); !current.ok()) return current;
  if (Status s = ensure_copy_path(); !s.ok()) return s;
  if (const hipError_t e = hip_.event_record(tail_event_, stream_); e != hipSuccess) {
    return hip_failure(hip_, e, "hipEventRecord");
  }
  if (const hipError_t e = hip_.stream_wait_event(copy_stream_, tail_event_, 0); e != hipSuccess) {
    return hip_failure(hip_, e, "hipStreamWaitEvent");
  }
  if (Status s = stage_pieces(device_dst, host_src, bytes); !s.ok()) return s;
  if (Status s = fence_uploads(); !s.ok()) return s;
  // A resident set's create and reload come through here. They stage through the ring like the asynchronous uploads, so their submissions,
  // bytes and padding are counted where every piece is; the request itself is counted here alone, among the synchronous ones.
  // What the call cost the host is the staging and any wait for a ring slot: on this backend it never waits for the device (the fence is
  // queued, and the next synchronize or download is where the copy is waited for).
  ++copy_stats_.sync_uploads;
  copy_stats_.sync_upload_bytes += bytes;
  copy_stats_.sync_upload_ns += nanoseconds_since(begun);
  return {};
}

Status HipContext::download(void* host_dst, const void* device_src, std::uint64_t bytes) {
  const auto begun = std::chrono::steady_clock::now();
  if (Status current = make_current(); !current.ok()) return current;
  auto* dst = static_cast<std::byte*>(host_dst);
  const auto* src = static_cast<const std::byte*>(device_src);
  // One copy, one wait: the contract is that the call blocks until earlier work and the copy
  // have finished - piecing it only added a full drain per 16 MiB for no ordering benefit.
  if (const hipError_t e = hip_.memcpy_async(dst, src, static_cast<std::size_t>(bytes), hipMemcpyDeviceToHost, stream_);
      e != hipSuccess) {
    return hip_failure(hip_, e, "hipMemcpyAsync");
  }
  if (const hipError_t e = hip_.stream_synchronize(stream_); e != hipSuccess) {
    return hip_failure(hip_, e, "hipStreamSynchronize");
  }
  if (Status drained = drain_copy_stream(); !drained.ok()) return drained;  // ABI 1.10: when a download returns, nothing is in flight
  // One copy to the host, and the host's wait for it and for everything queued before it (the second place a stall is observable).
  ++copy_stats_.downloads;
  copy_stats_.download_bytes += bytes;
  copy_stats_.download_ns += nanoseconds_since(begun);
  return {};
}

// ------------------------------------------------------------------------- ABI 1.10: uploads that overlap the compute

Status HipContext::mark(std::uint64_t token) {
  if (Status current = make_current(); !current.ok()) return current;
  MarkEvent& slot = mark_events_[token % kMarkMemory];
  if (slot.event == nullptr) {
    if (const hipError_t e = hip_.event_create_with_flags(&slot.event, hipEventDisableTiming); e != hipSuccess) {
      slot.event = nullptr;
      return hip_failure(hip_, e, "hipEventCreateWithFlags");
    }
  }
  // The slot of the token 64 earlier is reused: a wait that was already queued on the old record keeps the state it was queued with.
  if (const hipError_t e = hip_.event_record(slot.event, stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
  slot.token = token;
  return {};
}

Status HipContext::ensure_copy_path() {
  if (Status current = make_current(); !current.ok()) return current;
  if (copy_stream_ != nullptr) return {};
  // Everything or nothing: a failed first call leaves no half made ring behind.
  const auto fail = [&](hipError_t e, const char* entry_point) {
    destroy_copy_path();
    return hip_failure(hip_, e, entry_point);
  };
  if (const hipError_t e = hip_.stream_create_with_flags(&copy_stream_, hipStreamNonBlocking); e != hipSuccess) {
    copy_stream_ = nullptr;
    return hip_failure(hip_, e, "hipStreamCreateWithFlags");
  }
  for (StagingSlot& slot : staging_) {
    if (const hipError_t e = hip_.host_malloc(&slot.host, static_cast<std::size_t>(kStagingSlotBytes), hipHostMallocDefault);
        e != hipSuccess) {
      slot.host = nullptr;
      return fail(e, "hipHostMalloc");
    }
    if (const hipError_t e = hip_.event_create_with_flags(&slot.done, hipEventDisableTiming); e != hipSuccess) {
      slot.done = nullptr;
      return fail(e, "hipEventCreateWithFlags");
    }
  }
  for (hipEvent_t* event : {&fence_event_, &tail_event_}) {
    if (const hipError_t e = hip_.event_create_with_flags(event, hipEventDisableTiming); e != hipSuccess) {
      *event = nullptr;
      return fail(e, "hipEventCreateWithFlags");
    }
  }
  // Z-277: each staging slot times its own device span, and the mark wait it may carry. Timing on (flags 0): these are read, not used for
  // ordering.
  for (StagingSlot& slot : staging_) {
    for (hipEvent_t* event : {&slot.dma_began, &slot.dma_ended, &slot.wait_began, &slot.wait_ended}) {
      if (const hipError_t e = hip_.event_create_with_flags(event, 0); e != hipSuccess) {
        *event = nullptr;
        return fail(e, "hipEventCreateWithFlags");
      }
    }
  }
  open_slot_ = 0;
  open_fill_ = 0;
  staging_open_ = false;
  waited_mark_ = 0;
  return {};
}

Status HipContext::open_next_staging_slot() {
  if (staging_open_) {
    // Closing the slot being filled: the event goes behind every copy queued on the copy stream so far, which includes each copy that reads it.
    StagingSlot& closing = staging_[open_slot_];
    // Z-277: the slot's pair ends behind its last copy and before `done`, so waiting on `done` covers it too.
    if (closing.dma_ended != nullptr && closing.dma_open) {
      if (const hipError_t e = hip_.event_record(closing.dma_ended, copy_stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
    }
    if (const hipError_t e = hip_.event_record(closing.done, copy_stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
    closing.in_flight = true;
    open_slot_ = (open_slot_ + 1) % kStagingSlots;
  }
  StagingSlot& slot = staging_[open_slot_];
  // The DMA engine may still be reading this slot for copies queued a ring ago: the host is the one thing here that waits.
  if (slot.in_flight) {
    // The ring-reuse wait: the host standing still because the copies in flight hold every slot. A streamed block whose host side ran
    // ahead of the DMA engine shows here and nowhere else.
    const auto wait_begun = std::chrono::steady_clock::now();
    if (const hipError_t e = hip_.event_synchronize(slot.done); e != hipSuccess) return hip_failure(hip_, e, "hipEventSynchronize");
    copy_stats_.ring_wait_ns += nanoseconds_since(wait_begun);
    ++copy_stats_.ring_waits;
    slot.in_flight = false;
    read_slot_dma(slot);  // this slot's events are behind the `done` just waited for
  }
  open_fill_ = 0;
  staging_open_ = true;
  // Z-277: the pair opens before this slot's first copy is queued, so the span is the slot's own work.
  if (slot.dma_began != nullptr && slot.dma_ended != nullptr) {
    if (const hipError_t e = hip_.event_record(slot.dma_began, copy_stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
    slot.dma_open = true;
  }
  return {};
}

Status HipContext::upload_async(void* device_dst, const void* host_src, std::uint64_t bytes, std::uint64_t after_mark) {
  if (Status s = ensure_copy_path(); !s.ok()) return s;
  // One wait on a mark covers every copy queued behind it, and a streamed block's hundred copies all name the same mark.
  if (after_mark != 0 && after_mark != waited_mark_) {
    hipEvent_t wait_on = nullptr;
    const MarkEvent& known = mark_events_[after_mark % kMarkMemory];
    const bool remembered = known.token == after_mark && known.event != nullptr;
    if (remembered) {
      wait_on = known.event;
    } else {
      // A mark this context has forgotten stands for at least nothing: wait for everything queued on the compute stream so far,
      // which is more than it stood for and so is safe.
      if (const hipError_t e = hip_.event_record(tail_event_, stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
      wait_on = tail_event_;
    }
    // The wait goes into the slot being filled, between two timing events the slot keeps until its `done` has synced (read_slot_dma):
    // the first is reached when the copy stream has finished what was queued before the wait, the second when the wait is satisfied,
    // so their span is the time the stream stood still for the mark, on the device. (mark_enqueue_ns below is what queueing the wait cost
    // the CPU, which is not that.) A slot carries one wait: a second mark while one is open closes the slot first. The slot's own DMA
    // span is read around the pair, so the stall lands in mark_stall_ns and never in dma_ns.
    if (!staging_open_ || staging_[open_slot_].wait_recorded) {
      if (Status s = open_next_staging_slot(); !s.ok()) return s;
      ++copy_stats_.slot_opens;
    }
    StagingSlot& slot = staging_[open_slot_];
    const bool timed = slot.wait_began != nullptr && slot.wait_ended != nullptr;
    if (timed) {
      if (const hipError_t e = hip_.event_record(slot.wait_began, copy_stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
    }
    const auto enqueue_begun = std::chrono::steady_clock::now();
    if (const hipError_t e = hip_.stream_wait_event(copy_stream_, wait_on, 0); e != hipSuccess) {
      return hip_failure(hip_, e, "hipStreamWaitEvent");
    }
    copy_stats_.mark_enqueue_ns += nanoseconds_since(enqueue_begun);
    if (timed) {
      if (const hipError_t e = hip_.event_record(slot.wait_ended, copy_stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
      slot.wait_recorded = true;
    }
    waited_mark_ = remembered ? after_mark : 0;
  }
  if (Status s = stage_pieces(device_dst, host_src, bytes); !s.ok()) return s;
  // The request, once every piece of it was handed over: the asynchronous calls that succeeded and the bytes they asked for.
  ++copy_stats_.calls;
  copy_stats_.bytes += bytes;
  return {};
}

// The pieces of one upload through the pinned ring, for the synchronous entry point and the asynchronous one alike: what is counted here is
// physical - submissions, their bytes, the padding, the host's staging time - and belongs to both. The logical request is counted by the
// entry point that was called, and by one of them only: `calls` and `bytes` are the asynchronous requests (zethus/abi/copy_stats.h), and a
// synchronous upload that stages through this same ring is counted in sync_uploads and never there. Counted here for both, the adapter's own
// check read four synchronous uploads as eight requests for four submissions and refused the counters as contradictory.
Status HipContext::stage_pieces(void* device_dst, const void* host_src, std::uint64_t bytes) {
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
    const auto copy_began = std::chrono::steady_clock::now();
    std::memcpy(staged, src + done, static_cast<std::size_t>(piece));
    copy_stats_.memcpy_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - copy_began).count());
    if (const hipError_t e = hip_.memcpy_async(dst + done, staged, static_cast<std::size_t>(piece), hipMemcpyHostToDevice, copy_stream_);
        e != hipSuccess) {
      return hip_failure(hip_, e, "hipMemcpyAsync");
    }
    // Counted where the work is handed over: one submission for each copy the runtime took, split pieces one each. While a step graph is
    // being recorded the call is a node and not a submission: it is counted with the graph (graph_end) and again at every play.
    if (capturing_) {
      ++capture_copies_;
      capture_bytes_ += piece;
    } else {
      ++copy_stats_.submits;
      copy_stats_.submit_bytes += piece;
    }
    // The next copy starts on a boundary of its own; the staged bytes of this one stay where they are until the slot is closed, read by the
    // DMA engine and waited for. The room the boundary took is no copy's bytes.
    const std::uint64_t fill = std::min(kStagingSlotBytes, (open_fill_ + piece + kStagingAlign - 1) / kStagingAlign * kStagingAlign);
    copy_stats_.pad_bytes += fill - open_fill_ - piece;
    open_fill_ = fill;
    done += piece;
  }
  const auto in_flight = static_cast<std::uint32_t>(
      std::count_if(std::begin(staging_), std::end(staging_), [](const StagingSlot& slot) { return slot.in_flight; }));
  if (in_flight > copy_stats_.slots_in_flight_peak) copy_stats_.slots_in_flight_peak = in_flight;
  return {};
}

Status HipContext::fence_uploads() {
  if (copy_stream_ == nullptr) return {};  // no asynchronous upload was ever queued
  if (Status current = make_current(); !current.ok()) return current;
  if (const hipError_t e = hip_.event_record(fence_event_, copy_stream_); e != hipSuccess) return hip_failure(hip_, e, "hipEventRecord");
  if (const hipError_t e = hip_.stream_wait_event(stream_, fence_event_, 0); e != hipSuccess) {
    return hip_failure(hip_, e, "hipStreamWaitEvent");
  }
  return {};
}

Status HipContext::drain_copy_stream() {
  if (copy_stream_ == nullptr) return {};
  if (const hipError_t e = hip_.stream_synchronize(copy_stream_); e != hipSuccess) {
    return hip_failure(hip_, e, "hipStreamSynchronize");
  }
  // Nothing is in flight: no slot is being read, and the one being filled starts over. The sync above also completed
  // every slot's pair, so they are read here before the ring is reused.
  for (StagingSlot& slot : staging_) {
    read_slot_dma(slot);
    slot.in_flight = false;
  }
  open_fill_ = 0;
  return {};
}

// Z-277 / plan A.3 H-1: one line, on stderr, when the context goes away, carrying the host side of the asynchronous
// uploads it made - the `q_stage` the Z-188 frame could not name. Gated by ZETHUS_HIP_COPY_STATS=1 so a session asks for
// it and every other run stays silent; additive, no ABI change, and it reports only what copy_stats() holds.
// Z-277: one measured span per staging slot. The caller may only reach this after that slot's `done` event has synced, and the
// pair was recorded before `done`, so both ends are complete: the reading is elapsed device time, not a queue estimate. A span the
// runtime refuses is counted in dma_dropped rather than added as zero, which is what makes under-sampling visible on the line.
void HipContext::read_slot_dma(StagingSlot& slot) noexcept {
  const bool waited = slot.wait_recorded;
  const auto span_ns = [&](hipEvent_t from, hipEvent_t to, std::uint64_t& into) -> bool {
    float elapsed_ms = 0.0f;
    if (from == nullptr || to == nullptr || hip_.event_elapsed_time(&elapsed_ms, from, to) != hipSuccess || elapsed_ms < 0.0f) return false;
    into += static_cast<std::uint64_t>(static_cast<double>(elapsed_ms) * 1.0e6);
    return true;
  };
  if (slot.dma_open) {
    slot.dma_open = false;
    // With a wait in the slot the copies' own time is the span around the pair (the copies before the wait, and those after it), so the
    // stall is never booked as DMA.
    // Read into temporaries and booked only when every span answered: a slot drained before it closed has no end event, and it is
    // dropped whole, never half added.
    std::uint64_t before = 0, after = 0;
    const bool timed = waited ? span_ns(slot.dma_began, slot.wait_began, before) && span_ns(slot.wait_ended, slot.dma_ended, after)
                              : span_ns(slot.dma_began, slot.dma_ended, before);
    if (timed) {
      copy_stats_.dma_ns += before + after;
      ++copy_stats_.dma_slots;
    } else {
      ++copy_stats_.dma_dropped;
    }
  }
  if (waited) {
    slot.wait_recorded = false;
    if (span_ns(slot.wait_began, slot.wait_ended, copy_stats_.mark_stall_ns)) {
      ++copy_stats_.mark_stalls;
    } else {
      ++copy_stats_.stall_dropped;
    }
  }
}

void HipContext::report_copy_stats() const noexcept {
  const CopyStats& s = copy_stats_;
  if (s.calls == 0 && s.sync_uploads == 0 && s.downloads == 0 && s.graph_plays == 0) return;
  // Z-277: stderr as before, and the same line appended to a file when the gate names one. A detached core has no
  // captured stderr, so a session that means to read these counters sets ZETHUS_HIP_COPY_STATS to a path instead of 1.
  // Submissions first among the new ones: `calls` counts requests, and this is the number the driver was handed.
  char line[2048];
  std::snprintf(line, sizeof(line),
                "[hip] copy_stats calls=%llu bytes=%llu submits=%llu submit_bytes=%llu sync_uploads=%llu sync_upload_bytes=%llu pad_bytes=%llu "
                "graph_copies=%llu graph_plays=%llu downloads=%llu download_bytes=%llu memcpy_ns=%llu ring_wait_ns=%llu ring_waits=%llu "
                "sync_ns=%llu syncs=%llu download_ns=%llu sync_upload_ns=%llu mark_enqueue_ns=%llu mark_stall_ns=%llu mark_stalls=%llu dma_ns=%llu "
                "dma_slots=%llu dma_dropped=%llu stall_dropped=%llu slot_opens=%llu slots_in_flight_peak=%u\n",
                static_cast<unsigned long long>(s.calls), static_cast<unsigned long long>(s.bytes),
                static_cast<unsigned long long>(s.submits), static_cast<unsigned long long>(s.submit_bytes),
                static_cast<unsigned long long>(s.sync_uploads), static_cast<unsigned long long>(s.sync_upload_bytes),
                static_cast<unsigned long long>(s.pad_bytes), static_cast<unsigned long long>(s.graph_copies),
                static_cast<unsigned long long>(s.graph_plays), static_cast<unsigned long long>(s.downloads),
                static_cast<unsigned long long>(s.download_bytes), static_cast<unsigned long long>(s.memcpy_ns),
                static_cast<unsigned long long>(s.ring_wait_ns), static_cast<unsigned long long>(s.ring_waits),
                static_cast<unsigned long long>(s.sync_ns), static_cast<unsigned long long>(s.syncs),
                static_cast<unsigned long long>(s.download_ns), static_cast<unsigned long long>(s.sync_upload_ns),
                static_cast<unsigned long long>(s.mark_enqueue_ns),
                static_cast<unsigned long long>(s.mark_stall_ns), static_cast<unsigned long long>(s.mark_stalls),
                static_cast<unsigned long long>(s.dma_ns), static_cast<unsigned long long>(s.dma_slots),
                static_cast<unsigned long long>(s.dma_dropped), static_cast<unsigned long long>(s.stall_dropped),
                static_cast<unsigned long long>(s.slot_opens), s.slots_in_flight_peak);
  std::fputs(line, stderr);
  std::fflush(stderr);
  if (const char* gate = std::getenv("ZETHUS_HIP_COPY_STATS"); gate != nullptr && *gate != '\0' &&
      std::strcmp(gate, "0") != 0 && std::strcmp(gate, "1") != 0) {
    if (std::FILE* file = std::fopen(gate, "a"); file != nullptr) {
      std::fputs(line, file);
      std::fclose(file);
    }
  }
}

void HipContext::destroy_copy_path() noexcept {
  if (copy_stream_ != nullptr) (void)hip_.stream_synchronize(copy_stream_);
  for (hipEvent_t* event : {&fence_event_, &tail_event_}) {
    if (*event != nullptr) (void)hip_.event_destroy(*event);
    *event = nullptr;
  }
  for (StagingSlot& slot : staging_) {
    read_slot_dma(slot);  // the stream was synchronized above: any open pair is complete
    if (slot.dma_began != nullptr) (void)hip_.event_destroy(slot.dma_began);
    if (slot.dma_ended != nullptr) (void)hip_.event_destroy(slot.dma_ended);
    if (slot.wait_began != nullptr) (void)hip_.event_destroy(slot.wait_began);
    if (slot.wait_ended != nullptr) (void)hip_.event_destroy(slot.wait_ended);
    if (slot.done != nullptr) (void)hip_.event_destroy(slot.done);
    if (slot.host != nullptr) (void)hip_.host_free(slot.host);
    slot = StagingSlot{};
  }
  if (copy_stream_ != nullptr) (void)hip_.stream_destroy(copy_stream_);
  copy_stream_ = nullptr;
  open_slot_ = 0;
  open_fill_ = 0;
  staging_open_ = false;
  waited_mark_ = 0;
}

void HipContext::destroy_mark_events() noexcept {
  for (MarkEvent& slot : mark_events_) {
    if (slot.event != nullptr) (void)hip_.event_destroy(slot.event);
    slot = MarkEvent{};
  }
}

}  // namespace zethus::hip
