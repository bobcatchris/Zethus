// One CUDA device context: the device, one stream, and the cuBLAS handle bound to that stream. Created by
// the plugin's context_create, which is the first call allowed to load the vendor runtime. A context is
// used from one thread at a time (the ABI says so); the CUDA "current device" is a per-thread setting, so
// every operation makes the context's device current first.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>

#include "zethus/backend/adapter.hpp"
#include "zethus/cuda/runners.hpp"
#include "zethus/cuda/vendor.hpp"

namespace zethus::cuda {

struct CublasHandle {
  const CublasApi* api{nullptr};
  cublasHandle_t handle{nullptr};
};

class CudaContext final : public backend::DeviceContext {
 public:
  // Loads the CUDA runtime, checks the ordinal, creates the stream.
  static Result<std::unique_ptr<CudaContext>> create(std::int32_t device_ordinal);

  ~CudaContext() override;
  CudaContext(const CudaContext&) = delete;
  CudaContext& operator=(const CudaContext&) = delete;

  Result<backend::ContextInfo> info() override;
  Status synchronize() override;
  Result<void*> allocate(std::uint64_t bytes) override;
  Status release(void* device_ptr) override;
  Status upload(void* device_dst, const void* host_src, std::uint64_t bytes) override;
  Status download(void* host_dst, const void* device_src, std::uint64_t bytes) override;

  // ABI 1.16: the plugin's own count of the device memory it holds for this context (what CudaBackend::counts_device_memory() promises the
  // host). Every device byte the plugin asks the runtime for goes through allocate() and every byte it gives back through release(): there
  // is no other cudaMalloc in the plugin (vendor.cpp only resolves the symbol, and the operation kernels take no scratch). Not counted, and
  // the ABI header says so: workspaces cuBLAS takes inside a GEMM call, the driver's own per-context memory (about 294 MiB on the 5070 Ti, the
  // difference between this count and what nvidia-smi shows), and any pinned host memory.
  Result<backend::DeviceMemoryStats> memory_stats() override;
  // What this context's copies cost, by the count kept where the work is handed over (backend::CopyStats; the side-channel export
  // zethus_backend_copy_stats carries it to the host). `submits` is one per cudaMemcpyAsync the runtime accepted, so a request split over
  // the ring's slots is several, and a synchronous upload (which goes straight to the driver and waits there) is one. Read-only bookkeeping:
  // no vendor call, no wait.
  Result<backend::CopyStats> copy_stats() override { return copy_stats_; }

  // ABI 1.10: copies on a second stream that run while the compute stream computes. The source goes through a ring of pinned staging slots
  // owned by the context (so the caller's pointer is free when the call returns, and the pinned memory stays bounded at 64 MiB), and the
  // host waits only when every slot is still being read by the DMA engine. The copies share the slots: a copy is staged behind the one
  // before it in the slot being filled, and a copy larger than the room left is split so that every slot goes to the DMA engine full (a
  // streamed block of the checkpoint is a hundred small tensors between its matrices; a slot and an event for each of them would move it at
  // well under the link's rate). The rules around the calls (a mark that was never returned, use after an unfenced upload, overwrite after
  // use) are the adapter's, for every backend alike; what is here is the ordering the second stream owes them. synchronize(), download(),
  // release() and the destructor wait for the copy stream too: when they return nothing is in flight.
  Status mark(std::uint64_t token) override;
  Status upload_async(void* device_dst, const void* host_src, std::uint64_t bytes, std::uint64_t after_mark) override;
  Status fence_uploads() override;

  // For the GEMM runner.
  const CudaRuntime& runtime() const noexcept { return cuda_; }
  cudaStream_t stream() const noexcept { return stream_; }
  std::int32_t device_ordinal() const noexcept { return ordinal_; }
  Status make_current();
  // Created on first use (the first call that loads cuBLAS) and bound to stream().
  Result<CublasHandle> cublas();

  // ABI 1.19 (GEMM_NVFP4): what the cuBLASLt runner keeps per context (its handle, its workspace and the matmul descriptors it has planned), owned by
  // the context so that it goes down with it, before the stream and the memory counts do. The runner (zethus_nvfp4_cuda.cpp) defines the type behind
  // the pointer and creates it on its first call; the context only holds it and lets go of it first when it is destroyed.
  std::shared_ptr<void>& nvfp4_state() noexcept { return nvfp4_state_; }

  // For the operation runner: a kernel of the plugin's own device code. The image for this device's architecture ("sm_120": the
  // compute capability, exactly) is loaded into the device's primary context the first time any of its kernels is asked for, and
  // each kernel is looked up by name once. `images` is one of the plugin's embedded lists (ops_device_images()); a context keeps one
  // loaded module per list, so a later image (attention, tile order) is its own list and not a search of the operation module for
  // names it does not hold. A device whose architecture has no image is Unsupported, and the message names the architectures that
  // were built. The handle belongs to the context and stays valid until it is destroyed.
  Result<CUfunction> kernel(std::span<const DeviceImage> images, const std::string& name);

  // Enqueues a kernel on stream() with a one-dimensional grid of `blocks` blocks of `threads` threads, or with a three-dimensional one
  // and `shared_bytes` of dynamic shared memory. `args` holds the address of every argument, in order, as cuLaunchKernel wants it. The
  // work is enqueued and not waited for; a failure of the work itself shows at the next synchronize or download, as the ABI says. A
  // dynamic size above the 48 KB a launch may take by default opts the function in first (cuFuncSetAttribute), up to the device's own
  // limit, which is read, never assumed.
  Status launch(CUfunction function, std::uint32_t blocks, std::uint32_t threads, void** args);
  Status launch(CUfunction function, std::uint32_t blocks_x, std::uint32_t blocks_y, std::uint32_t blocks_z, std::uint32_t threads,
                std::uint32_t shared_bytes, void** args);

 private:
  CudaContext(const CudaRuntime& cuda, std::int32_t ordinal) : cuda_(cuda), ordinal_(ordinal) {}

  struct LoadedImage {
    CUmodule module{nullptr};
    std::unordered_map<std::string, CUfunction> functions;
  };

  // "sm_120", from the device's compute capability; read the first time device code is needed.
  Result<std::string> architecture();
  Result<CUmodule> load_device_image(std::span<const DeviceImage> images);

  // Creates the copy stream, the staging ring and the fence events the first time an asynchronous upload needs them. All or nothing.
  Status ensure_copy_path();
  // Waits for the copy stream (when there is one) and forgets which staging slots were in flight.
  Status drain_copy_stream();
  // Closes the slot being filled (an event behind every copy queued so far, which includes each copy that reads it) and opens the next one,
  // waiting for the DMA engine to be done with that slot's last use first.
  Status open_next_staging_slot();
  backend::CopyStats copy_stats_;
  void destroy_copy_path() noexcept;
  void destroy_mark_events() noexcept;

  static constexpr std::size_t kStagingSlots = 4;
  static constexpr std::uint64_t kStagingSlotBytes = 16ULL * 1024ULL * 1024ULL;  // 64 MiB of pinned host memory in all
  static constexpr std::uint64_t kStagingAlign = 256;                            // every staged copy starts at a multiple of this
  static constexpr std::uint64_t kStagingMinRoom = 4096;                         // a slot with less room than this is full
  static constexpr std::uint64_t kStagingWholeBelow = 1ULL << 20;                // a copy this small is never split over two slots
  static constexpr std::size_t kMarkMemory = 64;                                 // the ABI promises the last 64 marks; one event each

  struct StagingSlot {
    void* host{nullptr};
    cudaEvent_t done{nullptr};  // recorded on the copy stream when the slot was closed: behind every copy that reads `host`
    bool in_flight{false};      // closed, and its last use may still be read by the DMA engine
    // The mark wait this slot carries, if any (upload_async puts every wait into the slot being filled, and a second wait
    // in one slot closes it first): two timing events around the wait on the copy stream, whose span is the time the stream
    // stood still for the mark. Recorded before `done` in the stream's order, so both are complete when `done` syncs.
    cudaEvent_t wait_began{nullptr};
    cudaEvent_t wait_ended{nullptr};
    bool wait_recorded{false};
  };
  // Reads a slot's mark-wait pair into the counters. Only where that slot's `done` has synced (the pair was recorded before `done`).
  void read_slot_wait(StagingSlot& slot) noexcept;
  struct MarkEvent {
    std::uint64_t token{0};
    cudaEvent_t event{nullptr};  // recorded on the compute stream when the token was taken
  };

  // ABI 1.16's counter, incremented where the memory is obtained and given back (allocate / release).
  void count_allocated(std::uint64_t bytes);
  void count_released(std::uint64_t bytes);
  std::uint64_t live_bytes_{0};
  std::uint64_t peak_bytes_{0};
  std::uint64_t allocations_{0};
  std::uint64_t frees_{0};
  // The size of each live allocation, so a release brings the live total down by exactly what went up and needs no size from the caller.
  std::unordered_map<void*, std::uint64_t> allocated_sizes_;

  const CudaRuntime& cuda_;
  std::int32_t ordinal_;
  cudaStream_t stream_{nullptr};
  // ABI 1.10 (all null / empty until the first asynchronous upload, except the mark events, which are made as marks are taken).
  cudaStream_t copy_stream_{nullptr};
  StagingSlot staging_[kStagingSlots];
  std::size_t open_slot_{0};          // the slot the next copy is staged into
  std::uint64_t open_fill_{0};        // how much of it already holds staged copies
  bool staging_open_{false};          // false until the first copy: the slot has not been opened (and waited for) yet
  std::uint64_t waited_mark_{0};      // the mark the copy stream was last made to wait for: later copies behind it need no second wait
  cudaEvent_t fence_event_{nullptr};  // recorded on the copy stream by fence_uploads, waited for by the compute stream
  cudaEvent_t tail_event_{nullptr};   // an event for a mark the context has forgotten: everything queued so far
  MarkEvent mark_events_[kMarkMemory];  // indexed by token % kMarkMemory
  CublasHandle cublas_{};
  std::shared_ptr<void> nvfp4_state_;  // see nvfp4_state(); destroyed first (it may hold device memory)
  const CudaDriver* driver_{nullptr};               // set with the first loaded image
  std::string architecture_;
  std::unordered_map<const void*, LoadedImage> images_;
  std::unordered_map<CUfunction, std::uint32_t> dynamic_shared_;  // per function: the largest dynamic size opted in to so far
};

}  // namespace zethus::cuda
