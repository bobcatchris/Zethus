// One HIP device context: the device, one stream, and the rocBLAS and hipBLAS handles bound to that
// stream. Created by the plugin's context_create, which is the first call allowed to load the vendor
// runtime. A context is used from one thread at a time (the ABI says so); HIP's "current device" is a
// per-thread setting, so every operation makes the context's device current first.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>

#include "zethus/backend/adapter.hpp"
#include "zethus/hip/runners.hpp"
#include "zethus/hip/vendor.hpp"

namespace zethus::hip {

struct RocblasHandle {
  const RocblasApi* api{nullptr};
  rocblas_handle handle{nullptr};
};

struct HipblasHandle {
  const HipblasApi* api{nullptr};
  hipblasHandle_t handle{nullptr};
};

class HipContext final : public backend::DeviceContext {
 public:
  // Loads the HIP runtime, checks the ordinal, creates the stream.
  static Result<std::unique_ptr<HipContext>> create(std::int32_t device_ordinal);

  ~HipContext() override;
  HipContext(const HipContext&) = delete;
  HipContext& operator=(const HipContext&) = delete;

  Result<backend::ContextInfo> info() override;
  Status synchronize() override;

  // ABI 1.27 step graph. begin/end wrap a run of this context's launches (and its uploads/downloads,
  // which the runtime records as memcpy nodes from the pinned staging ring) into an instantiated
  // execution graph held by the context; play submits it as one unit on the stream; destroy frees it.
  // synchronize is refused while a recording is open (the capture must end first).
  Status graph_begin() override;
  Status graph_end(std::uint64_t* out_handle) override;
  Status graph_play(std::uint64_t handle) override;
  Status graph_destroy(std::uint64_t handle) override;
  Result<void*> allocate(std::uint64_t bytes) override;
  Status release(void* device_ptr) override;

  // ABI 1.16: the plugin's own count of the device memory it holds for this context - what HipBackend::counts_device_memory()
  // promises the host. Every device byte the backend asks the runtime for goes through allocate() and every byte it gives back
  // through release(), and there is no other hipMalloc in the backend, so the two increments below are the whole of it. Vendor
  // library workspaces inside a GEMM call and the pinned host staging ring are not counted, and the ABI header says so.
  Result<backend::DeviceMemoryStats> memory_stats() override;
  Status upload(void* device_dst, const void* host_src, std::uint64_t bytes) override;
  Status download(void* host_dst, const void* device_src, std::uint64_t bytes) override;

  // ABI 1.10: copies on a second stream that run while the compute stream computes. The source goes through a ring of pinned staging
  // slots owned by the context (so the caller's pointer is free when the call returns, and the pinned memory stays bounded: Windows books
  // it as shared GPU memory, rule 4 of AGENTS.md), and the host waits only when every slot is still being read by the DMA engine.
  // The copies share the slots: a copy is staged behind the one before it in the slot being filled, and a copy larger than the room left is
  // split so that every slot goes to the DMA engine full. A streamed block of the checkpoint is a hundred small tensors (scales, biases,
  // tables) between its matrices; a slot and an event for every one of them, which this was first, moved a block's 443 MB at 13.6 GB/s.
  // Staged behind each other the same block goes at 21 to 26 GB/s on a PCIe 4.0 x16 card, whose DMA engine alone reaches 28.5
  // (hip_async_upload_test prints the rate of a block and of its matrices alone).
  // synchronize(), download() and the destructor drain the copy stream too.
  Status mark(std::uint64_t token) override;
  Status upload_async(void* device_dst, const void* host_src, std::uint64_t bytes, std::uint64_t after_mark) override;
  Status fence_uploads() override;

  // For the GEMM runners.
  const HipRuntime& runtime() const noexcept { return hip_; }
  hipStream_t stream() const noexcept { return stream_; }
  std::int32_t device_ordinal() const noexcept { return ordinal_; }
  Status make_current();
  // Created on first use (this is the first call that loads rocBLAS / hipBLAS) and bound to stream().
  Result<RocblasHandle> rocblas();
  Result<HipblasHandle> hipblas();

  // For the operation runner: a kernel of the plugin's own device code. The image for this device's architecture is
  // picked from `images` and loaded into this context the first time a kernel of THAT list is asked for (so a machine
  // that never runs an operation never reads it); the modules are unloaded with the context. The plugin has more than
  // one code object (the operation kernels, and the attention kernels, which are built with their own flags), so a
  // module is kept per image list: a context that has run an operation must still find the attention kernels in the
  // attention image and not search the operation module for them. A device whose architecture has no image is
  // Unsupported, and the message names the architectures that were built. The handle belongs to the context and stays
  // valid until the context is destroyed.
  Result<hipFunction_t> kernel(std::span<const DeviceImage> images, const std::string& name);

  // Enqueues `function` on stream() over `blocks` blocks of `threads` threads (one-dimensional). `args` holds one
  // pointer per kernel parameter, each pointing at a value of exactly that parameter's type.
  Status launch(hipFunction_t function, std::uint32_t blocks, std::uint32_t threads, void** args);

  // The same with a two- or three-dimensional grid and dynamic shared memory (the attention kernels are one CTA per
  // (query tile, head), and their LDS tiles are the shared memory of the launch, not a static array).
  Status launch(hipFunction_t function, std::uint32_t blocks_x, std::uint32_t blocks_y, std::uint32_t blocks_z,
                std::uint32_t threads, std::uint32_t shared_bytes, void** args);

 private:
  HipContext(const HipRuntime& hip, std::int32_t ordinal) : hip_(hip), ordinal_(ordinal) {}

  // Picks this device's image from `images` and loads it as a module.
  Result<hipModule_t> load_device_image(std::span<const DeviceImage> images);

  // Creates the copy stream, the staging ring and the fence event the first time an asynchronous upload needs them.
  Status ensure_copy_path();
  // Waits for the copy stream (when there is one) and forgets which staging slots were in flight.
  // ABI 1.16's counter, incremented where the memory is obtained and given back (hip_memory.cpp).
  void count_allocated(std::uint64_t bytes);
  void count_released(std::uint64_t bytes);
  std::uint64_t live_bytes_{0};
  std::uint64_t peak_bytes_{0};
  std::uint64_t allocations_{0};
  std::uint64_t frees_{0};
  // The size of each live allocation, so a release brings the live total down by exactly what went up.
  std::unordered_map<void*, std::uint64_t> allocated_sizes_;

  Status drain_copy_stream();
  // Closes the slot being filled (an event behind every copy queued so far, which includes each copy that reads it) and opens the next one,
  // waiting for the DMA engine to be done with that slot's last use first.
  Status open_next_staging_slot();
  // The staging loop itself: host bytes into the pinned ring, one async copy per piece on the copy stream. Callers order it first -
  // upload_async behind its mark, the synchronous upload() behind the compute stream's tail.
  Status stage_pieces(void* device_dst, const void* host_src, std::uint64_t bytes);
  void destroy_copy_path() noexcept;
  void destroy_mark_events() noexcept;

  static constexpr std::size_t kStagingSlots = 4;
  static constexpr std::uint64_t kStagingSlotBytes = 16ULL * 1024ULL * 1024ULL;  // 64 MiB of pinned host memory in all
  static constexpr std::uint64_t kStagingAlign = 256;                            // every staged copy starts at a multiple of this
  static constexpr std::uint64_t kStagingMinRoom = 4096;                         // a slot with less room than this is full
  static constexpr std::uint64_t kStagingWholeBelow = 1ULL << 20;                // a copy this small is never split over two slots
  static constexpr std::size_t kMarkMemory = 64;                                  // the adapter forgets a mark after this many more

  struct StagingSlot {
    void* host{nullptr};
    hipEvent_t done{nullptr};  // recorded on the copy stream when the slot was closed: behind every copy that reads `host`
    bool in_flight{false};     // closed, and its last use may still be read by the DMA engine
    // Z-277: this slot's own device pair. Began is recorded when the slot opens, ended when it closes and before
    // `done`, so the two are complete by the time `done` syncs - which is the only place the pair is read.
    hipEvent_t dma_began{nullptr};
    hipEvent_t dma_ended{nullptr};
    bool dma_open{false};      // the pair is recorded and waiting for the read that follows `done`
    // The mark wait this slot carries, if any (upload_async puts every wait into the slot being filled, and a second wait
    // in one slot closes it first): two timing events around the wait on the copy stream, whose span is the time the stream
    // stood still for the mark. Recorded before `done` in the stream's order, so both are complete when `done` syncs.
    hipEvent_t wait_began{nullptr};
    hipEvent_t wait_ended{nullptr};
    bool wait_recorded{false};
  };
  struct MarkEvent {
    std::uint64_t token{0};
    hipEvent_t event{nullptr};  // recorded on the compute stream when the token was taken
  };

  // One loaded code object and the kernels already looked up in it.
  struct LoadedImage {
    hipModule_t module{nullptr};
    std::unordered_map<std::string, hipFunction_t> kernels;
  };

  const HipRuntime& hip_;
  std::int32_t ordinal_;
  hipStream_t stream_{nullptr};
  // ABI 1.27: open recording state and the graphs this context owns. A graph remembers the copies it recorded: each play of it hands
  // those to the driver again, and the copy counters say so at every play rather than once at the recording.
  bool capturing_{false};
  std::uint64_t graph_next_id_{1};
  struct Graph {
    hipGraph_t graph{nullptr};
    hipGraphExec_t exec{nullptr};
    std::uint64_t copies{0};
    std::uint64_t bytes{0};
  };
  std::unordered_map<std::uint64_t, Graph> graphs_;
  std::uint64_t capture_copies_{0};  // copies the recording in progress has taken (a node each, not a submission: counted at graph_end)
  std::uint64_t capture_bytes_{0};
  // ABI 1.10 (all null / empty until the first asynchronous upload, except the mark events, which are made as marks are taken).
  hipStream_t copy_stream_{nullptr};
  StagingSlot staging_[kStagingSlots];
  std::size_t open_slot_{0};             // the slot the next copy is staged into
  std::uint64_t open_fill_{0};           // how much of it already holds staged copies
  bool staging_open_{false};             // false until the first copy: the slot has not been opened (and waited for) yet

 public:
  // What this context's copies cost, per context, cumulative since it was created (backend::CopyStats; the side-channel export
  // zethus_backend_copy_stats carries it to the host). The host half is the Z-277 / plan A.3 H-1 split the Z-188 frame could not
  // name (`q_stage` was a staged copy timed as nothing): the memcpy into the pinned slot, the queueing of the wait behind the
  // caller's mark (mark_enqueue_ns: a CPU time, never a stall), the ring wait, the calls and the slots in flight. `submits` is
  // counted where the work is handed to the driver, once per hipMemcpyAsync the runtime accepted, so a request larger than a
  // staging slot is several: a 200 MiB matrix is one call and thirteen submissions, where `calls` read as one copy. The device
  // half (the slots' DMA and the mark stalls) is timed with GPU events and read only once complete. Read-only bookkeeping: no
  // vendor call, no wait.
  using CopyStats = backend::CopyStats;
  Result<CopyStats> copy_stats() override { return copy_stats_; }
  // One stderr line on destruction, gated by ZETHUS_HIP_COPY_STATS=1 (hip_context.cpp).
  void report_copy_stats() const noexcept;

 private:
  CopyStats copy_stats_{};
  std::uint64_t waited_mark_{0};         // the mark the copy stream was last made to wait for: later copies behind it need no second wait
  hipEvent_t fence_event_{nullptr};      // recorded on the copy stream by fence_uploads, waited for by the compute stream
  hipEvent_t tail_event_{nullptr};       // an event for a mark the context has forgotten: everything queued so far
  MarkEvent mark_events_[kMarkMemory];   // indexed by token % kMarkMemory
  // Z-277 / plan A.3 H-1: the device half of the copies, timed per staging slot with two GPU events and read only once that
  // slot's `done` event has synced (memcpy_ns is the host half). See read_slot_dma in hip_context.cpp.
  void read_slot_dma(StagingSlot& slot) noexcept;
  RocblasHandle rocblas_{};
  HipblasHandle hipblas_{};
  std::string architecture_;  // of this device, read the first time device code is needed
  // Keyed by the storage of the image list the caller passed (each list is a static array, so its address is its identity).
  std::unordered_map<const void*, LoadedImage> images_;
};

}  // namespace zethus::hip
