// The plugin side of the C ABI, written once.
//
// A backend plugin implements three small C++ interfaces (Backend, DeviceContext, GemmRunner) and
// exports zethus_backend_get_api as a one-line call to serve_get_api<MyBackend>. Everything the ABI
// promises that is not vendor specific lives here, so every plugin keeps it:
//
//   - every C function runs inside the exception barrier (nothing unwinds into the host);
//   - struct_size and argument validation, bounded caller-owned error records, "untouched on success";
//   - context and buffer handles are generation-checked: null, stale, freed, foreign and double-freed
//     handles are ZETHUS_ERROR_INVALID_HANDLE, never a crash and never someone else's memory;
//   - every device access is range checked against the buffer before a runner sees a pointer;
//   - implementation selection: a named implementation that cannot run the problem fails as
//     UNSUPPORTED, an unnamed request takes the first that can, and nothing is ever substituted;
//   - the device-memory counter (ABI 1.16) is honest both ways: a backend that does not count answers UNSUPPORTED and writes
//     nothing, one that does is held to what the host's own buffer calls put on the context and to its own arithmetic, so a counter
//     that counts nothing is refused (INTERNAL) rather than believed;
//   - the copy counters (the side-channel export zethus_backend_copy_stats) are held the same way: a backend that does not count
//     answers UNSUPPORTED, one that counts reports at least the copy calls the host's own calls made on the context and at least one
//     submission for every upload.
//
// Vendor code stays in the interface implementations; this file never includes a vendor header.
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "zethus/abi/backend.h"
#include "zethus/abi/copy_stats.h"
#include "zethus/backend/gemm.hpp"
#include "zethus/backend/ops.hpp"
#include "zethus/backend/status.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::backend {

struct BackendInfo {
  std::string name;     // "hip"
  std::string vendor;   // "amd"
  std::string version;  // the plugin's own version
  std::string build_libraries;
  bool device{false};  // executes on an accelerator rather than the host
};

struct ContextInfo {
  std::string device_name;
  std::string architecture;
  std::uint64_t total_memory_bytes{0};
  std::uint64_t free_memory_bytes{0};
  std::string runtime_version;
  std::string library_versions;
};

struct ContextOptions {
  std::int32_t device_ordinal{0};
};

// ABI 1.16 (the rules are in the block above the function table in backend.h): the plugin's own count of the device memory it holds for one
// context. Its bookkeeping, not a vendor query.
struct DeviceMemoryStats {
  std::uint64_t live_bytes{0};    // held now, in the sizes the plugin asked the vendor runtime for
  std::uint64_t peak_bytes{0};    // the most live_bytes has been since the context was created
  std::uint64_t allocations{0};   // successful allocations since the context was created
  std::uint64_t frees{0};         // successful releases since the context was created
};

// What a context's copies cost, by the plugin's own bookkeeping. The side-channel export zethus_backend_copy_stats carries it across as
// zethus_context_copy_stats, whose header (zethus/abi/copy_stats.h) says what each field counts; dispatch_copy_stats copies them one by
// one, so the two stay in step. Cumulative since the context was created.
//
// Count where the work is handed over, never where it is known to have finished: `submits` moves when the runtime accepted a copy call, so a
// request split over three pieces is three submissions. A backend that stages its copies through a ring of its own fills the ring's fields
// (pad_bytes, memcpy_ns, ring_wait_ns, slot_opens, the two device-timed ones); one that hands each copy straight to the driver fills the
// submit fields and leaves the ring's at zero. The time fields are nanoseconds: host ones on the steady clock, device ones between GPU events.
struct CopyStats {
  std::uint64_t calls{0};                // upload_async calls that succeeded: logical requests, not submissions
  std::uint64_t bytes{0};                // the bytes they asked for
  std::uint64_t submits{0};              // host to device submissions the runtime accepted at the enqueue, split pieces one each; a copy a step graph recorded
                                         // is counted at the recording (graph_copies) and again at every play of the graph
  std::uint64_t submit_bytes{0};         // the bytes those carry
  std::uint64_t sync_uploads{0};         // upload calls that succeeded (the synchronous ones)
  std::uint64_t sync_upload_bytes{0};    // the bytes they asked for
  std::uint64_t pad_bytes{0};            // staging room the alignment of the next copy took and no submission carried
  std::uint64_t graph_copies{0};         // copies recorded into step graphs
  std::uint64_t graph_plays{0};          // step graphs played
  std::uint64_t downloads{0};            // download calls that succeeded
  std::uint64_t download_bytes{0};       // the bytes they carried
  std::uint64_t memcpy_ns{0};            // host: the memcpy into the staging ring
  std::uint64_t ring_wait_ns{0};         // host: stood waiting for a staging slot the DMA engine was still reading
  std::uint64_t ring_waits{0};           // the times it did
  std::uint64_t sync_ns{0};              // host: stood inside synchronize()
  std::uint64_t syncs{0};                // the times it did
  std::uint64_t download_ns{0};          // host: stood inside download()
  std::uint64_t sync_upload_ns{0};       // host: stood inside upload(): a backend whose synchronous upload waits for the stream times that wait; one that
                                         // stages through a ring times the staging and any wait for a slot
  std::uint64_t mark_enqueue_ns{0};      // host: queueing the wait behind a mark. A CPU enqueue time and not a stall (mark_stall_ns is)
  std::uint64_t mark_stall_ns{0};        // device: the copy stream stood waiting for a mark
  std::uint64_t mark_stalls{0};          // the waits so timed
  std::uint64_t dma_ns{0};               // device: the DMA of the staging slots
  std::uint64_t dma_slots{0};            // the slots so timed
  std::uint64_t dma_dropped{0};          // spans the runtime would not time: an unmeasured span, never a zero
  std::uint64_t stall_dropped{0};        // mark waits the runtime would not time
  std::uint64_t slot_opens{0};           // staging slots opened
  std::uint32_t slots_in_flight_peak{0}; // the most staging slots the DMA engine held at once
};

static_assert(sizeof(zethus_context_copy_stats) == ZETHUS_CONTEXT_COPY_STATS_SIZE_1, "zethus_context_copy_stats grew: give it a new size name");

// One device, one stream. Used from one thread at a time. Device addresses are plain pointers here;
// the C ABI never shows them to the host.
class DeviceContext {
 public:
  virtual ~DeviceContext() = default;
  virtual Result<ContextInfo> info() = 0;
  // Blocks until all work enqueued on the context has finished, and reports a failure of that work.
  virtual Status synchronize() = 0;

  // ABI 1.27 step graph: a backend that can record a run of op_run calls into a replayable
  // submission implements these; the defaults answer Unsupported and the host runs sequences
  // directly. The rules are in zethus/abi/backend.h.
  virtual Status graph_begin() { return make_error(Errc::Unsupported, "this backend records no step graphs"); }
  virtual Status graph_end(std::uint64_t* out_handle) { (void)out_handle; return make_error(Errc::Unsupported, "this backend records no step graphs"); }
  virtual Status graph_play(std::uint64_t handle) { (void)handle; return make_error(Errc::Unsupported, "this backend records no step graphs"); }
  virtual Status graph_destroy(std::uint64_t handle) { (void)handle; return make_error(Errc::Unsupported, "this backend records no step graphs"); }  virtual Result<void*> allocate(std::uint64_t bytes) = 0;
  virtual Status release(void* device_ptr) = 0;
  // Both copies are complete when they return: the host pointer is not used afterwards.
  virtual Status upload(void* device_dst, const void* host_src, std::uint64_t bytes) = 0;
  virtual Status download(void* host_dst, const void* device_src, std::uint64_t bytes) = 0;

  // ---- ABI 1.10: uploads that overlap the compute (the rules are in the block above the function table in backend.h). ----
  //
  // The adapter numbers the marks and enforces the ordering rules before it calls these (a call that breaks them never reaches the
  // device), so an implementation only does the work. The defaults are what a backend with one stream does: the copy is made at once,
  // which satisfies every rule, and there is nothing to wait for. A backend that overlaps copies with compute overrides all three, and
  // also makes synchronize() and download() wait for its copy stream.

  // Notes that all the work queued so far has the token `token` (never 0, increasing). Must be cheap. A backend that keeps one object per
  // token may forget the oldest after 64 more.
  virtual Status mark(std::uint64_t token) {
    (void)token;
    return {};
  }
  // Queues the copy on a stream of its own, to begin after the work the token `after_mark` stands for (0: no wait; a token the backend
  // has forgotten: wait for everything queued now). The host source has been read when this returns.
  virtual Status upload_async(void* device_dst, const void* host_src, std::uint64_t bytes, std::uint64_t after_mark) {
    (void)after_mark;
    return upload(device_dst, host_src, bytes);
  }
  // Everything queued on the compute stream after this call waits for every copy queued before it. Does not wait on the host.
  virtual Status fence_uploads() { return {}; }

  // ---- ABI 1.16: the plugin's own count of the device memory it holds for this context. ----
  //
  // A backend that counts overrides this and Backend::counts_device_memory() together (the adapter sets the description's flag from the second
  // and refuses a plugin whose context declines after it claimed the flag). Count where the memory is obtained and given back: in allocate()
  // and release(), and wherever the plugin allocates for itself and keeps the memory between calls; a failed allocation counts nothing. Read
  // bookkeeping only: no vendor call, no wait for queued work. The default is the honest "not counted", which the adapter answers as
  // ZETHUS_ERROR_UNSUPPORTED; a backend that cannot count never answers with zeros instead.
  virtual Result<DeviceMemoryStats> memory_stats() {
    return make_error(Errc::Unsupported, "this backend does not count the device memory it holds");
  }

  // ---- The context's copy bookkeeping (CopyStats above; the side-channel export zethus_backend_copy_stats). ----
  //
  // Read bookkeeping only: no vendor call, no wait for queued work, so a host may ask between the rounds of a run. The default is the honest
  // "not counted", which the adapter answers as ZETHUS_ERROR_UNSUPPORTED; a backend that cannot count never answers with zeros instead.
  virtual Result<CopyStats> copy_stats() {
    return make_error(Errc::Unsupported, "this backend does not count its copies");
  }
};

class GemmRunner {
 public:
  virtual ~GemmRunner() = default;
  virtual const GemmImplInfo& info() const noexcept = 0;
  // Static: no device access, no vendor runtime call. Unsupported with a reason, or ok.
  virtual Status supports(const GemmProblem& problem) const = 0;
  // Enqueues the product on the context's stream. The operands are device addresses with the buffer
  // offsets applied; their extents have been checked against the buffer sizes.
  virtual Status run(DeviceContext& context, const GemmProblem& problem, const GemmOperands& operands) = 0;
};

// The element-wise and row-wise operations of ABI 1.1 (zethus_op_desc). One runner serves every kind a
// backend implements; what it does not implement it reports as Unsupported, never as a different operation.
class OpRunner {
 public:
  virtual ~OpRunner() = default;
  // Static: no device access, no vendor runtime call. Unsupported with a reason, or ok. Covers the kind, the
  // flags, the dtypes and any extent limit of the implementation.
  virtual Status supports(const OpProblem& problem) const = 0;
  // Enqueues the operation on the context's stream. The operands are device addresses with the buffer
  // offsets applied, in the order of op_buffers(); their extents have been checked against the buffer sizes
  // and the aliasing rule has been enforced.
  virtual Status run(DeviceContext& context, const OpProblem& problem, const OpOperands& operands) = 0;
};

struct W4a8DecodeOperands {
  const void* packed{nullptr};
  const void* scales{nullptr};
  const void* codebook{nullptr};
  void* out{nullptr};
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
};

struct Nvfp4DecodeOperands {
  const void* packed{nullptr};
  const void* scales{nullptr};
  float tensor_scale{1.0F};
  void* out{nullptr};
  std::uint32_t out_features{0};
  std::uint32_t in_features{0};
  DType output_dtype{DType::BF16};
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual BackendInfo describe() const = 0;
  virtual std::span<GemmRunner* const> gemm_runners() const noexcept = 0;
  // The backend's operations, or null when it implements none (op_check and op_run then report Unsupported).
  virtual OpRunner* op_runner() noexcept { return nullptr; }
  // ABI 1.16: whether every context of this backend answers DeviceContext::memory_stats() (describe's ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS).
  // Static, like describe(): no vendor runtime call. The default is false, and the flag and the answer are one claim: the adapter refuses a
  // context that declines under a set flag, and answers Unsupported to context_memory whatever a context could say under a clear one.
  virtual bool counts_device_memory() const noexcept { return false; }
  // Optional W4A8 weight-index decode entry point (side-channel export zethus_backend_w4a8_decode, outside the frozen ABI 1.18 table).
  virtual Status w4a8_decode(DeviceContext& context, const W4a8DecodeOperands& operands) {
    (void)context;
    (void)operands;
    return make_error(Errc::Unsupported, "this backend does not implement W4A8 weight decoding");
  }
  // Optional NVFP4 weight decode entry point (side-channel export zethus_backend_nvfp4_decode, outside the frozen ABI 1.18 table).
  virtual Status nvfp4_decode(DeviceContext& context, const Nvfp4DecodeOperands& operands) {
    (void)context;
    (void)operands;
    return make_error(Errc::Unsupported, "this backend does not implement NVFP4 weight decoding");
  }
  // Optional copy counters entry point (side-channel export zethus_backend_copy_stats, outside the frozen ABI table): the context's CopyStats.
  // The default answers for every context of a backend that does not count; one that counts asks its context (DeviceContext::copy_stats()).
  virtual Result<CopyStats> copy_stats(DeviceContext& context) {
    (void)context;
    return make_error(Errc::Unsupported, "this backend does not count its copies");
  }

  // The first call that may touch the vendor runtime.
  virtual Result<std::unique_ptr<DeviceContext>> create_context(const ContextOptions& options) = 0;
};

// Builds the function table for the backend. One backend per plugin library; calling it again with the
// same backend returns the same table, with a different one it fails. Checks the runners' static
// descriptions (names, combo counts) so a malformed plugin fails at load, not mid-job.
Result<const zethus_backend_api*> make_backend_api(Backend& backend);

// Validates the revision the host asked for and fills *out.
Status check_requested_revision(std::uint32_t abi_major, std::uint32_t abi_minor, const zethus_backend_api** out);

// The whole body of zethus_backend_get_api. The backend object is created on first use and lives for as
// long as the library stays loaded (the host never unloads a plugin); its constructor must not touch the
// vendor runtime.
template <class B>
zethus_status serve_get_api(std::uint32_t abi_major, std::uint32_t abi_minor, const zethus_backend_api** out,
                            zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (Status revision = check_requested_revision(abi_major, abi_minor, out); !revision.ok()) return revision;
    static B backend;
    auto api = make_backend_api(backend);
    if (!api) return std::move(api).take_error();
    *out = api.value();
    return {};
  });
}

// Adapter-validated dispatch for the optional W4A8 decode export (zethus_backend_w4a8_decode).
zethus_status dispatch_w4a8_decode(zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
                                   const zethus_buffer_ref* codebook, const zethus_buffer_ref* out,
                                   std::uint32_t out_features, std::uint32_t in_features, zethus_error* err) noexcept;

// Adapter-validated dispatch for the optional NVFP4 decode export (zethus_backend_nvfp4_decode).
zethus_status dispatch_nvfp4_decode(zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
                                    float tensor_scale, const zethus_buffer_ref* out,
                                    std::uint32_t out_features, std::uint32_t in_features,
                                    zethus_dtype output_dtype, zethus_error* err) noexcept;

// Adapter-validated dispatch for the optional copy counters export (zethus_backend_copy_stats): the rules of the argument and the handle are
// the adapter's, and a counting plugin is held to what the host's own copy calls put on the context and to its own arithmetic (dispatch_copy_stats).
zethus_status dispatch_copy_stats(zethus_context* ctx, zethus_context_copy_stats* out, zethus_error* err) noexcept;


}  // namespace zethus::backend
