// The host side of the backend plugin ABI: load a plugin, call its function table, and turn its
// status-plus-error-record results into Result<T>.
//
// This is the only code in the host that talks to a plugin. It includes only the plain-C header, so it
// links no vendor runtime; whatever a plugin needs from a vendor is the plugin's business and is loaded
// by the plugin when a context is created.
//
//   auto plugin = host::Plugin::load(host::plugin_path(dir, "hip"));
//   auto desc   = plugin->describe();            // static: no GPU, no vendor library
//   auto ctx    = plugin->create_context(0);     // first call that may touch the vendor runtime
//   auto buf    = ctx->allocate(bytes);
//
// Context and Buffer own what they hold: dropping them destroys the context and frees the buffer. A
// plugin library, once its entry point has been found, stays loaded for the life of the process: it keeps
// tables of its own and a vendor runtime may hold callbacks that point into it, so unloading is never safe.
// Loading the same file again finds it mapped and reuses its state.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/abi/backend.h"
#include "zethus/abi/copy_stats.h"
#include "zethus/runtime/result.hpp"

namespace zethus::host {

namespace detail {
struct PluginImpl;
struct ContextState;
}  // namespace detail

struct BackendDescription {
  std::string name;
  std::string vendor;
  std::string version;
  std::string build_libraries;
  bool device{false};            // executes on an accelerator rather than the host
  bool memory_counters{false};  // ABI 1.16: Context::device_memory() answers with the plugin's own counters; false, it is Unsupported
};

struct GemmImplementation {
  std::string name;
  std::string library;
  bool strided_batch{false};
  std::vector<zethus_gemm_type_combo> combos;
};

struct DeviceInfo {
  std::string device_name;
  std::string architecture;
  std::uint64_t total_memory_bytes{0};
  std::uint64_t free_memory_bytes{0};
  std::string runtime_version;
  std::string library_versions;
};

struct GemmRunReport {
  std::uint32_t implementation_index{0};
  std::string implementation;
};

// The descriptor the ABI expects, with struct_size set, everything else zero and no implementation
// named. Fill in the rest and hand it to Plugin::gemm_check or Context::gemm.
zethus_gemm_desc make_gemm_desc();

// The same for an operation (ABI 1.1): struct_size set, everything else zero. Fill in kind, dtypes, extents and
// flags, then hand it to Plugin::op_check or Context::op.
zethus_op_desc make_op_desc();

// What the host wrapper has allocated through this context (Z-242): live now, the high-water mark of what was live at once,
// and the counts. It is the wrapper's bookkeeping - memory a plugin plans for itself is invisible here - which is exactly
// what a "did the chain give everything back" test can assert without an ABI addition.
struct AllocationStats {
  std::uint64_t live_bytes{0};
  std::uint64_t peak_live_bytes{0};
  std::uint64_t live_buffers{0};
  std::uint64_t peak_live_buffers{0};
  std::uint64_t allocations{0};
  std::uint64_t frees{0};
};

// What the plugin itself holds on the device for one context, by its own count (ABI 1.16: the rules are in the block above the function table in
// backend.h). It is not AllocationStats: that is this wrapper's bookkeeping of the buffers it allocated, and this is read from the plugin, so it
// also holds what the plugin allocates for itself and keeps between calls, and it is what a "does the device agree with the host's books" test
// compares them to.
struct DeviceMemory {
  std::uint64_t live_bytes{0};   // held now, in the sizes the plugin asked the vendor runtime for
  std::uint64_t peak_bytes{0};   // the most live_bytes has been since the context was created
  std::uint64_t allocations{0};  // successful allocations since the context was created
  std::uint64_t frees{0};        // successful releases since the context was created
};

// What a context's copies cost, by the plugin's own bookkeeping, cumulative since the context was created. It is the ABI struct itself
// (zethus/abi/copy_stats.h says what every field counts), so nothing is transcribed by hand; struct_size is sizeof of it and the two reserved
// fields are 0. `submits` is the number the host's own calls cannot give: how many copies the driver was actually handed, a request split
// over pieces being several. The time fields are nanoseconds; the ones the header calls host are on the steady clock. It is a C struct
// with no member initializers: a local of it is zeroed where it is made (CopyStats name{};), and copy_stats_delta starts from zero.
using CopyStats = zethus_context_copy_stats;

// What moved between two readings of CopyStats on one context: every field of `after` less the one in `before`, counting fields clamped at
// zero (a plugin whose counters went backwards, a replaced context, is not a delta of anything) and slots_in_flight_peak carried over as it is
// (a high-water mark has no delta).
CopyStats copy_stats_delta(const CopyStats& before, const CopyStats& after) noexcept;

// Adds `other` into `into`: two readings that belong to one record (two contexts of one stage). slots_in_flight_peak is a high-water
// mark and takes the larger of the two.
void copy_stats_add(CopyStats& into, const CopyStats& other) noexcept;

// A failed ABI call as an Error: the status maps to an Errc, and the plugin's message and vendor fields
// ride along. `call` names the ABI function for the message.
Error abi_error(const char* call, zethus_status status, const zethus_error& record);

// "zethus_backend_hip.dll" or "libzethus_backend_hip.so".
std::string plugin_file_name(std::string_view backend_name);
std::filesystem::path plugin_path(const std::filesystem::path& directory, std::string_view backend_name);

// The backend names for which a plugin file sits in `directory`, sorted.
std::vector<std::string> discover_plugins(const std::filesystem::path& directory);

// What Plugin::load holds a function table to, as a function of the table alone: it is at least as long as the table this host was built
// against, it is the host's major revision and a minor no older than the host's own, and every entry is present. A table that is too short
// or of another revision is Errc::Version (the message names the plugin's revision and the host's), a null entry is Errc::Internal. A plugin
// of a newer minor is accepted: the table only ever grows at the end. Public so a test can hand it tables no plugin made, such as a 1.15
// table to a 1.16 host (a plugin that was not rebuilt after the entry was appended must not be called through a pointer it does not have).
Status check_api_table(const zethus_backend_api& api);

class Context;
class Buffer;

class Plugin {
 public:
  // Opens the library, resolves zethus_backend_get_api, asks for ABI 1.1 and checks the table it gets
  // back: major version, struct size, every function pointer present.
  static Result<Plugin> load(const std::filesystem::path& absolute_path);

  const std::filesystem::path& path() const noexcept;
  const zethus_backend_api& api() const noexcept;

  Result<BackendDescription> describe() const;
  Result<std::vector<GemmImplementation>> gemm_implementations() const;
  Status gemm_check(const zethus_gemm_desc& desc) const;
  // Whether the backend can run the operation, without a buffer or a context. Ok, InvalidArgument for a
  // malformed descriptor, Unsupported for one the backend does not do.
  Status op_check(const zethus_op_desc& desc) const;
  Result<Context> create_context(std::int32_t device_ordinal = 0) const;

 private:
  explicit Plugin(std::shared_ptr<const detail::PluginImpl> impl) : impl_(std::move(impl)) {}
  std::shared_ptr<const detail::PluginImpl> impl_;
};

// A buffer plus the byte offset a GEMM operand starts at.
struct BufferRef {
  const Buffer* buffer{nullptr};
  std::uint64_t offset_bytes{0};
  BufferRef() = default;
  BufferRef(const Buffer& b, std::uint64_t offset = 0) noexcept : buffer(&b), offset_bytes(offset) {}
  BufferRef(const Buffer* b, std::uint64_t offset = 0) noexcept : buffer(b), offset_bytes(offset) {}
};


// A caller's hold on the operations a context is asked to queue (Context::op; GEMMs and transfers are not operations in this sense). The convolutional
// components (the VAEs, the vocoder, the upscaler) run on nothing else, and they cannot ask whether the job was cancelled between two of them without
// every one of them carrying the question; the gate is where one place asks for all of them (paced_ops.hpp is the gate that does).
//
// Not thread safe: installed, and called, on the thread that drives the context.
class OpGate {
 public:
  virtual ~OpGate() = default;
  // Before the operation is queued. A status that is not ok is what Context::op returns, and the operation is not queued.
  virtual Status before_op(const zethus_op_desc& desc) = 0;
  // After the operation was queued without error. A status that is not ok is what Context::op returns (the operation stays queued).
  virtual Status after_op(const zethus_op_desc& desc) = 0;
  // Into how many pieces a caller that can cut `desc` into independent ones (a convolution along its leading axis) should cut it, so that no
  // piece is long enough to hold up a cancel; 1 leaves it whole. A hint: a caller that cannot cut the operation does not.
  virtual std::uint32_t slices_wanted(const zethus_op_desc& desc) const {
    (void)desc;
    return 1;
  }
};

class Context {
 public:
  Context(Context&&) noexcept = default;
  Context& operator=(Context&& other) noexcept;
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  ~Context();

  // The raw handle, for callers that want to speak the C ABI directly (the conformance tests do).
  zethus_context* raw() const noexcept;
  const zethus_backend_api& api() const noexcept;

  Result<DeviceInfo> info() const;
  Status synchronize();
  // How many times synchronize() has waited for the device on this context (0 for one that was moved from; a call that was refused is not counted). A
  // diagnostic: the drains of a pacer (run_ahead.hpp) are waits like any other, and a backend whose wait does nothing (the mock) still counts them.
  std::uint64_t synchronize_count() const noexcept;
  Result<Buffer> allocate(std::uint64_t size_bytes);
  Status upload(const Buffer& dst, std::uint64_t dst_offset_bytes, std::span<const std::byte> data);
  Status download(const Buffer& src, std::uint64_t src_offset_bytes, std::span<std::byte> out);

  // Uploads that overlap the compute (ABI 1.10; the rules are in the block above the function table in backend.h).
  //
  // mark: a token for all the work queued so far, never 0, larger than every earlier one.
  // upload_async: queues the copy on the plugin's copy stream and returns without waiting for it. `data` is read before the call returns, so
  //   the caller reuses or frees it at once. The copy begins after the work `after_mark` stands for (0: no wait). The buffer is not used by
  //   anything else until fence_uploads (or synchronize); and it is not named when queued work after `after_mark` uses it.
  // fence_uploads: what is queued on the compute stream afterwards waits for every copy queued before this call. Does not wait on the host.
  // Under ZETHUS_OP_PROFILE the copy is drained at once, like every other call.
  Result<std::uint64_t> mark();
  Status upload_async(const Buffer& dst, std::uint64_t dst_offset_bytes, std::span<const std::byte> data, std::uint64_t after_mark = 0);
  Status fence_uploads();

  Result<GemmRunReport> gemm(const zethus_gemm_desc& desc, const BufferRef& a, const BufferRef& b, const BufferRef& c);
  // Enqueues one operation (ABI 1.1). `buffers` are the operation's buffers in the order the ABI lists them. With a gate installed (below) it is
  // asked before the operation is queued and told after.
  Status op(const zethus_op_desc& desc, std::span<const BufferRef> buffers);

  // ABI 1.27 step graph (the plugin table entries after context_memory). A backend without them, or a
  // core built before 1.27, answers Unsupported and the caller runs its sequence directly.
  Status graph_begin();
  Status graph_end(std::uint64_t* out_handle);
  Status graph_play(std::uint64_t handle);
  Status graph_destroy(std::uint64_t handle);
  // Optional W4A8 weight-index decode via plugin side-channel export (zethus_backend_w4a8_decode).
  Status w4a8_decode(const BufferRef& packed, const BufferRef& scales, const BufferRef& codebook, const BufferRef& out,
                     std::uint32_t out_features, std::uint32_t in_features);
  // Optional NVFP4 weight decode via plugin side-channel export (zethus_backend_nvfp4_decode).
  Status nvfp4_decode(const BufferRef& packed, const BufferRef& scales, float tensor_scale, const BufferRef& out,
                      std::uint32_t out_features, std::uint32_t in_features,
                      zethus_dtype output_dtype = ZETHUS_DTYPE_BF16);


  // Whether this context's backend can run the operation, asked of the plugin by descriptor (the plugin's op_check: no buffer, no queued work, no
  // device call). Ok, InvalidArgument for a malformed descriptor, Unsupported for one the backend does not do.
  Status op_check(const zethus_op_desc& desc) const;

  // Installs `gate` on this context (null removes it) and returns the one it replaces. The context does not own the gate: whoever installs one
  // removes it, or puts the one it replaced back, before the gate is destroyed (PacedOps does, in its destructor). A moved-from context has none.
  OpGate* set_op_gate(OpGate* gate) noexcept;
  OpGate* op_gate() const noexcept;

  // What this context's buffers have cost (Z-242): live bytes and buffers, their peaks, and how many allocations and frees
  // the wrapper has made. Read-only, no device call, callable at any time.
  AllocationStats allocation_stats() const;

  // What the plugin holds on the device for this context, by its own count (ABI 1.16). Unsupported, never zeros in its place, when the backend
  // does not count (BackendDescription::memory_counters is false). Reads the plugin's bookkeeping: no wait for queued work. A counting plugin
  // whose numbers contradict each other, or are below the buffers the host's own calls put on the context, is an Internal error from the shared
  // kit's adapter: a counter that counts nothing is not a measurement.
  Result<DeviceMemory> device_memory() const;

  // What this context's copies cost (CopyStats above), through the plugin's optional side-channel export zethus_backend_copy_stats. Unsupported,
  // never zeros in its place, when the plugin does not have it. Reads the plugin's bookkeeping: no device call, no wait for queued work, so a
  // job may read it on a context that lives across jobs, before and after, and report the difference (copy_stats_delta). A plugin whose
  // numbers are below the copy calls this wrapper itself made on the context is an Internal error from the shared kit's adapter.
  Result<CopyStats> copy_stats() const;

  // Destroys the context now (the destructor does it otherwise). Buffers that outlive it become inert.
  Status destroy();

 private:
  friend class Plugin;
  friend class Buffer;
  explicit Context(std::shared_ptr<detail::ContextState> state) : state_(std::move(state)) {}
  std::shared_ptr<detail::ContextState> state_;
};

class Buffer {
 public:
  Buffer(Buffer&&) noexcept = default;
  Buffer& operator=(Buffer&& other) noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer();

  // The device allocation this buffer is, or is cut from (see Arena). `size_bytes` is the buffer's own size either way.
  zethus_buffer raw() const noexcept { return handle_; }
  std::uint64_t size_bytes() const noexcept { return size_; }
  // Where the buffer begins inside the allocation `raw()` names: 0 for a buffer that is an allocation of its own, the carve's offset for a view
  // (Z-315). Every offset a caller passes the Context (an upload, a download, a GEMM or operation operand) is from the buffer's start, and the
  // Context adds this before the call reaches the plugin; a caller that speaks the ABI to `raw()` itself adds it too.
  std::uint64_t base_offset() const noexcept { return base_offset_; }
  // Whether this buffer is a view cut from an Arena: it owns no allocation, only a hold on the arena that does.
  bool is_view() const noexcept { return hold_ != nullptr; }

  // Frees the buffer now (the destructor does it otherwise). A view lets go of its hold on the arena instead: the allocation goes when the arena
  // object and every view cut from it have.
  Status free();

 private:
  friend class Context;
  friend class Arena;
  Buffer(std::shared_ptr<detail::ContextState> owner, zethus_buffer handle, std::uint64_t size)
      : owner_(std::move(owner)), handle_(handle), size_(size) {}
  Buffer(std::shared_ptr<detail::ContextState> owner, zethus_buffer handle, std::uint64_t size, std::uint64_t offset, std::shared_ptr<const void> hold)
      : owner_(std::move(owner)), handle_(handle), size_(size), base_offset_(offset), hold_(std::move(hold)) {}
  std::shared_ptr<detail::ContextState> owner_;
  zethus_buffer handle_{0};
  std::uint64_t size_{0};
  std::uint64_t base_offset_{0};
  std::shared_ptr<const void> hold_;  // a view's hold on the arena that owns the allocation; null for a buffer that is an allocation of its own
};

// One device allocation, cut into buffers (Z-315). The resident bank keeps a block's worth of standby buffers, a hundred and thirty-eight allocations
// each on the 22B model, and every one of them is a free inside a cancel's 250 ms; carved from an arena they are views, the free is one, and a view is
// a Buffer like any other to the code that holds it (it is swapped, uploaded to and named in operations as one), so nothing that uses a buffer has
// to know.
//
// The arena object is a handle on shared state: copies of it do not exist, but every view cut from it holds the state, so the allocation outlives the
// arena object for as long as a view does (a view swapped into a layer by a kept activation is such a hold) and goes with the last of them. A view's
// bytes are its own range [offset, offset + size) of the allocation: the arena's caller keeps the ranges it carves disjoint, and the Context
// refuses a transfer that would leave a view's range (a plugin sees only the allocation, and would take the neighbour's bytes for the view's).
class Arena {
 public:
  Arena(Arena&&) noexcept = default;
  Arena& operator=(Arena&&) noexcept = default;
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // One allocation of `size_bytes` on `ctx` (the plugin's refusal comes back as it is: Errc::OutOfMemory for want of memory).
  static Result<Arena> create(Context& ctx, std::uint64_t size_bytes);

  // The allocation's size. 0 for an arena that was moved from.
  std::uint64_t size_bytes() const noexcept;

  // A view of `bytes` bytes at `offset_bytes`; Errc::InvalidArgument for an empty view or one that leaves the allocation. Does not check that the
  // range is free of another view: the caller's placement does.
  Result<Buffer> carve(std::uint64_t offset_bytes, std::uint64_t bytes) const;

 private:
  struct State {
    Buffer buffer;
  };
  explicit Arena(std::shared_ptr<State> state) : state_(std::move(state)) {}
  std::shared_ptr<State> state_;
};

// A diagnostic, not a setting (like ZETHUS_SHARED_ALLOWANCE_MB): with ZETHUS_OP_PROFILE=<file> in the environment, every GEMM, operation, upload and
// download this layer submits is followed by a synchronize, and its wall time is added to a table keyed by what it was (a GEMM's shape and types,
// an operation's kind and extents, a transfer's direction). The queue is drained after every call, so each entry is that call's own device time plus
// one launch and one synchronize (tens of microseconds), which makes the sum of a step longer than an unprofiled step and the large entries
// trustworthy. Off (the variable unset or empty), nothing is measured and the layer behaves exactly as before.
bool op_profile_enabled() noexcept;
void op_profile_reset();  // drops what was measured so far
void op_profile_flush();  // writes the table so far, slowest first, to the file named by the variable (rewritten whole)
// A caller's own span (host work between the layer's calls), added to the same table under `key`: the
// profile above only sees the calls it wraps, so a step's host side is invisible without this.
void op_profile_add(const std::string& key, double seconds, std::uint64_t bytes = 0);

// What the layer has submitted since the last op_use_take(): the calls and the bytes of every kind of work, counted at the
// submit. Unlike the profile this is no diagnostic - nothing is timed, nothing is synchronized, the queue is not touched - so a
// caller can leave it armed for a whole job and read, per stage, what that stage's own calls ran (a receipt that names the
// kernels a stage used instead of stamping it "native"). One ledger for the process: a caller that wants it arms it, takes it
// between its stages and disarms it when it is done; while nobody is armed the submits cost one load and a branch.
struct OpUse {
  std::uint64_t gemm{0};
  std::uint64_t upload_calls{0}, upload_bytes{0};
  std::uint64_t upload_async_calls{0}, upload_async_bytes{0};
  std::uint64_t download_calls{0}, download_bytes{0};
  std::uint64_t weight_decode_calls{0};  // the plugin's packed-weight decoders (W4A8, NVFP4)
  std::array<std::uint64_t, 64> ops{};   // by operation kind (zethus_op_desc::kind)
  void add(const OpUse& other) noexcept;
};
void op_use_arm(bool armed) noexcept;  // arming also drops whatever was counted before; disarming leaves the counts alone
OpUse op_use_take() noexcept;          // the counts so far, then zeroed; all zero while the ledger is not armed
const char* op_kind_name(unsigned kind) noexcept;  // the operation kind's name, spelled as the op profile spells it

// A second diagnostic, for the time the device spends with nothing queued (the profile above cannot show it: it synchronizes after every call): with
// ZETHUS_STEP_TRACE=<file> in the environment, the host layers record when they pass the named points of a model step (a step's begin and end, each
// block's begin, run, drain, and the VSA chunks' scores, selection and tables), one line "microseconds since the process began, point, a, b" each.
// The queue is not touched, so the marks sit where an unprofiled step is: the gap between the point where the host drained the device and the point
// where it queued the next kernel is time the card had nothing to do. Off (the variable unset or empty), a mark is one call and one branch.
bool trace_enabled() noexcept;
void trace_mark(const char* what, std::uint32_t a = 0, std::uint32_t b = 0);  // `what` is a string literal: only the pointer is kept
void trace_flush();  // appends the marks so far to the file and drops them (the file is emptied when the process first reads the variable)

}  // namespace zethus::host
