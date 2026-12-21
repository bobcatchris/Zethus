#include "zethus/backend/adapter.hpp"

#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "zethus/backend/handle_table.hpp"
#include "zethus/runtime/checked.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::backend {
namespace {

static_assert(sizeof(void*) == 8, "a context handle travels as a pointer-sized value");

Error invalid(std::string message) { return make_error(Errc::InvalidArgument, std::move(message)); }

struct BufferRecord {
  void* ptr{nullptr};
  std::uint64_t size{0};
  // ABI 1.10 bookkeeping, for the ordering rules of uploads that overlap the compute (backend.h).
  bool upload_pending{false};  // the destination of a buffer_upload_async no fence has covered yet
  std::uint64_t last_use{0};   // ContextBox::sequence of the last gemm_run, op_run or buffer_upload that used it
};

// Everything one context owns. Buffers are tracked here so destroying the context frees them and so
// every access can be checked against the real allocation size. `serial` tags the buffer handles of
// this context: no two live contexts share one, so a buffer handle from another context is rejected.
struct ContextBox {
  explicit ContextBox(std::uint16_t serial_number) : serial(serial_number), buffers(serial_number) {}
  std::uint16_t serial;
  std::unique_ptr<DeviceContext> device;
  HandleTable<BufferRecord> buffers;

  // ABI 1.10. `sequence` numbers the work queued on the compute stream (every successful gemm_run, op_run and buffer_upload);
  // `completed` is the highest number known to have finished (a context_synchronize or buffer_download returned since); a mark
  // remembers the sequence it was taken at. A buffer is safe to overwrite from the copy stream when its last use is at most the
  // mark's sequence, or at most `completed`.
  static constexpr std::size_t kMarkMemory = 64;
  std::uint64_t sequence{0};
  std::uint64_t completed{0};
  std::uint64_t last_mark{0};
  std::deque<std::pair<std::uint64_t, std::uint64_t>> marks;  // (token, sequence), oldest first
  std::vector<zethus_buffer> pending;                         // the buffers with upload_pending
  bool async_in_flight{false};                                // a copy may still run (cleared when a synchronize or download returned)

  // ABI 1.16. What the host's own buffer calls have put on this context, so a plugin that counts the device memory it holds is held to it: it
  // holds at least these bytes and has made at least these allocations and releases (it may hold more of its own).
  std::uint64_t buffers_allocated{0};
  std::uint64_t buffers_freed{0};
  std::uint64_t buffer_bytes_live{0};

  // What the host's own copy calls on this context made: the calls that succeeded and were not the zero-byte one (which asks the device for
  // nothing), and their bytes. A plugin that counts its copies is held to it (dispatch_copy_stats): it reports at least these.
  std::uint64_t uploads{0};
  std::uint64_t upload_bytes{0};
  std::uint64_t uploads_async{0};
  std::uint64_t upload_async_bytes{0};
  std::uint64_t downloads{0};
  std::uint64_t download_bytes{0};
};

struct State {
  std::mutex mutex;  // guards everything below; a context itself is single threaded by contract
  Backend* backend{nullptr};
  bool table_ready{false};
  zethus_backend_api api{};
  HandleTable<std::shared_ptr<ContextBox>> contexts;
  std::set<std::uint16_t> live_serials;
  std::uint32_t serial_counter{0};
};

// Leaked on purpose: a static destructor that ran vendor teardown at library unload (the vendor runtime
// may already be gone) is a crash at process exit, and the host destroys its contexts explicitly. The host
// never unloads a plugin library (Plugin::load pins it), so this state is never orphaned: it stays
// reachable from the mapped library and a second load of the same file reuses it.
State& state() {
  static State* instance = new State;
  return *instance;
}

Backend& backend() { return *state().backend; }

zethus_context* to_context_ptr(std::uint64_t handle) noexcept {
  return reinterpret_cast<zethus_context*>(static_cast<std::uintptr_t>(handle));
}
std::uint64_t to_context_handle(const zethus_context* ctx) noexcept {
  return static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(ctx));
}

template <class T>
Status check_out_struct(const T* out, const char* what) {
  if (out == nullptr) return invalid(strf("%s: the output pointer is null", what));
  if (out->struct_size < sizeof(T)) {
    return invalid(strf("%s: struct_size %u is smaller than the 1.0 layout (%zu bytes)", what,
                        static_cast<unsigned>(out->struct_size), sizeof(T)));
  }
  return {};
}

Result<std::shared_ptr<ContextBox>> lookup_context(const zethus_context* ctx) {
  State& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  auto* slot = st.contexts.find(to_context_handle(ctx));
  if (slot == nullptr) {
    return make_error(Errc::InvalidHandle, ctx == nullptr
                                               ? "the context handle is null"
                                               : "the context handle is stale, already destroyed, or not from this backend");
  }
  return *slot;
}

Result<BufferRecord*> lookup_buffer(ContextBox& box, zethus_buffer handle, const char* role) {
  BufferRecord* rec = box.buffers.find(handle);
  if (rec == nullptr) {
    return make_error(Errc::InvalidHandle,
                      strf("%s: the buffer handle is zero, stale, freed, or belongs to another context", role));
  }
  return rec;
}

// ------------------------------------------------------------------------------- implementation choice

struct Selection {
  GemmRunner* runner{nullptr};
  std::uint32_t index{0};
};

Result<Selection> select_runner(const GemmProblem& problem) {
  const auto runners = backend().gemm_runners();
  if (!problem.implementation.empty()) {
    for (std::size_t i = 0; i < runners.size(); ++i) {
      if (runners[i]->info().name != problem.implementation) continue;
      Status supported = runners[i]->supports(problem);
      // The caller named it: if it cannot run this, that is the answer. No other implementation is tried.
      if (!supported.ok()) return std::move(supported).take_error();
      return Selection{runners[i], static_cast<std::uint32_t>(i)};
    }
    std::string names;
    for (const GemmRunner* r : runners) {
      if (!names.empty()) names += ", ";
      names += r->info().name;
    }
    return make_error(Errc::NotFound, strf("no GEMM implementation named '%s' (this backend has: %s)",
                                           problem.implementation.c_str(), names.c_str()));
  }
  std::string reasons;
  for (std::size_t i = 0; i < runners.size(); ++i) {
    Status supported = runners[i]->supports(problem);
    if (supported.ok()) return Selection{runners[i], static_cast<std::uint32_t>(i)};
    reasons += "; ";
    reasons += supported.error().message;
  }
  return make_error(Errc::Unsupported, strf("no GEMM implementation supports %s%s", describe_problem(problem).c_str(),
                                            reasons.c_str()));
}

struct ResolvedGemm {
  GemmProblem problem;
  GemmExtents extents;
  Selection selection;
};

Result<ResolvedGemm> resolve_gemm(const zethus_gemm_desc* desc) {
  auto problem = validate_gemm_desc(desc);
  if (!problem) return std::move(problem).take_error();
  auto extents = gemm_extents(problem.value());
  if (!extents) return std::move(extents).take_error();
  auto selection = select_runner(problem.value());
  if (!selection) return std::move(selection).take_error();
  return ResolvedGemm{std::move(problem).value(), extents.value(), selection.value()};
}

struct ResolvedOperand {
  void* ptr{nullptr};
  zethus_buffer buffer{0};
  std::uint64_t begin{0};
  std::uint64_t end{0};
  BufferRecord* record{nullptr};  // valid until the buffer table next changes (the call that resolved it does not change it)
  const char* name{""};           // the operand's role in the call, for messages
};

// `what` names the entry point in messages ("gemm", "op").
Result<ResolvedOperand> resolve_operand(ContextBox& box, const zethus_buffer_ref* ref, const char* what, const char* name,
                                        const Extent& extent, DType type) {
  if (ref == nullptr) return invalid(strf("%s: the buffer reference for %s is null", what, name));
  auto rec = lookup_buffer(box, ref->buffer, name);
  if (!rec) return std::move(rec).take_error();
  const std::uint64_t elem = static_cast<std::uint64_t>(dtype_size(type));
  if (ref->offset_bytes % elem != 0) {
    return invalid(strf("%s: the offset %llu of %s is not a multiple of its %s element size (%llu)", what,
                        static_cast<unsigned long long>(ref->offset_bytes), name, dtype_name(type),
                        static_cast<unsigned long long>(elem)));
  }
  if (!checked::range_within(ref->offset_bytes, extent.bytes, rec.value()->size)) {
    return invalid(strf("%s: %s needs bytes [%llu, +%llu) but its buffer holds %llu", what, name,
                        static_cast<unsigned long long>(ref->offset_bytes), static_cast<unsigned long long>(extent.bytes),
                        static_cast<unsigned long long>(rec.value()->size)));
  }
  ResolvedOperand out;
  out.ptr = static_cast<char*>(rec.value()->ptr) + ref->offset_bytes;
  out.buffer = ref->buffer;
  out.begin = ref->offset_bytes;
  out.end = ref->offset_bytes + extent.bytes;  // cannot overflow: range_within held
  out.record = rec.value();
  out.name = name;
  return out;
}

// ----------------------------------------------------------------- ABI 1.10: uploads that overlap the compute

// The use-after-upload rule: a buffer whose async copy no fence has covered is not touched by queued work, a download or a
// synchronous upload.
Status check_not_pending(const BufferRecord& rec, const char* entry_point, const char* role) {
  if (!rec.upload_pending) return {};
  return invalid(strf("%s: %s is the destination of a buffer_upload_async that no context_fence_uploads or context_synchronize has "
                      "covered yet; fence the uploads before the buffer is used",
                      entry_point, role));
}

// Queued work (a gemm, an op, a synchronous upload) used these buffers: the next number of the compute stream.
void note_use(ContextBox& box, BufferRecord* const* records, std::size_t count) {
  ++box.sequence;
  for (std::size_t i = 0; i < count; ++i) records[i]->last_use = box.sequence;
}

// Everything known to have finished: the fence rule holds for every buffer, and no copy is in flight.
void note_all_finished(ContextBox& box) {
  box.completed = box.sequence;
  box.async_in_flight = false;
  for (zethus_buffer handle : box.pending) {
    if (BufferRecord* rec = box.buffers.find(handle)) rec->upload_pending = false;
  }
  box.pending.clear();
}

// A copy of the context's may still run: wait for it before the memory it writes can go.
Status drain_copies(ContextBox& box) {
  if (!box.async_in_flight) return {};
  Status s = box.device->synchronize();
  if (s.ok()) note_all_finished(box);
  return s;
}

bool overlaps(const ResolvedOperand& x, const ResolvedOperand& y) noexcept {
  return x.buffer == y.buffer && x.begin < y.end && y.begin < x.end;
}

// --------------------------------------------------------------------------------- C entry points

zethus_status c_describe(zethus_backend_description* out, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (Status s = check_out_struct(out, "describe"); !s.ok()) return s;
    const BackendInfo info = backend().describe();
    zethus_backend_description d{};
    d.struct_size = out->struct_size;  // the caller's size stays the caller's
    d.flags = info.device ? static_cast<std::uint32_t>(ZETHUS_BACKEND_FLAG_DEVICE) : 0u;
    if (backend().counts_device_memory()) d.flags |= static_cast<std::uint32_t>(ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS);
    copy_text(d.name, info.name);
    copy_text(d.vendor, info.vendor);
    copy_text(d.version, info.version);
    copy_text(d.build_libraries, info.build_libraries);
    std::memcpy(out, &d, sizeof d);
    return {};
  });
}

zethus_status c_gemm_implementation_count(std::uint32_t* out_count, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (out_count == nullptr) return invalid("gemm_implementation_count: the output pointer is null");
    *out_count = static_cast<std::uint32_t>(backend().gemm_runners().size());
    return {};
  });
}

zethus_status c_gemm_implementation_info(std::uint32_t index, zethus_gemm_impl_info* out, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (Status s = check_out_struct(out, "gemm_implementation_info"); !s.ok()) return s;
    const auto runners = backend().gemm_runners();
    if (index >= runners.size()) {
      return invalid(strf("gemm_implementation_info: index %u is out of range (the backend has %zu implementations)",
                          static_cast<unsigned>(index), runners.size()));
    }
    const GemmImplInfo& info = runners[index]->info();
    zethus_gemm_impl_info d{};
    d.struct_size = out->struct_size;
    d.flags = info.strided_batch ? static_cast<std::uint32_t>(ZETHUS_GEMM_IMPL_FLAG_STRIDED_BATCH) : 0u;
    copy_text(d.name, info.name);
    copy_text(d.library, info.library);
    d.combo_count = static_cast<std::uint32_t>(info.combos.size());
    for (std::size_t i = 0; i < info.combos.size(); ++i) {
      d.combos[i].a_type = static_cast<zethus_dtype>(info.combos[i].a);
      d.combos[i].b_type = static_cast<zethus_dtype>(info.combos[i].b);
      d.combos[i].c_type = static_cast<zethus_dtype>(info.combos[i].c);
      d.combos[i].compute_type = static_cast<zethus_dtype>(info.combos[i].compute);
    }
    std::memcpy(out, &d, sizeof d);
    return {};
  });
}

zethus_status c_gemm_check(const zethus_gemm_desc* desc, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto resolved = resolve_gemm(desc);
    if (!resolved) return std::move(resolved).take_error();
    return {};
  });
}

zethus_status c_context_create(const zethus_context_options* options, zethus_context** out, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (out == nullptr) return invalid("context_create: the output pointer is null");
    *out = nullptr;
    ContextOptions opts;
    if (options != nullptr) {
      if (options->struct_size < sizeof(zethus_context_options)) {
        return invalid(strf("context_create: options struct_size %u is smaller than the 1.0 layout (%zu bytes)",
                            static_cast<unsigned>(options->struct_size), sizeof(zethus_context_options)));
      }
      if (options->flags != 0) return invalid("context_create: option flags are reserved and must be 0");
      if (options->device_ordinal < 0) {
        return invalid(strf("context_create: device_ordinal %d is negative", static_cast<int>(options->device_ordinal)));
      }
      opts.device_ordinal = options->device_ordinal;
    }
    auto device = backend().create_context(opts);
    if (!device) return std::move(device).take_error();
    State& st = state();
    std::lock_guard<std::mutex> lock(st.mutex);
    std::uint16_t serial = 0;
    for (std::uint32_t attempt = 0; attempt < 0xffffu && serial == 0; ++attempt) {
      st.serial_counter = st.serial_counter % 0xffffu + 1u;  // 1 .. 65535
      const auto candidate = static_cast<std::uint16_t>(st.serial_counter);
      if (st.live_serials.count(candidate) == 0) serial = candidate;
    }
    if (serial == 0) return make_error(Errc::OutOfMemory, "context_create: 65535 contexts are already alive");
    auto box = std::make_shared<ContextBox>(serial);
    box->device = std::move(device).value();
    auto handle = st.contexts.insert(std::move(box));
    if (!handle) return std::move(handle).take_error();
    st.live_serials.insert(serial);
    *out = to_context_ptr(handle.value());
    return {};
  });
}

zethus_status c_context_destroy(zethus_context* ctx, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    std::shared_ptr<ContextBox> box;
    {
      State& st = state();
      std::lock_guard<std::mutex> lock(st.mutex);
      auto taken = st.contexts.erase(to_context_handle(ctx));
      if (!taken.has_value()) {
        return make_error(Errc::InvalidHandle, ctx == nullptr ? "the context handle is null"
                                                              : "the context handle is stale or already destroyed");
      }
      box = std::move(*taken);
      st.live_serials.erase(box->serial);
    }
    // The ABI frees whatever the caller left allocated. Keep going after a failure so nothing leaks, and
    // report the first one. A copy still running on the copy stream (ABI 1.10) finishes before its memory goes.
    Status first_failure = drain_copies(*box);
    for (auto& entry : box->buffers.drain()) {
      Status released = box->device->release(entry.second.ptr);
      if (!released.ok() && first_failure.ok()) first_failure = std::move(released);
    }
    box.reset();
    return first_failure;
  });
}

zethus_status c_context_info(zethus_context* ctx, zethus_context_info* out, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (Status s = check_out_struct(out, "context_info"); !s.ok()) return s;
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    auto info = box.value()->device->info();
    if (!info) return std::move(info).take_error();
    zethus_context_info d{};
    d.struct_size = out->struct_size;
    copy_text(d.device_name, info->device_name);
    copy_text(d.architecture, info->architecture);
    d.total_memory_bytes = info->total_memory_bytes;
    d.free_memory_bytes = info->free_memory_bytes;
    copy_text(d.runtime_version, info->runtime_version);
    copy_text(d.library_versions, info->library_versions);
    std::memcpy(out, &d, sizeof d);
    return {};
  });
}

zethus_status c_context_synchronize(zethus_context* ctx, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    Status s = box.value()->device->synchronize();
    if (s.ok()) note_all_finished(*box.value());
    return s;
  });
}

zethus_status c_buffer_alloc(zethus_context* ctx, std::uint64_t size_bytes, zethus_buffer* out, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (out == nullptr) return invalid("buffer_alloc: the output pointer is null");
    *out = 0;
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    if (size_bytes == 0) return invalid("buffer_alloc: a zero-sized buffer is rejected");
    auto ptr = box.value()->device->allocate(size_bytes);
    if (!ptr) return std::move(ptr).take_error();
    auto handle = box.value()->buffers.insert(BufferRecord{ptr.value(), size_bytes});
    if (!handle) {
      Status ignored = box.value()->device->release(ptr.value());  // best effort: the insert failure is the news
      (void)ignored;
      return std::move(handle).take_error();
    }
    ++box.value()->buffers_allocated;
    box.value()->buffer_bytes_live += size_bytes;
    *out = handle.value();
    return {};
  });
}

zethus_status c_buffer_free(zethus_context* ctx, zethus_buffer buffer, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    // A buffer an async copy may still be writing is not freed under the copy (ABI 1.10): the validation comes first, so a bad handle is
    // reported as one, then the copies finish, then the memory goes.
    if (box.value()->buffers.find(buffer) == nullptr) {
      return make_error(Errc::InvalidHandle, "buffer_free: the buffer handle is zero, stale, already freed, or from another context");
    }
    if (Status drained = drain_copies(*box.value()); !drained.ok()) return drained;
    auto taken = box.value()->buffers.erase(buffer);
    if (!taken.has_value()) {
      return make_error(Errc::InvalidHandle, "buffer_free: the buffer handle is zero, stale, already freed, or from another context");
    }
    // The handle is dead whatever the release says, so the bytes the host holds are given back; the release counts only when it succeeded.
    box.value()->buffer_bytes_live -= taken->size;
    Status released = box.value()->device->release(taken->ptr);
    if (released.ok()) ++box.value()->buffers_freed;
    return released;
  });
}

zethus_status c_buffer_upload(zethus_context* ctx, zethus_buffer dst, std::uint64_t dst_offset_bytes, const void* src,
                              std::uint64_t size_bytes, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    auto rec = lookup_buffer(*box.value(), dst, "buffer_upload");
    if (!rec) return std::move(rec).take_error();
    if (!checked::range_within(dst_offset_bytes, size_bytes, rec.value()->size)) {
      return invalid(strf("buffer_upload: bytes [%llu, +%llu) are outside the buffer (%llu bytes)",
                          static_cast<unsigned long long>(dst_offset_bytes), static_cast<unsigned long long>(size_bytes),
                          static_cast<unsigned long long>(rec.value()->size)));
    }
    if (size_bytes == 0) return {};
    if (src == nullptr) return invalid("buffer_upload: the host source pointer is null");
    if (Status pending = check_not_pending(*rec.value(), "buffer_upload", "the destination"); !pending.ok()) return pending;
    if (Status s = box.value()->device->upload(static_cast<char*>(rec.value()->ptr) + dst_offset_bytes, src, size_bytes); !s.ok()) {
      return s;
    }
    ++box.value()->uploads;
    box.value()->upload_bytes += size_bytes;
    BufferRecord* used = rec.value();
    note_use(*box.value(), &used, 1);
    return {};
  });
}

zethus_status c_buffer_download(zethus_context* ctx, zethus_buffer src, std::uint64_t src_offset_bytes, void* dst,
                                std::uint64_t size_bytes, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    auto rec = lookup_buffer(*box.value(), src, "buffer_download");
    if (!rec) return std::move(rec).take_error();
    if (!checked::range_within(src_offset_bytes, size_bytes, rec.value()->size)) {
      return invalid(strf("buffer_download: bytes [%llu, +%llu) are outside the buffer (%llu bytes)",
                          static_cast<unsigned long long>(src_offset_bytes), static_cast<unsigned long long>(size_bytes),
                          static_cast<unsigned long long>(rec.value()->size)));
    }
    if (Status pending = check_not_pending(*rec.value(), "buffer_download", "the source"); !pending.ok()) return pending;
    if (size_bytes == 0) {
      // Still a synchronisation point, as the ABI promises for every download.
      Status s = box.value()->device->synchronize();
      if (s.ok()) note_all_finished(*box.value());
      return s;
    }
    if (dst == nullptr) return invalid("buffer_download: the host destination pointer is null");
    Status s = box.value()->device->download(dst, static_cast<const char*>(rec.value()->ptr) + src_offset_bytes, size_bytes);
    // A download returns after all the work queued before it, and (ABI 1.10) after the copy stream.
    if (s.ok()) {
      note_all_finished(*box.value());
      ++box.value()->downloads;
      box.value()->download_bytes += size_bytes;
    }
    return s;
  });
}

zethus_status c_gemm_run(zethus_context* ctx, const zethus_gemm_desc* desc, const zethus_buffer_ref* a,
                         const zethus_buffer_ref* b, const zethus_buffer_ref* c, zethus_gemm_report* report,
                         zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    if (report != nullptr) {
      if (Status s = check_out_struct(report, "gemm_run report"); !s.ok()) return s;
    }
    auto resolved = resolve_gemm(desc);
    if (!resolved) return std::move(resolved).take_error();
    const ResolvedGemm& g = resolved.value();

    auto op_a = resolve_operand(*box.value(), a, "gemm", "A", g.extents.a, g.problem.a_type);
    if (!op_a) return std::move(op_a).take_error();
    auto op_b = resolve_operand(*box.value(), b, "gemm", "B", g.extents.b, g.problem.b_type);
    if (!op_b) return std::move(op_b).take_error();
    auto op_c = resolve_operand(*box.value(), c, "gemm", "C", g.extents.c, g.problem.c_type);
    if (!op_c) return std::move(op_c).take_error();
    if (overlaps(op_c.value(), op_a.value())) return invalid("gemm: C overlaps A; in-place products are not supported");
    if (overlaps(op_c.value(), op_b.value())) return invalid("gemm: C overlaps B; in-place products are not supported");

    BufferRecord* used[3] = {op_a.value().record, op_b.value().record, op_c.value().record};
    const char* const roles[3] = {"A", "B", "C"};
    for (int i = 0; i < 3; ++i) {
      if (Status pending = check_not_pending(*used[i], "gemm_run", roles[i]); !pending.ok()) return pending;
    }

    GemmOperands operands;
    operands.a = op_a.value().ptr;
    operands.b = op_b.value().ptr;
    operands.c = op_c.value().ptr;
    if (Status ran = g.selection.runner->run(*box.value()->device, g.problem, operands); !ran.ok()) return ran;
    note_use(*box.value(), used, 3);

    if (report != nullptr) {
      zethus_gemm_report r{};
      r.struct_size = report->struct_size;
      r.implementation_index = g.selection.index;
      copy_text(r.implementation, g.selection.runner->info().name);
      std::memcpy(report, &r, sizeof r);
    }
    return {};
  });
}

// Everything op_check and op_run decide without a buffer: the descriptor is well formed and this backend can
// run it.
struct ResolvedOp {
  OpProblem problem;
  std::vector<OpBuffer> buffers;  // in call order
  OpRunner* runner{nullptr};
};

Result<ResolvedOp> resolve_op(const zethus_op_desc* desc) {
  auto problem = validate_op_desc(desc);
  if (!problem) return std::move(problem).take_error();
  // The extents are part of the descriptor: one that cannot be sized is malformed, whatever the backend is.
  auto layout = op_buffers(problem.value());
  if (!layout) return std::move(layout).take_error();
  OpRunner* runner = backend().op_runner();
  if (runner == nullptr) {
    return make_error(Errc::Unsupported, strf("this backend implements no operations (%s)", describe_op(problem.value()).c_str()));
  }
  if (Status supported = runner->supports(problem.value()); !supported.ok()) return std::move(supported).take_error();
  return ResolvedOp{std::move(problem).value(), std::move(layout).value(), runner};
}

zethus_status c_op_check(const zethus_op_desc* desc, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto resolved = resolve_op(desc);
    if (!resolved) return std::move(resolved).take_error();
    return {};
  });
}

zethus_status c_op_run(zethus_context* ctx, const zethus_op_desc* desc, const zethus_buffer_ref* buffers,
                       std::uint32_t buffer_count, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    auto resolved = resolve_op(desc);
    if (!resolved) return std::move(resolved).take_error();
    const OpProblem& problem = resolved.value().problem;
    const std::vector<OpBuffer>& specs = resolved.value().buffers;
    if (buffer_count != specs.size()) {
      std::string names;
      for (const OpBuffer& spec : specs) {
        if (!names.empty()) names += ", ";
        names += spec.name;
      }
      return invalid(strf("op: %s takes %zu buffers (%s) but %u were passed", describe_op(problem).c_str(), specs.size(),
                          names.c_str(), static_cast<unsigned>(buffer_count)));
    }
    if (buffers == nullptr) return invalid("op: the buffer list is null");

    std::vector<ResolvedOperand> operands;
    operands.reserve(specs.size());
    OpOperands raw;
    raw.count = specs.size();
    for (std::size_t i = 0; i < specs.size(); ++i) {
      auto operand = resolve_operand(*box.value(), &buffers[i], "op", specs[i].name, Extent{specs[i].elements, specs[i].bytes},
                                     specs[i].type);
      if (!operand) return std::move(operand).take_error();
      raw.ptr[i] = operand.value().ptr;
      operands.push_back(operand.value());
    }
    // A written buffer overlaps nothing, except the one operand the operation lets it be the same range as.
    for (std::size_t i = 0; i < specs.size(); ++i) {
      for (std::size_t j = i + 1; j < specs.size(); ++j) {
        if (!specs[i].written && !specs[j].written) continue;
        if (!overlaps(operands[i], operands[j])) continue;
        const bool alias_allowed = (specs[i].in_place_with == static_cast<int>(j) || specs[j].in_place_with == static_cast<int>(i));
        const bool same_range = operands[i].buffer == operands[j].buffer && operands[i].begin == operands[j].begin &&
                                operands[i].end == operands[j].end;
        if (alias_allowed && same_range) continue;
        if (alias_allowed) {
          return invalid(strf("op: %s: %s and %s overlap without being the same range; in place means the same buffer at the same offset",
                              op_kind_name(problem.kind), specs[i].name, specs[j].name));
        }
        return invalid(strf("op: %s: %s overlaps %s, which this operation does not allow", op_kind_name(problem.kind),
                            specs[i].name, specs[j].name));
      }
    }
    std::vector<BufferRecord*> used;
    used.reserve(operands.size());
    for (const ResolvedOperand& operand : operands) {
      if (Status pending = check_not_pending(*operand.record, "op_run", operand.name); !pending.ok()) return pending;
      used.push_back(operand.record);
    }
    if (Status ran = resolved.value().runner->run(*box.value()->device, problem, raw); !ran.ok()) return ran;
    note_use(*box.value(), used.data(), used.size());
    return {};
  });
}

// ABI 1.10. The three entry points are described in the block above the function table in backend.h.

zethus_status c_context_mark(zethus_context* ctx, std::uint64_t* out_mark, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (out_mark == nullptr) return invalid("context_mark: the output pointer is null");
    *out_mark = 0;
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    ContextBox& b = *box.value();
    const std::uint64_t token = b.last_mark + 1;
    if (Status s = b.device->mark(token); !s.ok()) return s;
    b.last_mark = token;
    b.marks.emplace_back(token, b.sequence);
    while (b.marks.size() > ContextBox::kMarkMemory) b.marks.pop_front();
    *out_mark = token;
    return {};
  });
}

zethus_status c_buffer_upload_async(zethus_context* ctx, zethus_buffer dst, std::uint64_t dst_offset_bytes, const void* src,
                                    std::uint64_t size_bytes, std::uint64_t after_mark, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    ContextBox& b = *box.value();
    auto rec = lookup_buffer(b, dst, "buffer_upload_async");
    if (!rec) return std::move(rec).take_error();
    if (!checked::range_within(dst_offset_bytes, size_bytes, rec.value()->size)) {
      return invalid(strf("buffer_upload_async: bytes [%llu, +%llu) are outside the buffer (%llu bytes)",
                          static_cast<unsigned long long>(dst_offset_bytes), static_cast<unsigned long long>(size_bytes),
                          static_cast<unsigned long long>(rec.value()->size)));
    }
    // The mark: a token this context never returned is a bug of the caller's; one it has forgotten is honoured by the device (it may wait for
    // more than asked) but earns no credit in the overwrite rule below.
    std::uint64_t covered = b.completed;
    if (after_mark != 0) {
      if (after_mark > b.last_mark) {
        return invalid(strf("buffer_upload_async: after_mark %llu was never returned by this context (the last was %llu)",
                            static_cast<unsigned long long>(after_mark), static_cast<unsigned long long>(b.last_mark)));
      }
      for (const auto& entry : b.marks) {
        if (entry.first == after_mark) {
          if (entry.second > covered) covered = entry.second;
          break;
        }
      }
    }
    if (rec.value()->last_use > covered) {
      return invalid(strf("buffer_upload_async: work queued after %s uses this buffer, and the copy could overtake it; take the mark after "
                          "the work that reads the buffer (context_mark) and pass it as after_mark, or synchronize first",
                          after_mark == 0 ? "the last synchronization" : "the mark"));
    }
    if (size_bytes == 0) return {};
    if (src == nullptr) return invalid("buffer_upload_async: the host source pointer is null");
    // Flagged before the device is asked: a copy that fails half way has still queued part of its pieces.
    if (!rec.value()->upload_pending) {
      rec.value()->upload_pending = true;
      b.pending.push_back(dst);
    }
    b.async_in_flight = true;
    if (Status s = b.device->upload_async(static_cast<char*>(rec.value()->ptr) + dst_offset_bytes, src, size_bytes, after_mark); !s.ok()) {
      return s;
    }
    ++b.uploads_async;
    b.upload_async_bytes += size_bytes;
    return {};
  });
}

zethus_status c_context_fence_uploads(zethus_context* ctx, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    ContextBox& b = *box.value();
    if (Status s = b.device->fence_uploads(); !s.ok()) return s;
    for (zethus_buffer handle : b.pending) {
      if (BufferRecord* rec = b.buffers.find(handle)) rec->upload_pending = false;
    }
    b.pending.clear();
    return {};
  });
}

// ABI 1.16. The plugin's own count of the device memory it holds for the context (the rules are in the block above the function table in
// backend.h). The adapter answers for the backend as a whole before it asks the context, holds a counting plugin to what it can see (the host's
// own buffer calls on the context, and the arithmetic of the four numbers), and writes the caller's struct only after all of it has held, so a
// refusal leaves the caller's bytes as they were.
Error counter_contradiction(std::string message) { return make_error(Errc::Internal, "context_memory: " + std::move(message)); }

zethus_status c_graph_begin(zethus_context* ctx, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    return box.value()->device->graph_begin();
  });
}

zethus_status c_graph_end(zethus_context* ctx, uint64_t* out_graph, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (out_graph == nullptr) return invalid("graph_end: the output pointer is null");
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    return box.value()->device->graph_end(out_graph);
  });
}

zethus_status c_graph_play(zethus_context* ctx, uint64_t graph, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    return box.value()->device->graph_play(graph);
  });
}

zethus_status c_graph_destroy(zethus_context* ctx, uint64_t graph, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    return box.value()->device->graph_destroy(graph);
  });
}

zethus_status c_context_memory(zethus_context* ctx, zethus_context_memory* out, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (out == nullptr) return invalid("context_memory: the output pointer is null");
    if (out->struct_size < ZETHUS_CONTEXT_MEMORY_SIZE_1_16) {
      return invalid(strf("context_memory: struct_size %u is smaller than the 1.16 layout (%u bytes)", static_cast<unsigned>(out->struct_size),
                          static_cast<unsigned>(ZETHUS_CONTEXT_MEMORY_SIZE_1_16)));
    }
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    if (!backend().counts_device_memory()) {
      return make_error(Errc::Unsupported, strf("context_memory: the %s backend does not count the device memory it holds",
                                                backend().describe().name.c_str()));
    }
    ContextBox& b = *box.value();
    auto stats = b.device->memory_stats();
    if (!stats) {
      // The flag says every context counts: a context that declines contradicts it, and a refusal that is not the plugin's fault passes through.
      if (stats.error().code == Errc::Unsupported) {
        return counter_contradiction(strf("the backend sets ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS but its context declines (%s)",
                                          stats.error().message.c_str()));
      }
      return std::move(stats).take_error();
    }
    const DeviceMemoryStats& s = stats.value();
    const auto n = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    if (s.peak_bytes < s.live_bytes) {
      return counter_contradiction(strf("the plugin reports a peak of %llu bytes below the %llu it holds now", n(s.peak_bytes), n(s.live_bytes)));
    }
    if (s.frees > s.allocations) {
      return counter_contradiction(strf("the plugin reports %llu releases for %llu allocations", n(s.frees), n(s.allocations)));
    }
    if (s.live_bytes < b.buffer_bytes_live) {
      return counter_contradiction(strf("the plugin reports %llu live bytes, but the buffers the host holds on this context are %llu bytes",
                                        n(s.live_bytes), n(b.buffer_bytes_live)));
    }
    if (s.allocations < b.buffers_allocated || s.frees < b.buffers_freed) {
      return counter_contradiction(strf("the plugin reports %llu allocations and %llu releases, but the host's buffer calls on this context "
                                        "made %llu and %llu", n(s.allocations), n(s.frees), n(b.buffers_allocated), n(b.buffers_freed)));
    }
    out->reserved = 0;
    out->live_bytes = s.live_bytes;
    out->peak_bytes = s.peak_bytes;
    out->allocations = s.allocations;
    out->frees = s.frees;
    return {};
  });
}

Status validate_runners(Backend& b) {
  std::set<std::string> names;
  for (const GemmRunner* runner : b.gemm_runners()) {
    if (runner == nullptr) return make_error(Errc::Internal, "the backend lists a null GEMM runner");
    const GemmImplInfo& info = runner->info();
    const std::size_t name_capacity = sizeof(zethus_gemm_impl_info::name);
    const std::size_t library_capacity = sizeof(zethus_gemm_impl_info::library);
    if (info.name.empty() || info.name.size() >= name_capacity) {
      return make_error(Errc::Internal, strf("GEMM implementation name '%s' is empty or longer than %zu bytes",
                                             info.name.c_str(), name_capacity - 1));
    }
    if (info.library.size() >= library_capacity) {
      return make_error(Errc::Internal, strf("GEMM implementation '%s' names a library longer than %zu bytes",
                                             info.name.c_str(), library_capacity - 1));
    }
    if (!names.insert(info.name).second) {
      return make_error(Errc::Internal, strf("two GEMM implementations are both called '%s'", info.name.c_str()));
    }
    if (info.combos.empty() || info.combos.size() > ZETHUS_GEMM_MAX_COMBOS) {
      return make_error(Errc::Internal, strf("GEMM implementation '%s' lists %zu type combinations (1 to %u allowed)",
                                             info.name.c_str(), info.combos.size(), static_cast<unsigned>(ZETHUS_GEMM_MAX_COMBOS)));
    }
    for (const GemmCombo& combo : info.combos) {
      for (DType t : {combo.a, combo.b, combo.c, combo.compute}) {
        if (dtype_size(t) == 0) {
          return make_error(Errc::Internal, strf("GEMM implementation '%s' lists an invalid dtype", info.name.c_str()));
        }
      }
    }
  }
  return {};
}

}  // namespace

Result<const zethus_backend_api*> make_backend_api(Backend& b) {
  State& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  if (st.backend != nullptr && st.backend != &b) {
    return make_error(Errc::Internal, "this plugin library already serves a different backend object");
  }
  if (st.table_ready) return static_cast<const zethus_backend_api*>(&st.api);
  if (Status valid = validate_runners(b); !valid.ok()) return std::move(valid).take_error();

  zethus_backend_api api{};
  api.struct_size = static_cast<std::uint32_t>(sizeof(zethus_backend_api));
  api.abi_major = ZETHUS_ABI_VERSION_MAJOR;
  api.abi_minor = ZETHUS_ABI_VERSION_MINOR;
  api.describe = &c_describe;
  api.gemm_implementation_count = &c_gemm_implementation_count;
  api.gemm_implementation_info = &c_gemm_implementation_info;
  api.gemm_check = &c_gemm_check;
  api.context_create = &c_context_create;
  api.context_destroy = &c_context_destroy;
  api.context_info = &c_context_info;
  api.context_synchronize = &c_context_synchronize;
  api.buffer_alloc = &c_buffer_alloc;
  api.buffer_free = &c_buffer_free;
  api.buffer_upload = &c_buffer_upload;
  api.buffer_download = &c_buffer_download;
  api.gemm_run = &c_gemm_run;
  api.op_check = &c_op_check;
  api.op_run = &c_op_run;
  api.context_mark = &c_context_mark;
  api.buffer_upload_async = &c_buffer_upload_async;
  api.context_fence_uploads = &c_context_fence_uploads;
  api.context_memory = &c_context_memory;
  api.graph_begin = &c_graph_begin;
  api.graph_end = &c_graph_end;
  api.graph_play = &c_graph_play;
  api.graph_destroy = &c_graph_destroy;
  st.api = api;
  st.backend = &b;
  st.table_ready = true;
  return static_cast<const zethus_backend_api*>(&st.api);
}

Status check_requested_revision(std::uint32_t abi_major, std::uint32_t abi_minor, const zethus_backend_api** out) {
  if (out == nullptr) return make_error(Errc::InvalidArgument, "zethus_backend_get_api: the output pointer is null");
  *out = nullptr;
  if (abi_major != ZETHUS_ABI_VERSION_MAJOR) {
    return make_error(Errc::Version, strf("this plugin implements ABI %u.%u; the host asked for major version %u",
                                          static_cast<unsigned>(ZETHUS_ABI_VERSION_MAJOR),
                                          static_cast<unsigned>(ZETHUS_ABI_VERSION_MINOR), static_cast<unsigned>(abi_major)));
  }
  if (abi_minor > ZETHUS_ABI_VERSION_MINOR) {
    return make_error(Errc::Version, strf("this plugin implements ABI %u.%u; the host needs at least minor version %u",
                                          static_cast<unsigned>(ZETHUS_ABI_VERSION_MAJOR),
                                          static_cast<unsigned>(ZETHUS_ABI_VERSION_MINOR), static_cast<unsigned>(abi_minor)));
  }
  return {};
}

zethus_status dispatch_w4a8_decode(zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
                                   const zethus_buffer_ref* codebook, const zethus_buffer_ref* out,
                                   std::uint32_t out_features, std::uint32_t in_features, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    if (state().backend == nullptr) return make_error(Errc::Internal, "w4a8_decode: backend is not initialized");
    if (out_features == 0 || in_features == 0 || (in_features % 16) != 0) {
      return invalid(strf("w4a8_decode: invalid shape (%u x %u); out_features > 0 and in_features must be a non-zero multiple of 16",
                          static_cast<unsigned>(out_features), static_cast<unsigned>(in_features)));
    }
    const std::uint64_t packed_bytes = static_cast<std::uint64_t>(out_features) * (in_features / 2);
    const std::uint64_t scale_bytes = static_cast<std::uint64_t>(out_features) * (in_features / 16);
    const std::uint64_t out_bytes = static_cast<std::uint64_t>(out_features) * in_features;
    auto op_packed = resolve_operand(*box.value(), packed, "w4a8_decode", "packed", Extent{packed_bytes, packed_bytes}, DType::U8);
    if (!op_packed) return std::move(op_packed).take_error();
    auto op_scales = resolve_operand(*box.value(), scales, "w4a8_decode", "scales", Extent{scale_bytes, scale_bytes}, DType::U8);
    if (!op_scales) return std::move(op_scales).take_error();
    auto op_book = resolve_operand(*box.value(), codebook, "w4a8_decode", "codebook", Extent{16, 64}, DType::F32);
    if (!op_book) return std::move(op_book).take_error();
    auto op_out = resolve_operand(*box.value(), out, "w4a8_decode", "out", Extent{out_bytes, out_bytes}, DType::I8);
    if (!op_out) return std::move(op_out).take_error();
    if (overlaps(op_out.value(), op_packed.value()) || overlaps(op_out.value(), op_scales.value()) ||
        overlaps(op_out.value(), op_book.value())) {
      return invalid("w4a8_decode: output overlaps an input buffer");
    }
    BufferRecord* used[4] = {op_packed.value().record, op_scales.value().record, op_book.value().record, op_out.value().record};
    const char* const roles[4] = {"packed", "scales", "codebook", "out"};
    for (int i = 0; i < 4; ++i) {
      if (Status pending = check_not_pending(*used[i], "w4a8_decode", roles[i]); !pending.ok()) return pending;
    }
    W4a8DecodeOperands operands;
    operands.packed = op_packed.value().ptr;
    operands.scales = op_scales.value().ptr;
    operands.codebook = op_book.value().ptr;
    operands.out = op_out.value().ptr;
    operands.out_features = out_features;
    operands.in_features = in_features;
    if (Status s = backend().w4a8_decode(*box.value()->device, operands); !s.ok()) return s;
    note_use(*box.value(), used, 4);
    return {};
  });
}

zethus_status dispatch_nvfp4_decode(zethus_context* ctx, const zethus_buffer_ref* packed, const zethus_buffer_ref* scales,
                                    float tensor_scale, const zethus_buffer_ref* out,
                                    std::uint32_t out_features, std::uint32_t in_features,
                                    zethus_dtype output_dtype, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    if (state().backend == nullptr) return make_error(Errc::Internal, "nvfp4_decode: backend is not initialized");
    if (out_features == 0 || in_features == 0 || (in_features % 16) != 0) {
      return invalid(strf("nvfp4_decode: invalid shape (%u x %u); out_features > 0 and in_features must be a non-zero multiple of 16",
                          static_cast<unsigned>(out_features), static_cast<unsigned>(in_features)));
    }
    const std::uint64_t packed_bytes = static_cast<std::uint64_t>(out_features) * (in_features / 2);
    const std::uint64_t tile_rows = (static_cast<std::uint64_t>(out_features) + 127u) / 128u;
    const std::uint64_t k_tiles = (static_cast<std::uint64_t>(in_features) + 63u) / 64u;
    const std::uint64_t scale_bytes = tile_rows * k_tiles * 512u;

    DType out_dt = static_cast<DType>(output_dtype);
    std::size_t elem_size = dtype_size(out_dt);
    if (elem_size == 0) return invalid("nvfp4_decode: invalid output dtype");
    const std::uint64_t out_bytes = static_cast<std::uint64_t>(out_features) * in_features * elem_size;

    auto op_packed = resolve_operand(*box.value(), packed, "nvfp4_decode", "packed", Extent{packed_bytes, packed_bytes}, DType::U8);
    if (!op_packed) return std::move(op_packed).take_error();
    auto op_scales = resolve_operand(*box.value(), scales, "nvfp4_decode", "scales", Extent{scale_bytes, scale_bytes}, DType::U8);
    if (!op_scales) return std::move(op_scales).take_error();
    auto op_out = resolve_operand(*box.value(), out, "nvfp4_decode", "out", Extent{out_bytes, out_bytes}, out_dt);
    if (!op_out) return std::move(op_out).take_error();

    if (overlaps(op_out.value(), op_packed.value()) || overlaps(op_out.value(), op_scales.value())) {
      return invalid("nvfp4_decode: output overlaps an input buffer");
    }
    BufferRecord* used[3] = {op_packed.value().record, op_scales.value().record, op_out.value().record};
    const char* const roles[3] = {"packed", "scales", "out"};
    for (int i = 0; i < 3; ++i) {
      if (Status pending = check_not_pending(*used[i], "nvfp4_decode", roles[i]); !pending.ok()) return pending;
    }
    Nvfp4DecodeOperands operands;
    operands.packed = op_packed.value().ptr;
    operands.scales = op_scales.value().ptr;
    operands.tensor_scale = tensor_scale;
    operands.out = op_out.value().ptr;
    operands.out_features = out_features;
    operands.in_features = in_features;
    operands.output_dtype = out_dt;
    if (Status s = backend().nvfp4_decode(*box.value()->device, operands); !s.ok()) return s;
    note_use(*box.value(), used, 3);
    return {};
  });
}

namespace {

Error copy_contradiction(std::string message) { return make_error(Errc::Internal, "copy_stats: " + std::move(message)); }

// a + b, stopping at the largest value rather than round to a small one: the two are counters that have run for the life of a context.
std::uint64_t saturated_add(std::uint64_t a, std::uint64_t b) noexcept {
  const std::uint64_t sum = a + b;
  return sum < a ? ~std::uint64_t{0} : sum;
}

// Into the caller's struct, field by field: a field added to one of the two and not the other does not compile here, and never reads as a zero.
void write_copy_stats(const CopyStats& s, zethus_context_copy_stats* out) noexcept {
  out->reserved = 0;
  out->calls = s.calls;
  out->bytes = s.bytes;
  out->submits = s.submits;
  out->submit_bytes = s.submit_bytes;
  out->sync_uploads = s.sync_uploads;
  out->sync_upload_bytes = s.sync_upload_bytes;
  out->pad_bytes = s.pad_bytes;
  out->graph_copies = s.graph_copies;
  out->graph_plays = s.graph_plays;
  out->downloads = s.downloads;
  out->download_bytes = s.download_bytes;
  out->memcpy_ns = s.memcpy_ns;
  out->ring_wait_ns = s.ring_wait_ns;
  out->ring_waits = s.ring_waits;
  out->sync_ns = s.sync_ns;
  out->syncs = s.syncs;
  out->download_ns = s.download_ns;
  out->sync_upload_ns = s.sync_upload_ns;
  out->mark_enqueue_ns = s.mark_enqueue_ns;
  out->mark_stall_ns = s.mark_stall_ns;
  out->mark_stalls = s.mark_stalls;
  out->dma_ns = s.dma_ns;
  out->dma_slots = s.dma_slots;
  out->dma_dropped = s.dma_dropped;
  out->stall_dropped = s.stall_dropped;
  out->slot_opens = s.slot_opens;
  out->slots_in_flight_peak = s.slots_in_flight_peak;
  out->reserved2 = 0;
}

}  // namespace

// The body of zethus_backend_copy_stats, the side-channel export a host resolves by name (the layout and the rules of the fields are in
// zethus/abi/copy_stats.h). As for context_memory: the adapter answers for the backend as a whole before it asks the context, holds a counting
// plugin to what it can see (the copy calls the host's own calls made on the context, and the arithmetic of the numbers), and writes the caller's
// struct only after all of it has held, so a refusal leaves the caller's bytes as they were. Reading the counters makes no vendor call and
// waits for nothing, so a host may ask between two jobs of a context that lives across them.
zethus_status dispatch_copy_stats(zethus_context* ctx, zethus_context_copy_stats* out, zethus_error* err) noexcept {
  return guarded(err, [&]() -> Status {
    if (out == nullptr) return invalid("copy_stats: the output pointer is null");
    if (out->struct_size < ZETHUS_CONTEXT_COPY_STATS_SIZE_1) {
      return invalid(strf("copy_stats: struct_size %u is smaller than the layout this plugin writes (%u bytes)", static_cast<unsigned>(out->struct_size),
                          static_cast<unsigned>(ZETHUS_CONTEXT_COPY_STATS_SIZE_1)));
    }
    auto box = lookup_context(ctx);
    if (!box) return std::move(box).take_error();
    if (state().backend == nullptr) return make_error(Errc::Internal, "copy_stats: backend is not initialized");
    Result<CopyStats> stats = backend().copy_stats(*box.value()->device);
    if (!stats) return std::move(stats).take_error();
    const CopyStats& s = stats.value();
    const ContextBox& b = *box.value();
    const auto n = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    // Never below what the host's own calls made.
    if (s.calls < b.uploads_async) {
      return copy_contradiction(strf("the plugin reports %llu upload_async calls, but the host's own calls on this context made %llu", n(s.calls),
                                     n(b.uploads_async)));
    }
    if (s.bytes < b.upload_async_bytes) {
      return copy_contradiction(strf("the plugin reports %llu bytes of upload_async, but the host's own calls on this context made %llu", n(s.bytes),
                                     n(b.upload_async_bytes)));
    }
    if (s.sync_uploads < b.uploads || s.sync_upload_bytes < b.upload_bytes) {
      return copy_contradiction(strf("the plugin reports %llu synchronous uploads of %llu bytes, but the host's own calls on this context made %llu of %llu",
                                     n(s.sync_uploads), n(s.sync_upload_bytes), n(b.uploads), n(b.upload_bytes)));
    }
    if (s.downloads < b.downloads || s.download_bytes < b.download_bytes) {
      return copy_contradiction(strf("the plugin reports %llu downloads of %llu bytes, but the host's own calls on this context made %llu of %llu",
                                     n(s.downloads), n(s.download_bytes), n(b.downloads), n(b.download_bytes)));
    }
    // And never fewer submissions than the uploads need: every upload hands the driver at least one copy, directly or in a step graph.
    const std::uint64_t uploads = saturated_add(s.calls, s.sync_uploads);
    const std::uint64_t handed = saturated_add(s.submits, s.graph_copies);
    if (handed < uploads) {
      return copy_contradiction(strf("the plugin reports %llu submissions and %llu copies recorded into step graphs for %llu successful uploads: every upload "
                                     "hands the driver at least one copy",
                                     n(s.submits), n(s.graph_copies), n(uploads)));
    }
    write_copy_stats(s, out);
    return {};
  });
}

}  // namespace zethus::backend

