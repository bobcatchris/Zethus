#include "zethus/core/backend_host.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "zethus/runtime/dynlib.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::host {

namespace detail {

using W4a8DecodeFn = zethus_status (*)(zethus_context*, const zethus_buffer_ref*, const zethus_buffer_ref*,
                                      const zethus_buffer_ref*, const zethus_buffer_ref*, std::uint32_t,
                                      std::uint32_t, zethus_error*);

using Nvfp4DecodeFn = zethus_status (*)(zethus_context*, const zethus_buffer_ref*, const zethus_buffer_ref*,
                                        float, const zethus_buffer_ref*, std::uint32_t,
                                        std::uint32_t, zethus_dtype, zethus_error*);

using CopyStatsFn = zethus_status (*)(zethus_context*, zethus_context_copy_stats*, zethus_error*);

struct PluginImpl {
  DynLib library;
  const zethus_backend_api* api{nullptr};
  W4a8DecodeFn w4a8_decode{nullptr};
  Nvfp4DecodeFn nvfp4_decode{nullptr};
  CopyStatsFn copy_stats{nullptr};
  std::filesystem::path path;
};


struct ContextState {
  std::shared_ptr<const PluginImpl> plugin;
  zethus_context* ctx{nullptr};  // null once the context has been destroyed
  // The wrapper's own allocation bookkeeping (Z-242): what the caller asked for, what is live now, and the high-water mark
  // of what was live at once. It counts the buffers this wrapper allocates and frees; memory a plugin allocates for itself
  // (a plan's scratch, a kernel's private arena) is invisible here and would need a counter in the plugin's own ABI.
  std::uint64_t live_bytes{0};
  std::uint64_t peak_live_bytes{0};
  std::uint64_t live_buffers{0};
  std::uint64_t peak_live_buffers{0};
  std::uint64_t allocations{0};
  std::uint64_t frees{0};
  OpGate* gate{nullptr};  // the caller's hold on the operations queued through Context::op (not owned)
  std::atomic<std::uint64_t> synchronizes{0};  // the waits for the device Context::synchronize made (a diagnostic: a pacer's drains show in it)
};

}  // namespace detail

namespace {

#if defined(_WIN32)
constexpr const char* kFilePrefix = "zethus_backend_";
constexpr const char* kFileSuffix = ".dll";
constexpr char kPathListSeparator = ';';
#else
constexpr const char* kFilePrefix = "libzethus_backend_";
constexpr const char* kFileSuffix = ".so";
constexpr char kPathListSeparator = ':';
#endif

Errc errc_from_status(zethus_status status) noexcept {
  switch (status) {
    case ZETHUS_OK: return Errc::Ok;
    case ZETHUS_ERROR_INVALID_ARGUMENT: return Errc::InvalidArgument;
    case ZETHUS_ERROR_UNSUPPORTED: return Errc::Unsupported;
    case ZETHUS_ERROR_OUT_OF_MEMORY: return Errc::OutOfMemory;
    case ZETHUS_ERROR_DEVICE: return Errc::Device;
    case ZETHUS_ERROR_VERSION: return Errc::Version;
    case ZETHUS_ERROR_INVALID_HANDLE: return Errc::InvalidHandle;
    case ZETHUS_ERROR_CANCELLED: return Errc::Cancelled;
    case ZETHUS_ERROR_INTERNAL: return Errc::Internal;
    case ZETHUS_ERROR_NOT_FOUND: return Errc::NotFound;
    default: return Errc::Internal;  // a status this host does not know is a plugin defect
  }
}

// Whether a plugin implements an older minor revision than the host needs. A function rather than an inline
// `<`: while the host's minor revision is 0 the inline comparison is always false (the compiler says so),
// yet this is the rule to keep once there is a revision 1.
bool minor_revision_too_old(std::uint32_t plugin_minor, std::uint32_t needed_minor) noexcept {
  return plugin_minor < needed_minor;
}

// The text of a fixed-size char field a plugin filled in. A plugin that forgot the terminator must not
// make the host read past the field.
template <std::size_t N>
std::string field_text(const char (&field)[N]) {
  return std::string(field, ::strnlen(field, N));
}

template <class Fn>
Status call_abi(const char* name, Fn&& fn) {
  zethus_error record;
  zethus_error_init(&record);
  const zethus_status status = fn(&record);
  if (status == ZETHUS_OK) return {};
  return abi_error(name, status, record);
}

Status moved_from(const char* what) {
  return make_error(Errc::InvalidHandle, strf("%s was moved from or already destroyed", what));
}

// ---------------------------------------------------------------------------------------------- the op profile (a diagnostic)

using ProfileClock = std::chrono::steady_clock;

class OpProfile {
 public:
  OpProfile() {
    if (const char* named = std::getenv("ZETHUS_OP_PROFILE"); named != nullptr && *named != '\0') {
      file_ = path_from_utf8(named);
      on_ = true;
    }
  }
  bool on() const noexcept { return on_; }

  void add(std::string key, double seconds, std::uint64_t bytes) {
    const std::lock_guard<std::mutex> lock(mutex_);
    Entry& entry = entries_[std::move(key)];
    ++entry.calls;
    entry.seconds += seconds;
    entry.bytes += bytes;
  }

  void reset() {
    const std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
  }

  void flush() {
    std::vector<std::pair<std::string, Entry>> rows;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      rows.assign(entries_.begin(), entries_.end());
    }
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.seconds > b.second.seconds; });
    double total = 0.0;
    for (const auto& row : rows) total += row.second.seconds;
    std::ofstream out(file_, std::ios::trunc);
    if (!out) return;
    out << "# ZETHUS_OP_PROFILE: seconds, calls, bytes, what; every call followed by a synchronize\n";
    out << strf("total %.6f s over %zu kinds\n", total, rows.size());
    for (const auto& row : rows) {
      out << strf("%10.6f s  %8llu calls  %14llu bytes  %s\n", row.second.seconds, static_cast<unsigned long long>(row.second.calls),
                  static_cast<unsigned long long>(row.second.bytes), row.first.c_str());
    }
  }

 private:
  struct Entry {
    std::uint64_t calls{0};
    double seconds{0.0};
    std::uint64_t bytes{0};
  };
  bool on_{false};
  std::filesystem::path file_;
  std::mutex mutex_;
  std::map<std::string, Entry> entries_;
};

OpProfile& op_profile() {
  static OpProfile profile;
  return profile;
}

double profile_seconds_since(ProfileClock::time_point from) {
  return std::chrono::duration<double>(ProfileClock::now() - from).count();
}

// ---------------------------------------------------------------------------------------------- the op ledger (what ran)

// One relaxed counter per kind of work, bumped where the submit succeeds and read only by op_use_take. The counters are
// only touched by the thread that drives a job's context, so relaxed order is enough: a reader takes them between stages,
// never while a stage is still submitting.
struct OpLedger {
  std::atomic<bool> armed{false};
  std::atomic<std::uint64_t> gemm{0};
  std::atomic<std::uint64_t> upload_calls{0}, upload_bytes{0};
  std::atomic<std::uint64_t> upload_async_calls{0}, upload_async_bytes{0};
  std::atomic<std::uint64_t> download_calls{0}, download_bytes{0};
  std::atomic<std::uint64_t> weight_decode{0};
  std::atomic<std::uint64_t> ops[64]{};
};

OpLedger& op_ledger() {
  static OpLedger ledger;
  return ledger;
}

void count(std::atomic<std::uint64_t>& slot, std::uint64_t n = 1) noexcept {
  slot.fetch_add(n, std::memory_order_relaxed);
}

bool ledger_armed() noexcept {
  return op_ledger().armed.load(std::memory_order_relaxed);
}

void note_gemm() noexcept {
  if (ledger_armed()) count(op_ledger().gemm);
}

void note_op(unsigned kind) noexcept {
  if (ledger_armed() && kind < 64) count(op_ledger().ops[kind]);
}

void note_upload(std::uint64_t bytes, bool asynchronous) noexcept {
  if (!ledger_armed()) return;
  OpLedger& ledger = op_ledger();
  if (asynchronous) {
    count(ledger.upload_async_calls);
    count(ledger.upload_async_bytes, bytes);
  } else {
    count(ledger.upload_calls);
    count(ledger.upload_bytes, bytes);
  }
}

void note_download(std::uint64_t bytes) noexcept {
  if (!ledger_armed()) return;
  count(op_ledger().download_calls);
  count(op_ledger().download_bytes, bytes);
}

void note_weight_decode() noexcept {
  if (ledger_armed()) count(op_ledger().weight_decode);
}

// ---------------------------------------------------------------------------------------------- the step trace (a diagnostic)

class StepTrace {
 public:
  StepTrace() {
    if (const char* named = std::getenv("ZETHUS_STEP_TRACE"); named != nullptr && *named != '\0') {
      file_ = path_from_utf8(named);
      on_ = true;
      begun_ = ProfileClock::now();
      marks_.reserve(8192);
      std::ofstream truncated(file_, std::ios::trunc);  // a trace is of one process: what an earlier run left is gone
    }
  }
  bool on() const noexcept { return on_; }

  void mark(const char* what, std::uint32_t a, std::uint32_t b) {
    const std::int64_t micros = std::chrono::duration_cast<std::chrono::microseconds>(ProfileClock::now() - begun_).count();
    const std::lock_guard<std::mutex> lock(mutex_);
    marks_.push_back(Mark{micros, what, a, b});
  }

  void flush() {
    std::vector<Mark> taken;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      taken.swap(marks_);
    }
    if (taken.empty()) return;
    std::ofstream out(file_, std::ios::app);
    if (!out) return;
    for (const Mark& m : taken) {
      out << strf("%lld\t%s\t%u\t%u\n", static_cast<long long>(m.micros), m.what, static_cast<unsigned>(m.a), static_cast<unsigned>(m.b));
    }
  }

 private:
  struct Mark {
    std::int64_t micros;
    const char* what;
    std::uint32_t a;
    std::uint32_t b;
  };
  bool on_{false};
  ProfileClock::time_point begun_{};
  std::filesystem::path file_;
  std::mutex mutex_;
  std::vector<Mark> marks_;
};

StepTrace& step_trace() {
  static StepTrace trace;
  return trace;
}

// The operation kinds' names, in the ABI's order. One table for the op profile's labels and for the ledger's kernel ids
// (op_kind_name), so a receipt spells a kind exactly as the diagnostic that timed it does.
const char* const kOpKindNames[] = {"invalid",        "row_norm",         "bias_add",       "gelu_tanh",     "softmax_rows",
                                    "heads_split",    "heads_merge",      "gated_residual", "add",           "depth_to_space",
                                    "conv",           "conv_transpose",   "snake",          "clamp",         "mul",
                                    "sqrt",           "log",              "flash_attn",     "veda_sparse",   "scatter_gated",
                                    "gather_tiles",   "scatter_tiles",    "trip_pool",      "tile_scores",   "dequant_int8",
                                    "rotate_quant",   "dequant_acc",      "head_rope",      "swiglu_acc",    "vsa_select",
                                    "convert_rows",   "dequant_q6_k",     "dequant_nvfp4",  "quant_nvfp4",   "gemm_nvfp4",
                                    "dequant_w4a8",   "div_rows",         "finite_rows",    "q4_k_gemv",     "q6_k_gemv",
                                    "q4_k_gemm",      "q6_k_gemm",        "silu_mul",       "gdn_conv",      "gdn_heads",
                                    "attn_prep",      "attn_core",        "f32_gemm",       "q4_gemv_sp",    "q6_gemv_sp"};
constexpr std::size_t kOpKindCount = sizeof kOpKindNames / sizeof *kOpKindNames;

std::string op_label(const zethus_op_desc& d) {
  static_assert(kOpKindCount <= 64, "OpUse::ops holds one counter per ABI operation kind");
  const std::size_t kind = static_cast<std::size_t>(d.kind);
  const char* name = kind < kOpKindCount ? kOpKindNames[kind] : "op?";
  std::string label = strf("op %s dtype=%d aux=%d rows=%lld cols=%lld heads=%lld hd=%lld", name, static_cast<int>(d.dtype),
                           static_cast<int>(d.aux_dtype), static_cast<long long>(d.rows), static_cast<long long>(d.cols),
                           static_cast<long long>(d.heads), static_cast<long long>(d.head_dim));
  if (d.struct_size >= ZETHUS_OP_DESC_SIZE_1_5 && (d.veda_tile_slots != 0 || d.veda_video_tiles != 0)) {
    label += strf(" slots=%lld video_tiles=%lld", static_cast<long long>(d.veda_tile_slots), static_cast<long long>(d.veda_video_tiles));
  }
  if (d.flags != 0) label += strf(" flags=0x%x", d.flags);
  return label;
}

std::string gemm_label(const zethus_gemm_desc& d, const std::string& implementation) {
  return strf("gemm m=%lld n=%lld k=%lld batch=%lld ta=%u tb=%u a=%d b=%d c=%d [%s]", static_cast<long long>(d.m), static_cast<long long>(d.n),
              static_cast<long long>(d.k), static_cast<long long>(d.batch), d.trans_a, d.trans_b, static_cast<int>(d.a_type),
              static_cast<int>(d.b_type), static_cast<int>(d.c_type), implementation.c_str());
}

// Vendor libraries are found by the plugin, by absolute path, in these directories. Registering them
// with the loader as well lets a plugin that links a vendor library the ordinary way still resolve it.
void register_dll_directories_once() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* env = std::getenv("ZETHUS_BACKEND_DLL_DIRS");
    if (env == nullptr) return;
    std::string_view rest(env);
    while (!rest.empty()) {
      const std::size_t cut = rest.find(kPathListSeparator);
      const std::string_view item = rest.substr(0, cut);
      if (!item.empty()) {
        const std::filesystem::path dir = path_from_utf8(item);
        if (dir.is_absolute()) (void)DynLib::add_search_directory(dir);
      }
      if (cut == std::string_view::npos) break;
      rest.remove_prefix(cut + 1);
    }
  });
}

}  // namespace

zethus_gemm_desc make_gemm_desc() {
  zethus_gemm_desc desc;
  std::memset(&desc, 0, sizeof desc);
  desc.struct_size = static_cast<std::uint32_t>(sizeof desc);
  return desc;
}

zethus_op_desc make_op_desc() {
  zethus_op_desc desc;
  std::memset(&desc, 0, sizeof desc);
  desc.struct_size = static_cast<std::uint32_t>(sizeof desc);
  return desc;
}

Error abi_error(const char* call, zethus_status status, const zethus_error& record) {
  Error e;
  e.code = errc_from_status(status);
  std::string text = record.struct_size >= sizeof(zethus_error) ? field_text(record.message) : std::string();
  if (text.empty()) text = strf("status %d", static_cast<int>(status));
  e.message = strf("%s: %s", call, text.c_str());
  if (record.struct_size >= sizeof(zethus_error)) {
    e.vendor_api = field_text(record.vendor_api);
    e.vendor_code = static_cast<long long>(record.vendor_code);
  }
  return e;
}

std::string plugin_file_name(std::string_view backend_name) {
  return std::string(kFilePrefix) + std::string(backend_name) + kFileSuffix;
}

std::filesystem::path plugin_path(const std::filesystem::path& directory, std::string_view backend_name) {
  return directory / plugin_file_name(backend_name);
}

std::vector<std::string> discover_plugins(const std::filesystem::path& directory) {
  std::vector<std::string> names;
  std::error_code ec;
  const std::string prefix = kFilePrefix;
  const std::string suffix = kFileSuffix;
  for (std::filesystem::directory_iterator it(directory, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code type_ec;
    if (!it->is_regular_file(type_ec)) continue;
    const std::string file = path_to_utf8(it->path().filename());
    if (file.size() <= prefix.size() + suffix.size()) continue;
    if (!starts_with(file, prefix) || !ends_with(file, suffix)) continue;
    names.push_back(file.substr(prefix.size(), file.size() - prefix.size() - suffix.size()));
  }
  std::sort(names.begin(), names.end());
  return names;
}

// ------------------------------------------------------------------------------------------ Plugin

Status check_api_table(const zethus_backend_api& api) {
  if (api.struct_size < sizeof(zethus_backend_api)) {
    return make_error(Errc::Version, strf("the plugin's function table is %u bytes; ABI %u.%u needs at least %zu",
                                          static_cast<unsigned>(api.struct_size), ZETHUS_ABI_VERSION_MAJOR,
                                          ZETHUS_ABI_VERSION_MINOR, sizeof(zethus_backend_api)));
  }
  if (api.abi_major != ZETHUS_ABI_VERSION_MAJOR || minor_revision_too_old(api.abi_minor, ZETHUS_ABI_VERSION_MINOR)) {
    return make_error(Errc::Version, strf("the plugin implements ABI %u.%u; this host speaks %u.%u",
                                          static_cast<unsigned>(api.abi_major), static_cast<unsigned>(api.abi_minor),
                                          ZETHUS_ABI_VERSION_MAJOR, ZETHUS_ABI_VERSION_MINOR));
  }
  const bool complete = api.describe != nullptr && api.gemm_implementation_count != nullptr &&
                        api.gemm_implementation_info != nullptr && api.gemm_check != nullptr &&
                        api.context_create != nullptr && api.context_destroy != nullptr &&
                        api.context_info != nullptr && api.context_synchronize != nullptr &&
                        api.buffer_alloc != nullptr && api.buffer_free != nullptr &&
                        api.buffer_upload != nullptr && api.buffer_download != nullptr && api.gemm_run != nullptr &&
                        api.op_check != nullptr && api.op_run != nullptr && api.context_mark != nullptr &&
                        api.buffer_upload_async != nullptr && api.context_fence_uploads != nullptr &&
                        api.context_memory != nullptr;
  if (!complete) return make_error(Errc::Internal, "the plugin's function table has a null entry");
  return {};
}

Result<Plugin> Plugin::load(const std::filesystem::path& absolute_path) {
  register_dll_directories_once();
  auto library = DynLib::open(absolute_path);
  if (!library) return std::move(library).take_error();
  auto entry = library.value().symbol_as<zethus_backend_get_api_fn>(ZETHUS_BACKEND_ENTRY_POINT);
  if (!entry) {
    return make_error(Errc::NotFound, strf("'%s' is not a backend plugin: it does not export %s",
                                           path_to_utf8(absolute_path).c_str(), ZETHUS_BACKEND_ENTRY_POINT));
  }

  // From here the plugin's own code runs. It keeps tables for the life of the library and may hand a vendor
  // runtime callbacks that point into itself, so the library is never unloaded again, even when this load
  // is refused below. Loading the same file again finds it mapped and reuses its state.
  library.value().pin();

  zethus_error record;
  zethus_error_init(&record);
  const zethus_backend_api* api = nullptr;
  const zethus_status status = entry.value()(ZETHUS_ABI_VERSION_MAJOR, ZETHUS_ABI_VERSION_MINOR, &api, &record);
  if (status != ZETHUS_OK) return abi_error(ZETHUS_BACKEND_ENTRY_POINT, status, record);
  if (api == nullptr) {
    return make_error(Errc::Internal, strf("%s returned success but no function table", ZETHUS_BACKEND_ENTRY_POINT));
  }
  if (Status table = check_api_table(*api); !table.ok()) return std::move(table).take_error();

  auto impl = std::make_shared<detail::PluginImpl>();
  impl->library = std::move(library).value();
  impl->api = api;
  if (auto w4a8 = impl->library.symbol_as<detail::W4a8DecodeFn>("zethus_backend_w4a8_decode"); w4a8.ok()) {
    impl->w4a8_decode = w4a8.value();
  }
  if (auto nvfp4 = impl->library.symbol_as<detail::Nvfp4DecodeFn>("zethus_backend_nvfp4_decode"); nvfp4.ok()) {
    impl->nvfp4_decode = nvfp4.value();
  }
  if (auto copies = impl->library.symbol_as<detail::CopyStatsFn>("zethus_backend_copy_stats"); copies.ok()) {
    impl->copy_stats = copies.value();
  }
  impl->path = absolute_path;

  return Plugin(std::move(impl));
}

const std::filesystem::path& Plugin::path() const noexcept { return impl_->path; }
const zethus_backend_api& Plugin::api() const noexcept { return *impl_->api; }

Result<BackendDescription> Plugin::describe() const {
  zethus_backend_description raw;
  std::memset(&raw, 0, sizeof raw);
  raw.struct_size = static_cast<std::uint32_t>(sizeof raw);
  if (Status s = call_abi("describe", [&](zethus_error* err) { return api().describe(&raw, err); }); !s.ok()) {
    return std::move(s).take_error();
  }
  BackendDescription out;
  out.name = field_text(raw.name);
  out.vendor = field_text(raw.vendor);
  out.version = field_text(raw.version);
  out.build_libraries = field_text(raw.build_libraries);
  out.device = (raw.flags & ZETHUS_BACKEND_FLAG_DEVICE) != 0;
  out.memory_counters = (raw.flags & ZETHUS_BACKEND_FLAG_MEMORY_COUNTERS) != 0;
  return out;
}

Result<std::vector<GemmImplementation>> Plugin::gemm_implementations() const {
  std::uint32_t count = 0;
  if (Status s = call_abi("gemm_implementation_count", [&](zethus_error* err) { return api().gemm_implementation_count(&count, err); });
      !s.ok()) {
    return std::move(s).take_error();
  }
  std::vector<GemmImplementation> out;
  out.reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    zethus_gemm_impl_info raw;
    std::memset(&raw, 0, sizeof raw);
    raw.struct_size = static_cast<std::uint32_t>(sizeof raw);
    if (Status s = call_abi("gemm_implementation_info", [&](zethus_error* err) { return api().gemm_implementation_info(i, &raw, err); });
        !s.ok()) {
      return std::move(s).take_error();
    }
    if (raw.combo_count > ZETHUS_GEMM_MAX_COMBOS) {
      return make_error(Errc::Internal, strf("implementation %u reports %u type combinations (the ABI allows %u)", i,
                                             static_cast<unsigned>(raw.combo_count), static_cast<unsigned>(ZETHUS_GEMM_MAX_COMBOS)));
    }
    GemmImplementation impl;
    impl.name = field_text(raw.name);
    impl.library = field_text(raw.library);
    impl.strided_batch = (raw.flags & ZETHUS_GEMM_IMPL_FLAG_STRIDED_BATCH) != 0;
    impl.combos.assign(raw.combos, raw.combos + raw.combo_count);
    out.push_back(std::move(impl));
  }
  return out;
}

Status Plugin::gemm_check(const zethus_gemm_desc& desc) const {
  return call_abi("gemm_check", [&](zethus_error* err) { return api().gemm_check(&desc, err); });
}

Status Plugin::op_check(const zethus_op_desc& desc) const {
  return call_abi("op_check", [&](zethus_error* err) { return api().op_check(&desc, err); });
}

Result<Context> Plugin::create_context(std::int32_t device_ordinal) const {
  zethus_context_options options;
  std::memset(&options, 0, sizeof options);
  options.struct_size = static_cast<std::uint32_t>(sizeof options);
  options.device_ordinal = device_ordinal;
  zethus_context* ctx = nullptr;
  if (Status s = call_abi("context_create", [&](zethus_error* err) { return api().context_create(&options, &ctx, err); });
      !s.ok()) {
    return std::move(s).take_error();
  }
  if (ctx == nullptr) return make_error(Errc::Internal, "context_create returned success and a null context");
  auto state = std::make_shared<detail::ContextState>();
  state->plugin = impl_;
  state->ctx = ctx;
  return Context(std::move(state));
}

// ----------------------------------------------------------------------------------------- Context

Context::~Context() {
  if (state_ != nullptr && state_->ctx != nullptr) {
    // Whatever the plugin says about the destruction, there is nobody left to tell.
    (void)state_->plugin->api->context_destroy(state_->ctx, nullptr);
    state_->ctx = nullptr;
  }
}

Context& Context::operator=(Context&& other) noexcept {
  if (this != &other) {
    if (state_ != nullptr && state_->ctx != nullptr) {
      (void)state_->plugin->api->context_destroy(state_->ctx, nullptr);
      state_->ctx = nullptr;
    }
    state_ = std::move(other.state_);
  }
  return *this;
}

zethus_context* Context::raw() const noexcept { return state_ != nullptr ? state_->ctx : nullptr; }

const zethus_backend_api& Context::api() const noexcept { return *state_->plugin->api; }

Status Context::op_check(const zethus_op_desc& desc) const {
  if (raw() == nullptr) return moved_from("the context");
  return call_abi("op_check", [&](zethus_error* err) { return api().op_check(&desc, err); });
}

Result<DeviceInfo> Context::info() const {
  if (raw() == nullptr) return moved_from("the context").take_error();
  zethus_context_info raw_info;
  std::memset(&raw_info, 0, sizeof raw_info);
  raw_info.struct_size = static_cast<std::uint32_t>(sizeof raw_info);
  if (Status s = call_abi("context_info", [&](zethus_error* err) { return api().context_info(raw(), &raw_info, err); }); !s.ok()) {
    return std::move(s).take_error();
  }
  DeviceInfo out;
  out.device_name = field_text(raw_info.device_name);
  out.architecture = field_text(raw_info.architecture);
  out.total_memory_bytes = raw_info.total_memory_bytes;
  out.free_memory_bytes = raw_info.free_memory_bytes;
  out.runtime_version = field_text(raw_info.runtime_version);
  out.library_versions = field_text(raw_info.library_versions);
  return out;
}

Status Context::graph_begin() {
  if (raw() == nullptr) return moved_from("the context");
  if (api().struct_size < offsetof(zethus_backend_api, graph_begin) + 8 || api().graph_begin == nullptr) {
    return make_error(Errc::Unsupported, "the backend exposes no step graphs (ABI 1.27)");
  }
  return call_abi("graph_begin", [&](zethus_error* err) { return api().graph_begin(raw(), err); });
}

Status Context::graph_end(std::uint64_t* out_handle) {
  if (raw() == nullptr) return moved_from("the context");
  if (api().struct_size < offsetof(zethus_backend_api, graph_end) + 8 || api().graph_end == nullptr) {
    return make_error(Errc::Unsupported, "the backend exposes no step graphs (ABI 1.27)");
  }
  return call_abi("graph_end", [&](zethus_error* err) { return api().graph_end(raw(), out_handle, err); });
}

Status Context::graph_play(std::uint64_t handle) {
  if (raw() == nullptr) return moved_from("the context");
  if (api().struct_size < offsetof(zethus_backend_api, graph_play) + 8 || api().graph_play == nullptr) {
    return make_error(Errc::Unsupported, "the backend exposes no step graphs (ABI 1.27)");
  }
  return call_abi("graph_play", [&](zethus_error* err) { return api().graph_play(raw(), handle, err); });
}

Status Context::graph_destroy(std::uint64_t handle) {
  if (raw() == nullptr) return moved_from("the context");
  if (api().struct_size < offsetof(zethus_backend_api, graph_destroy) + 8 || api().graph_destroy == nullptr) {
    return make_error(Errc::Unsupported, "the backend exposes no step graphs (ABI 1.27)");
  }
  return call_abi("graph_destroy", [&](zethus_error* err) { return api().graph_destroy(raw(), handle, err); });
}

Status Context::synchronize() {
  if (raw() == nullptr) return moved_from("the context");
  state_->synchronizes.fetch_add(1, std::memory_order_relaxed);
  return call_abi("context_synchronize", [&](zethus_error* err) { return api().context_synchronize(raw(), err); });
}

namespace {

// A transfer on a view stays inside the view: the plugin sees the allocation the view is cut from, and would take the neighbour's bytes for the
// view's (Z-315). A buffer that is an allocation of its own is checked by the plugin, as it always was.
Status check_view_range(const char* what, const Buffer& buffer, std::uint64_t offset_bytes, std::uint64_t length) {
  if (!buffer.is_view()) return {};
  if (offset_bytes > buffer.size_bytes() || length > buffer.size_bytes() - offset_bytes) {
    return make_error(Errc::InvalidArgument,
                      strf("%s: bytes [%llu, +%llu) leave a view of %llu bytes", what, static_cast<unsigned long long>(offset_bytes),
                           static_cast<unsigned long long>(length), static_cast<unsigned long long>(buffer.size_bytes())));
  }
  return {};
}

}  // namespace

Result<Buffer> Context::allocate(std::uint64_t size_bytes) {
  if (raw() == nullptr) return moved_from("the context").take_error();
  zethus_buffer handle = 0;
  if (Status s = call_abi("buffer_alloc", [&](zethus_error* err) { return api().buffer_alloc(raw(), size_bytes, &handle, err); });
      !s.ok()) {
    return std::move(s).take_error();
  }
  if (handle == 0) return make_error(Errc::Internal, "buffer_alloc returned success and the null handle");
  state_->live_bytes += size_bytes;
  if (state_->live_bytes > state_->peak_live_bytes) state_->peak_live_bytes = state_->live_bytes;
  ++state_->live_buffers;
  if (state_->live_buffers > state_->peak_live_buffers) state_->peak_live_buffers = state_->live_buffers;
  ++state_->allocations;
  return Buffer(state_, handle, size_bytes);
}

Status Context::upload(const Buffer& dst, std::uint64_t dst_offset_bytes, std::span<const std::byte> data) {
  if (raw() == nullptr) return moved_from("the context");
  if (Status in_view = check_view_range("upload", dst, dst_offset_bytes, data.size()); !in_view.ok()) return in_view;
  OpProfile& profile = op_profile();
  const ProfileClock::time_point begun = profile.on() ? ProfileClock::now() : ProfileClock::time_point{};
  Status status = call_abi("buffer_upload", [&](zethus_error* err) {
    return api().buffer_upload(raw(), dst.raw(), dst.base_offset() + dst_offset_bytes, data.data(), data.size(), err);
  });
  if (status.ok()) note_upload(data.size(), false);
  if (profile.on() && status.ok()) {
    status = synchronize();
    profile.add("upload", profile_seconds_since(begun), data.size());
  }
  return status;
}

Result<std::uint64_t> Context::mark() {
  if (raw() == nullptr) return moved_from("the context").take_error();
  std::uint64_t token = 0;
  if (Status s = call_abi("context_mark", [&](zethus_error* err) { return api().context_mark(raw(), &token, err); }); !s.ok()) {
    return std::move(s).take_error();
  }
  if (token == 0) return make_error(Errc::Internal, "context_mark returned success and the null mark");
  return token;
}

Status Context::upload_async(const Buffer& dst, std::uint64_t dst_offset_bytes, std::span<const std::byte> data,
                             std::uint64_t after_mark) {
  if (raw() == nullptr) return moved_from("the context");
  if (Status in_view = check_view_range("upload_async", dst, dst_offset_bytes, data.size()); !in_view.ok()) return in_view;
  OpProfile& profile = op_profile();
  const ProfileClock::time_point begun = profile.on() ? ProfileClock::now() : ProfileClock::time_point{};
  Status status = call_abi("buffer_upload_async", [&](zethus_error* err) {
    return api().buffer_upload_async(raw(), dst.raw(), dst.base_offset() + dst_offset_bytes, data.data(), data.size(), after_mark, err);
  });
  if (status.ok()) note_upload(data.size(), true);
  if (profile.on() && status.ok()) {
    status = synchronize();
    profile.add("upload", profile_seconds_since(begun), data.size());
  }
  return status;
}

Status Context::fence_uploads() {
  if (raw() == nullptr) return moved_from("the context");
  return call_abi("context_fence_uploads", [&](zethus_error* err) { return api().context_fence_uploads(raw(), err); });
}

Result<DeviceMemory> Context::device_memory() const {
  if (raw() == nullptr) return moved_from("the context").take_error();
  zethus_context_memory counters;
  std::memset(&counters, 0, sizeof counters);
  counters.struct_size = static_cast<std::uint32_t>(sizeof counters);
  if (Status s = call_abi("context_memory", [&](zethus_error* err) { return api().context_memory(raw(), &counters, err); }); !s.ok()) {
    return std::move(s).take_error();
  }
  // The plugin's numbers as they are: the shared kit's adapter has already held a counting plugin to what it can see (the buffers the host's
  // calls put on the context, and the arithmetic of the four numbers) before it answered.
  DeviceMemory out;
  out.live_bytes = counters.live_bytes;
  out.peak_bytes = counters.peak_bytes;
  out.allocations = counters.allocations;
  out.frees = counters.frees;
  return out;
}

Result<CopyStats> Context::copy_stats() const {
  if (raw() == nullptr) return moved_from("the context").take_error();
  if (state_->plugin->copy_stats == nullptr) {
    return make_error(Errc::Unsupported, "this backend does not count its copies");
  }
  CopyStats counters;
  std::memset(&counters, 0, sizeof counters);
  counters.struct_size = static_cast<std::uint32_t>(sizeof counters);
  if (Status s = call_abi("copy_stats", [&](zethus_error* err) { return state_->plugin->copy_stats(raw(), &counters, err); }); !s.ok()) {
    return std::move(s).take_error();
  }
  // The plugin's numbers as they are: the shared kit's adapter has already held a counting plugin to what it can see (the copy calls this
  // wrapper's own calls made on the context, and the arithmetic of the numbers) before it answered.
  counters.struct_size = static_cast<std::uint32_t>(sizeof counters);  // the caller's, whatever a plugin wrote
  counters.reserved = 0;
  counters.reserved2 = 0;
  return counters;
}

CopyStats copy_stats_delta(const CopyStats& before, const CopyStats& after) noexcept {
  const auto less = [](std::uint64_t a, std::uint64_t b) noexcept { return a >= b ? a - b : 0; };
  CopyStats d;
  std::memset(&d, 0, sizeof d);
  d.struct_size = static_cast<std::uint32_t>(sizeof d);
  d.calls = less(after.calls, before.calls);
  d.bytes = less(after.bytes, before.bytes);
  d.submits = less(after.submits, before.submits);
  d.submit_bytes = less(after.submit_bytes, before.submit_bytes);
  d.sync_uploads = less(after.sync_uploads, before.sync_uploads);
  d.sync_upload_bytes = less(after.sync_upload_bytes, before.sync_upload_bytes);
  d.pad_bytes = less(after.pad_bytes, before.pad_bytes);
  d.graph_copies = less(after.graph_copies, before.graph_copies);
  d.graph_plays = less(after.graph_plays, before.graph_plays);
  d.downloads = less(after.downloads, before.downloads);
  d.download_bytes = less(after.download_bytes, before.download_bytes);
  d.memcpy_ns = less(after.memcpy_ns, before.memcpy_ns);
  d.ring_wait_ns = less(after.ring_wait_ns, before.ring_wait_ns);
  d.ring_waits = less(after.ring_waits, before.ring_waits);
  d.sync_ns = less(after.sync_ns, before.sync_ns);
  d.syncs = less(after.syncs, before.syncs);
  d.download_ns = less(after.download_ns, before.download_ns);
  d.sync_upload_ns = less(after.sync_upload_ns, before.sync_upload_ns);
  d.mark_enqueue_ns = less(after.mark_enqueue_ns, before.mark_enqueue_ns);
  d.mark_stall_ns = less(after.mark_stall_ns, before.mark_stall_ns);
  d.mark_stalls = less(after.mark_stalls, before.mark_stalls);
  d.dma_ns = less(after.dma_ns, before.dma_ns);
  d.dma_slots = less(after.dma_slots, before.dma_slots);
  d.dma_dropped = less(after.dma_dropped, before.dma_dropped);
  d.stall_dropped = less(after.stall_dropped, before.stall_dropped);
  d.slot_opens = less(after.slot_opens, before.slot_opens);
  d.slots_in_flight_peak = after.slots_in_flight_peak;
  return d;
}

void copy_stats_add(CopyStats& into, const CopyStats& other) noexcept {
  into.calls += other.calls;
  into.bytes += other.bytes;
  into.submits += other.submits;
  into.submit_bytes += other.submit_bytes;
  into.sync_uploads += other.sync_uploads;
  into.sync_upload_bytes += other.sync_upload_bytes;
  into.pad_bytes += other.pad_bytes;
  into.graph_copies += other.graph_copies;
  into.graph_plays += other.graph_plays;
  into.downloads += other.downloads;
  into.download_bytes += other.download_bytes;
  into.memcpy_ns += other.memcpy_ns;
  into.ring_wait_ns += other.ring_wait_ns;
  into.ring_waits += other.ring_waits;
  into.sync_ns += other.sync_ns;
  into.syncs += other.syncs;
  into.download_ns += other.download_ns;
  into.sync_upload_ns += other.sync_upload_ns;
  into.mark_enqueue_ns += other.mark_enqueue_ns;
  into.mark_stall_ns += other.mark_stall_ns;
  into.mark_stalls += other.mark_stalls;
  into.dma_ns += other.dma_ns;
  into.dma_slots += other.dma_slots;
  into.dma_dropped += other.dma_dropped;
  into.stall_dropped += other.stall_dropped;
  into.slot_opens += other.slot_opens;
  if (other.slots_in_flight_peak > into.slots_in_flight_peak) into.slots_in_flight_peak = other.slots_in_flight_peak;
}

Status Context::download(const Buffer& src, std::uint64_t src_offset_bytes, std::span<std::byte> out) {
  if (raw() == nullptr) return moved_from("the context");
  if (Status in_view = check_view_range("download", src, src_offset_bytes, out.size()); !in_view.ok()) return in_view;
  OpProfile& profile = op_profile();
  const ProfileClock::time_point begun = profile.on() ? ProfileClock::now() : ProfileClock::time_point{};
  Status status = call_abi("buffer_download", [&](zethus_error* err) {
    return api().buffer_download(raw(), src.raw(), src.base_offset() + src_offset_bytes, out.data(), out.size(), err);
  });
  if (status.ok()) note_download(out.size());
  if (profile.on() && status.ok()) profile.add("download", profile_seconds_since(begun), out.size());
  return status;
}

Result<GemmRunReport> Context::gemm(const zethus_gemm_desc& desc, const BufferRef& a, const BufferRef& b, const BufferRef& c) {
  if (raw() == nullptr) return moved_from("the context").take_error();
  if (a.buffer == nullptr || b.buffer == nullptr || c.buffer == nullptr) {
    return make_error(Errc::InvalidArgument, "gemm: an operand has no buffer");
  }
  const zethus_buffer_ref ra{a.buffer->raw(), a.buffer->base_offset() + a.offset_bytes};
  const zethus_buffer_ref rb{b.buffer->raw(), b.buffer->base_offset() + b.offset_bytes};
  const zethus_buffer_ref rc{c.buffer->raw(), c.buffer->base_offset() + c.offset_bytes};
  zethus_gemm_report report;
  std::memset(&report, 0, sizeof report);
  report.struct_size = static_cast<std::uint32_t>(sizeof report);
  OpProfile& profile = op_profile();
  const ProfileClock::time_point begun = profile.on() ? ProfileClock::now() : ProfileClock::time_point{};
  if (Status s = call_abi("gemm_run", [&](zethus_error* err) { return api().gemm_run(raw(), &desc, &ra, &rb, &rc, &report, err); });
      !s.ok()) {
    return std::move(s).take_error();
  }
  note_gemm();
  GemmRunReport out;
  out.implementation_index = report.implementation_index;
  out.implementation = field_text(report.implementation);
  if (profile.on()) {
    if (Status s = synchronize(); !s.ok()) return std::move(s).take_error();
    profile.add(gemm_label(desc, out.implementation), profile_seconds_since(begun), 0);
  }
  return out;
}

Status Context::op(const zethus_op_desc& desc, std::span<const BufferRef> buffers) {
  if (raw() == nullptr) return moved_from("the context");
  if (buffers.size() > ZETHUS_OP_MAX_BUFFERS) {
    return make_error(Errc::InvalidArgument, strf("op: %zu buffers were passed; the ABI allows at most %u", buffers.size(),
                                                  static_cast<unsigned>(ZETHUS_OP_MAX_BUFFERS)));
  }
  zethus_buffer_ref refs[ZETHUS_OP_MAX_BUFFERS];
  for (std::size_t i = 0; i < buffers.size(); ++i) {
    if (buffers[i].buffer == nullptr) return make_error(Errc::InvalidArgument, strf("op: buffer %zu has no buffer", i));
    refs[i] = zethus_buffer_ref{buffers[i].buffer->raw(), buffers[i].buffer->base_offset() + buffers[i].offset_bytes};
  }
  OpGate* const gate = state_->gate;
  if (gate != nullptr) {
    if (Status asked = gate->before_op(desc); !asked.ok()) return asked;
  }
  OpProfile& profile = op_profile();
  const ProfileClock::time_point begun = profile.on() ? ProfileClock::now() : ProfileClock::time_point{};
  Status status = call_abi("op_run", [&](zethus_error* err) {
    return api().op_run(raw(), &desc, refs, static_cast<std::uint32_t>(buffers.size()), err);
  });
  if (status.ok()) note_op(static_cast<unsigned>(desc.kind));
  if (profile.on() && status.ok()) {
    status = synchronize();
    profile.add(op_label(desc), profile_seconds_since(begun), 0);
  }
  if (gate != nullptr && status.ok()) status = gate->after_op(desc);
  return status;
}

Status Context::w4a8_decode(const BufferRef& packed, const BufferRef& scales, const BufferRef& codebook, const BufferRef& out,
                            std::uint32_t out_features, std::uint32_t in_features) {
  if (raw() == nullptr) return moved_from("the context");
  if (state_->plugin->w4a8_decode == nullptr) {
    return make_error(Errc::Unsupported, "this backend does not implement W4A8 weight decoding");
  }
  if (packed.buffer == nullptr || scales.buffer == nullptr || codebook.buffer == nullptr || out.buffer == nullptr) {
    return make_error(Errc::InvalidArgument, "w4a8_decode: an operand has no buffer");
  }
  const zethus_buffer_ref r_packed{packed.buffer->raw(), packed.buffer->base_offset() + packed.offset_bytes};
  const zethus_buffer_ref r_scales{scales.buffer->raw(), scales.buffer->base_offset() + scales.offset_bytes};
  const zethus_buffer_ref r_book{codebook.buffer->raw(), codebook.buffer->base_offset() + codebook.offset_bytes};
  const zethus_buffer_ref r_out{out.buffer->raw(), out.buffer->base_offset() + out.offset_bytes};
  OpProfile& profile = op_profile();
  const ProfileClock::time_point begun = profile.on() ? ProfileClock::now() : ProfileClock::time_point{};
  Status status = call_abi("w4a8_decode", [&](zethus_error* err) {
    return state_->plugin->w4a8_decode(raw(), &r_packed, &r_scales, &r_book, &r_out, out_features, in_features, err);
  });
  if (status.ok()) note_weight_decode();
  if (profile.on() && status.ok()) {
    status = synchronize();
    profile.add(strf("op dequant_w4a8 rows=%u cols=%u", static_cast<unsigned>(out_features), static_cast<unsigned>(in_features)),
                profile_seconds_since(begun), 0);
  }
  return status;
}

Status Context::nvfp4_decode(const BufferRef& packed, const BufferRef& scales, float tensor_scale, const BufferRef& out,
                            std::uint32_t out_features, std::uint32_t in_features,
                            zethus_dtype output_dtype) {
  if (raw() == nullptr) return moved_from("the context");

  if (state_->plugin->nvfp4_decode == nullptr) {
    return make_error(Errc::Unsupported, "this backend does not implement NVFP4 weight decoding");
  }
  if (packed.buffer == nullptr || scales.buffer == nullptr || out.buffer == nullptr) {
    return make_error(Errc::InvalidArgument, "nvfp4_decode: an operand has no buffer");
  }
  const zethus_buffer_ref r_packed{packed.buffer->raw(), packed.buffer->base_offset() + packed.offset_bytes};
  const zethus_buffer_ref r_scales{scales.buffer->raw(), scales.buffer->base_offset() + scales.offset_bytes};
  const zethus_buffer_ref r_out{out.buffer->raw(), out.buffer->base_offset() + out.offset_bytes};
  OpProfile& profile = op_profile();
  const ProfileClock::time_point begun = profile.on() ? ProfileClock::now() : ProfileClock::time_point{};
  Status status = call_abi("nvfp4_decode", [&](zethus_error* err) {
    return state_->plugin->nvfp4_decode(raw(), &r_packed, &r_scales, tensor_scale, &r_out, out_features, in_features,
                                                static_cast<zethus_dtype>(output_dtype), err);
  });
  if (status.ok()) note_weight_decode();
  if (profile.on() && status.ok()) {
    status = synchronize();
    profile.add(strf("op dequant_nvfp4 rows=%u cols=%u", static_cast<unsigned>(out_features), static_cast<unsigned>(in_features)),
                profile_seconds_since(begun), 0);
  }
  return status;
}


OpGate* Context::set_op_gate(OpGate* gate) noexcept {
  if (state_ == nullptr) return nullptr;
  OpGate* const before = state_->gate;
  state_->gate = gate;
  return before;
}

OpGate* Context::op_gate() const noexcept { return state_ != nullptr ? state_->gate : nullptr; }

std::uint64_t Context::synchronize_count() const noexcept {
  return state_ != nullptr ? state_->synchronizes.load(std::memory_order_relaxed) : 0;
}

AllocationStats Context::allocation_stats() const {
  AllocationStats stats;
  if (state_ == nullptr) return stats;
  stats.live_bytes = state_->live_bytes;
  stats.peak_live_bytes = state_->peak_live_bytes;
  stats.live_buffers = state_->live_buffers;
  stats.peak_live_buffers = state_->peak_live_buffers;
  stats.allocations = state_->allocations;
  stats.frees = state_->frees;
  return stats;
}

Status Context::destroy() {
  if (state_ == nullptr || state_->ctx == nullptr) return moved_from("the context");
  zethus_context* ctx = state_->ctx;
  state_->ctx = nullptr;
  return call_abi("context_destroy", [&](zethus_error* err) { return state_->plugin->api->context_destroy(ctx, err); });
}

// ------------------------------------------------------------------------------------------ Buffer

namespace {

// One release of `bytes` from a context's live total. `free()` clears the handle before it calls this, so a buffer that was
// freed explicitly is not counted again by its destructor.
void count_release(const std::shared_ptr<detail::ContextState>& state, std::uint64_t bytes) {
  if (state == nullptr) return;
  state->live_bytes = state->live_bytes >= bytes ? state->live_bytes - bytes : 0;
  if (state->live_buffers > 0) --state->live_buffers;
  ++state->frees;
}

}  // namespace

// A view (Z-315) owns no allocation: it holds the arena that does (`hold_`), and the allocation is freed, once and counted once, when the last hold
// goes: by the arena's own Buffer, which is an allocation like any other. So a view has nothing to free here and nothing to count.
Buffer::~Buffer() {
  if (hold_ == nullptr && owner_ != nullptr && owner_->ctx != nullptr && handle_ != 0) {
    (void)owner_->plugin->api->buffer_free(owner_->ctx, handle_, nullptr);
    count_release(owner_, size_);
  }
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    if (hold_ == nullptr && owner_ != nullptr && owner_->ctx != nullptr && handle_ != 0) {
      (void)owner_->plugin->api->buffer_free(owner_->ctx, handle_, nullptr);
      count_release(owner_, size_);
    }
    owner_ = std::move(other.owner_);
    handle_ = other.handle_;
    size_ = other.size_;
    base_offset_ = other.base_offset_;
    hold_ = std::move(other.hold_);  // lets go of this buffer's own hold, if it was a view: the arena goes with its last one
    other.handle_ = 0;
    other.base_offset_ = 0;
  }
  return *this;
}

Status Buffer::free() {
  if (owner_ == nullptr || handle_ == 0) return moved_from("the buffer");
  if (hold_ != nullptr) {
    // A view: the arena keeps the allocation until its last view and the arena object itself are gone.
    handle_ = 0;
    base_offset_ = 0;
    hold_.reset();
    return {};
  }
  const zethus_buffer handle = handle_;
  handle_ = 0;
  if (owner_->ctx == nullptr) return {};  // the context already freed everything it held
  Status status = call_abi("buffer_free", [&](zethus_error* err) { return owner_->plugin->api->buffer_free(owner_->ctx, handle, err); });
  count_release(owner_, size_);
  return status;
}

// ------------------------------------------------------------------------------------------ Arena

Result<Arena> Arena::create(Context& ctx, std::uint64_t size_bytes) {
  if (size_bytes == 0) return make_error(Errc::InvalidArgument, "an arena of no bytes");
  Result<Buffer> whole = ctx.allocate(size_bytes);
  if (!whole) return std::move(whole).take_error();
  return Arena(std::make_shared<State>(State{std::move(whole).value()}));
}

std::uint64_t Arena::size_bytes() const noexcept { return state_ != nullptr ? state_->buffer.size_bytes() : 0; }

Result<Buffer> Arena::carve(std::uint64_t offset_bytes, std::uint64_t bytes) const {
  if (state_ == nullptr) return moved_from("the arena").take_error();
  const Buffer& whole = state_->buffer;
  if (bytes == 0 || offset_bytes > whole.size_bytes() || bytes > whole.size_bytes() - offset_bytes) {
    return make_error(Errc::InvalidArgument, strf("a view of %llu bytes at %llu leaves an arena of %llu bytes", static_cast<unsigned long long>(bytes),
                                                  static_cast<unsigned long long>(offset_bytes), static_cast<unsigned long long>(whole.size_bytes())));
  }
  return Buffer(whole.owner_, whole.handle_, bytes, offset_bytes, state_);
}

// ------------------------------------------------------------------------------------------ the op profile

bool op_profile_enabled() noexcept { return op_profile().on(); }
void op_profile_reset() {
  if (op_profile().on()) op_profile().reset();
}
void op_profile_flush() {
  if (op_profile().on()) op_profile().flush();
}
void op_profile_add(const std::string& key, double seconds, std::uint64_t bytes) {
  if (op_profile().on()) op_profile().add(key, seconds, bytes);
}

void OpUse::add(const OpUse& other) noexcept {
  gemm += other.gemm;
  upload_calls += other.upload_calls;
  upload_bytes += other.upload_bytes;
  upload_async_calls += other.upload_async_calls;
  upload_async_bytes += other.upload_async_bytes;
  download_calls += other.download_calls;
  download_bytes += other.download_bytes;
  weight_decode_calls += other.weight_decode_calls;
  for (std::size_t i = 0; i < ops.size(); ++i) ops[i] += other.ops[i];
}

const char* op_kind_name(unsigned kind) noexcept {
  return kind < kOpKindCount ? kOpKindNames[kind] : "op?";
}

void op_use_arm(bool armed) noexcept {
  if (!armed) {
    op_ledger().armed.store(false, std::memory_order_relaxed);
    return;
  }
  // What ran before this caller armed the ledger is not this caller's to report.
  OpLedger& ledger = op_ledger();
  constexpr auto relaxed = std::memory_order_relaxed;
  (void)ledger.gemm.exchange(0, relaxed);
  (void)ledger.upload_calls.exchange(0, relaxed);
  (void)ledger.upload_bytes.exchange(0, relaxed);
  (void)ledger.upload_async_calls.exchange(0, relaxed);
  (void)ledger.upload_async_bytes.exchange(0, relaxed);
  (void)ledger.download_calls.exchange(0, relaxed);
  (void)ledger.download_bytes.exchange(0, relaxed);
  (void)ledger.weight_decode.exchange(0, relaxed);
  for (auto& slot : ledger.ops) (void)slot.exchange(0, relaxed);
  ledger.armed.store(true, relaxed);
}

OpUse op_use_take() noexcept {
  OpUse out;
  OpLedger& ledger = op_ledger();
  if (!ledger_armed()) return out;  // nobody is recording: nothing is read and nothing is zeroed
  constexpr auto relaxed = std::memory_order_relaxed;
  out.gemm = ledger.gemm.exchange(0, relaxed);
  out.upload_calls = ledger.upload_calls.exchange(0, relaxed);
  out.upload_bytes = ledger.upload_bytes.exchange(0, relaxed);
  out.upload_async_calls = ledger.upload_async_calls.exchange(0, relaxed);
  out.upload_async_bytes = ledger.upload_async_bytes.exchange(0, relaxed);
  out.download_calls = ledger.download_calls.exchange(0, relaxed);
  out.download_bytes = ledger.download_bytes.exchange(0, relaxed);
  out.weight_decode_calls = ledger.weight_decode.exchange(0, relaxed);
  for (std::size_t i = 0; i < out.ops.size(); ++i) out.ops[i] = ledger.ops[i].exchange(0, relaxed);
  return out;
}

bool trace_enabled() noexcept { return step_trace().on(); }
void trace_mark(const char* what, std::uint32_t a, std::uint32_t b) {
  StepTrace& trace = step_trace();
  if (trace.on()) trace.mark(what, a, b);
}
void trace_flush() {
  StepTrace& trace = step_trace();
  if (trace.on()) trace.flush();
}

}  // namespace zethus::host
