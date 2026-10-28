#include "zethus/core/backend_host.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "zethus/runtime/dynlib.hpp"
#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::host {

namespace detail {

struct PluginImpl {
  DynLib library;
  const zethus_backend_api* api{nullptr};
  std::filesystem::path path;
};

struct ContextState {
  std::shared_ptr<const PluginImpl> plugin;
  zethus_context* ctx{nullptr};  // null once the context has been destroyed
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
  if (api->struct_size < sizeof(zethus_backend_api)) {
    return make_error(Errc::Version, strf("the plugin's function table is %u bytes; ABI %u.%u needs at least %zu",
                                          static_cast<unsigned>(api->struct_size), ZETHUS_ABI_VERSION_MAJOR,
                                          ZETHUS_ABI_VERSION_MINOR, sizeof(zethus_backend_api)));
  }
  if (api->abi_major != ZETHUS_ABI_VERSION_MAJOR || minor_revision_too_old(api->abi_minor, ZETHUS_ABI_VERSION_MINOR)) {
    return make_error(Errc::Version, strf("the plugin implements ABI %u.%u; this host speaks %u.%u",
                                          static_cast<unsigned>(api->abi_major), static_cast<unsigned>(api->abi_minor),
                                          ZETHUS_ABI_VERSION_MAJOR, ZETHUS_ABI_VERSION_MINOR));
  }
  const bool complete = api->describe != nullptr && api->gemm_implementation_count != nullptr &&
                        api->gemm_implementation_info != nullptr && api->gemm_check != nullptr &&
                        api->context_create != nullptr && api->context_destroy != nullptr &&
                        api->context_info != nullptr && api->context_synchronize != nullptr &&
                        api->buffer_alloc != nullptr && api->buffer_free != nullptr &&
                        api->buffer_upload != nullptr && api->buffer_download != nullptr && api->gemm_run != nullptr &&
                        api->op_check != nullptr && api->op_run != nullptr;
  if (!complete) return make_error(Errc::Internal, "the plugin's function table has a null entry");

  auto impl = std::make_shared<detail::PluginImpl>();
  impl->library = std::move(library).value();
  impl->api = api;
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

Status Context::synchronize() {
  if (raw() == nullptr) return moved_from("the context");
  return call_abi("context_synchronize", [&](zethus_error* err) { return api().context_synchronize(raw(), err); });
}

Result<Buffer> Context::allocate(std::uint64_t size_bytes) {
  if (raw() == nullptr) return moved_from("the context").take_error();
  zethus_buffer handle = 0;
  if (Status s = call_abi("buffer_alloc", [&](zethus_error* err) { return api().buffer_alloc(raw(), size_bytes, &handle, err); });
      !s.ok()) {
    return std::move(s).take_error();
  }
  if (handle == 0) return make_error(Errc::Internal, "buffer_alloc returned success and the null handle");
  return Buffer(state_, handle, size_bytes);
}

Status Context::upload(const Buffer& dst, std::uint64_t dst_offset_bytes, std::span<const std::byte> data) {
  if (raw() == nullptr) return moved_from("the context");
  return call_abi("buffer_upload", [&](zethus_error* err) {
    return api().buffer_upload(raw(), dst.raw(), dst_offset_bytes, data.data(), data.size(), err);
  });
}

Status Context::download(const Buffer& src, std::uint64_t src_offset_bytes, std::span<std::byte> out) {
  if (raw() == nullptr) return moved_from("the context");
  return call_abi("buffer_download", [&](zethus_error* err) {
    return api().buffer_download(raw(), src.raw(), src_offset_bytes, out.data(), out.size(), err);
  });
}

Result<GemmRunReport> Context::gemm(const zethus_gemm_desc& desc, const BufferRef& a, const BufferRef& b, const BufferRef& c) {
  if (raw() == nullptr) return moved_from("the context").take_error();
  if (a.buffer == nullptr || b.buffer == nullptr || c.buffer == nullptr) {
    return make_error(Errc::InvalidArgument, "gemm: an operand has no buffer");
  }
  const zethus_buffer_ref ra{a.buffer->raw(), a.offset_bytes};
  const zethus_buffer_ref rb{b.buffer->raw(), b.offset_bytes};
  const zethus_buffer_ref rc{c.buffer->raw(), c.offset_bytes};
  zethus_gemm_report report;
  std::memset(&report, 0, sizeof report);
  report.struct_size = static_cast<std::uint32_t>(sizeof report);
  if (Status s = call_abi("gemm_run", [&](zethus_error* err) { return api().gemm_run(raw(), &desc, &ra, &rb, &rc, &report, err); });
      !s.ok()) {
    return std::move(s).take_error();
  }
  GemmRunReport out;
  out.implementation_index = report.implementation_index;
  out.implementation = field_text(report.implementation);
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
    refs[i] = zethus_buffer_ref{buffers[i].buffer->raw(), buffers[i].offset_bytes};
  }
  return call_abi("op_run", [&](zethus_error* err) {
    return api().op_run(raw(), &desc, refs, static_cast<std::uint32_t>(buffers.size()), err);
  });
}

Status Context::destroy() {
  if (state_ == nullptr || state_->ctx == nullptr) return moved_from("the context");
  zethus_context* ctx = state_->ctx;
  state_->ctx = nullptr;
  return call_abi("context_destroy", [&](zethus_error* err) { return state_->plugin->api->context_destroy(ctx, err); });
}

// ------------------------------------------------------------------------------------------ Buffer

Buffer::~Buffer() {
  if (owner_ != nullptr && owner_->ctx != nullptr && handle_ != 0) {
    (void)owner_->plugin->api->buffer_free(owner_->ctx, handle_, nullptr);
  }
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    if (owner_ != nullptr && owner_->ctx != nullptr && handle_ != 0) {
      (void)owner_->plugin->api->buffer_free(owner_->ctx, handle_, nullptr);
    }
    owner_ = std::move(other.owner_);
    handle_ = other.handle_;
    size_ = other.size_;
    other.handle_ = 0;
  }
  return *this;
}

Status Buffer::free() {
  if (owner_ == nullptr || handle_ == 0) return moved_from("the buffer");
  const zethus_buffer handle = handle_;
  handle_ = 0;
  if (owner_->ctx == nullptr) return {};  // the context already freed everything it held
  return call_abi("buffer_free", [&](zethus_error* err) { return owner_->plugin->api->buffer_free(owner_->ctx, handle, err); });
}

}  // namespace zethus::host
