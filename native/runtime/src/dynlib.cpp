#include "zethus/runtime/dynlib.hpp"

#include "zethus/runtime/paths.hpp"
#include "zethus/runtime/strutil.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace zethus {

#if defined(_WIN32)

Result<DynLib> DynLib::open(const std::filesystem::path& absolute_path) {
  if (!absolute_path.is_absolute()) {
    return make_error(Errc::InvalidArgument,
                      strf("library path '%s' is not absolute", path_to_utf8(absolute_path).c_str()));
  }
  std::error_code ec;
  if (!std::filesystem::exists(absolute_path, ec)) {
    // LoadLibraryEx reports a missing file and a missing dependency with the same code (126), so the
    // file is checked first and only then is a failed load blamed on a dependency.
    return make_error(Errc::NotFound, strf("library '%s' does not exist", path_to_utf8(absolute_path).c_str()));
  }
  HMODULE module = ::LoadLibraryExW(absolute_path.c_str(), nullptr,
                                    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
  if (module == nullptr) {
    const unsigned long code = last_os_error();
    std::string message = strf("cannot load '%s': %s (os error %lu)", path_to_utf8(absolute_path).c_str(),
                               os_error_text(code).c_str(), code);
    if (code == ERROR_MOD_NOT_FOUND) {
      message += "; a dependency of the library was not found (vendor runtime directories can be "
                 "registered with ZETHUS_BACKEND_DLL_DIRS)";
    }
    return make_error(Errc::Io, std::move(message));
  }
  DynLib lib;
  lib.handle_ = module;
  lib.path_ = absolute_path;
  return lib;
}

Status DynLib::add_search_directory(const std::filesystem::path& absolute_dir) {
  if (!absolute_dir.is_absolute()) {
    return make_error(Errc::InvalidArgument,
                      strf("directory '%s' is not absolute", path_to_utf8(absolute_dir).c_str()));
  }
  if (::AddDllDirectory(absolute_dir.c_str()) == nullptr) {
    const unsigned long code = last_os_error();
    return make_error(Errc::Io, strf("cannot register DLL directory '%s': %s (os error %lu)",
                                     path_to_utf8(absolute_dir).c_str(), os_error_text(code).c_str(), code));
  }
  return Status{};
}

Result<void*> DynLib::symbol(const char* name) const {
  if (handle_ == nullptr) return make_error(Errc::InvalidHandle, "library is not loaded");
  FARPROC proc = ::GetProcAddress(static_cast<HMODULE>(handle_), name);
  if (proc == nullptr) {
    return make_error(Errc::NotFound, strf("'%s' does not export '%s'", path_to_utf8(path_).c_str(), name));
  }
  return reinterpret_cast<void*>(proc);
}

void DynLib::close() noexcept {
  if (handle_ != nullptr && !pinned_) ::FreeLibrary(static_cast<HMODULE>(handle_));
  handle_ = nullptr;
  pinned_ = false;
}

#else  // POSIX

Result<DynLib> DynLib::open(const std::filesystem::path& absolute_path) {
  if (!absolute_path.is_absolute()) {
    return make_error(Errc::InvalidArgument,
                      strf("library path '%s' is not absolute", path_to_utf8(absolute_path).c_str()));
  }
  std::error_code ec;
  if (!std::filesystem::exists(absolute_path, ec)) {
    return make_error(Errc::NotFound, strf("library '%s' does not exist", path_to_utf8(absolute_path).c_str()));
  }
  void* handle = ::dlopen(absolute_path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* why = ::dlerror();
    return make_error(Errc::Io, strf("cannot load '%s': %s", path_to_utf8(absolute_path).c_str(),
                                     why != nullptr ? why : "unknown error"));
  }
  DynLib lib;
  lib.handle_ = handle;
  lib.path_ = absolute_path;
  return lib;
}

Status DynLib::add_search_directory(const std::filesystem::path&) { return Status{}; }

Result<void*> DynLib::symbol(const char* name) const {
  if (handle_ == nullptr) return make_error(Errc::InvalidHandle, "library is not loaded");
  ::dlerror();
  void* sym = ::dlsym(handle_, name);
  if (sym == nullptr) {
    return make_error(Errc::NotFound, strf("'%s' does not export '%s'", path_to_utf8(path_).c_str(), name));
  }
  return sym;
}

void DynLib::close() noexcept {
  if (handle_ != nullptr && !pinned_) ::dlclose(handle_);
  handle_ = nullptr;
  pinned_ = false;
}

#endif

}  // namespace zethus
