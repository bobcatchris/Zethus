// Loading a shared library and resolving a symbol from it.
#pragma once

#include <filesystem>
#include <utility>

#include "zethus/runtime/result.hpp"

namespace zethus {

class DynLib {
 public:
  DynLib() = default;
  DynLib(DynLib&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)),
        pinned_(std::exchange(other.pinned_, false)),
        path_(std::move(other.path_)) {}
  DynLib& operator=(DynLib&& other) noexcept {
    if (this != &other) {
      close();
      handle_ = std::exchange(other.handle_, nullptr);
      pinned_ = std::exchange(other.pinned_, false);
      path_ = std::move(other.path_);
    }
    return *this;
  }
  DynLib(const DynLib&) = delete;
  DynLib& operator=(const DynLib&) = delete;
  ~DynLib() { close(); }

  // Windows searches only the application directory, System32, the library's own directory and the
  // directories registered with add_search_directory; PATH is deliberately not consulted, so a stray
  // copy of a vendor DLL elsewhere on PATH cannot be picked up. Other platforms use the loader's
  // normal rules. The path must be absolute.
  static Result<DynLib> open(const std::filesystem::path& absolute_path);

  // Registers a directory the loader may resolve dependencies from (a vendor runtime's bin folder).
  // No-op where the loader has no equivalent (use RPATH or LD_LIBRARY_PATH there).
  static Status add_search_directory(const std::filesystem::path& absolute_dir);

  Result<void*> symbol(const char* name) const;

  template <class Fn>
  Result<Fn> symbol_as(const char* name) const {
    auto raw = symbol(name);
    if (!raw) return std::move(raw).take_error();
    return reinterpret_cast<Fn>(raw.value());
  }

  // After this call the destructor leaves the library mapped: it stays loaded until the process ends. For a
  // library whose code has run and may have left state behind (a backend plugin keeps tables, and a vendor
  // runtime may hold callbacks that point into it), unloading is never safe.
  void pin() noexcept { pinned_ = true; }
  bool pinned() const noexcept { return pinned_; }

  bool valid() const noexcept { return handle_ != nullptr; }
  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  void close() noexcept;

  void* handle_{nullptr};
  bool pinned_{false};
  std::filesystem::path path_;
};

}  // namespace zethus
