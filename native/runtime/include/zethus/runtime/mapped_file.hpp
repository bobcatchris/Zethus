// Read-only memory mapping of a whole file.
//
// Model weights are opened this way: the operating system pages them in on demand and shares the
// cache with every other reader, and a 20 GB checkpoint costs no resident memory until a tensor is
// copied out. The mapping is immutable; the file is opened so that another process cannot write to it
// while it is mapped, because a weight file that changes underneath a reader is corrupt data, not a
// race to tolerate.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

#include "zethus/runtime/result.hpp"

namespace zethus {

class MappedFile {
 public:
  // An empty file opens successfully and maps to an empty span; the format layer rejects it with a
  // precise message instead of the operating system's generic one.
  static Result<std::shared_ptr<const MappedFile>> open(const std::filesystem::path& path);

  ~MappedFile();
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  std::span<const std::byte> bytes() const noexcept { return {data_, static_cast<std::size_t>(size_)}; }
  std::uint64_t size() const noexcept { return size_; }
  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  MappedFile() = default;

  std::filesystem::path path_;
  const std::byte* data_{nullptr};
  std::uint64_t size_{0};
#if defined(_WIN32)
  void* file_handle_{nullptr};
  void* mapping_handle_{nullptr};
#endif
};

}  // namespace zethus
