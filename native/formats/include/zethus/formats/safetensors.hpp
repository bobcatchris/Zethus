// A bounded, strict, read-only safetensors reader.
//
// File layout: an 8-byte little-endian header length N, N bytes of JSON, then the tensor data. The
// JSON maps tensor names to {"dtype", "shape", "data_offsets": [begin, end]} (offsets are relative to
// the start of the data region) plus an optional "__metadata__" object of strings.
//
// Everything in the header is attacker-controlled, so before any tensor is exposed the reader proves
// that the header is well formed and that the tensors tile the data region exactly:
//
//   - the header length, tensor count, name length, rank and JSON size are within configured bounds;
//   - the JSON is strict (see json.hpp): valid UTF-8, no duplicate keys, integers kept exact;
//   - every tensor has exactly the fields dtype, shape and data_offsets, a supported dtype, and a
//     name that is non-empty and has no NUL byte;
//   - element counts and byte sizes are computed with overflow checking, and the offsets span exactly
//     elements * element_size bytes;
//   - sorted by offset the tensors start at 0, leave no gap, never overlap, and end exactly at the end
//     of the file. A zero-size tensor is legal; anything else is rejected, including trailing bytes.
//
// parse_safetensors_header is a pure function of the bytes it is given, so malformed and hostile
// inputs (and file sizes far beyond what could be allocated) are tested without touching a disk.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/formats/json.hpp"
#include "zethus/runtime/mapped_file.hpp"
#include "zethus/runtime/result.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus {

inline constexpr std::size_t kMaxTensorRank = 8;

struct SafetensorsLimits {
  std::uint64_t max_header_bytes = 100'000'000;  // the reference implementation's cap
  std::uint32_t max_tensors = 200'000;
  std::uint32_t max_name_bytes = 4096;
  json::ParseLimits json{};
};

struct TensorInfo {
  std::string name;
  DType dtype{DType::Invalid};
  std::uint32_t rank{0};
  std::array<std::uint64_t, kMaxTensorRank> dims{};
  std::uint64_t element_count{0};
  std::uint64_t nbytes{0};
  std::uint64_t data_begin{0};   // offset inside the data region
  std::uint64_t data_end{0};
  std::uint64_t file_offset{0};  // absolute offset of the first byte in the file

  std::span<const std::uint64_t> shape() const noexcept { return {dims.data(), rank}; }
};

struct SafetensorsIndex {
  std::uint64_t file_size{0};
  std::uint64_t header_length{0};  // the JSON, without the 8-byte length prefix
  std::uint64_t data_offset{0};    // 8 + header_length
  std::uint64_t data_size{0};      // file_size - data_offset
  std::vector<TensorInfo> tensors; // ordered by data_begin, ties broken by name
  std::vector<std::pair<std::string, std::string>> metadata;  // "__metadata__", in file order
  std::unordered_map<std::string, std::uint32_t, StringHash, std::equal_to<>> by_name;  // index into tensors

  const TensorInfo* find(std::string_view name) const;
  const std::string* find_metadata(std::string_view key) const;
  // True when the tensor's first byte is a multiple of its element size.
  bool is_naturally_aligned(const TensorInfo& t) const noexcept;
};

// file_prefix must hold at least the 8-byte length and the header. file_size is the size of the whole
// file, which may be far larger than the prefix. Corrupt or hostile input yields Errc::Corrupt, a
// bound that is exceeded yields Errc::LimitExceeded, a dtype this loader does not read yields
// Errc::Unsupported; a prefix that is too short for a header the file claims to have is the caller's
// mistake (Errc::InvalidArgument).
Result<SafetensorsIndex> parse_safetensors_header(std::span<const std::byte> file_prefix, std::uint64_t file_size,
                                                  const SafetensorsLimits& limits = {});

// A span of a tensor's bytes, for staging a large tensor in bounded pieces.
struct ByteRange {
  std::uint64_t offset;  // inside the tensor
  std::uint64_t length;
};

// Splits [0, nbytes) of the tensor into consecutive pieces of at most max_chunk_bytes, each a whole
// number of unit_bytes (the element size when 0; pass a row size to keep rows intact).
Result<std::vector<ByteRange>> plan_chunks(const TensorInfo& tensor, std::uint64_t max_chunk_bytes,
                                           std::uint64_t unit_bytes = 0);

class SafetensorsFile {
 public:
  static Result<SafetensorsFile> open(const std::filesystem::path& path, const SafetensorsLimits& limits = {});

  // Z-819 O1 (Ruling 921): the mapping is given back before the object dies, so a stage's checkpoint view stops being resident the
  // moment its stage ends instead of at the runner's destruction. Idempotent; every later tensor_bytes names the closed state.
  void close() noexcept { file_.reset(); }
  bool closed() const noexcept { return file_ == nullptr; }

  const std::filesystem::path& path() const noexcept {
    static const std::filesystem::path empty;
    return file_ ? file_->path() : empty;
  }
  const SafetensorsIndex& index() const noexcept { return index_; }
  std::shared_ptr<const MappedFile> mapping() const noexcept { return file_; }

  // Zero-copy view of a tensor's bytes. It stays valid while the mapping (or a copy of mapping()) lives.
  Result<std::span<const std::byte>> tensor_bytes(const TensorInfo& tensor) const;

  // Copies dst.size() bytes starting offset bytes into the tensor. Bounds-checked.
  Status copy_tensor_range(const TensorInfo& tensor, std::uint64_t offset, std::span<std::byte> dst) const;

 private:
  SafetensorsFile(std::shared_ptr<const MappedFile> file, SafetensorsIndex index)
      : file_(std::move(file)), index_(std::move(index)) {}

  std::shared_ptr<const MappedFile> file_;
  SafetensorsIndex index_;
};

}  // namespace zethus
