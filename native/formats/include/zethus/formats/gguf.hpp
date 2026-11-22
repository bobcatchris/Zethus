// A bounded, strict, read-only GGUF reader, plus the ggml-exact Q6_K dequantizer.
//
// GGUF (the format defined by ggml) layout, all integers little-endian:
//   - header: magic "GGUF", u32 version (2 or 3), u64 tensor_count, u64 metadata_kv_count
//   - metadata: per entry a string key, a u32 value type, and the value (strings and arrays are
//     length-prefixed; an array carries its element type and element count first)
//   - tensor infos: per tensor a string name, u32 n_dims, n_dims u64 dimensions in ggml `ne`
//     order (fastest-varying dimension first, so the row-major shape is the reverse), a u32
//     ggml type, and a u64 offset relative to the start of the tensor data region
//   - tensor data: starts at the header end aligned up to `general.alignment` (default 32)
//
// Everything in the header is attacker-controlled, so before any tensor is exposed the reader
// proves, with overflow-checked arithmetic, that names are unique and well formed, that every
// tensor's byte size follows from its shape and type, and that the tensors lie inside the data
// region without overlapping (alignment gaps between tensors are legal in GGUF).
//
// Only the types this build reads are accepted: F32, F16, BF16, Q4_K and Q6_K. Any other ggml type is
// rejected as Errc::Unsupported naming the tensor and the type, so a future type is a deliberate
// addition (one type-table entry plus its decoder), never a silent misread.
//
// parse_gguf_header is a pure function of the bytes it is given, so malformed and hostile inputs
// are tested without touching a disk.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"  // kMaxTensorRank
#include "zethus/runtime/mapped_file.hpp"
#include "zethus/runtime/result.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus {

// ggml type codes (GGMLQuantizationType in gguf-py / ggml.h). Only the four this build reads are
// listed; gguf_type_name() names the well-known rest for error messages.
enum class GgufType : std::uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_K = 12,
  Q6_K = 14,
  BF16 = 30,
  Invalid = 0xffffffffu,
};

const char* gguf_type_name(std::uint32_t code) noexcept;
bool gguf_type_supported(std::uint32_t code) noexcept;

// Q6_K: blocks of 256 weights in 210 bytes (ql[128] low nibbles, qh[64] high bit pairs,
// int8 scales[16], one fp16 super-block scale d).
inline constexpr std::uint64_t kQ6KBlockElements = 256;
inline constexpr std::uint64_t kQ6KBlockBytes = 210;

// Q4_K: blocks of 256 weights in 144 bytes (fp16 d, fp16 dmin, 12 packed 6-bit scale/min bytes,
// 128 quantized nibbles). Q4_K_M files mix these with Q6_K blocks for the sensitive tensors.
inline constexpr std::uint64_t kQ4KBlockElements = 256;
inline constexpr std::uint64_t kQ4KBlockBytes = 144;

struct GgufLimits {
  std::uint32_t max_tensors = 200'000;
  std::uint32_t max_metadata = 100'000;
  std::uint32_t max_name_bytes = 4096;
  std::uint64_t max_string_bytes = 16ull << 20;
  std::uint64_t max_array_elements = 1ull << 20;
};

enum class GgufMetadataType : std::uint32_t {
  UInt8 = 0,
  Int8 = 1,
  UInt16 = 2,
  Int16 = 3,
  UInt32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
  UInt64 = 10,
  Int64 = 11,
  Float64 = 12,
  Invalid = 0xffffffffu,
};

struct GgufMetadataValue {
  GgufMetadataType type{GgufMetadataType::Invalid};
  std::string text;                  // String values; empty otherwise
  std::uint64_t u64{0};              // unsigned integer values
  std::int64_t i64{0};               // signed integer values
  double f64{0.0};                   // Float32 / Float64 values
  bool boolean{false};               // Bool values
  GgufMetadataType array_type{GgufMetadataType::Invalid};  // Array element type
  std::uint64_t array_length{0};                           // Array element count
};

struct GgufTensorInfo {
  std::string name;
  GgufType type{GgufType::Invalid};
  std::uint32_t rank{0};
  std::array<std::uint64_t, kMaxTensorRank> dims{};  // ggml `ne` order (fastest first)
  std::uint64_t element_count{0};
  std::uint64_t nbytes{0};
  std::uint64_t data_offset{0};  // offset inside the data region
  std::uint64_t file_offset{0};  // absolute offset of the first byte in the file

  std::span<const std::uint64_t> ne() const noexcept { return {dims.data(), rank}; }
  // The row-major (torch-style) shape: ggml dims reversed.
  std::uint64_t row_major_dim(std::uint32_t i) const noexcept { return dims[rank - 1 - i]; }
};

struct GgufIndex {
  std::uint64_t file_size{0};
  std::uint32_t version{0};
  std::uint64_t header_end{0};   // first byte after the tensor infos
  std::uint64_t data_offset{0};  // header_end aligned up to the file's alignment
  std::uint64_t data_size{0};    // file_size - data_offset
  std::uint32_t alignment{32};
  std::vector<GgufTensorInfo> tensors;  // ordered by data_offset, ties broken by name
  std::vector<std::pair<std::string, GgufMetadataValue>> metadata;  // in file order
  std::unordered_map<std::string, std::uint32_t, StringHash, std::equal_to<>> by_name;
  std::unordered_map<std::string, std::uint32_t, StringHash, std::equal_to<>> metadata_by_key;

  const GgufTensorInfo* find(std::string_view name) const;
  const GgufMetadataValue* find_metadata(std::string_view key) const;
  std::optional<std::string_view> metadata_string(std::string_view key) const;
  std::optional<std::uint32_t> metadata_u32(std::string_view key) const;
};

// file_prefix must hold the whole header (through the last tensor info). file_size is the size of
// the whole file, which may be far larger than the prefix. Corrupt or hostile input yields
// Errc::Corrupt, a bound that is exceeded yields Errc::LimitExceeded, a ggml type this loader does
// not read yields Errc::Unsupported; a prefix that ends inside the header is the caller's mistake
// (Errc::InvalidArgument).
Result<GgufIndex> parse_gguf_header(std::span<const std::byte> file_prefix, std::uint64_t file_size,
                                    const GgufLimits& limits = {});

// ggml-exact Q6_K dequantization: y = (d * sc) * (q - 32) computed in float32, with d the fp16
// super-block scale, sc the int8 sub-block scale, q the reconstructed 6-bit value. No FMA and no
// intermediate rounding to a 16-bit type, so a device kernel can be held to the same bits.
// `blocks` must be a whole number of 210-byte blocks and `out` exactly 256 floats per block.
Status dequantize_q6_k(std::span<const std::byte> blocks, std::span<float> out);
// As above, with the single permitted rounding: float32 -> bf16 / f16, round-to-nearest-even.
Status dequantize_q6_k_bf16(std::span<const std::byte> blocks, std::span<std::uint16_t> out);
Status dequantize_q6_k_f16(std::span<const std::byte> blocks, std::span<std::uint16_t> out);

// ggml-exact Q4_K dequantization: for each of the four 64-weight super-blocks the 6-bit
// (scale, min) pair is unpacked from the 12 packed bytes, and each weight is
//   w = d * sc * q - dmin * mn   (q = nibble 0..15), in float32 with one rounding at the end.
// `blocks` must be a whole number of 144-byte blocks and `out` exactly 256 values per block.
Status dequantize_q4_k(std::span<const std::byte> blocks, std::span<float> out);
Status dequantize_q4_k_bf16(std::span<const std::byte> blocks, std::span<std::uint16_t> out);
Status dequantize_q4_k_f16(std::span<const std::byte> blocks, std::span<std::uint16_t> out);

class GgufFile {
 public:
  static Result<GgufFile> open(const std::filesystem::path& path, const GgufLimits& limits = {});

  // Z-819 O1 (Ruling 921): the mapping is given back before the object dies, as SafetensorsFile::close.
  void close() noexcept { file_.reset(); }
  bool closed() const noexcept { return file_ == nullptr; }

  const std::filesystem::path& path() const noexcept {
    static const std::filesystem::path empty;
    return file_ ? file_->path() : empty;
  }
  const GgufIndex& index() const noexcept { return index_; }
  std::shared_ptr<const MappedFile> mapping() const noexcept { return file_; }

  // Zero-copy view of a tensor's bytes. It stays valid while the mapping (or a copy of mapping()) lives.
  Result<std::span<const std::byte>> tensor_bytes(const GgufTensorInfo& tensor) const;

  // Copies dst.size() bytes starting offset bytes into the tensor. Bounds-checked.
  Status copy_tensor_range(const GgufTensorInfo& tensor, std::uint64_t offset, std::span<std::byte> dst) const;

 private:
  GgufFile(std::shared_ptr<const MappedFile> file, GgufIndex index)
      : file_(std::move(file)), index_(std::move(index)) {}

  std::shared_ptr<const MappedFile> file_;
  GgufIndex index_;
};

}  // namespace zethus
