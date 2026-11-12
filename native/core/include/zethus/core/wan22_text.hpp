// Pretokenized Wan UMT5 encoder. No tokenizer, transformer padding, or GPU qualification is implied.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/safetensors.hpp"

namespace zethus::wan22 {

struct Umt5Config {
  std::uint32_t vocab{256384}, dim{4096}, dim_attn{4096}, ffn_dim{10240};
  std::uint32_t num_heads{64}, num_blocks{24}, num_buckets{32}, max_distance{128};
  float eps{1e-6f};
  bool shared_pos{false};
};

struct TextOptions {
  DType activation{DType::BF16};  // legacy boundary roundings; F32 is an optional numerical mode
  std::uint32_t tokens{512};     // full fixed padded sequence, including masked query rows
  std::uint32_t query_chunk{32};
  std::uint64_t score_budget_elements{1ull << 20};
  std::string gemm_implementation;
};

// Metadata only: validates all requested globals and blocks, ignores other scope. No tensor_bytes or allocation.
Status validate_umt5_checkpoint(const SafetensorsIndex& index, const Umt5Config& config = {},
                                const std::function<bool()>& cancel = {});
// Signed k-q, bidirectional float32 log buckets. Config must satisfy validate_umt5_checkpoint's geometry rules.
std::uint32_t umt5_relative_bucket(std::int32_t relative, std::uint32_t buckets = 32,
                                  std::uint32_t max_distance = 128) noexcept;

struct TextDeviceView {
  host::BufferRef values;
  std::uint32_t rows{0}, dim{0};
  DType dtype{DType::Invalid};
};

// Owns a mapped checkpoint, small decoded metadata, one reusable device block weight set and fixed scratch.
// Context must outlive this object. Calls are serial on the context's driving thread, not reentrant.
class Wan22TextEncoder {
 public:
  static Result<Wan22TextEncoder> create(host::Context& context,
                                        std::shared_ptr<const SafetensorsFile> checkpoint,
                                        Umt5Config config = {}, TextOptions options = {},
                                        const std::function<bool()>& cancel = {});
  Wan22TextEncoder(Wan22TextEncoder&&) noexcept;
  Wan22TextEncoder& operator=(Wan22TextEncoder&&) noexcept;
  Wan22TextEncoder(const Wan22TextEncoder&) = delete;
  Wan22TextEncoder& operator=(const Wan22TextEncoder&) = delete;
  ~Wan22TextEncoder();

  // Mask form requires exactly options.tokens IDs and a 1-prefix/0-suffix mask. Every ID, including padding, is read.
  // Length form accepts valid_length <= ids.size() <= tokens; missing IDs are padded with ID 0.
  // Device results refer to the encoder's owned published bank (not scratch), valid until the NEXT SUCCESS or destruction.
  // Moves preserve views. Errors/cancellation drain work and leave the previous published bank and shape untouched.
  Result<TextDeviceView> encode_device(std::span<const std::int64_t> ids, std::span<const std::uint8_t> prefix_mask,
                                       const std::function<bool()>& cancel = {});
  Result<TextDeviceView> encode_device(std::span<const std::int64_t> ids, std::uint32_t valid_length,
                                       const std::function<bool()>& cancel = {});
  Result<std::vector<float>> encode(std::span<const std::int64_t> ids, std::span<const std::uint8_t> prefix_mask,
                                    const std::function<bool()>& cancel = {});
  Result<std::vector<float>> encode(std::span<const std::int64_t> ids, std::uint32_t valid_length,
                                    const std::function<bool()>& cancel = {});
  TextDeviceView output() const noexcept;  // empty until first success; already synchronized

 private:
  struct Impl;
  explicit Wan22TextEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::wan22
