#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::core::ph3 {

struct Ph3TextConfig {
  std::uint32_t vocab_size{151936};
  std::uint32_t hidden_size{2560};
  std::uint32_t intermediate_size{9728};
  std::uint32_t num_layers{36};
  std::uint32_t num_heads{32};
  std::uint32_t num_kv_heads{8};
  std::uint32_t head_dim{128};
  float rms_norm_eps{1e-6F};
  double rope_theta{5000000.0};
};

struct Ph3TextOutput {
  std::vector<float> hidden_states;
  std::vector<std::uint8_t> tags;
  std::vector<std::int64_t> token_ids;
  std::uint32_t num_tokens{0};
  std::uint32_t hidden_size{5120};
};

class Ph3TextEncoder {
 public:
  static Result<std::unique_ptr<Ph3TextEncoder>> load(const std::filesystem::path& checkpoint_path,
                                                      const std::filesystem::path& tokenizer_path,
                                                      const std::filesystem::path& config_path,
                                                      const std::function<bool()>& cancel = {});

  virtual ~Ph3TextEncoder() = default;

  virtual Result<Ph3TextOutput> encode(std::string_view prompt,
                                       const std::function<bool()>& cancel = {}) = 0;
};

}  // namespace zethus::core::ph3
