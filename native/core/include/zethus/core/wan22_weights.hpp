#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "zethus/core/wan22_block.hpp"
#include "zethus/formats/safetensors.hpp"

namespace zethus::wan22 {

// The caller keeps the file mapping alive because raw I8 payloads are borrowed.
class MappedQuantoBlock {
 public:
  static Result<MappedQuantoBlock> open(const SafetensorsFile& file, std::uint32_t block_index,
                                       models::wan22::BlockConfig config = {},
                                       const std::function<bool()>& cancel = {});

  MappedQuantoBlock(MappedQuantoBlock&&) noexcept = default;
  MappedQuantoBlock& operator=(MappedQuantoBlock&&) noexcept = default;
  MappedQuantoBlock(const MappedQuantoBlock&) = delete;
  MappedQuantoBlock& operator=(const MappedQuantoBlock&) = delete;

  QuantoBlockView view() const noexcept;

 private:
  struct Linear {
    std::uint32_t out{0}, in{0};
    std::span<const std::int8_t> data;
    std::vector<float> scale, bias;
  };

  MappedQuantoBlock() = default;
  std::array<Linear, 10> linears_;
  std::array<std::vector<float>, 7> parameters_;
};

}
