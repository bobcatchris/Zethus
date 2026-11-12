#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "zethus/core/wan22_block.hpp"
#include "zethus/models/wan22_model.hpp"

namespace zethus::wan22 {

using ModelConfig = models::wan22::ModelConfig;
using ModelWeights = models::wan22::ModelWeights;
using ModelGrid = models::wan22::ModelGrid;
using ModelDeviceBlockFn = std::function<Status(std::uint32_t, const ModelGrid&, host::BufferRef,
                                               host::BufferRef, host::BufferRef, host::BufferRef,
                                               const std::function<bool()>&)>;

class Wan22Model {
 public:
  static Result<Wan22Model> create(host::Context& context, const ModelWeights& weights,
                                  ModelConfig config, ModelGrid grid, ModelDeviceBlockFn block,
                                  BlockOptions options = {});
  Wan22Model(Wan22Model&&) noexcept;
  Wan22Model& operator=(Wan22Model&&) noexcept;
  Wan22Model(const Wan22Model&) = delete;
  Wan22Model& operator=(const Wan22Model&) = delete;
  ~Wan22Model();

  Status forward_device(host::BufferRef packed_input, host::BufferRef padded_raw_text,
                        std::int64_t timestep, host::BufferRef output,
                        const std::function<bool()>& cancel = {});
  Result<std::vector<float>> forward(std::span<const float> input, std::span<const float> text,
                                     std::int64_t timestep, const std::function<bool()>& cancel = {});

 private:
  struct Impl;
  explicit Wan22Model(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}
