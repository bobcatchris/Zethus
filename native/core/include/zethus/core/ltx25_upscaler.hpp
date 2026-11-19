// The LTX 2.5 latent upscalers: what the engine runs between the two denoising stages to double the video latent
// (ltx_core/model/upsampler/model.py: LatentUpsampler, in the spatial checkpoint's case also wrapped by the
// pipeline's per-channel-statistics normalisation, which is the caller's step, not this component's). Two
// checkpoints share the architecture: the spatial upscaler (1024 mid channels, a per-frame 2D convolution and
// pixel shuffle, the grid (F, H, W) -> (F, 2H, 2W)) and the temporal upscaler (512 mid channels, a 3D convolution
// and pixel shuffle over the frame axis with the first frame dropped, (F, H, W) -> (2F - 1, H, W)).
//
//   x = SiLU(GroupNorm(initial_conv(latent)))     128 -> mid channels, 3x3x3 convolutions throughout
//   x = ResBlock^4(x)                             conv -> GroupNorm -> SiLU -> conv -> GroupNorm, then
//                                                 SiLU(x + residual); 32 norm groups
//   x = shuffle(upsample_conv(x))                 spatial: per-frame conv to 4*mid, shuffle (1, 2, 2);
//                                                 temporal: conv to 2*mid, shuffle (2, 1, 1), first frame dropped
//   x = ResBlock^4(x)
//   out = final_conv(x)                           mid -> 128
//
// Everything runs through the backend plugin on the operations of ABI 1.2/1.3 (CONV, DEPTH_TO_SPACE, ADD,
// ROW_NORM, MUL). GroupNorm is the one piece with no direct operation: its two statistics per group (the mean
// and the mean of squares over the group's channels and every position) are a convolution whose kernel covers
// the whole grid, grouped by the norm groups, run once on the tensor and once on its square (MUL); the 64
// resulting values per norm are read back, and the normalisation itself is applied on the device as a per-channel
// affine (ROW_NORM with WEIGHT and SHIFT, the SiLU folded into the same call where the engine has one). Only
// those statistics cross to the host; every activation stays on the device. Weights are uploaded once by
// create(). Not thread safe. The context and the weight source must outlive the upscaler.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/core/backend_host.hpp"
#include "zethus/formats/safetensors.hpp"

namespace zethus::ltx25 {

// The latent grid an upscaler consumes: frames, height, width (the channel count is the dimensions').
struct UpscalerGrid {
  std::uint32_t frames{0};
  std::uint32_t height{0};
  std::uint32_t width{0};

  bool operator==(const UpscalerGrid&) const = default;
};

// Which LatentUpsampler a checkpoint holds, as its embedded config declares it.
struct LatentUpscalerDims {
  std::uint32_t in_channels{128};
  std::uint32_t mid_channels{512};
  std::uint32_t blocks_per_stage{4};  // residual blocks before and after the shuffle
  std::uint32_t norm_groups{32};      // GroupNorm groups of every norm (the model's constant)
  bool spatial{true};                 // double height and width
  bool temporal{false};               // double the frames (minus the dropped first frame)

  // The grid a run produces.
  UpscalerGrid output_grid(UpscalerGrid in) const noexcept {
    if (temporal) return {2 * in.frames - 1, in.height, in.width};
    return {in.frames, 2 * in.height, 2 * in.width};
  }
};

// The two checkpoints of the family, as their embedded configs declare them.
LatentUpscalerDims ltx25_spatial_upscaler_dims();
LatentUpscalerDims ltx25_temporal_upscaler_dims();

// Where an upscaler's weights come from: the tensor of checkpoint name `name` ("initial_conv.weight",
// "res_blocks.0.conv1.weight", "upsampler.0.weight", ...) with exactly the given shape, as float32 values. The
// shape is [out, in, k...] as the checkpoint stores it. Errors are reported, never substituted.
class UpscalerWeightSource {
 public:
  virtual ~UpscalerWeightSource() = default;
  virtual Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) = 0;

  // A tensor as the source holds it: its element type (F32, BF16 or F16) and its bytes, in memory the source keeps for as long as it lives.
  struct Stored {
    DType dtype{DType::F32};
    std::span<const std::byte> bytes;
  };
  // The tensor `name` as stored, for a source that holds its tensors in memory that costs nothing to read (a mapped checkpoint): the same checks as
  // tensor(), the same refusals, and the bytes in place of a float32 copy of them. The loader then makes the device's copy from the stored bytes, a block
  // at a time, and the weights on the device are the ones tensor() would have given. A source that makes its values on the call returns no value here
  // (the default), and the loader asks tensor() for them.
  virtual Result<std::optional<Stored>> stored(const std::string& name, std::span<const std::uint64_t> shape) {
    (void)name;
    (void)shape;
    return std::optional<Stored>{};
  }
};

// The weights of an upscaler checkpoint file, read tensor by tensor (its keys carry no prefix). The file must
// outlive the source. F32, BF16 and F16 tensors are read; anything else is refused by name.
class CheckpointUpscalerSource final : public UpscalerWeightSource {
 public:
  explicit CheckpointUpscalerSource(const SafetensorsFile& file) : file_(file) {}
  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override;
  Result<std::optional<Stored>> stored(const std::string& name, std::span<const std::uint64_t> shape) override;

 private:
  const SafetensorsFile& file_;
};

class LatentUpscaler {
 public:
  // Reads and uploads every weight. `activation` is F32 or BF16.
  //
  // `cancel` (null: nothing to ask) is asked before every tensor and between the blocks of a big one's permute and copy to the device (ltx25_weight_load.hpp:
  // blocks of a few million weights, so a few milliseconds of host work between two asks): a yes ends the create with Errc::Cancelled and nothing is kept.
  static Result<LatentUpscaler> create(host::Context& context, const LatentUpscalerDims& dims, DType activation, UpscalerWeightSource& weights,
                                       const std::function<bool()>* cancel = nullptr);

  LatentUpscaler(LatentUpscaler&&) noexcept;
  LatentUpscaler& operator=(LatentUpscaler&&) noexcept;
  LatentUpscaler(const LatentUpscaler&) = delete;
  LatentUpscaler& operator=(const LatentUpscaler&) = delete;
  ~LatentUpscaler();

  const LatentUpscalerDims& dims() const noexcept;
  DType activation() const noexcept;

  // Upscales `latent` ([frames, height, width, in_channels], channels last) on `grid`. The result is the
  // upscaled latent on dims().output_grid(grid), same layout.
  //
  // `cancel` (null: nothing to ask) is asked before every operation of the run (host::PacedOps, paced_ops.hpp): a yes ends the run with Errc::Cancelled,
  // nothing queued after it, and the upscaler stays usable. `run_ahead_ms` is the milliseconds of the device's work the run may queue ahead of the host
  // (negative: ZETHUS_LTX_RUN_AHEAD_MS, else 30; 0: no bound; a run with no cancel to ask is not paced: nothing is read, so nothing is bounded).
  Result<std::vector<float>> run(std::span<const float> latent, UpscalerGrid grid, const std::function<bool()>* cancel = nullptr,
                                 double run_ahead_ms = -1.0);

 private:
  struct Impl;
  explicit LatentUpscaler(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace zethus::ltx25
