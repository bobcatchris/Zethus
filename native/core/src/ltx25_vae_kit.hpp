// What the LTX 2.5 convolutional decoders (the video VAE decoder, the audio VAE decoder) share: reading a convolution from a checkpoint,
// the activation buffers a graph of CONV, ROW_NORM, ADD and DEPTH_TO_SPACE steps rotates through, and the four operations described to
// the plugin. Internal to zethus_ltx25; it is not installed and not part of the library's interface.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ltx25_device.hpp"
#include "zethus/core/backend_host.hpp"
#include "zethus/core/ltx25_vae_weights.hpp"
#include "zethus/formats/dtype.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25::detail {

// The operations index their tensors with 32 bits; a graph whose largest tensor has more elements than that is refused up front, with a
// message that says what to do, instead of by an operation deep inside.
inline constexpr std::uint64_t kVaeMaxElements = (std::uint64_t{1} << 31) - 1;

// The element counts of an absurd extent must not wrap around into a small number that passes a limit check.
std::uint64_t sat_mul(std::uint64_t a, std::uint64_t b) noexcept;

double seconds_since(std::chrono::steady_clock::time_point start) noexcept;

// 'key', for messages.
std::string quote_key(const std::string& key);

// ------------------------------------------------------------------------------------------------------------------------ reading

// The convolution `weight_key` / `bias_key` of `file` in the layout the operations take. The checkpoint's weight has rank 2 + `kernel_axes`
// ([out, in, k0, k1, k2] for 3, [out, in, k0, k1] for 2: the missing axes of the operation's kernel are 1), is F32, BF16 or F16 and is
// converted to float32; the bias is [out]. Anything else is refused by name; `reader` ("video decoder") says who is asking.
Result<ConvWeights> read_conv_tensors(const SafetensorsFile& file, const std::string& weight_key, const std::string& bias_key,
                                      std::uint32_t kernel_axes, const char* reader);

// ---------------------------------------------------------------------------------------------------------------------- operations

// A convolution on the device: the weight in the activation type, and the bias when the convolution has one.
struct ConvDevice {
  std::optional<host::Buffer> weight;
  std::optional<host::Buffer> bias;
};

// The geometry of one CONV; strides and dilations are 1 (a decoder's convolutions all are).
struct ConvCall {
  std::array<std::uint32_t, 3> extent{1, 1, 1};  // the input's [E0, E1, E2]
  std::uint32_t in_channels{0};
  std::uint32_t out_channels{0};
  std::array<std::uint32_t, 3> kernel{1, 1, 1};
  std::array<std::uint32_t, 3> pad_before{0, 0, 0};
  std::array<std::uint32_t, 3> pad_after{0, 0, 0};
  std::uint32_t flags{0};  // ZETHUS_CONV_*; the bias is read when ZETHUS_CONV_BIAS is set
};

// The device side of a decoder: the context, the activation type, the weights uploaded so far and `kSlots` activation buffers of one size
// that the steps rotate through. Not thread safe.
class VaeKit {
 public:
  static constexpr std::size_t kSlots = 3;

  VaeKit() = default;
  // `label` starts every message ("LTX 2.5 video decoder").
  VaeKit(host::Context& context, DType activation, std::string label);

  DType act() const noexcept { return act_; }
  std::uint64_t act_bytes() const noexcept { return dtype_size(act_); }
  std::uint64_t weight_bytes() const noexcept { return weight_bytes_; }
  const std::string& label() const noexcept { return label_; }
  host::Context& context() const noexcept { return *ctx_; }

  // Weights: values stored in the activation type on the device (counted in weight_bytes()).
  Result<host::Buffer> upload_weights(std::span<const float> values);

  // The activation buffers: at least `elements` of the activation type each, reallocated only when a larger tensor needs it.
  Status ensure_slots(std::uint64_t elements);
  const host::Buffer& slot(std::size_t index) const { return *slots_[index]; }

  Status upload(const host::Buffer& dst, std::span<const float> values) const;
  Result<std::vector<float>> fetch(const host::Buffer& src, std::uint64_t elements) const;

  // y = conv(x) with the weights `w`; y is distinct from x.
  Status conv(const ConvCall& call, const ConvDevice& w, const host::Buffer& x, const host::Buffer& y) const;
  // y = silu(x / sqrt(mean over the channels of x^2 + eps)) over `rows` rows of `channels`; y may be x.
  Status norm_act(std::uint64_t rows, std::uint32_t channels, float eps, const host::Buffer& x, const host::Buffer& y) const;
  // y = x + a over `rows` rows of `channels`; y may be x, not a.
  Status add(std::uint64_t rows, std::uint32_t channels, const host::Buffer& x, const host::Buffer& a, const host::Buffer& y) const;
  // The pixel shuffle of a tensor of extent `extent` and out_channels * prod(block) channels; y is distinct from x.
  Status shuffle(const std::array<std::uint32_t, 3>& extent, std::uint32_t out_channels, const std::array<std::uint32_t, 3>& block,
                 bool drop_first, bool width_first, const host::Buffer& x, const host::Buffer& y) const;

 private:
  zethus_op_desc base_desc(zethus_op_kind kind) const;

  host::Context* ctx_{nullptr};
  DType act_{DType::BF16};
  std::string label_;
  std::uint64_t weight_bytes_{0};
  std::array<std::optional<host::Buffer>, kSlots> slots_;
  std::uint64_t slot_elements_{0};
};

}  // namespace zethus::ltx25::detail
