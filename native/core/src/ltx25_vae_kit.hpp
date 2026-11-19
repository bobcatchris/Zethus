// What the LTX 2.5 convolutional decoders (the video VAE decoder, the audio VAE decoder) share: reading a convolution from a checkpoint,
// the activation buffers a graph of CONV, ROW_NORM, ADD and DEPTH_TO_SPACE steps rotates through, and the four operations described to
// the plugin. Internal to zethus_ltx25; it is not installed and not part of the library's interface.
#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ltx25_device.hpp"
#include "ltx25_weight_load.hpp"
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

// The convolution `weight_key` / `bias_key` of `file` as the file stores it: the checks and the refusals of read_conv_tensors (which is this and the
// conversion), and the bytes in place of a float32 copy of them. The weight has rank 2 + `kernel_axes`, is F32, BF16 or F16, and the bias is [out].
Result<StoredConv> locate_conv(const SafetensorsFile& file, const std::string& weight_key, const std::string& bias_key, std::uint32_t kernel_axes,
                               const char* reader);

// The convolution `weight_key` / `bias_key` of `file` in the layout the operations take. The checkpoint's weight has rank 2 + `kernel_axes`
// ([out, in, k0, k1, k2] for 3, [out, in, k0, k1] for 2: the missing axes of the operation's kernel are 1), is F32, BF16 or F16 and is
// converted to float32; the bias is [out]. Anything else is refused by name; `reader` ("video decoder") says who is asking. The weight is permuted in
// blocks of `block_elements` of output channels, and `cancel` (null: nothing to ask) is asked as `site` before each block after the first (ltx25_weight_load.hpp):
// a yes is Errc::Cancelled and the read is abandoned. The result is the same whatever the block.
Result<ConvWeights> read_conv_tensors(const SafetensorsFile& file, const std::string& weight_key, const std::string& bias_key,
                                      std::uint32_t kernel_axes, const char* reader, const std::function<bool()>* cancel = nullptr,
                                      const char* site = "", std::uint64_t block_elements = weight_block_elements());

// ---------------------------------------------------------------------------------------------------------------------- operations

// A convolution on the device: the weight in the activation type, and the bias when the convolution has one.
struct ConvDevice {
  std::optional<host::Buffer> weight;
  std::optional<host::Buffer> bias;
};

// The geometry of one CONV; dilations are 1. A decoder's convolutions all have stride 1 and one group; the video encoder's pixel-unshuffle (its
// downsampling blocks' shuffle of the convolution's result and their skip connection) are depthwise convolutions with a stride, which is what `stride`
// and `groups` are for. A call with either left at its default is the call the decoders have always made (the descriptor and the cut are unchanged).
struct ConvCall {
  std::array<std::uint32_t, 3> extent{1, 1, 1};  // the input's [E0, E1, E2]
  std::uint32_t in_channels{0};
  std::uint32_t out_channels{0};
  std::array<std::uint32_t, 3> kernel{1, 1, 1};
  std::array<std::uint32_t, 3> pad_before{0, 0, 0};
  std::array<std::uint32_t, 3> pad_after{0, 0, 0};
  std::array<std::uint32_t, 3> stride{1, 1, 1};
  std::uint32_t groups{1};  // divides both channel counts; the weight is [out, k0, k1, k2, in / groups]
  std::uint32_t flags{0};  // ZETHUS_CONV_*; the bias is read when ZETHUS_CONV_BIAS is set
};

// One piece of a convolution cut along the first axis its output is longer than 1 along (the frames of a video, else its rows): the output rows
// [output_begin, output_end) of that axis, made from the input rows [input_begin, input_end) that their taps reach, with the padding the piece still needs
// at the ends of the whole (its interior edges read real rows, not padding). Every output element is the same sum of the same products in the same order
// whatever piece it falls in, so the pieces together are the whole's output bit for bit.
struct ConvSlab {
  std::uint32_t axis{0};
  std::uint32_t input_begin{0}, input_end{0};
  std::uint32_t output_begin{0}, output_end{0};
  std::uint32_t pad_before{0}, pad_after{0};
  std::uint64_t input_elements_before{0};   // elements of the input before the piece (its offset, in elements of the activation type)
  std::uint64_t output_elements_before{0};  // elements of the output before the piece
};

// The pieces of `call` when it is cut into `wanted` (fewer when its output has fewer rows along the axis; none, a call left whole, when the cut is not
// one this can make: a call with nothing to cut, a pad that is more than the kernel reaches, an axis the input is not contiguous along). Stride and
// dilation of every convolution of a decoder are 1, so the piece boundaries are exact.
std::vector<ConvSlab> cut_conv(const ConvCall& call, std::uint32_t wanted);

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

  // Weights: values stored in the activation type on the device (counted in weight_bytes()). Copied in blocks of `block_elements`, and `cancel` (null:
  // nothing to ask) is asked as `site` before each block after the first (ltx25_weight_load.hpp); a yes is Errc::Cancelled and nothing is kept.
  Result<host::Buffer> upload_weights(std::span<const float> values, const std::function<bool()>* cancel = nullptr, const char* site = "",
                                      std::uint64_t block_elements = weight_block_elements());

  // A convolution from the bytes its source stores (VaeWeightSource::stored_conv) into `dev`: the weight permuted to [out, taps, in] and rounded to the
  // activation type a block of output channels at a time (ltx25_weight_load.hpp: upload_permuted_conv), the bias read and copied; both counted in
  // weight_bytes(). The device holds what upload_weights of the float32 conv() gives, bit for bit. `cancel` is asked as `site` before each block after the
  // first; a yes is Errc::Cancelled and nothing is kept.
  Status upload_stored_conv(const StoredConv& conv, ConvDevice& dev, const std::function<bool()>* cancel = nullptr, const char* site = "",
                            std::uint64_t block_elements = weight_block_elements());

  // The activation buffers: at least `elements` of the activation type each, reallocated only when a larger tensor needs it.
  Status ensure_slots(std::uint64_t elements);
  const host::Buffer& slot(std::size_t index) const { return *slots_[index]; }

  Status upload(const host::Buffer& dst, std::span<const float> values) const;
  Result<std::vector<float>> fetch(const host::Buffer& src, std::uint64_t elements) const;

  // y = conv(x) with the weights `w`; y is distinct from x. With a gate on the context (host::OpGate) that asks for it, the convolution is run in pieces
  // along its leading axis (cut_conv), one operation each, so that none of them holds up a cancel; the result is the same bit for bit.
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
  zethus_op_desc conv_desc(const ConvCall& call) const;

  host::Context* ctx_{nullptr};
  DType act_{DType::BF16};
  std::string label_;
  std::uint64_t weight_bytes_{0};
  ConvScratch scratch_;  // upload_stored_conv's two blocks, kept from one convolution to the next
  std::array<std::optional<host::Buffer>, kSlots> slots_;
  std::uint64_t slot_elements_{0};
};

}  // namespace zethus::ltx25::detail
