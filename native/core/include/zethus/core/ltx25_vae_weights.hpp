// What the LTX 2.5 convolutional decoders (the video VAE decoder, the audio VAE decoder) read their weights through: one convolution as
// the operations take it, and the source that makes it from a checkpoint or from a test.
//
// A convolution is stored by the checkpoints as [out, in, k...] and the CONV operation takes [out, k0, k1, k2, in] (the taps of the
// kernel before the input channel, the three axes of the operation whatever the network's own rank: a 2D network's kernel is
// [k0, k1, 1]); a source delivers the second layout, in float32, and the decoder converts to its activation type when it uploads.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "zethus/formats/dtype.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// One convolution of a decoder: the key stem inside the file (without the decoder's prefix and the trailing ".conv") and the channel
// counts and kernel the plan needs of it. Every convolution has a bias.
struct VaeConvSpec {
  std::string stem;
  std::uint32_t in_channels{0};
  std::uint32_t out_channels{0};
  std::array<std::uint32_t, 3> kernel{3, 3, 3};
};

// One convolution as a weight source decodes it, in the layout the operations take: weight [out, k0, k1, k2, in], bias [out].
struct ConvWeights {
  std::uint32_t out_channels{0};
  std::uint32_t in_channels{0};
  std::array<std::uint32_t, 3> kernel{3, 3, 3};
  std::vector<float> weight;
  std::vector<float> bias;
};

// One convolution as its source stores it: [out, in, k...] in `weight_type` and [out] in `bias_type` (F32, BF16 or F16), the bytes in memory the source keeps
// for as long as it lives (a mapped checkpoint). The kernel is the operation's three axes, as in ConvWeights.
struct StoredConv {
  std::uint32_t out_channels{0};
  std::uint32_t in_channels{0};
  std::array<std::uint32_t, 3> kernel{3, 3, 3};
  DType weight_type{DType::F32};
  std::span<const std::byte> weight;
  DType bias_type{DType::F32};
  std::span<const std::byte> bias;
};

// The per-channel statistics of a latent: the latent is stored normalised, `x * std-of-means + mean-of-means` undoes it.
enum class VaeStatistic : std::uint8_t { StdOfMeans, MeanOfMeans };

class VaeWeightSource {
 public:
  virtual ~VaeWeightSource() = default;
  // The convolution named by `stem` (a convolution spec's stem, see the decoder's plan).
  virtual Result<ConvWeights> conv(const std::string& stem) = 0;
  // The same convolution, read so that a cancel is not held up by it: a source that reads a convolution in pieces asks `cancel` (null: nothing to ask) as
  // `site` between the pieces and ends the read with Errc::Cancelled on a yes (host::ask_cancel, poll_site.hpp; a convolution of a hundred million weights is
  // a second of host work in one piece). The result is conv()'s, bit for bit. A source that does not read in pieces leaves the default, which is conv().
  virtual Result<ConvWeights> conv_polled(const std::string& stem, const std::function<bool()>* cancel, const char* site) {
    (void)cancel;
    (void)site;
    return conv(stem);
  }
  // The same convolution as the source stores it, for a source that holds its tensors in memory that a read costs nothing of (a mapped checkpoint): the
  // refusals are conv()'s, and the decoder makes the device's weights from the stored bytes a block of output channels at a time, with no float32 copy of the
  // tensor in between (ltx25_weight_load.hpp: upload_permuted_conv). What is on the device is what conv() would have put there, bit for bit. A source that
  // makes its values on the call returns no value (the default), and the decoder asks conv_polled().
  virtual Result<std::optional<StoredConv>> stored_conv(const std::string& stem) {
    (void)stem;
    return std::optional<StoredConv>{};
  }
  // The latent's per-channel statistics, one value per latent channel (per token channel for the audio decoder).
  virtual Result<std::vector<float>> statistic(VaeStatistic which) = 0;
};

}  // namespace zethus::ltx25
