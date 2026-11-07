#include "zethus/core/h3_audio_vae.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <utility>

#include "ltx25_weight_load.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3::audio {
namespace {

constexpr const char* kSite = "inside the audio decoder";
constexpr const char* kLabel = "H3 audio VAE decoder";

// The pipeline's latent statistics (backend/engine/models/minimax_h3/audio_vae.py: LATENTS_MEAN, LATENTS_STD), which the checkpoint does not store.
constexpr std::array<double, 32> kLatentsMean = {
    -0.020211687488382354, 0.3876466479950502, -0.04398279799186767, -0.28591514936373,
    0.08179686214561671, -0.35782641352446604, 0.040623809960919084, -0.01552534501956604,
    -0.223362481667332, 0.1821006842509091, 0.2941778783780663, -0.07901167601970885,
    -0.056815072777201, -0.3699028221860095, -0.31616315591624855, 0.5905951377425391,
    -0.052139568068853864, 0.013673160263486295, -0.03691647864630577, 0.09732660653298163,
    -0.3394662328788498, -0.30685677538541667, -0.24504598907458763, -0.034698524462007344,
    0.02868032184767538, -0.21217779266454084, -0.1678263169941987, 0.3221287889040614,
    -0.1223055851554907, 0.4356604928128464, -0.0502599202236253, 0.3979258376211797,
};

constexpr std::array<double, 32> kLatentsStd = {
    1.6895524230479284, 2.76263727217653, 1.7945344281264435, 1.6801681847309828,
    1.6390226546605453, 2.7788298348882177, 1.7659090095747236, 1.6199757612137327,
    2.6336525640336896, 1.8539356672817833, 2.5056497896915633, 1.811019237886178,
    1.9579657790720237, 1.6685498243529284, 1.4922469314453364, 3.298670198067373,
    1.9491804496832168, 1.8720003270431442, 1.8334080103291832, 1.6488070416529093,
    1.6176957696319716, 1.9131449234774398, 1.5695245398428617, 1.6943659940418612,
    1.8318420762504692, 1.5540637421583379, 1.9344930328968526, 1.599198216109855,
    1.718045989838149, 1.6307219190837705, 1.8661226051202384, 1.5613768203168363,
};

double seconds_since(std::chrono::steady_clock::time_point start) noexcept {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

bool ends_with(const std::string& text, const std::string& tail) {
  return text.size() >= tail.size() && text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
}

// The checkpoint's name for a tensor the generator asks for by the LTX checkpoint's name:
//   decoder.ups.<i>.<x>                        -> decoder.ups.<i>.0.<x>          (each upsampler is wrapped in a one-element list)
//   decoder.resblocks.<n>.acts1.<p>.<x>        -> decoder.resblocks.<n>.activations.<2p>.<x>
//   decoder.resblocks.<n>.acts2.<p>.<x>        -> decoder.resblocks.<n>.activations.<2p+1>.<x>
//   decoder.act_post.<x>                       -> decoder.activation_post.<x>
// Everything else keeps its name.
std::string checkpoint_name(const std::string& name) {
  const std::string ups = "decoder.ups.";
  if (name.compare(0, ups.size(), ups) == 0) {
    const std::size_t dot = name.find('.', ups.size());
    if (dot != std::string::npos) return name.substr(0, dot) + ".0" + name.substr(dot);
    return name;
  }
  for (int which = 1; which <= 2; ++which) {
    const std::string marker = which == 1 ? ".acts1." : ".acts2.";
    const std::size_t at = name.find(marker);
    if (at == std::string::npos) continue;
    const std::size_t digit = at + marker.size();
    const std::size_t dot = name.find('.', digit);
    if (dot == std::string::npos) return name;
    const std::uint32_t pair = static_cast<std::uint32_t>(std::strtoul(name.substr(digit, dot - digit).c_str(), nullptr, 10));
    return name.substr(0, at) + ".activations." + std::to_string(2 * pair + static_cast<std::uint32_t>(which - 1)) + name.substr(dot);
  }
  const std::string post = "decoder.act_post.";
  if (name.compare(0, post.size(), post) == 0) return "decoder.activation_post." + name.substr(post.size());
  return name;
}

Result<std::vector<float>> read_floats(const SafetensorsFile& file, const std::string& key, std::span<const std::uint64_t> shape) {
  const TensorInfo* info = file.index().find(key);
  if (info == nullptr) return make_error(Errc::NotFound, strf("the audio VAE checkpoint has no tensor '%s'", key.c_str()));
  if (info->rank != shape.size()) {
    return make_error(Errc::InvalidArgument, strf("tensor '%s' has rank %u, expected %zu", key.c_str(), info->rank, shape.size()));
  }
  for (std::size_t a = 0; a < shape.size(); ++a) {
    if (info->dims[a] != shape[a]) {
      return make_error(Errc::InvalidArgument, strf("tensor '%s' axis %zu is %llu, expected %llu", key.c_str(), a, static_cast<unsigned long long>(info->dims[a]),
                                                    static_cast<unsigned long long>(shape[a])));
    }
  }
  if (info->dtype != DType::F32 && info->dtype != DType::BF16 && info->dtype != DType::F16) {
    return make_error(Errc::Unsupported, strf("tensor '%s' is %s; the audio VAE reads F32, BF16 and F16", key.c_str(), dtype_name(info->dtype)));
  }
  Result<std::span<const std::byte>> bytes = file.tensor_bytes(*info);
  if (!bytes) return std::move(bytes).take_error();
  return ltx25::detail::decode_split(info->dtype, bytes.value());
}

}  // namespace

AudioVaeDims h3_audio_vae_dims() {
  AudioVaeDims d;
  d.decoder.in_channels = d.latent_dim;
  d.decoder.out_channels = 1;
  d.decoder.initial_channel = 1024;
  d.decoder.upsample_rates = {5, 5, 2, 2, 2, 2, 2};
  d.decoder.upsample_kernels = {9, 9, 4, 4, 4, 4, 4};
  d.decoder.resblock_kernels = {3, 7, 11};
  d.decoder.resblock_dilations = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
  d.decoder.apply_final_activation = true;
  d.decoder.tanh_at_final = false;
  d.decoder.bias_at_final = false;
  d.latents_mean = kLatentsMean;
  d.latents_std = kLatentsStd;
  return d;
}

// ------------------------------------------------------------------------------------------------------------- source

Result<std::vector<float>> CheckpointAudioVaeSource::tensor(const std::string& name, std::span<const std::uint64_t> shape) {
  const std::string real = checkpoint_name(name);
  const std::string weight_tail = ".weight";
  if (ends_with(real, weight_tail)) {
    const std::string stem = real.substr(0, real.size() - weight_tail.size());
    if (file_.index().find(stem + ".weight_v") != nullptr) {
      // torch's weight_norm over dim 0: w[i] = g[i] * v[i] / ||v[i]|| with the norm over every other axis of the slice.
      if (shape.empty()) return make_error(Errc::InvalidArgument, strf("tensor '%s' has no axes to normalize over", real.c_str()));
      Result<std::vector<float>> v = read_floats(file_, stem + ".weight_v", shape);
      if (!v) return std::move(v).take_error();
      const std::array<std::uint64_t, 3> g_shape{shape[0], 1, 1};
      Result<std::vector<float>> g = read_floats(file_, stem + ".weight_g", g_shape);
      if (!g) return std::move(g).take_error();
      const std::size_t rows = static_cast<std::size_t>(shape[0]);
      const std::size_t width = rows == 0 ? 0 : v.value().size() / rows;
      std::vector<float> out(v.value().size());
      for (std::size_t i = 0; i < rows; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < width; ++j) {
          const double x = v.value()[i * width + j];
          sum += x * x;
        }
        const double norm = std::sqrt(sum);
        const double scale = norm > 0.0 ? static_cast<double>(g.value()[i]) / norm : 0.0;
        for (std::size_t j = 0; j < width; ++j) out[i * width + j] = static_cast<float>(static_cast<double>(v.value()[i * width + j]) * scale);
      }
      return out;
    }
  }
  return read_floats(file_, real, shape);
}

// ------------------------------------------------------------------------------------------------------------- decoder

struct H3AudioDecoder::Impl {
  AudioVaeDims dims;
  std::vector<float> in_weight;  // dec_in_proj [latent_dim, latent_channels]
  std::vector<float> in_bias;    // [latent_dim]
  std::optional<ltx25::BigVganGenerator> generator;
};

H3AudioDecoder::H3AudioDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
H3AudioDecoder::H3AudioDecoder(H3AudioDecoder&&) noexcept = default;
H3AudioDecoder& H3AudioDecoder::operator=(H3AudioDecoder&&) noexcept = default;
H3AudioDecoder::~H3AudioDecoder() = default;

const AudioVaeDims& H3AudioDecoder::dims() const noexcept { return impl_->dims; }

Result<H3AudioDecoder> H3AudioDecoder::create(host::Context& context, const AudioVaeDims& dims, DType activation, ltx25::VocoderWeightSource& weights,
                                              const std::function<bool()>* cancel) {
  if (dims.latent_channels == 0 || dims.latent_channels > dims.latents_mean.size() || dims.stereo == 0 || dims.hop == 0) {
    return make_error(Errc::InvalidArgument, "the audio VAE's latent geometry must be at least 1 (and at most 32 channels)");
  }
  if (dims.decoder.in_channels != dims.latent_dim) {
    return make_error(Errc::InvalidArgument, strf("the generator takes %u input channels; dec_in_proj makes %u", dims.decoder.in_channels, dims.latent_dim));
  }
  if (dims.decoder.upsample_factor() != dims.hop) {
    return make_error(Errc::InvalidArgument, strf("the generator upsamples by %llu; a latent frame is %u samples",
                                                  static_cast<unsigned long long>(dims.decoder.upsample_factor()), dims.hop));
  }
  if (dims.decoder.out_channels != 1) return make_error(Errc::InvalidArgument, "the audio VAE's decoder makes one (mono) channel per run");
  auto impl = std::make_unique<Impl>();
  impl->dims = dims;
  if (Status s = ltx25::detail::ask_weights(cancel, "while the audio decoder's weights load"); !s.ok()) return std::move(s).take_error();
  Result<std::vector<float>> in_w = weights.tensor("dec_in_proj.weight", std::array<std::uint64_t, 3>{dims.latent_dim, dims.latent_channels, 1});
  if (!in_w) return std::move(in_w).take_error();
  Result<std::vector<float>> in_b = weights.tensor("dec_in_proj.bias", std::array<std::uint64_t, 1>{dims.latent_dim});
  if (!in_b) return std::move(in_b).take_error();
  impl->in_weight = std::move(in_w).value();
  impl->in_bias = std::move(in_b).value();
  Result<ltx25::BigVganGenerator> made = ltx25::BigVganGenerator::create(context, dims.decoder, activation, weights, "decoder", kLabel, kSite, cancel);
  if (!made) return std::move(made).take_error();
  impl->generator.emplace(std::move(made).value());
  return H3AudioDecoder(std::move(impl));
}

Result<AudioResult> H3AudioDecoder::decode(std::span<const float> latent, std::uint32_t frames, std::uint32_t keep_samples, const std::function<bool()>* cancel) {
  const auto begun = std::chrono::steady_clock::now();
  Impl& m = *impl_;
  const AudioVaeDims& dims = m.dims;
  if (frames == 0) return make_error(Errc::InvalidArgument, "the audio decoder needs at least one latent frame");
  const std::size_t expected = static_cast<std::size_t>(dims.latent_channels) * dims.stereo * frames;
  if (latent.size() != expected) {
    return make_error(Errc::InvalidArgument, strf("the audio latent has %zu values; %u channels x %u stereo x %u frames are %zu", latent.size(), dims.latent_channels,
                                                  dims.stereo, frames, expected));
  }
  for (float v : latent) {
    if (!std::isfinite(v)) return make_error(Errc::InvalidArgument, "the audio latent holds a value that is not finite");
  }
  const std::uint64_t per_channel = static_cast<std::uint64_t>(frames) * dims.hop;
  if (keep_samples > per_channel) {
    return make_error(Errc::InvalidArgument, strf("keep_samples %u is more than the %llu samples a channel decodes to", keep_samples,
                                                  static_cast<unsigned long long>(per_channel)));
  }
  const std::uint32_t kept = keep_samples == 0 ? static_cast<std::uint32_t>(per_channel) : keep_samples;
  AudioResult result;
  result.sample_rate = dims.sample_rate;
  result.samples = kept;
  result.waveform.assign(static_cast<std::size_t>(kept) * dims.stereo, 0.0F);

  std::vector<float> input(static_cast<std::size_t>(frames) * dims.latent_dim);
  std::vector<double> z(dims.latent_channels);
  for (std::uint32_t s = 0; s < dims.stereo; ++s) {
    for (std::uint32_t t = 0; t < frames; ++t) {
      for (std::uint32_t c = 0; c < dims.latent_channels; ++c) {
        const double x = latent[(static_cast<std::size_t>(c) * dims.stereo + s) * frames + t];
        z[c] = static_cast<double>(static_cast<float>(x * dims.latents_std[c] + dims.latents_mean[c]));  // the engine scales in float32
      }
      float* row = &input[static_cast<std::size_t>(t) * dims.latent_dim];
      for (std::uint32_t j = 0; j < dims.latent_dim; ++j) {
        const float* w = &m.in_weight[static_cast<std::size_t>(j) * dims.latent_channels];
        double sum = m.in_bias[j];
        for (std::uint32_t c = 0; c < dims.latent_channels; ++c) sum += static_cast<double>(w[c]) * z[c];
        row[j] = static_cast<float>(sum);
      }
    }
    Result<std::vector<float>> wave = m.generator->run(input, frames, cancel);
    if (!wave) return std::move(wave).take_error();
    if (wave.value().size() != per_channel) {
      return make_error(Errc::Internal, strf("the generator made %zu samples for %u frames; %llu were expected", wave.value().size(), frames,
                                             static_cast<unsigned long long>(per_channel)));
    }
    for (std::uint32_t t = 0; t < kept; ++t) result.waveform[static_cast<std::size_t>(t) * dims.stereo + s] = wave.value()[t];
  }
  result.seconds = seconds_since(begun);
  return result;
}

Result<AudioResult> decode_audio_latent(host::Context& context, const std::filesystem::path& checkpoint, std::span<const float> latent, std::uint32_t frames,
                                        std::uint32_t keep_samples, const std::function<bool()>* cancel, DType activation, const AudioVaeDims* dims) {
  Result<SafetensorsFile> file = SafetensorsFile::open(checkpoint);
  if (!file) return std::move(file).take_error();
  CheckpointAudioVaeSource source(file.value());
  Result<H3AudioDecoder> decoder = H3AudioDecoder::create(context, dims != nullptr ? *dims : h3_audio_vae_dims(), activation, source, cancel);
  if (!decoder) return std::move(decoder).take_error();
  return decoder.value().decode(latent, frames, keep_samples, cancel);
}

}  // namespace zethus::h3::audio
