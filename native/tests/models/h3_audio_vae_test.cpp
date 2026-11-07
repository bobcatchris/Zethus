// The MiniMax H3 audio VAE's decoder (h3_audio_vae.hpp) with no real checkpoint: a small decoder with synthetic weights, written to a safetensors file in the
// checkpoint's own layout (weight_g and weight_v per convolution, each upsampler wrapped in a one-element list, the anti-aliased activations numbered 0..5 in
// one list per residual block, activation_post), through the mock backend plugin. The BigVGAN network itself is held to a float64 definition by
// ltx25_vocoder_test (it is the LTX vocoder's generator) and the whole decoder to the engine's decode of the real checkpoint by cuda_h3_audio_test; what this
// test holds is what this module adds:
//
//   * the checkpoint's names and the weight norm: every tensor the generator asks for comes back as what the file holds under the checkpoint's name, a weight as
//     g * v / ||v|| (the norm over every axis but the first) computed here in float64, a shape that differs refused by name;
//   * the decode: the latent's scaling, the 1x1 projection, the stereo channels as two independent runs and their interleaving, against a generator made from the
//     merged weights by hand and fed by a host projection written in this file;
//   * the trim, the shipped dimensions, the refusals and a cancel.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "ltx25_vae_test_util.hpp"
#include "zethus/core/h3_audio_vae.hpp"
#include "zethus/core/ltx25_vocoder.hpp"
#include "zethus/formats/safetensors.hpp"
#include "zethus/runtime/strutil.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::h3::audio;
using namespace zethus::ltx25::vae_test;

namespace {

// Two stages (x2 each, hop 4), eight channels at the start, two latent channels of the family's 32 projected to four, kernels 3 and 5 so both residual blocks differ.
AudioVaeDims tiny_dims() {
  AudioVaeDims d = h3_audio_vae_dims();
  d.latent_channels = 3;
  d.latent_dim = 4;
  d.hop = 4;
  d.decoder.in_channels = 4;
  d.decoder.out_channels = 1;
  d.decoder.initial_channel = 8;
  d.decoder.upsample_rates = {2, 2};
  d.decoder.upsample_kernels = {4, 4};
  d.decoder.resblock_kernels = {3, 5};
  d.decoder.resblock_dilations = {{1, 3, 5}, {1, 3, 5}};
  d.latents_mean = {};
  d.latents_std = {};
  d.latents_mean[0] = 0.25;
  d.latents_mean[1] = -0.5;
  d.latents_mean[2] = 0.125;
  d.latents_std[0] = 1.5;
  d.latents_std[1] = 0.75;
  d.latents_std[2] = 2.0;
  return d;
}

// A checkpoint in the H3 layout and the same tensors merged and renamed the way the generator asks for them, both from one seeded generator.
struct Synth {
  std::vector<TensorSpec> file;                       // what the checkpoint holds
  std::map<std::string, std::vector<float>> merged;   // what the generator is asked for, by its name, weight norm applied (float64 here, rounded once)
  std::map<std::string, std::vector<float>> stored;   // every file tensor by its file name, for the checks
};

class MergedSource final : public ltx25::VocoderWeightSource {
 public:
  explicit MergedSource(const std::map<std::string, std::vector<float>>& store) : store_(store) {}
  Result<std::vector<float>> tensor(const std::string& name, std::span<const std::uint64_t> shape) override {
    const auto found = store_.find(name);
    if (found == store_.end()) return make_error(Errc::NotFound, "no merged tensor '" + name + "'");
    std::uint64_t expect = 1;
    for (const std::uint64_t d : shape) expect *= d;
    if (found->second.size() != expect) return make_error(Errc::InvalidArgument, strf("merged tensor '%s' has %zu values, %llu asked", name.c_str(), found->second.size(),
                                                                                       static_cast<unsigned long long>(expect)));
    return found->second;
  }

 private:
  const std::map<std::string, std::vector<float>>& store_;
};

void add_plain(Synth& s, const std::string& file_name, const std::string& asked_name, const std::vector<float>& values, std::vector<std::uint64_t> shape) {
  s.file.push_back({file_name, "F32", std::move(shape), f32_bytes(values)});
  s.stored[file_name] = values;
  if (!asked_name.empty()) s.merged[asked_name] = values;
}

// A weight-normalized convolution: v [shape], g [shape[0], 1, 1] (the file's), merged = g * v / ||v|| per slice of the first axis, in float64.
void add_normed(Synth& s, Lcg& rng, const std::string& file_stem, const std::string& asked_stem, std::vector<std::uint64_t> shape, double scale) {
  const std::size_t rows = static_cast<std::size_t>(shape[0]);
  std::size_t count = 1;
  for (const std::uint64_t d : shape) count *= static_cast<std::size_t>(d);
  const std::vector<float> v = random_floats(rng, count, scale);
  std::vector<float> g(rows);
  for (std::size_t i = 0; i < rows; ++i) g[i] = static_cast<float>(0.6 + 0.5 * (rng.next() + 1.0));
  std::vector<float> merged(count);
  const std::size_t width = count / rows;
  for (std::size_t i = 0; i < rows; ++i) {
    double norm = 0.0;
    for (std::size_t j = 0; j < width; ++j) norm += static_cast<double>(v[i * width + j]) * static_cast<double>(v[i * width + j]);
    norm = std::sqrt(norm);
    for (std::size_t j = 0; j < width; ++j) merged[i * width + j] = static_cast<float>(static_cast<double>(g[i]) * static_cast<double>(v[i * width + j]) / norm);
  }
  s.file.push_back({file_stem + ".weight_v", "F32", shape, f32_bytes(v)});
  s.file.push_back({file_stem + ".weight_g", "F32", {shape[0], 1, 1}, f32_bytes(g)});
  s.stored[file_stem + ".weight_v"] = v;
  s.stored[file_stem + ".weight_g"] = g;
  s.merged[asked_stem + ".weight"] = merged;
}

void add_activation(Synth& s, Lcg& rng, const std::string& file_stem, const std::string& asked_stem, std::uint32_t channels) {
  add_plain(s, file_stem + ".upsample.filter", asked_stem + ".upsample.filter", random_floats(rng, 12, 0.3), {1, 1, 12});
  add_plain(s, file_stem + ".downsample.lowpass.filter", asked_stem + ".downsample.lowpass.filter", random_floats(rng, 12, 0.3), {1, 1, 12});
  add_plain(s, file_stem + ".act.alpha", asked_stem + ".act.alpha", random_floats(rng, channels, 0.4), {channels});
  add_plain(s, file_stem + ".act.beta", asked_stem + ".act.beta", random_floats(rng, channels, 0.4), {channels});
}

Synth make_synth(const AudioVaeDims& dims) {
  Synth s;
  Lcg rng(9001);
  const ltx25::BigVganDims& d = dims.decoder;
  add_plain(s, "dec_in_proj.weight", "dec_in_proj.weight", random_floats(rng, std::size_t{dims.latent_dim} * dims.latent_channels, 0.6),
            {dims.latent_dim, dims.latent_channels, 1});
  add_plain(s, "dec_in_proj.bias", "dec_in_proj.bias", random_floats(rng, dims.latent_dim, 0.2), {dims.latent_dim});
  add_normed(s, rng, "decoder.conv_pre", "decoder.conv_pre", {d.initial_channel, d.in_channels, 7}, 0.3);
  add_plain(s, "decoder.conv_pre.bias", "decoder.conv_pre.bias", random_floats(rng, d.initial_channel, 0.1), {d.initial_channel});
  const std::size_t kernels = d.resblock_kernels.size();
  for (std::size_t i = 0; i < d.upsample_rates.size(); ++i) {
    const std::uint32_t cin = d.initial_channel >> i;
    const std::uint32_t cout = d.initial_channel >> (i + 1);
    add_normed(s, rng, "decoder.ups." + std::to_string(i) + ".0", "decoder.ups." + std::to_string(i), {cin, cout, d.upsample_kernels[i]}, 0.3);
    add_plain(s, "decoder.ups." + std::to_string(i) + ".0.bias", "decoder.ups." + std::to_string(i) + ".bias", random_floats(rng, cout, 0.1), {cout});
    for (std::size_t j = 0; j < kernels; ++j) {
      const std::string stem = "decoder.resblocks." + std::to_string(i * kernels + j);
      for (int p = 0; p < 3; ++p) {
        const std::string pair = std::to_string(p);
        add_normed(s, rng, stem + ".convs1." + pair, stem + ".convs1." + pair, {cout, cout, d.resblock_kernels[j]}, 0.25);
        add_plain(s, stem + ".convs1." + pair + ".bias", stem + ".convs1." + pair + ".bias", random_floats(rng, cout, 0.1), {cout});
        add_normed(s, rng, stem + ".convs2." + pair, stem + ".convs2." + pair, {cout, cout, d.resblock_kernels[j]}, 0.25);
        add_plain(s, stem + ".convs2." + pair + ".bias", stem + ".convs2." + pair + ".bias", random_floats(rng, cout, 0.1), {cout});
        add_activation(s, rng, stem + ".activations." + std::to_string(2 * p), stem + ".acts1." + pair, cout);
        add_activation(s, rng, stem + ".activations." + std::to_string(2 * p + 1), stem + ".acts2." + pair, cout);
      }
    }
  }
  add_activation(s, rng, "decoder.activation_post", "decoder.act_post", d.final_channel());
  add_normed(s, rng, "decoder.conv_post", "decoder.conv_post", {1, d.final_channel(), 7}, 0.3);
  return s;
}

std::filesystem::path write_checkpoint(const Synth& s, const char* name) { return write_safetensors(name, s.file); }

std::vector<float> seeded_latent(const AudioVaeDims& d, std::uint32_t frames, std::uint64_t seed) {
  Lcg rng(seed);
  return random_floats(rng, std::size_t{d.latent_channels} * d.stereo * frames, 1.5);
}

// What the decode must make: the host's scaling and projection written out here, the merged weights through a generator made by hand.
std::vector<float> expected_waveform(host::Context& ctx, const AudioVaeDims& d, const Synth& s, std::span<const float> latent, std::uint32_t frames) {
  MergedSource source(s.merged);
  Result<ltx25::BigVganGenerator> gen = ltx25::BigVganGenerator::create(ctx, d.decoder, DType::F32, source, "decoder", "expected", "in the test");
  ZT_REQUIRE_OK(gen);
  const std::vector<float>& w = s.merged.at("dec_in_proj.weight");
  const std::vector<float>& b = s.merged.at("dec_in_proj.bias");
  std::vector<float> out(std::size_t{frames} * d.hop * d.stereo);
  for (std::uint32_t st = 0; st < d.stereo; ++st) {
    std::vector<float> input(std::size_t{frames} * d.latent_dim);
    for (std::uint32_t t = 0; t < frames; ++t) {
      for (std::uint32_t j = 0; j < d.latent_dim; ++j) {
        double sum = b[j];
        for (std::uint32_t c = 0; c < d.latent_channels; ++c) {
          const double x = static_cast<double>(latent[(std::size_t{c} * d.stereo + st) * frames + t]) * d.latents_std[c] + d.latents_mean[c];
          sum += static_cast<double>(w[std::size_t{j} * d.latent_channels + c]) * static_cast<double>(static_cast<float>(x));
        }
        input[std::size_t{t} * d.latent_dim + j] = static_cast<float>(sum);
      }
    }
    Result<std::vector<float>> wave = gen.value().run(input, frames);
    ZT_REQUIRE_OK(wave);
    ZT_REQUIRE_EQ(wave.value().size(), std::size_t{frames} * d.hop);
    for (std::size_t t = 0; t < wave.value().size(); ++t) out[t * d.stereo + st] = wave.value()[t];
  }
  return out;
}

}  // namespace

ZT_TEST(h3_audio_vae, the_shipped_dimensions_are_the_checkpoints_and_the_statistics_are_the_pipelines) {
  const AudioVaeDims d = h3_audio_vae_dims();
  ZT_CHECK_EQ(d.latent_channels, 32u);
  ZT_CHECK_EQ(d.latent_dim, 2048u);
  ZT_CHECK_EQ(d.stereo, 2u);
  ZT_CHECK_EQ(d.hop, 800u);
  ZT_CHECK_EQ(d.sample_rate, 32000u);
  ZT_CHECK_EQ(d.decoder.in_channels, 2048u);
  ZT_CHECK_EQ(d.decoder.out_channels, 1u);
  ZT_CHECK_EQ(d.decoder.initial_channel, 1024u);
  ZT_CHECK_EQ(d.decoder.stages(), 7u);
  ZT_CHECK_EQ(d.decoder.final_channel(), 8u);
  ZT_CHECK_EQ(d.decoder.upsample_factor(), std::uint64_t{800});
  ZT_CHECK(d.decoder.apply_final_activation && !d.decoder.tanh_at_final && !d.decoder.bias_at_final);
  ZT_CHECK_EQ(d.decoder.resblock_kernels.size(), std::size_t{3});
  // the first and the last of the pipeline's 32 numbers each
  ZT_CHECK(std::fabs(d.latents_mean[0] - (-0.020211687488382354)) < 1e-15);
  ZT_CHECK(std::fabs(d.latents_mean[31] - 0.3979258376211797) < 1e-15);
  ZT_CHECK(std::fabs(d.latents_std[0] - 1.6895524230479284) < 1e-15);
  ZT_CHECK(std::fabs(d.latents_std[31] - 1.5613768203168363) < 1e-15);
}

ZT_TEST(h3_audio_vae, the_source_reads_the_checkpoints_names_and_applies_the_weight_norm) {
  const AudioVaeDims dims = tiny_dims();
  const Synth synth = make_synth(dims);
  const std::filesystem::path path = write_checkpoint(synth, "h3_audio_synth_names.safetensors");
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointAudioVaeSource source(file.value());

  // every tensor the generator can ask for, by the name it asks with, is what the merged map holds
  std::size_t asked = 0;
  for (const auto& [name, merged] : synth.merged) {
    const TensorSpec* spec = nullptr;
    // the shape: the file's value tensor for a normed weight, the tensor itself otherwise
    std::vector<std::uint64_t> shape;
    for (const TensorSpec& t : synth.file) {
      if (t.name == name || t.name == name + "_v") {
        spec = &t;
        break;
      }
    }
    if (spec == nullptr) {
      // a renamed one: find it by its element count and the kind of name (a weight is `.weight_v` under the file's stem; the rest are looked up below)
      continue;
    }
    shape = spec->shape;
    Result<std::vector<float>> got = source.tensor(name, shape);
    ZT_REQUIRE_OK(got);
    ZT_CHECK_EQ(got.value().size(), merged.size());
    double worst = 0.0;
    for (std::size_t i = 0; i < merged.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(got.value()[i]) - static_cast<double>(merged[i])));
    ZT_CHECK(worst <= 1e-6);
    ++asked;
  }
  ZT_CHECK(asked > 20);

  // the renamed ones, by name
  const auto equals_stored = [&](const std::string& asked_name, const std::string& file_name, std::vector<std::uint64_t> shape) {
    Result<std::vector<float>> got = source.tensor(asked_name, shape);
    ZT_REQUIRE_OK(got);
    ZT_CHECK(got.value() == synth.stored.at(file_name));
  };
  equals_stored("decoder.resblocks.3.acts1.0.upsample.filter", "decoder.resblocks.3.activations.0.upsample.filter", {1, 1, 12});
  equals_stored("decoder.resblocks.3.acts2.2.upsample.filter", "decoder.resblocks.3.activations.5.upsample.filter", {1, 1, 12});
  equals_stored("decoder.resblocks.2.acts1.1.downsample.lowpass.filter", "decoder.resblocks.2.activations.2.downsample.lowpass.filter", {1, 1, 12});
  equals_stored("decoder.resblocks.0.acts2.0.act.beta", "decoder.resblocks.0.activations.1.act.beta", {4});
  equals_stored("decoder.act_post.act.alpha", "decoder.activation_post.act.alpha", {2});
  equals_stored("decoder.ups.1.bias", "decoder.ups.1.0.bias", {2});
  equals_stored("dec_in_proj.bias", "dec_in_proj.bias", {4});

  // the upsamplers are wrapped in a one-element list in the file ("decoder.ups.<i>.0"): both of the tiny decoder's, normed and renamed
  for (std::uint32_t i = 0; i < 2; ++i) {
    const std::uint32_t cin = 8u >> i;
    const std::uint32_t cout = 8u >> (i + 1);
    Result<std::vector<float>> up = source.tensor("decoder.ups." + std::to_string(i) + ".weight", std::array<std::uint64_t, 3>{cin, cout, 4});
    ZT_REQUIRE_OK(up);
    const std::vector<float>& want = synth.merged.at("decoder.ups." + std::to_string(i) + ".weight");
    ZT_REQUIRE_EQ(up.value().size(), want.size());
    double worst = 0.0;
    for (std::size_t k = 0; k < want.size(); ++k) worst = std::max(worst, std::fabs(static_cast<double>(up.value()[k]) - static_cast<double>(want[k])));
    ZT_CHECK(worst <= 1e-6);
  }

  // a normed weight is not the stored value tensor
  Result<std::vector<float>> pre = source.tensor("decoder.conv_pre.weight", std::array<std::uint64_t, 3>{8, 4, 7});
  ZT_REQUIRE_OK(pre);
  ZT_CHECK(pre.value() != synth.stored.at("decoder.conv_pre.weight_v"));
  // each slice of the first axis has the norm its g says
  const std::size_t width = 4 * 7;
  for (std::size_t i = 0; i < 8; ++i) {
    double norm = 0.0;
    for (std::size_t j = 0; j < width; ++j) norm += static_cast<double>(pre.value()[i * width + j]) * static_cast<double>(pre.value()[i * width + j]);
    ZT_CHECK(std::fabs(std::sqrt(norm) - static_cast<double>(synth.stored.at("decoder.conv_pre.weight_g")[i])) < 1e-5);
  }

  // refusals, by name
  Result<std::vector<float>> wrong = source.tensor("decoder.conv_pre.weight", std::array<std::uint64_t, 3>{8, 4, 5});
  ZT_CHECK(!wrong.ok());
  if (!wrong.ok()) ZT_CHECK(wrong.error().message.find("decoder.conv_pre.weight_v") != std::string::npos);
  Result<std::vector<float>> missing = source.tensor("decoder.resblocks.99.convs1.0.bias", std::array<std::uint64_t, 1>{4});
  ZT_CHECK(!missing.ok());
  if (!missing.ok()) ZT_CHECK(missing.error().code == Errc::NotFound);
  Result<std::vector<float>> bad_g = source.tensor("decoder.conv_post.weight", std::array<std::uint64_t, 3>{2, 2, 7});
  ZT_CHECK(!bad_g.ok());
}

ZT_TEST(h3_audio_vae, the_decoder_makes_the_two_stereo_channels_from_the_scaled_projected_latent) {
  const AudioVaeDims dims = tiny_dims();
  const Synth synth = make_synth(dims);
  const std::filesystem::path path = write_checkpoint(synth, "h3_audio_synth_decode.safetensors");
  host::Context ctx = mock_context();
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointAudioVaeSource source(file.value());
  Result<H3AudioDecoder> decoder = H3AudioDecoder::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(decoder);

  const std::uint32_t frames = 5;
  const std::vector<float> latent = seeded_latent(dims, frames, 17);
  Result<AudioResult> got = decoder.value().decode(latent, frames);
  ZT_REQUIRE_OK(got);
  ZT_CHECK_EQ(got->samples, frames * dims.hop);
  ZT_CHECK_EQ(got->sample_rate, 32000u);
  ZT_REQUIRE_EQ(got->waveform.size(), std::size_t{frames} * dims.hop * 2);
  const std::vector<float> want = expected_waveform(ctx, dims, synth, latent, frames);
  ZT_CHECK(rel_l2(got->waveform, widen(want)) < 1e-6);
  // not silent, and inside the clamp
  double peak = 0.0;
  for (float v : got->waveform) peak = std::max(peak, static_cast<double>(std::fabs(v)));
  ZT_CHECK(peak > 1e-3);
  ZT_CHECK(peak <= 1.0);

  // the same latent twice gives the same bits
  Result<AudioResult> again = decoder.value().decode(latent, frames);
  ZT_REQUIRE_OK(again);
  ZT_CHECK(identical(got->waveform, again->waveform));

  // a clip of another length on the same decoder
  const std::vector<float> longer = seeded_latent(dims, 9, 18);
  Result<AudioResult> nine = decoder.value().decode(longer, 9);
  ZT_REQUIRE_OK(nine);
  ZT_CHECK(rel_l2(nine->waveform, widen(expected_waveform(ctx, dims, synth, longer, 9))) < 1e-6);
}

ZT_TEST(h3_audio_vae, the_stereo_channels_are_independent_and_the_trim_cuts_the_tail) {
  const AudioVaeDims dims = tiny_dims();
  const Synth synth = make_synth(dims);
  const std::filesystem::path path = write_checkpoint(synth, "h3_audio_synth_stereo.safetensors");
  host::Context ctx = mock_context();
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointAudioVaeSource source(file.value());
  Result<H3AudioDecoder> decoder = H3AudioDecoder::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(decoder);

  const std::uint32_t frames = 4;
  std::vector<float> latent = seeded_latent(dims, frames, 31);
  Result<AudioResult> base = decoder.value().decode(latent, frames);
  ZT_REQUIRE_OK(base);
  // change only stereo channel 1 of the latent: channel 0 of the waveform is the same bits and channel 1 is not
  for (std::uint32_t c = 0; c < dims.latent_channels; ++c) {
    for (std::uint32_t t = 0; t < frames; ++t) latent[(std::size_t{c} * dims.stereo + 1) * frames + t] += 0.75F;
  }
  Result<AudioResult> changed = decoder.value().decode(latent, frames);
  ZT_REQUIRE_OK(changed);
  bool left_same = true, right_differs = false;
  for (std::size_t t = 0; t < std::size_t{frames} * dims.hop; ++t) {
    if (base->waveform[t * 2] != changed->waveform[t * 2]) left_same = false;
    if (base->waveform[t * 2 + 1] != changed->waveform[t * 2 + 1]) right_differs = true;
  }
  ZT_CHECK(left_same);
  ZT_CHECK(right_differs);

  // the trim: the first `keep` samples of each channel, interleaved
  const std::uint32_t keep = frames * dims.hop - 3;
  Result<AudioResult> trimmed = decoder.value().decode(latent, frames, keep);
  ZT_REQUIRE_OK(trimmed);
  ZT_CHECK_EQ(trimmed->samples, keep);
  ZT_REQUIRE_EQ(trimmed->waveform.size(), std::size_t{keep} * 2);
  ZT_CHECK(std::equal(trimmed->waveform.begin(), trimmed->waveform.end(), changed->waveform.begin()));
}

ZT_TEST(h3_audio_vae, the_decoder_refuses_what_it_cannot_decode_by_name_and_stops_when_asked) {
  const AudioVaeDims dims = tiny_dims();
  const Synth synth = make_synth(dims);
  const std::filesystem::path path = write_checkpoint(synth, "h3_audio_synth_refuse.safetensors");
  host::Context ctx = mock_context();
  Result<SafetensorsFile> file = SafetensorsFile::open(path);
  ZT_REQUIRE_OK(file);
  CheckpointAudioVaeSource source(file.value());
  Result<H3AudioDecoder> decoder = H3AudioDecoder::create(ctx, dims, DType::F32, source);
  ZT_REQUIRE_OK(decoder);

  const std::vector<float> latent = seeded_latent(dims, 3, 5);
  const auto refused = [&](Result<AudioResult> r, const char* what) {
    ZT_CHECK(!r.ok());
    if (!r.ok()) {
      ZT_CHECK(r.error().code == Errc::InvalidArgument);
      ZT_CHECK(r.error().message.find(what) != std::string::npos);
    }
  };
  refused(decoder.value().decode(latent, 0), "at least one latent frame");
  refused(decoder.value().decode(std::span<const float>(latent).subspan(1), 3), "values");
  std::vector<float> nan = latent;
  nan[4] = std::nanf("");
  refused(decoder.value().decode(nan, 3), "not finite");
  refused(decoder.value().decode(latent, 3, 3 * dims.hop + 1), "keep_samples");

  // the dimensions that cannot be a decoder
  AudioVaeDims bad = dims;
  bad.hop = 5;
  Result<H3AudioDecoder> hop = H3AudioDecoder::create(ctx, bad, DType::F32, source);
  ZT_CHECK(!hop.ok());
  if (!hop.ok()) ZT_CHECK(hop.error().message.find("upsamples by") != std::string::npos);
  bad = dims;
  bad.decoder.out_channels = 2;
  ZT_CHECK(!H3AudioDecoder::create(ctx, bad, DType::F32, source).ok());
  bad = dims;
  bad.decoder.in_channels = 3;
  ZT_CHECK(!H3AudioDecoder::create(ctx, bad, DType::F32, source).ok());
  ZT_CHECK(!H3AudioDecoder::create(ctx, dims, DType::F16, source).ok());

  // a stop at the first operation is a cancellation, and the decoder works afterwards
  Asker asker;
  asker.yes_at = 1;
  const std::function<bool()> ask = asker.predicate();
  Result<AudioResult> stopped = decoder.value().decode(latent, 3, 0, &ask);
  ZT_CHECK(!stopped.ok());
  if (!stopped.ok()) ZT_CHECK(stopped.error().code == Errc::Cancelled);
  Result<AudioResult> after = decoder.value().decode(latent, 3);
  ZT_REQUIRE_OK(after);
  ZT_CHECK(rel_l2(after->waveform, widen(expected_waveform(ctx, dims, synth, latent, 3))) < 1e-6);

  // a stop while the weights load leaves nothing: the create returns Cancelled
  Asker loading;
  loading.yes_at = 3;
  const std::function<bool()> ask_load = loading.predicate();
  Result<H3AudioDecoder> cut = H3AudioDecoder::create(ctx, dims, DType::F32, source, &ask_load);
  ZT_CHECK(!cut.ok());
  if (!cut.ok()) ZT_CHECK(cut.error().code == Errc::Cancelled);
}

ZT_TEST(h3_audio_vae, the_whole_stage_opens_a_file_and_names_a_missing_one) {
  const AudioVaeDims dims = h3_audio_vae_dims();  // the shipped dimensions against a file that is not the shipped one: the first tensor refuses it by name
  const Synth synth = make_synth(tiny_dims());
  const std::filesystem::path path = write_checkpoint(synth, "h3_audio_synth_stage.safetensors");
  host::Context ctx = mock_context();
  const std::vector<float> latent(std::size_t{dims.latent_channels} * dims.stereo * 2, 0.1F);
  Result<AudioResult> wrong = decode_audio_latent(ctx, path, latent, 2);
  ZT_CHECK(!wrong.ok());
  if (!wrong.ok()) ZT_CHECK(wrong.error().message.find("dec_in_proj.weight") != std::string::npos);
  Result<AudioResult> absent = decode_audio_latent(ctx, zt::scratch_dir() / "h3_audio_no_such_file.safetensors", latent, 2);
  ZT_CHECK(!absent.ok());
}
