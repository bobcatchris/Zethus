// A synthetic checkpoint of the MiniMax H3 audio VAE's decoder at the size a test can hold, in the real one's layout: weight_g and weight_v per convolution, each
// upsampler wrapped in a one-element list, the anti-aliased activations numbered 0..5 in one list per residual block, activation_post. The same tensors are kept
// merged and renamed the way the generator asks for them (the weight norm applied in float64), so a test can hold a decode against a generator made by hand.
// Used by h3_audio_vae_test.cpp (the module) and h3_clip_decode_test.cpp (the stage that wraps it).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "ltx25_vae_test_util.hpp"
#include "zethus/core/h3_audio_vae.hpp"

namespace zethus::h3::audio::synth {

using namespace zethus::ltx25::vae_test;

// Two stages (x2 each, hop 4), eight channels at the start, two latent channels of the family's 32 projected to four, kernels 3 and 5 so both residual blocks differ.
inline AudioVaeDims tiny_dims() {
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

inline void add_plain(Synth& s, const std::string& file_name, const std::string& asked_name, const std::vector<float>& values, std::vector<std::uint64_t> shape) {
  s.file.push_back({file_name, "F32", std::move(shape), f32_bytes(values)});
  s.stored[file_name] = values;
  if (!asked_name.empty()) s.merged[asked_name] = values;
}

// A weight-normalized convolution: v [shape], g [shape[0], 1, 1] (the file's), merged = g * v / ||v|| per slice of the first axis, in float64.
inline void add_normed(Synth& s, Lcg& rng, const std::string& file_stem, const std::string& asked_stem, std::vector<std::uint64_t> shape, double scale) {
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

inline void add_activation(Synth& s, Lcg& rng, const std::string& file_stem, const std::string& asked_stem, std::uint32_t channels) {
  add_plain(s, file_stem + ".upsample.filter", asked_stem + ".upsample.filter", random_floats(rng, 12, 0.3), {1, 1, 12});
  add_plain(s, file_stem + ".downsample.lowpass.filter", asked_stem + ".downsample.lowpass.filter", random_floats(rng, 12, 0.3), {1, 1, 12});
  add_plain(s, file_stem + ".act.alpha", asked_stem + ".act.alpha", random_floats(rng, channels, 0.4), {channels});
  add_plain(s, file_stem + ".act.beta", asked_stem + ".act.beta", random_floats(rng, channels, 0.4), {channels});
}

inline Synth make_synth(const AudioVaeDims& dims) {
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

inline std::filesystem::path write_checkpoint(const Synth& s, const char* name) { return write_safetensors(name, s.file); }

// A latent [latent_channels][stereo][frames] of seeded values, in the staged file's order.
inline std::vector<float> seeded_latent(const AudioVaeDims& d, std::uint32_t frames, std::uint64_t seed) {
  Lcg rng(seed);
  return random_floats(rng, std::size_t{d.latent_channels} * d.stereo * frames, 1.5);
}

}  // namespace zethus::h3::audio::synth
