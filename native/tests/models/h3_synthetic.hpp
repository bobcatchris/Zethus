// What the H3 transformer and pipeline tests share on top of h3_reference.hpp: seeded synthetic weights of a small model (a
// TransformerWeights the transformer, the pipeline runner and the job engine can all be given), a job and a step of it, and the float64
// definition of the whole model call, written without sharing code with the one under test. The transformer test (h3_transformer_test.cpp)
// judges one model call against it, the pipeline test (core/h3_pipeline_test.cpp) judges a whole sampled run, and the engine test
// (core/ipc_engine_test.cpp) runs the same model through a GENERATE.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "h3_reference.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_pipeline.hpp"
#include "zethus/core/h3_transformer.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

namespace zethus::h3::ref {

// ------------------------------------------------------------------------------------------------ the synthetic model

inline TransformerDims small_model() {
  TransformerDims t;
  t.block.hidden = 32;
  t.block.heads = 2;
  t.block.head_dim = 16;
  t.block.ffn = 24;
  t.block.time_dim = 16;
  t.block.rope_pairs = 6;  // 3 axes x 2 frequencies
  t.block.norm_eps = 1e-5F;
  t.blocks = 3;
  t.refiner_blocks = 2;
  t.text_dim = 20;
  t.time_freq = 8;
  t.time_hidden = 12;
  t.final_norm_eps = 1e-5F;
  return t;
}

inline LinearWeights random_layer(Lcg& rng, std::uint32_t out, std::uint32_t in, bool bias) {
  LinearWeights w;
  w.out_features = out;
  w.in_features = in;
  w.rotation_group = 0;
  w.weight = random_floats(rng, static_cast<std::size_t>(out) * in, 1.4 / std::sqrt(static_cast<double>(in)));
  if (bias) w.bias = random_floats(rng, out, 0.3);
  return w;
}

// Forwards to a synthetic block.
class Borrowed final : public BlockWeightSource {
 public:
  explicit Borrowed(SyntheticWeights& base) : base_(base) {}
  Result<LinearWeights> linear(LinearSlot slot) override { return base_.linear(slot); }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

 protected:
  SyntheticWeights& base_;
};

// The token refiner's blocks have no AdaLN layer: asking for it is a defect of the caller.
class RefinerBorrowed final : public BlockWeightSource {
 public:
  RefinerBorrowed(SyntheticWeights& base, bool* asked) : base_(base), asked_(asked) {}
  Result<LinearWeights> linear(LinearSlot slot) override {
    if (slot == LinearSlot::Adaln) {
      *asked_ = true;
      return make_error(Errc::Internal, "the refiner was asked for an AdaLN layer");
    }
    return base_.linear(slot);
  }
  Result<std::vector<float>> vector(VectorSlot slot) override { return base_.vector(slot); }

 private:
  SyntheticWeights& base_;
  bool* asked_;
};

class SyntheticModel final : public TransformerWeights {
 public:
  explicit SyntheticModel(const TransformerDims& d, std::uint64_t seed = 7) : dims(d) {
    Lcg rng(seed);
    const std::uint32_t D = d.block.hidden;
    layers["video_patch_proj"] = random_layer(rng, D, kVideoTokenWidth, true);
    layers["audio_patch_proj"] = random_layer(rng, D, kAudioLatentChannels, true);
    layers["condition_proj"] = random_layer(rng, D, d.text_dim, true);
    layers["time_embedder.proj_in"] = random_layer(rng, d.time_hidden, d.time_freq, true);
    layers["time_embedder.proj_out"] = random_layer(rng, d.block.time_dim, d.time_hidden, true);
    layers["final_layer.adaln_proj.linear"] = random_layer(rng, 2 * D, d.block.time_dim, true);
    layers["final_layer.video_out"] = random_layer(rng, kVideoTokenWidth, D, true);
    layers["final_layer.audio_out"] = random_layer(rng, kAudioLatentChannels, D, true);
    vectors["final_layer.norm.weight"] = plus_one(rng, D);
    vectors["token_refiner.final_norm.weight"] = plus_one(rng, D);
    std::vector<float> freq(d.block.rope_pairs / kRopeAxes);
    for (std::size_t i = 0; i < freq.size(); ++i) freq[i] = static_cast<float>(1.0 / std::pow(10.0, static_cast<double>(i) / static_cast<double>(freq.size())));
    vectors["rope.inv_freq"] = freq;
    for (std::uint32_t i = 0; i < d.blocks; ++i) blocks.emplace_back(d.block, seed * 100 + i);
    for (std::uint32_t i = 0; i < d.refiner_blocks; ++i) {
      refiner.emplace_back(d.block, seed * 100 + 50 + i);
      refiner.back().identity_modulation(d.block);  // for the definition, which runs the refiner through the AdaLN path
    }
  }

  Result<LinearWeights> layer(std::string_view stem) override {
    ++layer_reads;
    const auto found = layers.find(std::string(stem));
    if (found == layers.end()) return make_error(Errc::NotFound, "no layer " + std::string(stem));
    return found->second;
  }
  Result<std::vector<float>> vector(std::string_view key) override {
    const auto found = vectors.find(std::string(key));
    if (found == vectors.end()) return make_error(Errc::NotFound, "no vector " + std::string(key));
    return found->second;
  }
  std::unique_ptr<BlockWeightSource> refiner_source(std::uint32_t index) override {
    return std::make_unique<RefinerBorrowed>(refiner.at(index), &refiner_asked_for_adaln);
  }
  std::unique_ptr<BlockWeightSource> block_source(std::uint32_t index) override {
    ++block_reads;
    return std::make_unique<Borrowed>(blocks.at(index));
  }

  TransformerDims dims;
  std::map<std::string, LinearWeights> layers;
  std::map<std::string, std::vector<float>> vectors;
  std::vector<SyntheticWeights> blocks, refiner;
  int block_reads{0};
  int layer_reads{0};
  bool refiner_asked_for_adaln{false};

 private:
  static std::vector<float> plus_one(Lcg& rng, std::uint32_t n) {
    std::vector<float> v = random_floats(rng, n, 0.2);
    for (float& x : v) x += 1.0F;
    return v;
  }
};

inline LayoutSpec small_spec(bool softened = false) {
  LayoutSpec s;
  s.text_tags = {1, 1, 0, 1, 2, 1};
  s.latent_frames = 3;
  s.latent_height = 4;
  s.latent_width = 4;
  s.audio_latents = 3;
  Keyframe first;
  first.anchor = Anchor::First;
  first.latent_frames = 1;
  Keyframe last;
  last.anchor = Anchor::Last;
  last.latent_frames = 1;
  if (softened) last.timestep = 0.6;
  s.keyframes = {first, last};
  s.video_time_scale = 1.0;
  s.audio_time_offset = 0.0;
  return s;
}

struct JobData {
  LayoutSpec spec;
  std::vector<float> text, condition;
};

inline JobData make_job(const TransformerDims& d, std::uint64_t seed, bool softened = false) {
  JobData j;
  j.spec = small_spec(softened);
  Result<PackedLayout> layout = build_packed_layout(j.spec);
  ZT_REQUIRE_OK(layout);
  Lcg rng(seed);
  j.text = random_floats(rng, static_cast<std::size_t>(layout.value().text_rows) * d.text_dim, 1.0);
  j.condition = random_floats(rng, static_cast<std::size_t>(layout.value().condition_video_rows) * kVideoTokenWidth, 1.0);
  return j;
}

struct StepData {
  std::vector<float> video, audio;
  float sigma_video{0.0F}, sigma_audio{0.0F};
};

inline StepData make_step(const LayoutSpec& spec, std::uint64_t seed, float sigma_video, float sigma_audio) {
  Lcg rng(seed);
  StepData s;
  s.video = random_floats(rng, static_cast<std::size_t>(kVideoLatentChannels) * spec.latent_frames * spec.latent_height * spec.latent_width, 1.0);
  s.audio = random_floats(rng, static_cast<std::size_t>(kAudioLatentChannels) * kAudioChannels * spec.audio_latents, 1.0);
  s.sigma_video = sigma_video;
  s.sigma_audio = sigma_audio;
  return s;
}

// ---------------------------------------------------------------------------------------- the float64 definition

struct Definition {
  std::map<std::string, Vec> named;
  Vec video_rows, audio_rows;
  std::vector<float> video, audio;  // in latent layout, from the rows
};

inline Vec ref_rms_norm(const Vec& x, std::size_t rows, std::size_t cols, const std::vector<float>& weight, double eps) {
  Vec out(x.size());
  for (std::size_t r = 0; r < rows; ++r) {
    double ms = 0.0;
    for (std::size_t i = 0; i < cols; ++i) ms += x[r * cols + i] * x[r * cols + i];
    const double inv = 1.0 / std::sqrt(ms / static_cast<double>(cols) + eps);
    for (std::size_t i = 0; i < cols; ++i) out[r * cols + i] = x[r * cols + i] * inv * static_cast<double>(weight[i]);
  }
  return out;
}

inline std::vector<float> to_float(const Vec& v) {
  std::vector<float> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = static_cast<float>(v[i]);
  return out;
}

inline Definition define(SyntheticModel& m, const JobData& job, const StepData& step) {
  const TransformerDims& dims = m.dims;
  const BlockDims& bd = dims.block;
  const std::size_t D = bd.hidden;
  Definition out;

  Result<PackedLayout> layout_r = build_packed_layout(job.spec);
  ZT_REQUIRE_OK(layout_r);
  const PackedLayout& layout = layout_r.value();
  const std::size_t T = layout.tokens, Nt = layout.text_rows, Nc = layout.condition_video_rows, Na = layout.audio_rows, Nv = layout.video_rows;

  const float vt = 1.0F - step.sigma_video, at = 1.0F - step.sigma_audio;
  Result<RowTimesteps> rt = build_row_timesteps(job.spec, layout, vt, at, condition_video_timestep(vt));
  ZT_REQUIRE_OK(rt);
  const std::vector<Segment> segments = build_segments(layout, rt.value());
  Result<RopeAngles> angles = build_rope_angles(layout, m.vectors.at("rope.inv_freq"));
  ZT_REQUIRE_OK(angles);
  const std::size_t R = rt.value().values.size();

  // the time embedder
  Vec temb;
  {
    const std::size_t half = dims.time_freq / 2;
    Vec sinusoid(R * dims.time_freq);
    for (std::size_t r = 0; r < R; ++r) {
      for (std::size_t i = 0; i < half; ++i) {
        const double freq = std::exp(-std::log(10000.0) * static_cast<double>(i) / static_cast<double>(half));
        const double angle = static_cast<double>(rt.value().values[r]) * freq;
        sinusoid[r * dims.time_freq + i] = std::cos(angle);
        sinusoid[r * dims.time_freq + half + i] = std::sin(angle);
      }
    }
    Vec hidden = linear_ref(m.layers.at("time_embedder.proj_in"), sinusoid, R);
    for (double& v : hidden) v = silu_of(v);
    temb = linear_ref(m.layers.at("time_embedder.proj_out"), hidden, R);
    out.named["time_embedding"] = temb;
  }

  // the text: the condition projection, the refiner, its closing norm
  Vec text = linear_ref(m.layers.at("condition_proj"), to_double(job.text), Nt);
  {
    for (std::uint32_t i = 0; i < dims.refiner_blocks; ++i) {
      Sequence s;
      s.tokens = static_cast<std::uint32_t>(Nt);
      s.temb_rows = 1;
      s.x = to_float(text);
      s.temb.assign(bd.time_dim, 0.0F);
      s.cos.assign(Nt * bd.rope_pairs, 1.0F);
      s.sin.assign(Nt * bd.rope_pairs, 0.0F);
      s.segments = {{0, static_cast<std::uint32_t>(Nt), 0}};
      text = reference_stages(bd, m.refiner.at(i), s).by_name.at("out");
    }
    text = ref_rms_norm(text, Nt, D, m.vectors.at("token_refiner.final_norm.weight"), static_cast<double>(dims.final_norm_eps));
    out.named["text_embeds"] = text;
  }

  // the patch embeddings
  Vec cond = linear_ref(m.layers.at("video_patch_proj"), to_double(job.condition), Nc);
  out.named["cond_embeds"] = cond;
  Result<std::vector<float>> video_tokens = patchify_video(step.video, job.spec.latent_frames, job.spec.latent_height, job.spec.latent_width);
  ZT_REQUIRE_OK(video_tokens);
  const Vec video = linear_ref(m.layers.at("video_patch_proj"), to_double(video_tokens.value()), Nv);
  out.named["video_embeds"] = video;
  Result<std::vector<float>> audio_tokens = pack_audio(step.audio, job.spec.audio_latents);
  ZT_REQUIRE_OK(audio_tokens);
  const Vec audio = linear_ref(m.layers.at("audio_patch_proj"), to_double(audio_tokens.value()), Na);
  out.named["audio_embeds"] = audio;

  Vec hidden(T * D, 0.0);
  std::copy(text.begin(), text.end(), hidden.begin());
  std::copy(cond.begin(), cond.end(), hidden.begin() + static_cast<std::ptrdiff_t>(layout.condition_video_start * D));
  std::copy(audio.begin(), audio.end(), hidden.begin() + static_cast<std::ptrdiff_t>(layout.audio_start * D));
  std::copy(video.begin(), video.end(), hidden.begin() + static_cast<std::ptrdiff_t>(layout.video_start * D));
  out.named["hidden"] = hidden;

  // the blocks
  for (std::uint32_t i = 0; i < dims.blocks; ++i) {
    Sequence s;
    s.tokens = static_cast<std::uint32_t>(T);
    s.temb_rows = static_cast<std::uint32_t>(R);
    s.x = to_float(hidden);
    s.temb = to_float(temb);
    s.cos = angles.value().cos;
    s.sin = angles.value().sin;
    s.segments = segments;
    hidden = reference_stages(bd, m.blocks.at(i), s).by_name.at("out");
    out.named["block." + std::to_string(i)] = hidden;
  }

  // the final layer
  Vec activated = temb;
  for (double& v : activated) v = silu_of(v);
  const Vec ada = linear_ref(m.layers.at("final_layer.adaln_proj.linear"), activated, R);
  const std::uint32_t audio_row = rt.value().index[layout.audio_start], video_row = rt.value().index[layout.video_start];
  const auto head = [&](std::uint32_t first, std::size_t rows, std::uint32_t row, const char* layer_name) {
    Vec x(hidden.begin() + static_cast<std::ptrdiff_t>(first * D), hidden.begin() + static_cast<std::ptrdiff_t>((first + rows) * D));
    Vec normed = ref_rms_norm(x, rows, D, m.vectors.at("final_layer.norm.weight"), static_cast<double>(dims.final_norm_eps));
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t i = 0; i < D; ++i) {
        const double shift = ada[static_cast<std::size_t>(row) * 2 * D + i], scale = ada[static_cast<std::size_t>(row) * 2 * D + D + i];
        normed[r * D + i] = normed[r * D + i] * (1.0 + scale) + shift;
      }
    }
    return linear_ref(m.layers.at(layer_name), normed, rows);
  };
  out.audio_rows = head(layout.audio_start, Na, audio_row, "final_layer.audio_out");
  out.video_rows = head(layout.video_start, Nv, video_row, "final_layer.video_out");
  out.named["audio_rows"] = out.audio_rows;
  out.named["video_rows"] = out.video_rows;
  Result<std::vector<float>> latent = unpatchify_video(to_float(out.video_rows), job.spec.latent_frames, job.spec.latent_height, job.spec.latent_width);
  ZT_REQUIRE_OK(latent);
  out.video = std::move(latent).value();
  Result<std::vector<float>> audio_latent = unpack_audio(to_float(out.audio_rows), job.spec.audio_latents);
  ZT_REQUIRE_OK(audio_latent);
  out.audio = std::move(audio_latent).value();
  return out;
}

// A provider that does the attention itself on the host in float64, the way the sparse module takes it over: the transformer must hand it
// the block's query, key and value for every layer of the model, and none for the token refiner.
class HostAttention final : public AttentionProvider {
 public:
  Status attend(const AttentionCall& call) override {
    if (call.activation != DType::F32) return make_error(Errc::Unsupported, "the test provider reads float32");
    layers.push_back(call.layer);
    tokens = call.tokens;
    const std::size_t T = call.tokens, inner = static_cast<std::size_t>(call.heads) * call.head_dim;
    const auto fetch = [&](const host::Buffer& b) -> Result<std::vector<float>> {
      std::vector<float> v(T * inner);
      if (Status s = call.context->download(b, 0, std::as_writable_bytes(std::span<float>(v))); !s.ok()) return std::move(s).take_error();
      return v;
    };
    Result<std::vector<float>> q = fetch(*call.q), k = fetch(*call.k), v = fetch(*call.v);
    if (!q || !k || !v) return make_error(Errc::Internal, "the test provider could not read its operands");
    std::vector<float> core(T * inner);
    const double scale = 1.0 / std::sqrt(static_cast<double>(call.head_dim));
    for (std::size_t h = 0; h < call.heads; ++h) {
      for (std::size_t tq = 0; tq < T; ++tq) {
        std::vector<double> p(T);
        double peak = -1e300;
        for (std::size_t tk = 0; tk < T; ++tk) {
          double acc = 0.0;
          for (std::size_t i = 0; i < call.head_dim; ++i) acc += static_cast<double>(q.value()[tq * inner + h * call.head_dim + i]) * k.value()[tk * inner + h * call.head_dim + i];
          p[tk] = acc * scale;
          peak = std::max(peak, p[tk]);
        }
        double sum = 0.0;
        for (double& e : p) sum += (e = std::exp(e - peak));
        for (std::size_t i = 0; i < call.head_dim; ++i) {
          double acc = 0.0;
          for (std::size_t tk = 0; tk < T; ++tk) acc += p[tk] / sum * static_cast<double>(v.value()[tk * inner + h * call.head_dim + i]);
          core[tq * inner + h * call.head_dim + i] = static_cast<float>(acc);
        }
      }
    }
    return call.context->upload(*call.out, 0, std::as_bytes(std::span<const float>(core)));
  }

  std::vector<std::uint32_t> layers;
  std::uint32_t tokens{0};
};

// -------------------------------------------------------------------------------------------------- a job's staged inputs

// One tensor of a safetensors file the test writes.
struct RawTensor {
  std::string name;
  std::string dtype;  // "F32", "BF16", "F16", "I32", "I64", "U8"
  std::vector<std::uint64_t> shape;
  std::vector<std::uint8_t> bytes;
};

inline RawTensor f32_tensor(std::string name, std::vector<std::uint64_t> shape, const std::vector<float>& values) {
  RawTensor t{std::move(name), "F32", std::move(shape), std::vector<std::uint8_t>(values.size() * sizeof(float))};
  if (!values.empty()) std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
  return t;
}

// Each value rounded to the nearest bfloat16 (ties to even), as the gateway's cast does.
inline RawTensor bf16_tensor(std::string name, std::vector<std::uint64_t> shape, const std::vector<float>& values) {
  RawTensor t{std::move(name), "BF16", std::move(shape), std::vector<std::uint8_t>(values.size() * 2)};
  for (std::size_t i = 0; i < values.size(); ++i) {
    const std::uint16_t bits = f32_to_bf16(values[i]);
    std::memcpy(t.bytes.data() + 2 * i, &bits, sizeof(bits));
  }
  return t;
}

inline RawTensor i32_tensor(std::string name, std::vector<std::uint64_t> shape, const std::vector<std::int32_t>& values) {
  RawTensor t{std::move(name), "I32", std::move(shape), std::vector<std::uint8_t>(values.size() * sizeof(std::int32_t))};
  if (!values.empty()) std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
  return t;
}

inline RawTensor i64_tensor(std::string name, std::vector<std::uint64_t> shape, const std::vector<std::int64_t>& values) {
  RawTensor t{std::move(name), "I64", std::move(shape), std::vector<std::uint8_t>(values.size() * sizeof(std::int64_t))};
  if (!values.empty()) std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
  return t;
}

inline RawTensor u8_tensor(std::string name, std::vector<std::uint64_t> shape, const std::vector<std::uint8_t>& values) {
  return RawTensor{std::move(name), "U8", std::move(shape), values};
}

// A safetensors file of `tensors` in the order given, its header padded to a multiple of 8 bytes.
inline void write_safetensors_file(const std::filesystem::path& path, const std::vector<RawTensor>& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const RawTensor& t = tensors[i];
    if (i != 0) header += ",";
    header += "\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
    for (std::size_t d = 0; d < t.shape.size(); ++d) header += (d != 0 ? "," : "") + std::to_string(t.shape[d]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + t.bytes.size()) + "]}";
    offset += t.bytes.size();
  }
  header += "}";
  while (header.size() % 8 != 0) header += ' ';
  std::vector<std::uint8_t> file(8);
  const std::uint64_t length = header.size();
  for (std::size_t i = 0; i < 8; ++i) file[i] = static_cast<std::uint8_t>((length >> (8 * i)) & 0xFF);
  file.insert(file.end(), header.begin(), header.end());
  for (const RawTensor& t : tensors) file.insert(file.end(), t.bytes.begin(), t.bytes.end());
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  ::zt::write_file(path, file);
}

// The inputs the gateway's pre-stage leaves for one job, in the shapes of the small model: the text states and their tags, the noise tape
// and, for each keyframe, its latent with the noise draw that blends into it. Seeded: the same seed is the same scene.
struct Scene {
  struct Frame {
    bool present{false};
    std::vector<float> latent, noise;  // [24, 1, height, width] each
  };
  std::uint32_t text_dim{0};
  std::vector<std::uint8_t> tags;      // one per text token
  std::vector<float> text;             // [tokens, text_dim]; every value exactly representable in bfloat16, so that either dtype reads back the same
  std::uint32_t frames{0}, height{0}, width{0}, audio_latents{0};
  std::vector<float> video_noise;      // [24, frames, height, width]
  std::vector<float> audio_noise;      // [32, 2, audio_latents]
  Frame first, last;
};

inline Scene make_scene(const TransformerDims& dims, std::uint64_t seed, bool with_first = true, bool with_last = true, std::uint32_t frames = 3,
                        std::uint32_t height = 4, std::uint32_t width = 4, std::uint32_t audio_latents = 3,
                        std::vector<std::uint8_t> tags = {1, 1, 0, 1, 2, 1}) {
  Scene s;
  s.text_dim = dims.text_dim;
  s.tags = std::move(tags);
  s.frames = frames;
  s.height = height;
  s.width = width;
  s.audio_latents = audio_latents;
  Lcg rng(seed);
  s.text = random_floats(rng, s.tags.size() * dims.text_dim, 1.0);
  for (float& v : s.text) v = bf16_to_f32(f32_to_bf16(v));
  s.video_noise = random_floats(rng, static_cast<std::size_t>(kVideoLatentChannels) * frames * height * width, 1.0);
  s.audio_noise = random_floats(rng, static_cast<std::size_t>(kAudioLatentChannels) * kAudioChannels * audio_latents, 1.0);
  const std::size_t cells = static_cast<std::size_t>(kVideoLatentChannels) * height * width;
  s.first.present = with_first;
  s.last.present = with_last;
  for (Scene::Frame* frame : {&s.first, &s.last}) {
    if (!frame->present) continue;
    frame->latent = random_floats(rng, cells, 1.0);
    frame->noise = random_floats(rng, cells, 1.0);
  }
  return s;
}

// Writes the scene into `dir` under the names the pre-stage gives its files (text as bfloat16 or float32, tags as int32 [1, tokens]) and
// returns where each is.
inline StagedFiles stage_scene(const std::filesystem::path& dir, const Scene& scene, bool bf16_text = true) {
  std::filesystem::create_directories(dir);
  StagedFiles files;
  const std::uint64_t tokens = scene.tags.size();
  files.text_hidden_states = dir / "text_hidden_states.safetensors";
  write_safetensors_file(files.text_hidden_states,
                         {bf16_text ? bf16_tensor("hidden_states", {1, tokens, scene.text_dim}, scene.text)
                                    : f32_tensor("hidden_states", {1, tokens, scene.text_dim}, scene.text)});
  files.text_token_tags = dir / "text_token_tags.safetensors";
  write_safetensors_file(files.text_token_tags,
                         {i32_tensor("token_tags", {1, tokens}, std::vector<std::int32_t>(scene.tags.begin(), scene.tags.end()))});
  files.video_noise = dir / "video_noise.safetensors";
  write_safetensors_file(files.video_noise, {f32_tensor("video_noise", {1, kVideoLatentChannels, scene.frames, scene.height, scene.width}, scene.video_noise)});
  files.audio_noise = dir / "audio_noise.safetensors";
  write_safetensors_file(files.audio_noise, {f32_tensor("audio_noise", {1, kAudioLatentChannels, kAudioChannels, scene.audio_latents}, scene.audio_noise)});
  const auto keyframe = [&](const char* file_name, const Scene::Frame& frame) {
    const std::filesystem::path path = dir / file_name;
    write_safetensors_file(path, {f32_tensor("latent", {1, kVideoLatentChannels, 1, scene.height, scene.width}, frame.latent),
                                  f32_tensor("cond_noise", {1, kVideoLatentChannels, 1, scene.height, scene.width}, frame.noise)});
    return path;
  };
  if (scene.first.present) files.first_frame_latent = keyframe("first_frame_latent.safetensors", scene.first);
  if (scene.last.present) files.end_frame_latent = keyframe("end_frame_latent.safetensors", scene.last);
  return files;
}

// ------------------------------------------------------------------------------------------- the sampled run, in float64

// The scene as the float64 definition takes a job: the layout and the condition rows, mixed in float64 (the pipeline mixes in float32).
inline JobData job_of(const Scene& scene, double fps = 24.0) {
  JobData job;
  job.spec.text_tags = scene.tags;
  job.spec.latent_frames = scene.frames;
  job.spec.latent_height = scene.height;
  job.spec.latent_width = scene.width;
  job.spec.audio_latents = scene.audio_latents;
  job.spec.video_time_scale = 24.0 / fps;
  job.spec.audio_time_offset = 0.0;
  job.text = scene.text;
  const std::pair<const Scene::Frame*, Anchor> frames[] = {{&scene.first, Anchor::First}, {&scene.last, Anchor::Last}};
  for (const auto& [frame, anchor] : frames) {
    if (!frame->present) continue;
    Keyframe keyframe;
    keyframe.anchor = anchor;
    keyframe.latent_frames = 1;
    job.spec.keyframes.push_back(keyframe);
    Result<std::vector<float>> rows = patchify_video(frame->latent, 1, scene.height, scene.width);
    Result<std::vector<float>> noise = patchify_video(frame->noise, 1, scene.height, scene.width);
    ZT_REQUIRE_OK(rows);
    ZT_REQUIRE_OK(noise);
    for (std::size_t i = 0; i < rows.value().size(); ++i) {
      job.condition.push_back(static_cast<float>(static_cast<double>(rows.value()[i]) * kKeyframeTimestep +
                                                 static_cast<double>(noise.value()[i]) * (1.0 - kKeyframeTimestep)));
    }
  }
  return job;
}

struct Sampled {
  Vec video, audio;
};

// `steps` Euler steps from the scene's noise with the model call replaced by the float64 definition, and the schedule and the update both
// in float64:  sigma_i = shift * b / (1 + (shift - 1) * b)  with b = 1 - i / steps, and
//   denoised = velocity * sigma + x;  x = x * (sigma_next / sigma) + denoised * (1 - sigma_next / sigma).
// Shifts that make two schedule points equal (which the engine's unique_consecutive would drop) are not for this function.
inline Sampled reference_sample(SyntheticModel& model, const Scene& scene, std::uint32_t steps, double shift, double audio_shift = 3.0,
                                double fps = 24.0) {
  const JobData job = job_of(scene, fps);
  const auto schedule = [steps](double s) {
    Vec out(steps + 1);
    for (std::uint32_t i = 0; i <= steps; ++i) {
      const double base = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
      out[i] = s * base / (1.0 + (s - 1.0) * base);
    }
    return out;
  };
  const Vec video_sigmas = schedule(shift), audio_sigmas = schedule(audio_shift);
  Sampled x{to_double(scene.video_noise), to_double(scene.audio_noise)};
  const auto advance = [](Vec& state, const std::vector<float>& velocity, double sigma, double sigma_next) {
    const double ratio = sigma_next / sigma;
    for (std::size_t i = 0; i < state.size(); ++i) {
      const double denoised = static_cast<double>(velocity[i]) * sigma + state[i];
      state[i] = state[i] * ratio + denoised * (1.0 - ratio);
    }
  };
  for (std::uint32_t step = 0; step < steps; ++step) {
    StepData data;
    data.video = to_float(x.video);
    data.audio = to_float(x.audio);
    data.sigma_video = static_cast<float>(video_sigmas[step]);
    data.sigma_audio = static_cast<float>(audio_sigmas[step]);
    const Definition call = define(model, job, data);
    advance(x.video, call.video, video_sigmas[step], video_sigmas[step + 1]);
    advance(x.audio, call.audio, audio_sigmas[step], audio_sigmas[step + 1]);
  }
  return x;
}

}  // namespace zethus::h3::ref
