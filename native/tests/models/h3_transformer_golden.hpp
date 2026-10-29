// Support for the tests that run the WHOLE MiniMax-H3 model call (zethus::h3::H3Transformer: the patch projections, the time embedder,
// the condition projection and token refiner, the packed sequence, fifty streamed blocks and the final layer) with the real
// checkpoint's weights, and compare every tensor of it against what the engine's own MiniMaxH3Model.forward produced for the same
// inputs (native/tools/h3_transformer_golden.py writes them under Temp/golden/; they are never committed, their summary is
// native/tests/data/h3_transformer_golden.json). Shared by the host-reference test and the device test, so both judge by the same rules.
//
// The rules were written, as the block's were, before any native number of the whole call was looked at. The block rules carry over
// (h3_golden.hpp); what is new is that fifty blocks chain, and a float32 chain amplifies the last-bit difference between two correct
// implementations. The engine side of the golden measures that amplification directly, the way the LTX transformer golden does: it
// reruns the same float32 call with a multiplicative noise of +-2.43e-6 injected after every block (three seeds) and records, per tensor,
// the largest relative L2 distance to the clean run. That is what "two correct float32 implementations differ by" looks like at that
// tensor, so:
//
//   float32 run, the stages that do not depend on the chain (the time embedding, the text, keyframe, video and audio embeddings, the
//   assembled hidden stream): relative L2 error <= 2e-5 and largest absolute error <= 1e-4 * the stage's largest |value|.
//
//   float32 run, the chain stages (every block's output, the two heads' rows, the two model outputs): the same two limits, both
//   multiplied by max(1, 3 * drift / 2e-5), drift being the measured noise sensitivity of that tensor. A tensor the noise moves by
//   1e-6 keeps the strict limit; one it moves by 1e-4 is allowed 3 * 1e-4 and 1.5e1 times the absolute limit.
//
//   bfloat16 run, every tensor: relative L2 error <= max(3 * the engine's own bfloat16-vs-float32 error for that tensor, 2e-3), with
//   the one exception that a tensor the engine's two runs formed identically (its error is exactly 0: the stages the engine keeps in
//   float32) is held to the strict float32 limits.
//
// Both runs are compared with the engine's FLOAT32 call as the reference. The engine's bfloat16 call is also in the file; it is only
// printed (a second noisy realization of the same chain is no better a reference than the exact one).
//
// This header does not run the device: the tests include it, take a context and pick the activation type and the attention.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <vector>

#include "h3_golden.hpp"
#include "zethus/core/h3_layout.hpp"
#include "zethus/core/h3_transformer.hpp"

namespace h3t_golden {

inline constexpr const char* kName = "h3_transformer_s104";
inline constexpr const char* kSchema = "zethus.native.h3_transformer_golden/1";
inline constexpr std::uint32_t kBlocks = 50;
// How much of the measured noise sensitivity a float32 chain stage is allowed.
inline constexpr double kDriftMultiple = 3.0;

using h3_golden::distance;
using h3_golden::Distance;
using h3_golden::Mode;

// The tensors the native transformer reports, in the order it reports them, and the two model outputs after them.
inline std::vector<std::string> stage_order() {
  std::vector<std::string> order = {"time_embedding", "text_embeds", "cond_embeds", "video_embeds", "audio_embeds", "hidden"};
  for (std::uint32_t i = 0; i < kBlocks; ++i) order.push_back(zethus::strf("block.%u", i));
  order.insert(order.end(), {"video_rows", "audio_rows", "video_out", "audio_out"});
  return order;
}

// The stages whose value depends on the whole chain of blocks before them (the float32 limits widen with the measured drift).
inline bool depends_on_the_chain(const std::string& stage) {
  return stage.rfind("block.", 0) == 0 || stage == "video_rows" || stage == "audio_rows" || stage == "video_out" || stage == "audio_out";
}

inline std::uint32_t json_u32(const zethus::json::Value& object, const char* key) {
  const zethus::json::Value* field = object.find(key);
  ZT_REQUIRE(field != nullptr && field->is_number());
  return static_cast<std::uint32_t>(field->as_number().u64);
}

// The golden file: the job's inputs, the engine's tensors and the layout's description.
class File {
 public:
  File() {
    path_ = h3_golden::golden_dir() / (std::string(kName) + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run native/tools/h3_transformer_golden.py)");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    const std::string* meta = file_->index().find_metadata("zethus");
    ZT_REQUIRE(meta != nullptr);
    zethus::Result<zethus::json::Value> parsed = zethus::json::parse(*meta);
    ZT_REQUIRE_OK(parsed);
    meta_ = std::move(parsed).value();
    const zethus::json::Value* schema = meta_.find("schema");
    ZT_REQUIRE(schema != nullptr && schema->is_string());
    ZT_REQUIRE_EQ(schema->as_string(), std::string(kSchema));
    ZT_REQUIRE_EQ(json_u32(meta_, "tokens"), h3_golden::kTokens);
    ZT_REQUIRE_EQ(json_u32(meta_, "layers"), kBlocks);
  }

  bool has(const std::string& name) const { return file_->index().find(name) != nullptr; }

  std::vector<float> get(const std::string& name) const {
    const zethus::TensorInfo& info = need(name);
    if (info.dtype != zethus::DType::F32) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not float32");
    std::vector<float> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(float));
    return out;
  }

  std::vector<std::int64_t> get_i64(const std::string& name) const {
    const zethus::TensorInfo& info = need(name);
    if (info.dtype != zethus::DType::I64) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not int64");
    std::vector<std::int64_t> out(static_cast<std::size_t>(info.element_count));
    std::memcpy(out.data(), bytes(info).data(), out.size() * sizeof(std::int64_t));
    return out;
  }

  // The job's layout as the pipeline will state it: the text tags, the latent grid, the audio, the two keyframes.
  zethus::h3::LayoutSpec layout_spec() const {
    zethus::h3::LayoutSpec spec;
    for (const std::int64_t tag : get_i64("text_tags")) spec.text_tags.push_back(static_cast<std::uint8_t>(tag));
    const zethus::json::Value* grid = meta_.find("grid");
    ZT_REQUIRE(grid != nullptr && grid->is_array() && grid->as_array().size() == 3);
    spec.latent_frames = static_cast<std::uint32_t>(grid->as_array()[0].as_number().u64);
    spec.latent_height = static_cast<std::uint32_t>(grid->as_array()[1].as_number().u64);
    spec.latent_width = static_cast<std::uint32_t>(grid->as_array()[2].as_number().u64);
    spec.audio_latents = json_u32(meta_, "audio_latents");
    const zethus::json::Value* keyframes = meta_.find("keyframes");
    ZT_REQUIRE(keyframes != nullptr && keyframes->is_array());
    for (const zethus::json::Value& k : keyframes->as_array()) {
      const zethus::json::Value* anchor = k.find("anchor");
      ZT_REQUIRE(anchor != nullptr && anchor->is_string());
      zethus::h3::Keyframe keyframe;
      if (anchor->as_string() == "first") keyframe.anchor = zethus::h3::Anchor::First;
      else if (anchor->as_string() == "last") keyframe.anchor = zethus::h3::Anchor::Last;
      else zt::fatal(__FILE__, __LINE__, "the golden has a keyframe anchor this support does not build: " + anchor->as_string());
      keyframe.latent_frames = json_u32(k, "latent_frame_count");
      spec.keyframes.push_back(keyframe);
    }
    const zethus::json::Value* fps = meta_.find("fps");
    ZT_REQUIRE(fps != nullptr && fps->is_number());
    spec.video_time_scale = 24.0 / fps->as_number().f64;
    return spec;
  }

  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  const zethus::TensorInfo& need(const std::string& name) const {
    const zethus::TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    return *info;
  }
  std::span<const std::byte> bytes(const zethus::TensorInfo& info) const {
    zethus::Result<std::span<const std::byte>> data = file_->tensor_bytes(info);
    ZT_REQUIRE_OK(data);
    return data.value();
  }

  std::filesystem::path path_;
  std::optional<zethus::SafetensorsFile> file_;
  zethus::json::Value meta_;
};

// What the engine measured about itself, from the committed summary.
struct Summary {
  std::map<std::string, double> bf16_noise;  // the engine's bfloat16-vs-float32 relative L2 error per tensor
  std::map<std::string, double> drift;       // the float32 chain's largest relative L2 movement under the injected noise, per chain tensor
};

inline std::map<std::string, double> read_numbers(const zethus::json::Value& object, const char* inner) {
  std::map<std::string, double> out;
  ZT_REQUIRE(object.is_object());
  for (const zethus::json::Member& m : object.as_object()) {
    if (inner == nullptr) {
      ZT_REQUIRE(m.value.is_number());
      out[m.key] = m.value.as_number().f64;
    } else {
      const zethus::json::Value* field = m.value.find(inner);
      ZT_REQUIRE(field != nullptr && field->is_number());
      out[m.key] = field->as_number().f64;
    }
  }
  return out;
}

inline Summary read_summary() {
  const std::filesystem::path path = std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "h3_transformer_golden.json";
  std::ifstream in(path, std::ios::binary);
  if (!in) zt::fatal(__FILE__, __LINE__, "the committed summary " + zethus::path_to_utf8(path) + " cannot be read");
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  const zethus::json::Value* goldens = parsed.value().find("goldens");
  ZT_REQUIRE(goldens != nullptr);
  const zethus::json::Value* entry = goldens->find(kName);
  ZT_REQUIRE(entry != nullptr);
  Summary summary;
  const zethus::json::Value* noise = entry->find("engine_bf16_vs_f32");
  ZT_REQUIRE(noise != nullptr);
  summary.bf16_noise = read_numbers(*noise, "rel_l2");
  const zethus::json::Value* drift = entry->find("chain_drift");
  ZT_REQUIRE(drift != nullptr);
  const zethus::json::Value* by_tensor = drift->find("rel_l2");
  ZT_REQUIRE(by_tensor != nullptr);
  summary.drift = read_numbers(*by_tensor, nullptr);
  return summary;
}

// Everything one transformer call produced, with the clock.
struct Captured {
  std::map<std::string, std::vector<float>> seen;
  zethus::h3::StepOutputs outputs;
  double create_seconds{0.0};  // the resident layers and the first block
  double job_seconds{0.0};     // begin_job: the layout, the text through the refiner, the keyframes
  double step_seconds{0.0};    // forward, wall clock
};

inline double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// One job and one step on the golden's inputs, with every tensor the transformer reports kept.
inline Captured run_golden_inputs(zethus::host::Context& ctx, const File& gold, zethus::SafetensorsFile& checkpoint, zethus::DType activation,
                                  zethus::h3::Attention attention, const zethus::h3::BlockOptions& block_options) {
  Captured run;
  zethus::h3::CheckpointTransformerWeights weights(checkpoint);
  zethus::h3::TransformerOptions options;
  options.attention = attention;
  options.block = block_options;
  options.observe = [&run](std::string_view name, std::span<const float> values) -> zethus::Status {
    run.seen[std::string(name)] = std::vector<float>(values.begin(), values.end());
    return {};
  };
  const zethus::h3::TransformerDims dims;

  auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::h3::H3Transformer> transformer = zethus::h3::H3Transformer::create(ctx, dims, activation, weights, options);
  ZT_REQUIRE_OK(transformer);
  run.create_seconds = seconds_since(t0);

  const std::vector<float> text = gold.get("text_states");
  const std::vector<float> condition = gold.get("condition_rows");
  zethus::h3::JobInputs job;
  job.layout = gold.layout_spec();
  job.text_states = text;
  job.condition_rows = condition;
  t0 = std::chrono::steady_clock::now();
  ZT_REQUIRE_OK(transformer.value().begin_job(job));
  run.job_seconds = seconds_since(t0);

  const std::vector<float> video = gold.get("video_latent");
  const std::vector<float> audio = gold.get("audio_latent");
  const std::vector<float> sigma = gold.get("sigma");
  ZT_REQUIRE_EQ(sigma.size(), static_cast<std::size_t>(2));
  zethus::h3::StepInputs step;
  step.video = video;
  step.audio = audio;
  step.sigma_video = sigma[0];
  step.sigma_audio = sigma[1];
  t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::h3::StepOutputs> outputs = transformer.value().forward(step);
  ZT_REQUIRE_OK(outputs);
  run.step_seconds = seconds_since(t0);
  run.outputs = std::move(outputs).value();
  return run;
}

struct Report {
  double worst_rel_l2{0.0};
  std::string worst_stage;
  double worst_over_bound{0.0};  // the largest error as a fraction of its own bound; above 1 is a failure
  std::string tightest_stage;
  Captured run;
};

// Runs the call on the golden inputs and judges every tensor by the rules at the top of this file.
inline Report verify(zethus::host::Context& ctx, zethus::DType activation, Mode mode, zethus::h3::Attention attention = zethus::h3::Attention::Dense,
                     const zethus::h3::BlockOptions& block_options = {}) {
  const std::filesystem::path checkpoint_path = h3_golden::need_checkpoint();
  const File gold;
  const Summary summary = read_summary();
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);

  Report report;
  report.run = run_golden_inputs(ctx, gold, checkpoint.value(), activation, attention, block_options);
  const Captured& run = report.run;

  const std::vector<std::string> order = stage_order();
  // the transformer reports 8 tensors and one per block; the two outputs come back in the step's result
  ZT_REQUIRE_EQ(run.seen.size(), order.size() - 2);
  const char* label = mode == Mode::F32 ? "f32" : "bf16";
  std::printf("h3 transformer (%s): create %.2fs, job %.2fs, forward %.2fs (embed %.2f, decode %.2f, compute %.2f, head %.2f)\n", label, run.create_seconds,
              run.job_seconds, run.step_seconds, run.outputs.timings.embed_s, run.outputs.timings.decode_s, run.outputs.timings.compute_s,
              run.outputs.timings.head_s);

  for (const std::string& name : order) {
    const std::vector<float>* got = nullptr;
    if (name == "video_out") got = &run.outputs.video;
    else if (name == "audio_out") got = &run.outputs.audio;
    else {
      const auto found = run.seen.find(name);
      if (found == run.seen.end()) {
        zt::record_failure(__FILE__, __LINE__, "the transformer did not report '" + name + "'");
        continue;
      }
      got = &found->second;
    }
    const std::vector<float> want = gold.get(name);
    if (want.size() != got->size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("%s has %zu values, the golden %zu", name.c_str(), got->size(), want.size()));
      continue;
    }
    const Distance d = distance(*got, want);

    double bound_rel = 0.0;
    double bound_abs = 0.0;  // 0 where the rule has no absolute limit
    bool float_rule = mode == Mode::F32;
    if (mode == Mode::Bf16) {
      const auto noise = summary.bf16_noise.find(name);
      if (noise == summary.bf16_noise.end()) zt::fatal(__FILE__, __LINE__, "the summary has no bfloat16 noise figure for '" + name + "'");
      float_rule = noise->second == 0.0;  // formed identically by the engine's two runs: the engine keeps it in float32
      if (!float_rule) bound_rel = std::max(h3_golden::kBf16Multiple * noise->second, h3_golden::kBf16Floor);
    }
    if (float_rule) {
      double relax = 1.0;
      if (mode == Mode::F32 && depends_on_the_chain(name)) {
        const auto drift = summary.drift.find(name);
        if (drift == summary.drift.end()) zt::fatal(__FILE__, __LINE__, "the summary has no chain drift figure for '" + name + "'");
        relax = std::max(1.0, kDriftMultiple * drift->second / h3_golden::kF32RelL2);
      }
      bound_rel = h3_golden::kF32RelL2 * relax;
      bound_abs = h3_golden::kF32MaxAbsOfPeak * d.peak * relax;
    }
    const bool ok = d.rel_l2 <= bound_rel && (bound_abs == 0.0 || d.max_abs <= bound_abs);
    const double over = std::max(bound_rel > 0.0 ? d.rel_l2 / bound_rel : 0.0, bound_abs > 0.0 ? d.max_abs / bound_abs : 0.0);
    if (d.rel_l2 > report.worst_rel_l2) {
      report.worst_rel_l2 = d.rel_l2;
      report.worst_stage = name;
    }
    if (over > report.worst_over_bound) {
      report.worst_over_bound = over;
      report.tightest_stage = name;
    }
    std::printf("  %-15s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e", name.c_str(), d.rel_l2, d.max_abs, d.peak, bound_rel);
    if (bound_abs > 0.0) std::printf(" / %.3e", bound_abs);
    std::printf("  (%.2f of it) %s\n", over, ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__,
                         zethus::strf("%s %s: rel_l2 %.3e (bound %.3e), max_abs %.3e (bound %.3e)", label, name.c_str(), d.rel_l2, bound_rel, d.max_abs, bound_abs));
    }
  }
  std::printf("  worst relative L2 error %.3e at %s; closest to its bound: %s at %.2f of it\n", report.worst_rel_l2, report.worst_stage.c_str(),
              report.tightest_stage.c_str(), report.worst_over_bound);

  // The engine's own bfloat16 outputs, for the reader: a second noisy realization of the same chain.
  if (mode == Mode::Bf16 && gold.has("video_out_bf16") && gold.has("audio_out_bf16")) {
    const Distance v = distance(run.outputs.video, gold.get("video_out_bf16"));
    const Distance a = distance(run.outputs.audio, gold.get("audio_out_bf16"));
    std::printf("  against the engine's own bfloat16 outputs: video_out %.3e, audio_out %.3e (information, not judged)\n", v.rel_l2, a.rel_l2);
  }
  return report;
}

}  // namespace h3t_golden
