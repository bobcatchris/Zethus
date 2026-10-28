// Support for the tests that run passes with HELD TOKENS and the SECOND PASS of the LTX 2.5 distilled route around the real
// checkpoint's video transformer and compare them, step by step, with the chains the engine's own code produced
// (native/tools/ltx_pass_golden.py writes one golden file per case under Temp/golden/; it is never committed, its summary is).
// Shared by the host-reference test and the device test, so both are judged by the same rules. The stage-one pass with nothing
// held is ltx25_sampler_golden.hpp's; the rules below are its rules, extended to what is new here.
//
// What is new: tokens held at an image latent have a denoise mask below one, so the engine hands the transformer one timestep
// per token (the mask times sigma) and the AdaLN of the blocks and of the output head differs between held and free tokens;
// the native model takes each token's share of sigma (ModelInputs::token_scale) and cuts the tokens into runs. The second pass
// starts from an upsampled latent noised by its first sigma, on a larger grid, and takes the plain Euler step.
//
// The cases (video stream only; a grid is frames x height x width of latent tokens of 128 channels; 32 context tokens):
//
//   cond1         stage one, 8 ancestral steps, 3 x 4 x 4 = 48 tokens: frame 0 held at an image latent (mask 0), frame 1 at
//                 strength 0.6 (mask 0.4), frame 2 free. Three runs of tokens with their own timestep. The block-by-block forward
//                 of step 5 is recorded as well.
//   stage2        stage two for the 22B class, 3 Euler steps over kStage2Sigmas, 2 x 8 x 16 = 256 tokens, from a LABELLED SYNTHETIC
//                 start: the stage-one final latent of the sampler golden enlarged 2x in height and width by nearest neighbour,
//                 noised by the first sigma (0.85). One run.
//   stage2_cond   the same with frame 0 held at an image latent. Two runs.
//
// The held latents, the starting states, the text context, the positions and every noise draw are the golden's own (the engine
// draws on a device generator whose stream a CPU cannot reproduce; the sampler takes noise as input).
//
// Views of the same passes, because they answer different questions:
//
//   the arithmetic          no transformer, no checkpoint: add_noise on the engine's noise forms the engine's starting state,
//                           token_scale_from_mask forms the engine's base timestep, and the sampler fed the engine's velocities
//                           and noise reproduces its estimates and latents after every step
//   the masked forward      (cond1, step 5) every block fed the engine's own stream with the engine's per-run modulation, and the
//                           output head fed the engine's last stream: nothing upstream to amplify, so the strict float32 rule
//   teacher-forced steps    each step run alone from the ENGINE's latent entering it
//   the free-running chain  every step starts from the latent the native sampler produced, the engine's noise draws in
//   bfloat16 chain          the free-running chain with bfloat16 activations and the sampler's state still float32
//
// The rules, written down before any native number of these cases was looked at. The engine-only golden log (the engine's own
// bfloat16-versus-float32 distance of its latent after each step, which says how sensitive each pass is) was known; nothing
// below was changed after a native number was seen.
//
//   the arithmetic
//     token_scale_from_mask(mask, first sigma) equals the golden's token scale (the engine's cached base timestep, expanded to
//       the tokens) bit for bit: the masks of these cases are 0 and 1, or the first sigma is 1, where the scale is the mask (a
//       fractional mask at another first sigma, where it need not be, is the committed scale probes' business: see
//       ltx25_sampler_test)
//     add_noise(noise, clean, mask, noise scale) equals the golden's starting state, and the sampler fed the engine's velocities
//       and noise equals its denoised estimates and latents: relative L2 <= 1e-6 (expected: bit-identical; the number of
//       elements that differ is reported)
//   float32, every step, either feed
//     the conditioning of the step's forward (t_proj, t_h1, t_emb and mod with one row per run, p_h1, p_emb, prompt_mod) does not
//       depend on the latent, and the projected input x0 does not depend on the chain when the step is fed the engine's latent:
//       the strict float32 rule, relative L2 <= 2e-5 and largest absolute error <= 1e-4 of the stage's peak
//   float32, teacher-forced
//     the step's velocity, denoised estimate and latent after the step: relative L2 <= kLocalRelL2 (1.5e-4), the bound of the
//       stage-one pass, carried over unchanged to the larger grid and to the held tokens
//   float32, free-running
//     the same three quantities: relative L2 <= kLocalRelL2 * G(step), G being the growth of a perturbation along the engine's
//       own chain in that case: its bfloat16-versus-float32 distance of the latent after each step divided by the same at step 0
//       (never below 1)
//   bfloat16, either feed (sampler state float32, transformer bfloat16)
//     the step's velocity, denoised estimate and latent: relative L2 <= max(3 x the engine's own bfloat16-vs-float32 error of that
//       step for that quantity, 2e-3), against the engine's float32 chain
//   the masked forward given the engine's inputs
//     every block's output and the head's shift, scale, norm and velocity: the strict float32 rule above
//
// A step is judged against the engine's value of that step, not against a value derived from the step before it, so the first
// step that goes wrong is the one reported.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "ltx25_golden.hpp"
#include "ltx25_sampler_golden.hpp"
#include "zethus/core/ltx25_block.hpp"
#include "zethus/core/ltx25_model.hpp"
#include "zethus/core/ltx25_sampler.hpp"

namespace golden::pass {

using golden::sampler::Feed;
using golden::sampler::Report;
using golden::sampler::StepReport;

inline constexpr const char* kSchema = "zethus.native.ltx_pass_golden/1";
inline constexpr std::uint32_t kChannels = golden::sampler::kChannels;
inline constexpr std::uint32_t kLayers = 48;
inline constexpr double kLocalRelL2 = golden::sampler::kLocalRelL2;
inline constexpr double kArithmeticRelL2 = golden::sampler::kArithmeticRelL2;

struct Case {
  const char* name;
  std::uint32_t frames, height, width;   // the grid of latent tokens
  std::uint32_t steps;
  zethus::ltx25::StepRule rule;
  bool stage_two;                         // the schedule is kStage2Sigmas, else kStage1Sigmas
  std::uint32_t runs;                     // runs of consecutive tokens with their own timestep
  std::int32_t forward_step;              // the step whose block-by-block forward the golden holds, or -1

  std::uint32_t tokens() const noexcept { return frames * height * width; }
  std::uint32_t tokens_per_frame() const noexcept { return height * width; }
};

inline const Case& cond1() {
  static const Case c{"cond1", 3, 4, 4, 8, zethus::ltx25::StepRule::EulerAncestral, false, 3, 5};
  return c;
}
inline const Case& stage2() {
  static const Case c{"stage2", 2, 8, 16, 3, zethus::ltx25::StepRule::Euler, true, 1, -1};
  return c;
}
inline const Case& stage2_cond() {
  static const Case c{"stage2_cond", 2, 8, 16, 3, zethus::ltx25::StepRule::Euler, true, 2, -1};
  return c;
}

// The pass's schedule as the library ships it.
inline std::vector<float> library_schedule(const Case& c) {
  if (c.stage_two) return std::vector<float>(zethus::ltx25::kStage2Sigmas.begin(), zethus::ltx25::kStage2Sigmas.end());
  return std::vector<float>(zethus::ltx25::kStage1Sigmas.begin(), zethus::ltx25::kStage1Sigmas.end());
}

inline std::filesystem::path summary_path() {
  return std::filesystem::path(ZETHUS_REPO_ROOT_DIR) / "native" / "tests" / "data" / "ltx25_pass_golden.json";
}

inline zethus::json::Value load_summary() {
  std::ifstream in(summary_path(), std::ios::binary);
  ZT_REQUIRE(in.good());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  zethus::Result<zethus::json::Value> parsed = zethus::json::parse(text);
  ZT_REQUIRE_OK(parsed);
  return std::move(parsed).value();
}

// The record of one case in the committed summary.
inline const zethus::json::Value& case_record(const zethus::json::Value& root, const Case& c) {
  const zethus::json::Value* cases = root.find("cases");
  if (cases == nullptr) zt::fatal(__FILE__, __LINE__, "the summary holds no cases (run native/tools/ltx_pass_golden.py)");
  const zethus::json::Value* entry = cases->find(c.name);
  if (entry == nullptr) zt::fatal(__FILE__, __LINE__, std::string("the summary holds no case '") + c.name + "' (run native/tools/ltx_pass_golden.py --case " + c.name + ")");
  return *entry;
}

// The engine's own bfloat16-vs-float32 error per step of one quantity of its chain: "latent_after_step", "velocity" or "denoised".
inline std::vector<double> engine_noise(const zethus::json::Value& record, const char* quantity) {
  const zethus::json::Value* noise = record.find("engine_bf16_vs_f32");
  if (noise == nullptr || !noise->is_object()) {
    zt::fatal(__FILE__, __LINE__, "the summary holds no engine_bf16_vs_f32 figures (regenerate with native/tools/ltx_pass_golden.py without --no-bf16)");
  }
  const zethus::json::Value* list = noise->find(quantity);
  ZT_REQUIRE(list != nullptr && list->is_array());
  std::vector<double> out;
  for (const zethus::json::Value& entry : list->as_array()) {
    const zethus::json::Value* rel = entry.find("rel_l2");
    ZT_REQUIRE(rel != nullptr && rel->is_number());
    out.push_back(rel->as_number().f64);
  }
  return out;
}

// All tensors of one case's golden file, as float32.
class File {
 public:
  explicit File(const Case& c) {
    path_ = golden_dir() / (std::string("ltx25_pass_") + c.name + ".safetensors");
    if (!std::filesystem::is_regular_file(path_)) {
      ZT_SKIP("the golden file " + zethus::path_to_utf8(path_) + " is absent (run native/tools/ltx_pass_golden.py --case " + c.name + ")");
    }
    zethus::Result<zethus::SafetensorsFile> file = zethus::SafetensorsFile::open(path_);
    ZT_REQUIRE_OK(file);
    file_.emplace(std::move(file).value());
    expect_metadata("schema", kSchema);
    expect_metadata("case", c.name);
    expect_metadata("layers", std::to_string(kLayers));
    expect_metadata("steps", std::to_string(c.steps));
    expect_metadata("tokens", std::to_string(c.tokens()));
    expect_metadata("context", std::to_string(golden::kContext));
    expect_metadata("runs", std::to_string(c.runs));
  }

  bool has(const std::string& name) const { return file_->index().find(name) != nullptr; }

  std::vector<float> get(const std::string& name) const {
    const zethus::TensorInfo* info = file_->index().find(name);
    if (info == nullptr) zt::fatal(__FILE__, __LINE__, "the golden file has no tensor '" + name + "'");
    if (info->dtype != zethus::DType::F32) zt::fatal(__FILE__, __LINE__, "golden tensor '" + name + "' is not float32");
    zethus::Result<std::span<const std::byte>> bytes = file_->tensor_bytes(*info);
    ZT_REQUIRE_OK(bytes);
    std::vector<float> out(static_cast<std::size_t>(info->element_count));
    std::memcpy(out.data(), bytes.value().data(), out.size() * sizeof(float));
    return out;
  }

  std::vector<float> step(std::uint32_t index, const char* what) const { return get(zethus::strf("step%02u_%s", index, what)); }

 private:
  void expect_metadata(const char* key, const std::string& value) const {
    const std::string* found = file_->index().find_metadata(key);
    if (found == nullptr || *found != value) {
      zt::fatal(__FILE__, __LINE__,
                zethus::strf("the golden file's metadata '%s' is '%s', the tests need '%s'", key, found ? found->c_str() : "(absent)", value.c_str()));
    }
  }

  std::filesystem::path path_;
  std::optional<zethus::SafetensorsFile> file_;
};

// The pass's schedule as the golden holds it, and a check that it is the schedule this library ships.
inline std::vector<float> golden_schedule(const File& gold, const Case& c) {
  const std::vector<float> sigmas = gold.get("sigmas");
  const std::vector<float> library = library_schedule(c);
  ZT_REQUIRE_EQ(sigmas.size(), static_cast<std::size_t>(c.steps) + 1);
  ZT_REQUIRE_EQ(library.size(), static_cast<std::size_t>(c.steps) + 1);
  for (std::size_t i = 0; i < sigmas.size(); ++i) ZT_CHECK_EQ(sigmas[i], library[i]);
  return sigmas;
}

// The number of float32 values that differ between two tensors in any bit.
inline std::size_t elements_not_identical(const std::vector<float>& a, const std::vector<float>& b) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  std::size_t odd = 0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    if (std::memcmp(&a[k], &b[k], sizeof(float)) != 0) ++odd;
  }
  return odd;
}

// The tokens of each run of the golden's token scales, in order.
inline std::vector<std::uint32_t> run_rows_of(const std::vector<float>& token_scale, std::uint32_t tokens, std::uint32_t expected_runs) {
  const zethus::Result<std::vector<zethus::ltx25::TokenRun>> runs = zethus::ltx25::partition_token_scale(token_scale, tokens);
  ZT_REQUIRE_OK(runs);
  ZT_REQUIRE_EQ(runs.value().size(), static_cast<std::size_t>(expected_runs));
  std::vector<std::uint32_t> rows;
  for (const zethus::ltx25::TokenRun& run : runs.value()) rows.push_back(run.tokens);
  return rows;
}

// ------------------------------------------------------------------ the arithmetic: no transformer, no checkpoint

// The starting state, the token scales and the sampler's arithmetic against the engine's, on real-sized tensors: the engine's
// velocity and noise of every step go in, the engine's estimates and latents are compared on the way out.
inline void verify_arithmetic_given_the_engines_velocities(const Case& c) {
  const File gold(c);
  const zethus::ltx25::Layout layout{c.tokens(), kChannels};
  const std::vector<float> sigmas = golden_schedule(gold, c);
  const std::vector<float> latent_init = gold.get("latent_init"), clean = gold.get("clean"), mask = gold.get("mask"), noise_init = gold.get("noise_init"),
                           noise_scale = gold.get("noise_scale"), token_scale = gold.get("token_scale");
  ZT_REQUIRE_EQ(latent_init.size(), layout.size());
  ZT_REQUIRE_EQ(noise_scale.size(), std::size_t{1});
  std::printf("%s: %s\n", c.name, c.stage_two ? "stage two, Euler" : "stage one, ancestral Euler");

  // the starting state: noise * (mask * s) + clean * (1 - mask * s)
  std::vector<float> state(layout.size());
  ZT_REQUIRE_OK(zethus::ltx25::add_noise(layout, noise_init, clean, mask, noise_scale[0], state));
  {
    const golden::Distance d = golden::distance(state, latent_init);
    const std::size_t odd = elements_not_identical(state, latent_init);
    std::printf("  the noised start (noise scale %.6g): rel_l2 %.2e, %zu of %zu elements not identical\n", static_cast<double>(noise_scale[0]), d.rel_l2, odd,
                state.size());
    if (d.rel_l2 > kArithmeticRelL2) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s: the noised start is %.3e from the engine's (bound %.1e)", c.name, d.rel_l2, kArithmeticRelL2));
  }

  // the tokens' timestep scales: the engine's cached base timestep, from the mask and the pass's first sigma
  {
    const zethus::Result<std::vector<float>> scale = zethus::ltx25::token_scale_from_mask(mask, sigmas[0]);
    ZT_REQUIRE_OK(scale);
    const std::size_t odd = elements_not_identical(scale.value(), token_scale);
    std::printf("  token scales from the mask and the first sigma %.6g: %zu of %zu not identical to the engine's\n", static_cast<double>(sigmas[0]), odd,
                token_scale.size());
    if (odd != 0) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s: %zu token scales differ from the engine's base timestep", c.name, odd));
  }

  // the pass given the engine's velocities and noise
  zethus::ltx25::SamplerPass pass;
  pass.sigmas = sigmas;
  pass.rule = c.rule;
  zethus::ltx25::SamplerInputs inputs;
  inputs.layout = layout;
  inputs.latent = latent_init;
  inputs.mask = mask;
  inputs.clean = clean;
  std::vector<double> entering;  // the native latent entering each step against the engine's
  zethus::ltx25::SamplerCallbacks callbacks;
  callbacks.velocity = [&](const zethus::ltx25::StepInfo& info, std::span<const float> latent) -> zethus::Result<std::vector<float>> {
    entering.push_back(golden::distance(std::vector<float>(latent.begin(), latent.end()), gold.step(info.index, "latent")).rel_l2);
    return gold.step(info.index, "velocity");
  };
  if (c.rule == zethus::ltx25::StepRule::EulerAncestral) {
    callbacks.noise = [&](const zethus::ltx25::StepInfo& info, std::span<float> out) -> zethus::Status {
      const std::vector<float> draw = gold.step(info.index, "noise");
      std::memcpy(out.data(), draw.data(), out.size() * sizeof(float));
      return {};
    };
  }
  zethus::Result<zethus::ltx25::SamplerResult> run = zethus::ltx25::run_sampler(pass, inputs, callbacks, true);
  ZT_REQUIRE_OK(run);
  ZT_REQUIRE_EQ(run.value().trace.size(), static_cast<std::size_t>(c.steps));
  std::printf("  step  entering latent   denoised rel_l2   next rel_l2   elements not identical (denoised, next)\n");
  for (std::uint32_t i = 0; i < c.steps; ++i) {
    const std::vector<float> want_denoised = gold.step(i, "denoised"), want_next = gold.step(i, "next");
    const golden::Distance d = golden::distance(run.value().trace[i].denoised, want_denoised), n = golden::distance(run.value().trace[i].next, want_next);
    std::printf("  %4u  %.2e          %.2e          %.2e      %zu, %zu of %zu\n", i, entering[i], d.rel_l2, n.rel_l2,
                elements_not_identical(run.value().trace[i].denoised, want_denoised), elements_not_identical(run.value().trace[i].next, want_next),
                want_next.size());
    if (entering[i] > kArithmeticRelL2) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s step %u starts from a latent %.3e from the engine's", c.name, i, entering[i]));
    if (d.rel_l2 > kArithmeticRelL2) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s step %u: denoised estimate rel_l2 %.3e (bound %.1e)", c.name, i, d.rel_l2, kArithmeticRelL2));
    if (n.rel_l2 > kArithmeticRelL2) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s step %u: latent after the step rel_l2 %.3e (bound %.1e)", c.name, i, n.rel_l2, kArithmeticRelL2));
  }
}

// ----------------------------------------------------------------------- the masked forward, given the engine's inputs

// The forward the golden records (cond1, step 5): every block on its own, each given the ENGINE's stream (the one it produced after
// the block before), the engine's per-run modulation, the tables and the context, judged against the engine's output of that block;
// then the output head given the engine's last stream and its per-run embedded timestep. The strict float32 rule throughout.
inline void verify_forward_given_the_engines_inputs(zethus::host::Context& ctx, const Case& c, const zethus::ltx25::BlockOptions& options = {}) {
  ZT_REQUIRE(c.forward_step >= 0);
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const File gold(c);
  const std::uint32_t step = static_cast<std::uint32_t>(c.forward_step);
  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  const zethus::ltx25::ModelDims dims{};

  const std::vector<float> context = gold.get("context"), mod = gold.step(step, "mod"), prompt_mod = gold.step(step, "prompt_mod"), cos = gold.get("cos"),
                           sin = gold.get("sin"), t_emb = gold.step(step, "t_emb"), token_scale = gold.get("token_scale");
  const std::vector<std::uint32_t> run_rows = run_rows_of(token_scale, c.tokens(), c.runs);
  ZT_REQUIRE_EQ(mod.size(), static_cast<std::size_t>(c.runs) * 9 * dims.block.dim);
  ZT_REQUIRE_EQ(t_emb.size(), static_cast<std::size_t>(c.runs) * dims.block.dim);

  std::printf("%s: the forward of step %u block by block, each block given the engine's stream (f32), %u runs of tokens\n", c.name, step, c.runs);
  std::vector<float> x = gold.get("fwd_x0");
  double worst = 0.0;
  std::uint32_t worst_block = 0;
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    zethus::ltx25::CheckpointBlockSource source(checkpoint.value(), i);
    zethus::Result<zethus::ltx25::Ltx25Block> block = zethus::ltx25::Ltx25Block::create(ctx, dims.block, zethus::DType::F32, source, options);
    ZT_REQUIRE_OK(block);
    zethus::ltx25::BlockInputs inputs;
    inputs.tokens = c.tokens();
    inputs.context_tokens = golden::kContext;
    inputs.x = x;
    inputs.context = context;
    inputs.mod = mod;
    inputs.prompt_mod = prompt_mod;
    inputs.cos = cos;
    inputs.sin = sin;
    inputs.run_rows = run_rows;
    zethus::Result<zethus::ltx25::BlockResult> run = block.value().run(inputs, false);
    ZT_REQUIRE_OK(run);
    const std::string name = zethus::strf("x_block%02u", i);
    const std::vector<float> want = gold.get(name);
    if (want.size() != run.value().x.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("%s block %u has %zu values, the golden %zu", c.name, i, run.value().x.size(), want.size()));
      continue;
    }
    const golden::Distance d = golden::distance(run.value().x, want);
    const double bound_abs = golden::kF32MaxAbsOfPeak * d.peak;
    const bool ok = d.rel_l2 <= golden::kF32RelL2 && d.max_abs <= bound_abs;
    if (d.rel_l2 > worst) {
      worst = d.rel_l2;
      worst_block = i;
    }
    std::printf("  %-11s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e / %.3e %s\n", name.c_str(), d.rel_l2, d.max_abs, d.peak, golden::kF32RelL2, bound_abs,
                ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__,
                         zethus::strf("%s block %u given the engine's input: rel_l2 %.3e (bound %.3e), max_abs %.3e (bound %.3e)", c.name, i, d.rel_l2,
                                      golden::kF32RelL2, d.max_abs, bound_abs));
    }
    x = want;  // the next block is given the engine's own output
  }
  std::printf("  worst block %u, relative L2 error %.3e\n", worst_block, worst);

  // the head, given the engine's last stream and its per-run embedded timestep
  zethus::ltx25::CheckpointModelSource model_source(checkpoint.value());
  zethus::Result<zethus::ltx25::Ltx25Model> model = zethus::ltx25::Ltx25Model::create(ctx, dims, zethus::DType::F32, model_source, options);
  ZT_REQUIRE_OK(model);
  zethus::Result<zethus::ltx25::HeadResult> head = model.value().output_head(gold.get(zethus::strf("x_block%02u", kLayers - 1)), t_emb, c.tokens(), run_rows);
  ZT_REQUIRE_OK(head);
  std::printf("%s: the output head given the engine's stream and per-run embedded timestep (f32)\n", c.name);
  const auto judge = [&](const char* label, const std::vector<float>& got, const std::vector<float>& want) {
    if (want.size() != got.size()) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("%s head stage %s has %zu values, the golden %zu", c.name, label, got.size(), want.size()));
      return;
    }
    const golden::Distance d = golden::distance(got, want);
    const double bound_abs = golden::kF32MaxAbsOfPeak * d.peak;
    const bool ok = d.rel_l2 <= golden::kF32RelL2 && d.max_abs <= bound_abs;
    std::printf("  %-11s rel_l2 %.3e  max_abs %.3e  peak %.3e  bound %.3e / %.3e %s\n", label, d.rel_l2, d.max_abs, d.peak, golden::kF32RelL2, bound_abs,
                ok ? "ok" : "FAIL");
    if (!ok) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("%s head stage %s given the engine's stream: rel_l2 %.3e, max_abs %.3e (bound %.3e)", c.name, label,
                                                          d.rel_l2, d.max_abs, bound_abs));
    }
  };
  judge("out_shift", head.value().shift, gold.get("fwd_out_shift"));
  judge("out_scale", head.value().scale, gold.get("fwd_out_scale"));
  judge("out_norm", head.value().normed, gold.get("fwd_out_norm"));
  judge("velocity", head.value().velocity, gold.step(step, "velocity"));
}

// -------------------------------------------------------------------------------------------------- around the transformer

// Runs the first `steps` steps of the case's pass (all of them when 0) around the real transformer, fed as `feed` says, and judges
// every step as described at the top of this file.
inline Report verify_chain(zethus::host::Context& ctx, const Case& c, zethus::DType activation, golden::Mode mode, Feed feed, std::uint32_t steps,
                           const zethus::ltx25::BlockOptions& options = {}) {
  const std::filesystem::path checkpoint_path = need_checkpoint();
  const File gold(c);
  const std::uint32_t count = steps == 0 ? c.steps : std::min(steps, c.steps);
  const zethus::json::Value summary = load_summary();
  const zethus::json::Value& record = case_record(summary, c);
  const std::vector<double> latent_noise = engine_noise(record, "latent_after_step"), velocity_noise = engine_noise(record, "velocity"),
                            denoised_noise = engine_noise(record, "denoised");
  ZT_REQUIRE_EQ(latent_noise.size(), static_cast<std::size_t>(c.steps));
  ZT_REQUIRE_EQ(velocity_noise.size(), static_cast<std::size_t>(c.steps));
  ZT_REQUIRE_EQ(denoised_noise.size(), static_cast<std::size_t>(c.steps));
  const std::vector<double> growth = golden::sampler::chain_growth(latent_noise);

  zethus::Result<zethus::SafetensorsFile> checkpoint = zethus::SafetensorsFile::open(checkpoint_path);
  ZT_REQUIRE_OK(checkpoint);
  zethus::ltx25::CheckpointModelSource source(checkpoint.value());
  const zethus::ltx25::ModelDims dims{};  // the 22B model's video stream

  Report report;
  const auto t0 = std::chrono::steady_clock::now();
  zethus::Result<zethus::ltx25::Ltx25Model> model = zethus::ltx25::Ltx25Model::create(ctx, dims, activation, source, options);
  ZT_REQUIRE_OK(model);
  report.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const std::vector<float> sigmas = golden_schedule(gold, c);
  const std::vector<float> latent_init = gold.get("latent_init"), context = gold.get("context"), positions = gold.get("positions"), mask = gold.get("mask"),
                           clean = gold.get("clean"), token_scale = gold.get("token_scale");
  const zethus::ltx25::Layout layout{c.tokens(), kChannels};
  const bool ancestral = c.rule == zethus::ltx25::StepRule::EulerAncestral;
  const char* label = mode == golden::Mode::F32 ? "f32" : "bf16";
  const char* feed_label = feed == Feed::FreeRunning ? "free-running" : "teacher-forced";

  // the conditioning stages and the projected input are kept as the steps go by (float32 chains only: a bfloat16 chain asks the
  // model for no stages)
  std::uint32_t current = 0;  // the step being run (a teacher-forced step is a pass of one step, whose own index is 0)
  std::vector<std::map<std::string, std::vector<float>>> kept(count);
  zethus::ltx25::ModelStepContext step_context{c.tokens(), golden::kContext, positions, context, mode == golden::Mode::F32, token_scale};
  const auto global_step = [&](const zethus::ltx25::StepInfo& info) { return feed == Feed::FreeRunning ? info.index : current; };
  zethus::ltx25::ModelObserver observer;
  if (mode == golden::Mode::F32) {
    observer = [&](const zethus::ltx25::StepInfo& info, const zethus::ltx25::ModelResult& result) {
      const std::uint32_t at = global_step(info);
      for (const char* name : golden::sampler::kConditioningStages) kept[at][name] = golden::sampler::stage_of(result, name);
      kept[at]["x0"] = golden::sampler::stage_of(result, "x0");
    };
  }
  zethus::ltx25::SamplerCallbacks callbacks;
  callbacks.velocity = zethus::ltx25::model_velocity(model.value(), step_context, observer);
  if (ancestral) {
    callbacks.noise = [&](const zethus::ltx25::StepInfo& info, std::span<float> out) -> zethus::Status {
      const std::vector<float> draw = gold.step(global_step(info), "noise");
      std::memcpy(out.data(), draw.data(), out.size() * sizeof(float));
      return {};
    };
  }
  callbacks.progress = [&](const zethus::ltx25::StepInfo& info, double seconds, double model_seconds) {
    std::printf("  [step %u of %u done in %.1fs (transformer %.1fs)]\n", global_step(info) + 1, count, seconds, model_seconds);
    std::fflush(stdout);
  };

  std::printf("%s: sampler around the transformer (%s activations, %s), %u of %u steps, %u tokens in %u run(s)\n", c.name, label, feed_label, count, c.steps,
              c.tokens(), c.runs);
  std::vector<zethus::ltx25::StepTrace> traces;
  const auto run_started = std::chrono::steady_clock::now();
  const auto make_inputs = [&](std::span<const float> latent) {
    zethus::ltx25::SamplerInputs inputs;
    inputs.layout = layout;
    inputs.latent = latent;
    inputs.mask = mask;
    inputs.clean = clean;
    return inputs;
  };
  if (feed == Feed::FreeRunning) {
    zethus::ltx25::SamplerPass pass;
    pass.sigmas = std::span<const float>(sigmas).first(count + 1);
    pass.rule = c.rule;
    zethus::Result<zethus::ltx25::SamplerResult> run = zethus::ltx25::run_sampler(pass, make_inputs(latent_init), callbacks, true);
    ZT_REQUIRE_OK(run);
    traces = std::move(run.value().trace);
  } else {
    for (current = 0; current < count; ++current) {
      zethus::ltx25::SamplerPass pass;
      pass.sigmas = std::span<const float>(sigmas).subspan(current, 2);
      pass.rule = c.rule;
      const std::vector<float> entering = gold.step(current, "latent");
      zethus::Result<zethus::ltx25::SamplerResult> run = zethus::ltx25::run_sampler(pass, make_inputs(entering), callbacks, true);
      ZT_REQUIRE_OK(run);
      traces.push_back(std::move(run.value().trace[0]));
    }
  }
  report.run_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_started).count();
  ZT_REQUIRE_EQ(traces.size(), static_cast<std::size_t>(count));
  for (const zethus::ltx25::StepTrace& t : traces) report.model_seconds += t.velocity_seconds;

  std::printf("  head load %.2fs, %u steps %.2fs (transformer %.2fs)\n", report.load_seconds, count, report.run_seconds, report.model_seconds);
  std::printf("  step  sigma -> next           velocity rel_l2 / bound    denoised rel_l2 / bound    latent rel_l2 / bound     latent max_abs / peak\n");
  for (std::uint32_t i = 0; i < count; ++i) {
    StepReport s;
    s.model_seconds = traces[i].velocity_seconds;
    s.step_seconds = traces[i].seconds;
    const golden::Distance v = golden::distance(traces[i].velocity, gold.step(i, "velocity"));
    const golden::Distance d = golden::distance(traces[i].denoised, gold.step(i, "denoised"));
    const golden::Distance n = golden::distance(traces[i].next, gold.step(i, "next"));
    const golden::sampler::Bounds bound = golden::sampler::bounds_for(mode, feed, i, growth, velocity_noise, denoised_noise, latent_noise);
    s.velocity = v.rel_l2;
    s.velocity_bound = bound.velocity;
    s.denoised = d.rel_l2;
    s.denoised_bound = bound.denoised;
    s.latent = n.rel_l2;
    s.latent_bound = bound.latent;
    s.latent_max_abs = n.max_abs;
    s.latent_peak = n.peak;

    if (mode == golden::Mode::F32) {
      // the strict rule for what does not depend on the chain
      for (const char* name : golden::sampler::kConditioningStages) {
        const std::vector<float> want = gold.step(i, name);
        const std::vector<float>& got = kept[i][name];
        if (got.size() != want.size()) {
          zt::record_failure(__FILE__, __LINE__, zethus::strf("%s step %u stage %s has %zu values, the golden %zu", c.name, i, name, got.size(), want.size()));
          continue;
        }
        const golden::Distance cd = golden::distance(got, want);
        s.conditioning_worst = std::max(s.conditioning_worst, cd.rel_l2);
        if (cd.rel_l2 > golden::kF32RelL2 || cd.max_abs > golden::kF32MaxAbsOfPeak * cd.peak) {
          zt::record_failure(__FILE__, __LINE__,
                             zethus::strf("%s step %u stage %s: rel_l2 %.3e (bound %.1e), max_abs %.3e (bound %.3e)", c.name, i, name, cd.rel_l2,
                                          golden::kF32RelL2, cd.max_abs, golden::kF32MaxAbsOfPeak * cd.peak));
        }
      }
      if (feed == Feed::TeacherForced || i == 0) {
        const golden::Distance x = golden::distance(kept[i]["x0"], gold.step(i, "x0"));
        s.x0 = x.rel_l2;
        if (x.rel_l2 > golden::kF32RelL2 || x.max_abs > golden::kF32MaxAbsOfPeak * x.peak) {
          zt::record_failure(__FILE__, __LINE__, zethus::strf("%s step %u stage x0: rel_l2 %.3e (bound %.1e), max_abs %.3e", c.name, i, x.rel_l2, golden::kF32RelL2, x.max_abs));
        }
      }
    }
    const bool velocity_ok = s.velocity <= s.velocity_bound, denoised_ok = s.denoised <= s.denoised_bound, latent_ok = s.latent <= s.latent_bound;
    report.worst_velocity = std::max(report.worst_velocity, s.velocity);
    report.worst_latent = std::max(report.worst_latent, s.latent);
    std::printf("  %4u  %.6f -> %.6f   %.3e / %.3e %-4s   %.3e / %.3e %-4s   %.3e / %.3e %-4s   %.3e / %.3e", i, sigmas[i], sigmas[i + 1], s.velocity,
                s.velocity_bound, velocity_ok ? "ok" : "FAIL", s.denoised, s.denoised_bound, denoised_ok ? "ok" : "FAIL", s.latent, s.latent_bound,
                latent_ok ? "ok" : "FAIL", s.latent_max_abs, s.latent_peak);
    if (mode == golden::Mode::F32) {
      std::printf("   conditioning worst %.2e", s.conditioning_worst);
      if (s.x0 >= 0.0) std::printf(", x0 %.2e", s.x0);
    }
    std::printf("\n");
    if (!velocity_ok) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s %s step %u: velocity rel_l2 %.3e (bound %.3e)", c.name, label, feed_label, i, s.velocity, s.velocity_bound));
    if (!denoised_ok) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s %s step %u: denoised estimate rel_l2 %.3e (bound %.3e)", c.name, label, feed_label, i, s.denoised, s.denoised_bound));
    if (!latent_ok) zt::record_failure(__FILE__, __LINE__, zethus::strf("%s %s %s step %u: latent after the step rel_l2 %.3e (bound %.3e)", c.name, label, feed_label, i, s.latent, s.latent_bound));
    report.steps.push_back(s);
  }
  report.final_rel_l2 = report.steps.back().latent;
  std::printf("  worst velocity %.3e, worst latent %.3e, after the last step run %.3e\n", report.worst_velocity, report.worst_latent, report.final_rel_l2);

  // what the engine's own bfloat16 chain did, for the record: the native latents against the engine's bfloat16 latents
  if (mode == golden::Mode::Bf16 && feed == Feed::FreeRunning && gold.has("bf16_step00_next")) {
    std::printf("  against the engine's own bfloat16 chain (information only): latent rel_l2");
    for (std::uint32_t i = 0; i < count; ++i) std::printf(" %.2e", golden::distance(traces[i].next, gold.get(zethus::strf("bf16_step%02u_next", i))).rel_l2);
    std::printf("\n");
  }
  return report;
}

}  // namespace golden::pass
