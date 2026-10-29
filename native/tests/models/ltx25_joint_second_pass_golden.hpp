// What the SECOND pass of the LTX 2.5 distilled route adds to the joint harness (ltx25_joint_pass_golden.hpp has the rules and the
// machinery; this file only says which pass this is and checks what is particular to it).
//
// What the pass is: stage two of the route as the engine runs it for an audio plus video job, after the stage-one chain
// (native/tools/ltx_joint_pass_golden.py writes the golden file under Temp/golden/ from the stage-one golden; it is never committed,
// its summary is). Both streams do not start from pure noise: the stage-one result of each is noised by the first sigma of the second
// schedule through ONE noiser (the video state first, then the audio state), and refined along the 22B class's three stage-two
// sigmas by the PLAIN Euler rule, which draws no noise. The video stream runs on a larger grid (8 x 4 x 8, 256 latent tokens) than
// in stage one (8 x 2 x 4, 64): its start is the stage-one video latent enlarged 2x in height and width by nearest neighbour, a
// LABELLED SYNTHETIC input standing for the spatial upsampler's output (that network is not part of the native core yet; the tokens
// and the noising are what the transformer and the sampler see). The audio stream keeps its 67 tokens and starts from the stage-one
// audio latent as it is. There is no conditioning, so every mask is one; the same sigma goes to both streams of a step.
//
// The views and the rules are the chain's (ltx25_joint_pass_golden.hpp), applied to this pass's own golden and its own engine
// figures (the summary's "pass" section): the arithmetic given the engine's velocities, teacher-forced and free-running float32 steps,
// the bfloat16 pass. What the second pass adds is one check that needs no transformer and no checkpoint:
//
//   the starting states    add_noise on the engine's recorded noise draws, the stage-one results and the first sigma forms the
//                          engine's starting state of each stream, to the bit up to the compiler's freedom (relative L2 <= 1e-6);
//                          the number of elements that differ is reported
//
// Rules declared before any native number of this pass was looked at: the chain's, unchanged (the bounds are functions of the engine's
// own bfloat16-vs-float32 distances, which the golden's summary holds for this pass; none was tuned afterwards).
#pragma once

#include "ltx25_joint_pass_golden.hpp"

namespace golden::joint_pass {

// Stage two of an audio plus video job: 3 plain Euler steps from the noised stage-one results, a 8 x 4 x 8 video grid and 67 audio tokens.
inline Spec second_pass() {
  Spec s;
  s.what = "second pass";
  s.steps = 3;
  s.video_tokens = 256;
  s.audio_tokens = 67;
  s.context_tokens = 32;
  s.schedule = zethus::ltx25::kStage2Sigmas;
  s.rule = zethus::ltx25::StepRule::Euler;
  s.schema = "zethus.native.ltx_joint_pass_golden/1";
  s.full_name = "ltx25_joint_pass_stage2_v256_a67_s32";
  s.tool = "native/tools/ltx_joint_pass_golden.py --bf16";
  s.summary_file = "ltx25_joint_pass_golden.json";
  s.summary_section = "pass";
  s.layers_env = "ZETHUS_JOINT_PASS_LAYERS";
  s.summary_env = "ZETHUS_JOINT_PASS_SUMMARY";
  return s;
}

// The number of float32 values that differ between two tensors in any bit.
inline std::size_t elements_not_identical(const std::vector<float>& a, const std::vector<float>& b) {
  ZT_REQUIRE_EQ(a.size(), b.size());
  std::size_t odd = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++odd;
  }
  return odd;
}

// The engine's starting state of each stream from its recorded noise draw, the stage-one result and the noise scale: no transformer,
// no checkpoint.
inline void verify_starting_states(const Spec& spec) {
  const File gold(spec);
  const std::array<zethus::ltx25::Layout, 2> layout = layouts(spec);
  const std::vector<float> noise_scale = gold.get("noise_scale");
  ZT_REQUIRE_EQ(noise_scale.size(), std::size_t{1});
  ZT_CHECK_EQ(noise_scale[0], spec.schedule[0]);  // the pass is noised by its own first sigma
  std::printf("joint %s: the starting states, noise * s + clean * (1 - s) with s = %.6g\n", spec.what, static_cast<double>(noise_scale[0]));
  for (std::size_t k = 0; k < 2; ++k) {
    const std::string tag = kTags[k];
    const std::vector<float> clean = gold.get(tag + "_clean"), noise = gold.get(tag + "_noise_init"), want = gold.get(tag + "_latent_init");
    ZT_REQUIRE_EQ(clean.size(), layout[k].size());
    ZT_REQUIRE_EQ(noise.size(), layout[k].size());
    ZT_REQUIRE_EQ(want.size(), layout[k].size());
    std::vector<float> state(layout[k].size());
    ZT_REQUIRE_OK(zethus::ltx25::add_noise(layout[k], noise, clean, {}, noise_scale[0], state));
    const golden::Distance d = golden::distance(state, want);
    const std::size_t odd = elements_not_identical(state, want);
    std::printf("  %-6s rel_l2 %.2e, %zu of %zu elements not identical\n", kNames[k], d.rel_l2, odd, state.size());
    if (d.rel_l2 > golden::sampler::kArithmeticRelL2) {
      zt::record_failure(__FILE__, __LINE__, zethus::strf("the %s starting state is %.3e from the engine's (bound %.1e)", kNames[k], d.rel_l2, golden::sampler::kArithmeticRelL2));
    }
  }
}

}  // namespace golden::joint_pass
