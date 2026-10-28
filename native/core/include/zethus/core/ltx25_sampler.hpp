// The distilled sampler of LTX 2.5: the sigma schedules, the conversion of the transformer's velocity into a denoised estimate,
// the two update rules, the noise that starts a pass, and the loop that runs a pass. It is what the engine does between two
// transformer calls (euler_denoising_loop with its step rules, noiser, to_denoised and post_process_latent), in float32 on the
// host, in the order the engine does it and with the same float32 operations, so that for the same inputs it forms the same
// numbers.
//
// What a pass is (the engine's ltx_pipelines/distilled.py, video stream only, no guidance: one transformer call per step):
//
//   state    x_0 = noise * (mask * s) + clean * (1 - mask * s)        s is the noise scale: 1.0 for stage one (clean is zero),
//                                                                      the pass's first sigma for stage two (clean is the
//                                                                      upsampled latent)
//   step i   v      = transformer(x_i, sigma_i)                       the caller's: the velocity
//            d      = x_i - v * (mask * sigma_i)                      the X0 model's to_denoised, float32; each token's
//                                                                      timestep is its mask times sigma
//            d      = d * mask + clean * (1 - mask)                   post_process_latent: tokens whose mask is below one
//                                                                      are pulled back to the clean latent; with a mask of
//                                                                      ones it is the identity and the arguments may be omitted
//            x_i+1  = rule(x_i, d, sigma_i, sigma_i+1, noise_i)       Euler: x + ((x - d) / sigma) * (sigma_next - sigma)
//                                                                      ancestral Euler (eta, s_noise): see ancestral_coefficients;
//                                                                      the same blend with the clean latent follows it
//
// Stage one of the LTX 2.5 route is 8 ancestral steps over kStage1Sigmas; stage two is 3 Euler steps over kStage2Sigmas (the 22B
// class) or kStage2SigmasCompact. The ancestral rule needs one noise tensor per step; the engine draws them from one generator
// seeded seed + 10000, in step order, one draw for every step including the last (which does not read it); in a joint
// audio/video run the same generator also draws the audio tensor after each video one. Where the noise comes from is the
// caller's: this file takes it through NoiseFn and does not reproduce a generator.
//
// Layout: a latent is [tokens, channels] float32, row-major; a mask is [tokens]. Errors come back as Result and Status; nothing
// here throws on its own (an allocation failure still raises std::bad_alloc), allocates behind the caller's back (outputs are
// caller-provided spans, except the loop's results) or reads the transformer: the velocity comes through VelocityFn, and
// model_velocity() below makes one from an Ltx25Model.
//
// Failures are reported, not smoothed over: a schedule that is not descending, a velocity or a result with a non-finite value,
// an ancestral step whose sigma_down reaches one, a cancelled pass.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "zethus/core/ltx25_model.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// The engine's schedules (ltx_pipelines/utils/constants.py), as the pipeline forms them: torch.Tensor(list), float32.
inline constexpr std::array<float, 9> kStage1Sigmas{1.0F, 0.99375F, 0.9875F, 0.98125F, 0.975F, 0.909375F, 0.725F, 0.421875F, 0.0F};
// DISTILLED_8_STEPS_STAGE_2_SIGMA_VALUES, used for the 22B class. The 0.4219 is the engine's own value, not 0.421875.
inline constexpr std::array<float, 4> kStage2Sigmas{0.85F, 0.725F, 0.4219F, 0.0F};
// STAGE_2_DISTILLED_SIGMA_VALUES.
inline constexpr std::array<float, 4> kStage2SigmasCompact{0.909375F, 0.725F, 0.421875F, 0.0F};

enum class StepRule : std::uint8_t {
  Euler,           // EulerDiffusionStep
  EulerAncestral,  // EulerAncestralDiffusionStep, the LTX 2.5 route's stage one
};

struct AncestralParams {
  float eta{1.0F};      // 0 makes the rule the deterministic x0-form Euler step; negative values are rejected
  float s_noise{1.0F};  // the noise draw's scale
};

// A latent's shape.
struct Layout {
  std::uint32_t tokens{0};
  std::uint32_t channels{0};
  std::size_t size() const noexcept { return static_cast<std::size_t>(tokens) * channels; }
};

// ------------------------------------------------------------------------------------------------ the arithmetic
// out = noise * (mask * noise_scale) + clean * (1 - mask * noise_scale), per token. `mask` is empty for all ones; `clean` is
// empty for a zero latent (stage one); a mask that is not empty needs `clean`.
Status add_noise(const Layout& layout, std::span<const float> noise, std::span<const float> clean, std::span<const float> mask,
                 float noise_scale, std::span<float> out);

// out = d * mask + clean * (1 - mask) with d = latent - velocity * (mask * sigma), per token. `mask` empty: d = latent - velocity
// * sigma and no blend (`clean` is then not read). `out` may be `latent` or `velocity`. Needs sigma > 0.
Status denoised_from_velocity(const Layout& layout, std::span<const float> latent, std::span<const float> velocity, float sigma,
                              std::span<const float> mask, std::span<const float> clean, std::span<float> out);

// EulerDiffusionStep: out = latent + ((latent - denoised) / sigma) * (sigma_next - sigma). Needs sigma > 0. It does not treat
// sigma_next == 0 specially (the engine's does not): the last step lands near the denoised estimate, not on it. `out` may alias.
Status euler_step(const Layout& layout, std::span<const float> latent, std::span<const float> denoised, float sigma, float sigma_next,
                  std::span<float> out);

// The scalars of one ancestral step, formed in float32 in the engine's order:
//   downstep = 1 + (sigma_next / sigma - 1) * eta;  sigma_down = sigma_next * downstep;  down_ratio = sigma_down / sigma
//   keep = 1 - down_ratio
//   eta > 0:  alpha_next = 1 - sigma_next;  alpha_down = 1 - sigma_down;  rescale = alpha_next / alpha_down
//             renoise = sqrt(max(sigma_next^2 - sigma_down^2 * alpha_next^2 / alpha_down^2, 0))
struct AncestralCoefficients {
  bool final_step{false};  // sigma_next == 0: the step returns the denoised estimate
  float down_ratio{0.0F};  // weight of the latent
  float keep{0.0F};        // weight of the denoised estimate
  float rescale{1.0F};     // multiplies the mixed latent (1 when eta is 0)
  float renoise{0.0F};     // weight of the noise draw (0 when eta is 0)
};
Result<AncestralCoefficients> ancestral_coefficients(float sigma, float sigma_next, const AncestralParams& params);

// EulerAncestralDiffusionStep followed by the loop's blend with the clean latent (post_process_latent):
//   x = down_ratio * latent + keep * denoised;  x = rescale * x + (noise * s_noise) * renoise;  x = x * mask + clean * (1 - mask)
// or x = denoised for the last step (the blend still applies). `noise` may be empty when eta is 0 or the step is the last;
// `mask` empty skips the blend. `out` may alias `latent` or `denoised`.
Status ancestral_step(const Layout& layout, std::span<const float> latent, std::span<const float> denoised, std::span<const float> noise,
                      float sigma, float sigma_next, const AncestralParams& params, std::span<const float> mask,
                      std::span<const float> clean, std::span<float> out);

// ------------------------------------------------------------------------------------------------------ the loop
struct StepInfo {
  std::uint32_t index{0};    // 0-based
  std::uint32_t steps{0};
  float sigma{0.0F};
  float sigma_next{0.0F};
};

struct SamplerPass {
  std::span<const float> sigmas;  // steps + 1 values; every one but the last above zero; the last is 0 for a pass that ends clean
  StepRule rule{StepRule::EulerAncestral};
  AncestralParams ancestral{};
};

struct SamplerInputs {
  Layout layout;
  std::span<const float> latent;  // the state entering step 0, [tokens, channels] (see add_noise)
  std::span<const float> mask;    // [tokens], or empty for all ones
  std::span<const float> clean;   // [tokens, channels]; needed with a mask
};

// The transformer: the velocity for `latent` at info.sigma, [tokens, channels].
using VelocityFn = std::function<Result<std::vector<float>>(const StepInfo& info, std::span<const float> latent)>;
// The ancestral rule's noise draw of a step, written into `out` ([tokens, channels]).
using NoiseFn = std::function<Status(const StepInfo& info, std::span<float> out)>;
// Asked before every step; true stops the pass with Errc::Cancelled.
using CancelFn = std::function<bool(const StepInfo& info)>;
// Told after every step with the step's wall time and the share spent in the velocity call.
using ProgressFn = std::function<void(const StepInfo& info, double seconds, double velocity_seconds)>;

struct SamplerCallbacks {
  VelocityFn velocity;  // required
  NoiseFn noise;        // required for the ancestral rule with eta > 0
  CancelFn cancel;      // optional
  ProgressFn progress;  // optional
};

struct StepTrace {
  std::vector<float> velocity;
  std::vector<float> denoised;  // after the blend: what the rule received
  std::vector<float> next;      // the state after the step
  double seconds{0.0};
  double velocity_seconds{0.0};
};

struct SamplerResult {
  std::vector<float> latent;      // the state after the last step
  std::vector<StepTrace> trace;   // one per step when asked, else empty
  double seconds{0.0};
  double velocity_seconds{0.0};
};

Result<SamplerResult> run_sampler(const SamplerPass& pass, const SamplerInputs& inputs, const SamplerCallbacks& callbacks,
                                  bool capture_trace = false);

// ----------------------------------------------------------------------------------------- the transformer as the velocity
// What a step's transformer call sees besides the latent and sigma: the pass's positions ([rope_axes, tokens, 2]: 3 axes for the
// video stream, 1 for the audio stream) and text context, and for a pass with held tokens each token's share of sigma. The spans
// must outlive the function.
struct ModelStepContext {
  std::uint32_t tokens{0};
  std::uint32_t context_tokens{0};
  std::span<const float> positions;
  std::span<const float> context;
  bool capture_stages{false};  // ask the model for its intermediate tensors on every call
  // [tokens], or empty for every token at sigma: the base timestep of the engine's pass, see token_scale_from_mask. It is the same
  // on every step (the engine forms it once per pass), and is what ModelInputs::token_scale takes.
  std::span<const float> token_scale;
};

// The timestep scale of each token of a pass with a denoise mask, formed the way the engine forms it: the timestep a token takes
// at the pass's first sigma, mask * first_sigma, divided by that sigma, float32, once for the pass. (The engine's preprocessor
// caches this "base timestep" on the first call of a pass and multiplies it by the step's sigma on every call, so the first sigma
// is the one that enters; for a mask of 0 or 1 the result is the mask itself whatever the sigma is, and a fractional mask can
// come back one rounding off when the first sigma is not 1: ltx25_sampler_test compares the result with the engine's own cached
// base timestep for eight masks at each first sigma of the routes, bit for bit, one of which is such a case.) The engine's
// timestep plan reads one mask value per latent frame (its first token's) when the mask is constant within every frame, and
// each token's own otherwise; the mask here is per token, and for masks constant within their frames the two agree. Needs
// first_sigma finite and above zero.
Result<std::vector<float>> token_scale_from_mask(std::span<const float> mask, float first_sigma);

// Called after every model call with the step and the model's result (stages included when asked).
using ModelObserver = std::function<void(const StepInfo& info, const ModelResult& result)>;

// A VelocityFn that runs `model` (one forward per step: sigma is multiplied by the model's timestep scale inside). The model
// must outlive the function and must not be used by anything else while the function is in use.
VelocityFn model_velocity(Ltx25Model& model, const ModelStepContext& context, ModelObserver observer = {});

}  // namespace zethus::ltx25
