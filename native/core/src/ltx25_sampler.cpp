#include "zethus/core/ltx25_sampler.hpp"

#include <chrono>
#include <cmath>
#include <utility>

#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {

namespace {

// Every operation below is a float32 operation on float32 values, one rounding each, in the order the engine's tensor code
// performs them (each tensor operation rounds to float32, there is no fused multiply-add, no reassociation, no reciprocal in
// place of a division). That is what makes the results comparable to the engine's to the last bit rather than to a tolerance.

bool all_finite(std::span<const float> values) noexcept {
  for (const float v : values) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

float mask_of(std::span<const float> mask, std::uint32_t token) noexcept { return mask.empty() ? 1.0F : mask[token]; }

Status check_layout(const char* who, const Layout& layout) {
  if (layout.tokens == 0 || layout.channels == 0) {
    return make_error(Errc::InvalidArgument, strf("%s: the latent has %u tokens of %u channels; both must be above zero", who, layout.tokens, layout.channels));
  }
  return {};
}

Status check_span(const char* who, const char* what, std::size_t got, std::size_t want) {
  if (got != want) return make_error(Errc::InvalidArgument, strf("%s: %s holds %zu values, expected %zu", who, what, got, want));
  return {};
}

// A mask is empty (all ones) or [tokens]; one that is not empty needs the clean latent to blend with.
Status check_mask(const char* who, const Layout& layout, std::span<const float> mask, std::span<const float> clean) {
  if (mask.empty()) return {};
  if (Status s = check_span(who, "the mask", mask.size(), layout.tokens); !s.ok()) return s;
  if (clean.empty()) return make_error(Errc::InvalidArgument, strf("%s: a mask needs the clean latent to blend with", who));
  if (!all_finite(mask)) return make_error(Errc::InvalidArgument, strf("%s: the mask holds a non-finite value", who));
  return check_span(who, "the clean latent", clean.size(), layout.size());
}

}  // namespace

Status add_noise(const Layout& layout, std::span<const float> noise, std::span<const float> clean, std::span<const float> mask,
                 float noise_scale, std::span<float> out) {
  constexpr const char* kWho = "sampler noise";
  if (Status s = check_layout(kWho, layout); !s.ok()) return s;
  const std::size_t size = layout.size();
  if (Status s = check_span(kWho, "the noise", noise.size(), size); !s.ok()) return s;
  if (Status s = check_span(kWho, "the output", out.size(), size); !s.ok()) return s;
  if (!clean.empty()) {
    if (Status s = check_span(kWho, "the clean latent", clean.size(), size); !s.ok()) return s;
  }
  if (Status s = check_mask(kWho, layout, mask, clean); !s.ok()) return s;
  if (!std::isfinite(noise_scale)) return make_error(Errc::InvalidArgument, strf("%s: the noise scale must be finite", kWho));

  for (std::uint32_t t = 0; t < layout.tokens; ++t) {
    const float scaled = mask_of(mask, t) * noise_scale;  // the noiser's scaled_mask
    const float keep = 1.0F - scaled;
    const std::size_t row = static_cast<std::size_t>(t) * layout.channels;
    for (std::uint32_t c = 0; c < layout.channels; ++c) {
      const float base = clean.empty() ? 0.0F : clean[row + c];
      const float noised = noise[row + c] * scaled;
      const float kept = base * keep;
      out[row + c] = noised + kept;
    }
  }
  return {};
}

Status denoised_from_velocity(const Layout& layout, std::span<const float> latent, std::span<const float> velocity, float sigma,
                              std::span<const float> mask, std::span<const float> clean, std::span<float> out) {
  constexpr const char* kWho = "sampler denoise";
  if (Status s = check_layout(kWho, layout); !s.ok()) return s;
  const std::size_t size = layout.size();
  if (Status s = check_span(kWho, "the latent", latent.size(), size); !s.ok()) return s;
  if (Status s = check_span(kWho, "the velocity", velocity.size(), size); !s.ok()) return s;
  if (Status s = check_span(kWho, "the output", out.size(), size); !s.ok()) return s;
  if (Status s = check_mask(kWho, layout, mask, clean); !s.ok()) return s;
  if (!(sigma > 0.0F) || !std::isfinite(sigma)) return make_error(Errc::InvalidArgument, strf("%s: sigma must be finite and above zero (got %g)", kWho, static_cast<double>(sigma)));

  const bool blend = !mask.empty();
  for (std::uint32_t t = 0; t < layout.tokens; ++t) {
    const float m = mask_of(mask, t);
    const float timestep = m * sigma;  // timesteps_from_mask
    const float keep = 1.0F - m;
    const std::size_t row = static_cast<std::size_t>(t) * layout.channels;
    for (std::uint32_t c = 0; c < layout.channels; ++c) {
      const float moved = velocity[row + c] * timestep;
      float d = latent[row + c] - moved;  // to_denoised
      if (blend) {
        const float own = d * m;
        const float held = clean[row + c] * keep;
        d = own + held;  // post_process_latent
      }
      out[row + c] = d;
    }
  }
  return {};
}

Status euler_step(const Layout& layout, std::span<const float> latent, std::span<const float> denoised, float sigma, float sigma_next,
                  std::span<float> out) {
  constexpr const char* kWho = "sampler Euler step";
  if (Status s = check_layout(kWho, layout); !s.ok()) return s;
  const std::size_t size = layout.size();
  if (Status s = check_span(kWho, "the latent", latent.size(), size); !s.ok()) return s;
  if (Status s = check_span(kWho, "the denoised estimate", denoised.size(), size); !s.ok()) return s;
  if (Status s = check_span(kWho, "the output", out.size(), size); !s.ok()) return s;
  if (!(sigma > 0.0F) || !std::isfinite(sigma)) return make_error(Errc::InvalidArgument, strf("%s: sigma must be finite and above zero (got %g)", kWho, static_cast<double>(sigma)));
  if (!std::isfinite(sigma_next)) return make_error(Errc::InvalidArgument, strf("%s: the next sigma must be finite", kWho));

  const float dt = sigma_next - sigma;
  for (std::size_t i = 0; i < size; ++i) {
    const float difference = latent[i] - denoised[i];
    const float velocity = difference / sigma;  // to_velocity
    const float moved = velocity * dt;
    out[i] = latent[i] + moved;
  }
  return {};
}

Result<AncestralCoefficients> ancestral_coefficients(float sigma, float sigma_next, const AncestralParams& params) {
  constexpr const char* kWho = "sampler ancestral step";
  if (!(sigma > 0.0F) || !std::isfinite(sigma)) return make_error(Errc::InvalidArgument, strf("%s: sigma must be finite and above zero (got %g)", kWho, static_cast<double>(sigma)));
  if (!(sigma_next >= 0.0F) || !std::isfinite(sigma_next)) {
    return make_error(Errc::InvalidArgument, strf("%s: the next sigma must be finite and not below zero (got %g)", kWho, static_cast<double>(sigma_next)));
  }
  if (!(params.eta >= 0.0F) || !std::isfinite(params.eta)) {
    return make_error(Errc::InvalidArgument, strf("%s: eta must be finite and not below zero (got %g)", kWho, static_cast<double>(params.eta)));
  }
  if (!std::isfinite(params.s_noise)) return make_error(Errc::InvalidArgument, strf("%s: s_noise must be finite", kWho));

  AncestralCoefficients out;
  if (sigma_next == 0.0F) {
    out.final_step = true;
    return out;
  }
  const float ratio = sigma_next / sigma;
  const float downstep = 1.0F + (ratio - 1.0F) * params.eta;
  const float sigma_down = sigma_next * downstep;
  out.down_ratio = sigma_down / sigma;
  out.keep = 1.0F - out.down_ratio;
  if (params.eta > 0.0F) {
    const float alpha_next = 1.0F - sigma_next;
    const float alpha_down = 1.0F - sigma_down;
    if (!(alpha_down > 0.0F)) {
      return make_error(Errc::InvalidArgument, strf("%s: sigma_down is %g, so the step's rescale 1 / (1 - sigma_down) is undefined (sigma %g, next %g, eta %g)",
                                                    kWho, static_cast<double>(sigma_down), static_cast<double>(sigma), static_cast<double>(sigma_next),
                                                    static_cast<double>(params.eta)));
    }
    out.rescale = alpha_next / alpha_down;
    const float down_squared = sigma_down * sigma_down;
    const float alpha_next_squared = alpha_next * alpha_next;
    const float alpha_down_squared = alpha_down * alpha_down;
    const float weighted = down_squared * alpha_next_squared;
    const float quotient = weighted / alpha_down_squared;
    const float next_squared = sigma_next * sigma_next;
    const float inner = next_squared - quotient;
    out.renoise = std::sqrt(inner < 0.0F ? 0.0F : inner);
  }
  return out;
}

Status ancestral_step(const Layout& layout, std::span<const float> latent, std::span<const float> denoised, std::span<const float> noise,
                      float sigma, float sigma_next, const AncestralParams& params, std::span<const float> mask,
                      std::span<const float> clean, std::span<float> out) {
  constexpr const char* kWho = "sampler ancestral step";
  if (Status s = check_layout(kWho, layout); !s.ok()) return s;
  const std::size_t size = layout.size();
  if (Status s = check_span(kWho, "the latent", latent.size(), size); !s.ok()) return s;
  if (Status s = check_span(kWho, "the denoised estimate", denoised.size(), size); !s.ok()) return s;
  if (Status s = check_span(kWho, "the output", out.size(), size); !s.ok()) return s;
  if (Status s = check_mask(kWho, layout, mask, clean); !s.ok()) return s;
  Result<AncestralCoefficients> coefficients = ancestral_coefficients(sigma, sigma_next, params);
  if (!coefficients.ok()) return std::move(coefficients).take_error();
  const AncestralCoefficients c = coefficients.value();
  const bool renoise = !c.final_step && params.eta > 0.0F;
  if (renoise) {
    if (Status s = check_span(kWho, "the noise draw", noise.size(), size); !s.ok()) return s;
  }

  const bool blend = !mask.empty();
  for (std::uint32_t t = 0; t < layout.tokens; ++t) {
    const float m = mask_of(mask, t);
    const float keep_mask = 1.0F - m;
    const std::size_t row = static_cast<std::size_t>(t) * layout.channels;
    for (std::uint32_t ch = 0; ch < layout.channels; ++ch) {
      const std::size_t i = row + ch;
      float x = 0.0F;
      if (c.final_step) {
        x = denoised[i];
      } else {
        const float from_latent = c.down_ratio * latent[i];
        const float from_estimate = c.keep * denoised[i];
        x = from_latent + from_estimate;
        if (renoise) {
          const float rescaled = c.rescale * x;
          const float scaled_noise = noise[i] * params.s_noise;
          const float fresh = scaled_noise * c.renoise;
          x = rescaled + fresh;
        }
      }
      if (blend) {
        const float own = x * m;
        const float held = clean[i] * keep_mask;
        x = own + held;  // the loop's post_process_latent after an ancestral step
      }
      out[i] = x;
    }
  }
  return {};
}

Result<SamplerResult> run_sampler(const SamplerPass& pass, const SamplerInputs& inputs, const SamplerCallbacks& callbacks, bool capture_trace) {
  constexpr const char* kWho = "sampler";
  const Layout& layout = inputs.layout;
  if (Status s = check_layout(kWho, layout); !s.ok()) return std::move(s).take_error();
  const std::size_t size = layout.size();
  if (Status s = check_span(kWho, "the starting latent", inputs.latent.size(), size); !s.ok()) return std::move(s).take_error();
  if (Status s = check_mask(kWho, layout, inputs.mask, inputs.clean); !s.ok()) return std::move(s).take_error();
  if (pass.sigmas.size() < 2) return make_error(Errc::InvalidArgument, strf("%s: a pass needs at least two sigmas (got %zu)", kWho, pass.sigmas.size()));
  const std::uint32_t steps = static_cast<std::uint32_t>(pass.sigmas.size() - 1);
  for (std::uint32_t i = 0; i < steps; ++i) {
    const float sigma = pass.sigmas[i], next = pass.sigmas[i + 1];
    if (!std::isfinite(sigma) || !std::isfinite(next) || !(sigma > 0.0F) || !(next >= 0.0F) || !(next < sigma)) {
      return make_error(Errc::InvalidArgument, strf("%s: the schedule must descend from above zero to not below zero; step %u goes from %g to %g", kWho, i,
                                                    static_cast<double>(sigma), static_cast<double>(next)));
    }
  }
  if (!callbacks.velocity) return make_error(Errc::InvalidArgument, strf("%s: no velocity function", kWho));
  const bool needs_noise = pass.rule == StepRule::EulerAncestral && pass.ancestral.eta > 0.0F;
  if (needs_noise && !callbacks.noise) return make_error(Errc::InvalidArgument, strf("%s: the ancestral rule with eta above zero needs a noise function", kWho));
  if (pass.rule == StepRule::EulerAncestral) {
    // the rule's parameters are checked against every step before any transformer call is spent
    for (std::uint32_t i = 0; i < steps; ++i) {
      Result<AncestralCoefficients> probe = ancestral_coefficients(pass.sigmas[i], pass.sigmas[i + 1], pass.ancestral);
      if (!probe.ok()) return std::move(probe).take_error();
    }
  }
  if (!all_finite(inputs.latent)) return make_error(Errc::InvalidArgument, strf("%s: the starting latent holds a non-finite value", kWho));

  using Clock = std::chrono::steady_clock;
  const auto seconds_since = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };

  SamplerResult result;
  std::vector<float> latent(inputs.latent.begin(), inputs.latent.end());
  std::vector<float> denoised(size), next(size), noise(needs_noise ? size : 0);
  if (capture_trace) result.trace.reserve(steps);
  const auto started = Clock::now();
  for (std::uint32_t i = 0; i < steps; ++i) {
    const StepInfo info{i, steps, pass.sigmas[i], pass.sigmas[i + 1]};
    if (callbacks.cancel && callbacks.cancel(info)) {
      return make_error(Errc::Cancelled, strf("%s: cancelled before step %u of %u", kWho, i + 1, steps));
    }
    const auto step_started = Clock::now();

    const auto velocity_started = Clock::now();
    Result<std::vector<float>> velocity = callbacks.velocity(info, latent);
    const double velocity_seconds = seconds_since(velocity_started);
    if (!velocity.ok()) return std::move(velocity).take_error();
    if (velocity.value().size() != size) {
      return make_error(Errc::Internal, strf("%s: step %u's velocity holds %zu values, expected %zu", kWho, i + 1, velocity.value().size(), size));
    }
    if (!all_finite(velocity.value())) return make_error(Errc::Internal, strf("%s: step %u's velocity holds a non-finite value", kWho, i + 1));

    if (Status s = denoised_from_velocity(layout, latent, velocity.value(), info.sigma, inputs.mask, inputs.clean, denoised); !s.ok()) return std::move(s).take_error();
    if (pass.rule == StepRule::Euler) {
      if (Status s = euler_step(layout, latent, denoised, info.sigma, info.sigma_next, next); !s.ok()) return std::move(s).take_error();
    } else {
      const bool draws = needs_noise && info.sigma_next != 0.0F;  // the last step does not read its draw, so none is asked for
      if (draws) {
        if (Status s = callbacks.noise(info, noise); !s.ok()) return std::move(s).take_error();
      }
      if (Status s = ancestral_step(layout, latent, denoised, draws ? std::span<const float>(noise) : std::span<const float>(), info.sigma, info.sigma_next,
                                    pass.ancestral, inputs.mask, inputs.clean, next);
          !s.ok()) {
        return std::move(s).take_error();
      }
    }
    if (!all_finite(next)) return make_error(Errc::Internal, strf("%s: the state after step %u holds a non-finite value", kWho, i + 1));

    const double step_seconds = seconds_since(step_started);
    result.velocity_seconds += velocity_seconds;
    if (capture_trace) {
      StepTrace trace;
      trace.velocity = std::move(velocity).value();
      trace.denoised = denoised;
      trace.next = next;
      trace.seconds = step_seconds;
      trace.velocity_seconds = velocity_seconds;
      result.trace.push_back(std::move(trace));
    }
    latent.swap(next);
    if (callbacks.progress) callbacks.progress(info, step_seconds, velocity_seconds);
  }
  result.latent = std::move(latent);
  result.seconds = seconds_since(started);
  return result;
}

Result<std::vector<float>> token_scale_from_mask(std::span<const float> mask, float first_sigma) {
  constexpr const char* kWho = "sampler token timestep scale";
  if (!std::isfinite(first_sigma) || !(first_sigma > 0.0F)) {
    return make_error(Errc::InvalidArgument, strf("%s: the pass's first sigma must be finite and above zero (got %g)", kWho, static_cast<double>(first_sigma)));
  }
  std::vector<float> scale(mask.size());
  for (std::size_t t = 0; t < mask.size(); ++t) {
    if (!std::isfinite(mask[t])) return make_error(Errc::InvalidArgument, strf("%s: the mask of token %zu is not finite", kWho, t));
    const float timestep = mask[t] * first_sigma;  // the plan's timestep at the first sigma
    scale[t] = timestep / first_sigma;             // the base timestep the preprocessor caches
  }
  return scale;
}

VelocityFn model_velocity(Ltx25Model& model, const ModelStepContext& context, ModelObserver observer) {
  return [&model, context, observer = std::move(observer)](const StepInfo& info, std::span<const float> latent) -> Result<std::vector<float>> {
    ModelInputs inputs;
    inputs.tokens = context.tokens;
    inputs.context_tokens = context.context_tokens;
    inputs.sigma = info.sigma;
    inputs.latent = latent;
    inputs.positions = context.positions;
    inputs.context = context.context;
    inputs.token_scale = context.token_scale;
    Result<ModelResult> run = model.run(inputs, context.capture_stages);
    if (!run.ok()) return std::move(run).take_error();
    if (observer) observer(info, run.value());
    return std::move(run).value().velocity;
  };
}

}  // namespace zethus::ltx25
