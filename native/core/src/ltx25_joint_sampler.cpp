#include "zethus/core/ltx25_joint_sampler.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <utility>

#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {

namespace {

constexpr std::array<const char*, 2> kStreamNames{"video", "audio"};

bool all_finite(std::span<const float> values) noexcept {
  for (const float v : values) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

// The shape of one stream's inputs. The starting latent's values are checked after the pass's other refusals, as the single-stream
// sampler does.
Status check_lane_shape(const char* who, const char* stream, const JointLane& lane) {
  if (lane.layout.tokens == 0 || lane.layout.channels == 0) {
    return make_error(Errc::InvalidArgument, strf("%s: the %s latent has %u tokens of %u channels; both must be above zero", who, stream, lane.layout.tokens,
                                                  lane.layout.channels));
  }
  const std::size_t size = lane.layout.size();
  if (lane.latent.size() != size) {
    return make_error(Errc::InvalidArgument, strf("%s: the %s stream's starting latent holds %zu values, expected %zu", who, stream, lane.latent.size(), size));
  }
  if (!lane.mask.empty()) {
    if (lane.mask.size() != lane.layout.tokens) {
      return make_error(Errc::InvalidArgument, strf("%s: the %s stream's mask holds %zu values, expected %u", who, stream, lane.mask.size(), lane.layout.tokens));
    }
    if (lane.clean.empty()) {
      return make_error(Errc::InvalidArgument, strf("%s: the %s stream's mask needs the clean latent to blend with", who, stream));
    }
    if (!all_finite(lane.mask)) return make_error(Errc::InvalidArgument, strf("%s: the %s stream's mask holds a non-finite value", who, stream));
    if (lane.clean.size() != size) {
      return make_error(Errc::InvalidArgument, strf("%s: the %s stream's clean latent holds %zu values, expected %zu", who, stream, lane.clean.size(), size));
    }
  }
  return {};
}

// One stream's working buffers.
struct LaneBuffers {
  std::vector<float> latent;
  std::vector<float> denoised;
  std::vector<float> next;
  std::vector<float> noise;
};

}  // namespace

Result<JointSamplerResult> run_joint_sampler(const SamplerPass& pass, const JointSamplerInputs& inputs, const JointSamplerCallbacks& callbacks,
                                             bool capture_trace) {
  constexpr const char* kWho = "joint sampler";
  const std::array<const JointLane*, 2> lanes{&inputs.video, &inputs.audio};
  for (std::size_t k = 0; k < lanes.size(); ++k) {
    if (Status s = check_lane_shape(kWho, kStreamNames[k], *lanes[k]); !s.ok()) return std::move(s).take_error();
  }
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
  for (std::size_t k = 0; k < lanes.size(); ++k) {
    if (!all_finite(lanes[k]->latent)) {
      return make_error(Errc::InvalidArgument, strf("%s: the %s stream's starting latent holds a non-finite value", kWho, kStreamNames[k]));
    }
  }

  using Clock = std::chrono::steady_clock;
  const auto seconds_since = [](Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); };

  JointSamplerResult result;
  std::array<LaneBuffers, 2> lane_buffers;
  for (std::size_t k = 0; k < lanes.size(); ++k) {
    const std::size_t size = lanes[k]->layout.size();
    lane_buffers[k].latent.assign(lanes[k]->latent.begin(), lanes[k]->latent.end());
    lane_buffers[k].denoised.resize(size);
    lane_buffers[k].next.resize(size);
    lane_buffers[k].noise.resize(needs_noise ? size : 0);
  }
  if (capture_trace) result.trace.reserve(steps);
  const auto started = Clock::now();
  for (std::uint32_t i = 0; i < steps; ++i) {
    const StepInfo info{i, steps, pass.sigmas[i], pass.sigmas[i + 1]};
    if (callbacks.cancel && callbacks.cancel(info)) {
      return make_error(Errc::Cancelled, strf("%s: cancelled before step %u of %u", kWho, i + 1, steps));
    }
    const auto step_started = Clock::now();

    // one joint forward: both velocities from the two states as they enter the step
    const auto velocity_started = Clock::now();
    Result<JointVelocities> velocities = callbacks.velocity(info, lane_buffers[0].latent, lane_buffers[1].latent);
    const double velocity_seconds = seconds_since(velocity_started);
    if (!velocities.ok()) return std::move(velocities).take_error();
    const std::array<std::vector<float>*, 2> velocity{&velocities.value().video, &velocities.value().audio};
    for (std::size_t k = 0; k < lanes.size(); ++k) {
      const std::size_t size = lanes[k]->layout.size();
      if (velocity[k]->size() != size) {
        return make_error(Errc::Internal, strf("%s: step %u's %s velocity holds %zu values, expected %zu", kWho, i + 1, kStreamNames[k], velocity[k]->size(), size));
      }
      if (!all_finite(*velocity[k])) {
        return make_error(Errc::Internal, strf("%s: step %u's %s velocity holds a non-finite value", kWho, i + 1, kStreamNames[k]));
      }
    }

    // each stream's estimate, from its own mask: the video stream first, as the engine's denoise function builds them
    for (std::size_t k = 0; k < lanes.size(); ++k) {
      if (Status s = denoised_from_velocity(lanes[k]->layout, lane_buffers[k].latent, *velocity[k], info.sigma, lanes[k]->mask, lanes[k]->clean,
                                            lane_buffers[k].denoised);
          !s.ok()) {
        return std::move(s).take_error();
      }
    }
    if (pass.rule == StepRule::Euler) {
      for (std::size_t k = 0; k < lanes.size(); ++k) {
        if (Status s = euler_step(lanes[k]->layout, lane_buffers[k].latent, lane_buffers[k].denoised, info.sigma, info.sigma_next, lane_buffers[k].next);
            !s.ok()) {
          return std::move(s).take_error();
        }
      }
    } else {
      const bool draws = needs_noise && info.sigma_next != 0.0F;  // the last step does not read its draws, so none are asked for
      if (draws) {
        if (Status s = callbacks.noise(info, lane_buffers[0].noise, lane_buffers[1].noise); !s.ok()) return std::move(s).take_error();
      }
      for (std::size_t k = 0; k < lanes.size(); ++k) {
        const std::span<const float> draw = draws ? std::span<const float>(lane_buffers[k].noise) : std::span<const float>();
        if (Status s = ancestral_step(lanes[k]->layout, lane_buffers[k].latent, lane_buffers[k].denoised, draw, info.sigma, info.sigma_next, pass.ancestral,
                                      lanes[k]->mask, lanes[k]->clean, lane_buffers[k].next);
            !s.ok()) {
          return std::move(s).take_error();
        }
      }
    }
    for (std::size_t k = 0; k < lanes.size(); ++k) {
      if (!all_finite(lane_buffers[k].next)) {
        return make_error(Errc::Internal, strf("%s: the %s state after step %u holds a non-finite value", kWho, kStreamNames[k], i + 1));
      }
    }

    const double step_seconds = seconds_since(step_started);
    result.velocity_seconds += velocity_seconds;
    if (capture_trace) {
      JointStepTrace trace;
      trace.video.velocity = std::move(velocities.value().video);
      trace.audio.velocity = std::move(velocities.value().audio);
      trace.video.denoised = lane_buffers[0].denoised;
      trace.audio.denoised = lane_buffers[1].denoised;
      trace.video.next = lane_buffers[0].next;
      trace.audio.next = lane_buffers[1].next;
      trace.seconds = step_seconds;
      trace.velocity_seconds = velocity_seconds;
      result.trace.push_back(std::move(trace));
    }
    for (LaneBuffers& buffers : lane_buffers) buffers.latent.swap(buffers.next);
    if (callbacks.progress) callbacks.progress(info, step_seconds, velocity_seconds);
  }
  result.video_latent = std::move(lane_buffers[0].latent);
  result.audio_latent = std::move(lane_buffers[1].latent);
  result.seconds = seconds_since(started);
  return result;
}

JointVelocityFn joint_model_velocity(Ltx25JointModel& model, const JointStepContext& context, JointModelObserver observer,
                                     const JointCancelFn* cancel) {
  return [&model, context, observer = std::move(observer), cancel](const StepInfo& info, std::span<const float> video_latent,
                                                                   std::span<const float> audio_latent) -> Result<JointVelocities> {
    JointInputs inputs;
    inputs.video.tokens = context.video_tokens;
    inputs.video.context_tokens = context.video_context_tokens;
    inputs.video.sigma = info.sigma;
    inputs.video.latent = video_latent;
    inputs.video.positions = context.video_positions;
    inputs.video.context = context.video_context;
    inputs.video.token_scale = context.video_token_scale;
    inputs.audio.tokens = context.audio_tokens;
    inputs.audio.context_tokens = context.audio_context_tokens;
    inputs.audio.sigma = info.sigma;
    inputs.audio.latent = audio_latent;
    inputs.audio.positions = context.audio_positions;
    inputs.audio.context = context.audio_context;
    inputs.audio.token_scale = context.audio_token_scale;
    Result<JointResult> run = model.run(inputs, context.capture_stages, cancel);
    if (!run.ok()) return std::move(run).take_error();
    if (observer) observer(info, run.value());
    JointResult forward = std::move(run).value();

    if (context.has_negative && context.cfg > 1.0f && !context.negative_video_context.empty()) {
      JointInputs neg_inputs = inputs;
      neg_inputs.video.context_tokens = context.negative_context_tokens;
      neg_inputs.video.context = context.negative_video_context;
      neg_inputs.audio.context_tokens = context.negative_context_tokens;
      neg_inputs.audio.context = context.negative_audio_context;

      Result<JointResult> neg_run = model.run(neg_inputs, context.capture_stages, cancel);
      if (!neg_run.ok()) return std::move(neg_run).take_error();
      JointResult neg_forward = std::move(neg_run).value();

      const float cfg = context.cfg;
      for (std::size_t i = 0; i < forward.video_velocity.size(); ++i) {
        forward.video_velocity[i] = neg_forward.video_velocity[i] + cfg * (forward.video_velocity[i] - neg_forward.video_velocity[i]);
      }
      for (std::size_t i = 0; i < forward.audio_velocity.size(); ++i) {
        forward.audio_velocity[i] = neg_forward.audio_velocity[i] + cfg * (forward.audio_velocity[i] - neg_forward.audio_velocity[i]);
      }
    }

    return JointVelocities{std::move(forward.video_velocity), std::move(forward.audio_velocity)};
  };
}

}  // namespace zethus::ltx25
