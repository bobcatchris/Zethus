// The distilled sampler of LTX 2.5 for a JOINT audio/video pass: both modalities denoised together, one joint transformer forward per
// step, each stream advanced by the same step rule along the same sigma schedule. It is what the engine's euler_denoising_loop does
// when it is given both a video state and an audio state, in float32 on the host, in the engine's order and with the engine's float32
// operations, so that for the same inputs it forms the same numbers. The arithmetic of one stream is ltx25_sampler.hpp's (denoised
// estimate, the two step rules, the blend with the clean latent); this file is the part that is about two streams.
//
// What a joint pass is (the engine's ltx_pipelines/distilled.py with a video and an audio state, no guidance):
//
//   states   each stream has its own state x_0 = noise * (mask * s) + clean * (1 - mask * s), made by the caller (add_noise, one
//            stream at a time). The engine's noiser makes the video state first and then the audio state from ONE generator, so the
//            noise of the audio state is the draw that follows the video's.
//   step i   (v, a)  = joint_transformer(video_i, audio_i, sigma_i)        the caller's: one velocity for each stream, both from the
//                                                                          states as they ENTER the step, at the same sigma
//            per stream: d = x - v * (mask * sigma), blended with the clean latent where the mask is below one
//            per stream: x_i+1 = rule(x_i, d, sigma_i, sigma_i+1, noise_i)  the step rule is the one of the single-stream sampler;
//                                                                          the two streams do not see each other's update within
//                                                                          a step: the audio stream's step reads the audio state that
//                                                                          entered the step, not anything the video stream just did
//
// The ancestral rule needs a noise draw for each stream at every step but the last. The engine draws them from one generator
// seeded seed + 10000, advancing the video state first and then the audio state in every iteration, so a step's video tensor is drawn
// first and its audio tensor next (the last step draws two tensors it does not read). Where the noise comes from is the caller's: this
// file asks for the pair through JointNoiseFn, video span first, and does not reproduce a generator.
//
// One schedule and one rule serve both streams (the engine has one sigma list and one stepper), so SamplerPass is the single-stream
// sampler's. Each stream has its own layout, optional mask and clean latent: the streams have different token counts (video 64 and
// audio 67 in the golden pass) and may have different widths.
//
// A lane with a mask is the arithmetic of a conditioned pass (tokens held at a clean latent: image conditioning), judged against the
// engine's loop with a velocity that is a plain tensor. Around the joint model such a pass needs the transformer to take per-token
// timesteps: the VIDEO stream's does (Ltx25JointModel forms its AdaLN and cross conditioning once for each run of tokens with an equal
// share of sigma, see ltx25_joint.hpp), the audio stream's does not (a token scale on it is refused with Errc::Unsupported, never run
// wrongly). joint_model_velocity() hands each stream's token scale to the model unchanged; a pass without conditioning has masks of ones
// (the arguments may be omitted) and no token scale.
//
// Layout and error handling are the single-stream sampler's: latents are [tokens, channels] float32, row-major; errors come back as
// Result and Status; a schedule that is not descending, a velocity or a state with a non-finite value, an ancestral step whose
// sigma_down reaches one and a cancelled pass are reported, not smoothed over; everything the pass can refuse is refused before the
// first transformer call is spent.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "zethus/core/ltx25_joint.hpp"
#include "zethus/core/ltx25_sampler.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::ltx25 {

// One stream's state in a joint pass.
struct JointLane {
  Layout layout;
  std::span<const float> latent;  // the state entering step 0, [tokens, channels] (see add_noise)
  std::span<const float> mask;    // [tokens], or empty for all ones
  std::span<const float> clean;   // [tokens, channels]; needed with a mask
};

struct JointSamplerInputs {
  JointLane video;
  JointLane audio;
};

// The joint transformer's two velocities, each [tokens, channels] of its stream.
struct JointVelocities {
  std::vector<float> video;
  std::vector<float> audio;
};

// The joint transformer: a velocity for each stream, from the two states entering the step, at info.sigma.
using JointVelocityFn =
    std::function<Result<JointVelocities>(const StepInfo& info, std::span<const float> video_latent, std::span<const float> audio_latent)>;
// The ancestral rule's noise draws of a step: the video stream's tensor and then the audio stream's, written into the two spans
// ([tokens, channels] of each stream). Asked once per step but the last.
using JointNoiseFn = std::function<Status(const StepInfo& info, std::span<float> video, std::span<float> audio)>;

struct JointSamplerCallbacks {
  JointVelocityFn velocity;  // required
  JointNoiseFn noise;        // required for the ancestral rule with eta > 0
  CancelFn cancel;           // optional: asked before every step; true stops the pass with Errc::Cancelled
  ProgressFn progress;       // optional: told after every step with the step's wall time and the share spent in the velocity call
};

struct JointLaneTrace {
  std::vector<float> velocity;
  std::vector<float> denoised;  // after the blend: what the rule received
  std::vector<float> next;      // the stream's state after the step
};

struct JointStepTrace {
  JointLaneTrace video;
  JointLaneTrace audio;
  double seconds{0.0};
  double velocity_seconds{0.0};
};

struct JointSamplerResult {
  std::vector<float> video_latent;  // the video stream's state after the last step
  std::vector<float> audio_latent;
  std::vector<JointStepTrace> trace;  // one per step when asked, else empty
  double seconds{0.0};
  double velocity_seconds{0.0};
};

// Runs the pass `pass` (its schedule, rule and ancestral parameters apply to both streams) on the two states.
Result<JointSamplerResult> run_joint_sampler(const SamplerPass& pass, const JointSamplerInputs& inputs, const JointSamplerCallbacks& callbacks,
                                             bool capture_trace = false);

// ------------------------------------------------------------------------------------- the joint transformer as the velocity
// What a step's joint forward sees besides the two latents and sigma: each stream's positions ([3, tokens, 2] for the video stream,
// [1, tokens, 2] for the audio stream) and text context at the stream's own width, and what the model needs to be told about their
// sizes. The spans must outlive the function.
struct JointStepContext {
  std::uint32_t video_tokens{0};
  std::uint32_t video_context_tokens{0};
  std::span<const float> video_positions;
  std::span<const float> video_context;
  std::uint32_t audio_tokens{0};
  std::uint32_t audio_context_tokens{0};
  std::span<const float> audio_positions;
  std::span<const float> audio_context;
  bool capture_stages{false};  // ask the model for its intermediate tensors on every call
  // Each stream's share of sigma per token ([tokens], or empty for every token at sigma): handed to the model as it is (token_scale_from_mask
  // makes the video's from its mask); the joint model takes one for the video stream and refuses one for the audio stream (see the top of this file).
  std::span<const float> video_token_scale;
  std::span<const float> audio_token_scale;
  bool has_negative{false};
  float cfg{1.0f};
  std::uint32_t negative_context_tokens{0};
  std::span<const float> negative_video_context;
  std::span<const float> negative_audio_context;
};

// Called after every model call with the step and the model's result (stages included when asked).
using JointModelObserver = std::function<void(const StepInfo& info, const JointResult& result)>;

// A JointVelocityFn that runs `model` (one joint forward per step; both streams are given info.sigma, which the model multiplies by
// its timestep scales inside). The model must outlive the function and must not be used by anything else while the function is in use.
// `cancel`, when given, is polled inside the forward (between blocks and between a block's stages); the pointed-to predicate must
// outlive the function.
JointVelocityFn joint_model_velocity(Ltx25JointModel& model, const JointStepContext& context, JointModelObserver observer = {},
                                     const JointCancelFn* cancel = nullptr);

}  // namespace zethus::ltx25
