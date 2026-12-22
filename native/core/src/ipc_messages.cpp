#include "zethus/core/ipc/messages.hpp"

#include <utility>

#include "zethus/core/ipc/wire.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ipc {

namespace {

// A repeated field is bounded before its elements are decoded: a hostile frame of one-byte elements must
// not turn a few megabytes of input into millions of allocations.
constexpr std::size_t kMaxCapabilities = 4096;
constexpr std::size_t kMaxGuideFrames = 4096;
constexpr std::size_t kMaxLoras = 4096;

Error corrupt(std::string message) { return make_error(Errc::Corrupt, std::move(message)); }

template <class Fn>
Status for_each_field(std::span<const std::uint8_t> bytes, Fn&& fn) {
  wire::Reader reader(bytes);
  wire::Field field;
  for (;;) {
    Result<bool> more = reader.next(&field);
    if (!more) return std::move(more).take_error();
    if (!*more) return {};
    Status st = fn(field);
    if (!st) return st;
  }
}

template <class T>
Status take(Result<T> value, T* dst) {
  if (!value) return std::move(value).take_error();
  *dst = std::move(value).value();
  return {};
}

template <class T>
Status take(Result<T> value, std::optional<T>* dst) {
  if (!value) return std::move(value).take_error();
  *dst = std::move(value).value();
  return {};
}

// A decoded embedded message into its destination: `decode` takes the field's bytes.
template <class T, class Decode>
Status take_message(const wire::Field& field, Decode decode, T* dst) {
  Result<std::span<const std::uint8_t>> body = wire::as_message(field);
  if (!body) return std::move(body).take_error();
  Result<T> decoded = decode(*body);
  if (!decoded) return std::move(decoded).take_error();
  *dst = std::move(decoded).value();
  return {};
}

template <class T, class Decode>
Status take_message(const wire::Field& field, Decode decode, std::optional<T>* dst) {
  T value;
  Status st = take_message(field, decode, &value);
  if (st) *dst = std::move(value);
  return st;
}

// ------------------------------------------------------------------------------------------ capability

std::vector<std::uint8_t> encode_capability(const Capability& capability) {
  wire::Writer w;
  w.put_string(1, capability.key).put_string(2, capability.value);
  return std::move(w).take();
}

Result<Capability> decode_capability(std::span<const std::uint8_t> bytes) {
  Capability out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.key);
      case 2: return take(wire::as_string(f), &out.value);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

Status take_capability(const wire::Field& field, Capabilities* capabilities) {
  if (capabilities->size() >= kMaxCapabilities) {
    return corrupt(strf("more than %zu capabilities", kMaxCapabilities));
  }
  Capability capability;
  Status st = take_message(field, decode_capability, &capability);
  if (st) capabilities->push_back(std::move(capability));
  return st;
}

void put_capabilities(wire::Writer& w, std::uint32_t field, const Capabilities& capabilities) {
  for (const Capability& capability : capabilities) w.put_message(field, encode_capability(capability));
}

// ------------------------------------------------------------------------------------------ payloads

std::vector<std::uint8_t> encode_shared_region(const SharedRegion& region) {
  wire::Writer w;
  w.put_string(1, region.region_id)
      .put_uint(2, region.offset)
      .put_uint(3, region.length)
      .put_string(4, region.media_type)
      .put_uint(5, region.generation)
      .put_uint(6, region.crc32);
  return std::move(w).take();
}

Result<SharedRegion> decode_shared_region(std::span<const std::uint8_t> bytes) {
  SharedRegion out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.region_id);
      case 2: return take(wire::as_u64(f), &out.offset);
      case 3: return take(wire::as_u64(f), &out.length);
      case 4: return take(wire::as_string(f), &out.media_type);
      case 5: return take(wire::as_u64(f), &out.generation);
      case 6: return take(wire::as_u32(f), &out.crc32);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_payload_ref(const PayloadRef& ref) {
  wire::Writer w;
  if (ref.inline_bytes.has_value()) w.put_message(1, *ref.inline_bytes);
  if (ref.region.has_value()) w.put_message(2, encode_shared_region(*ref.region));
  w.put_string(3, ref.path);
  return std::move(w).take();
}

Result<PayloadRef> decode_payload_ref(std::span<const std::uint8_t> bytes) {
  PayloadRef out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: {  // a oneof: the member that arrives last is the one that is set
        Status taken = take(wire::as_bytes(f), &out.inline_bytes);
        if (taken) out.region.reset();
        return taken;
      }
      case 2: {
        Status taken = take_message(f, decode_shared_region, &out.region);
        if (taken) out.inline_bytes.reset();
        return taken;
      }
      case 3: return take(wire::as_string(f), &out.path);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

// ------------------------------------------------------------------------------------------ commands

std::vector<std::uint8_t> encode_lora_spec(const LoraSpec& lora) {
  wire::Writer w;
  w.put_string(1, lora.name).put_double(2, lora.strength);
  w.put_string(3, lora.path).put_uint(4, lora.rank).put_double(5, lora.alpha);  // 1.3: omitted at their defaults
  return std::move(w).take();
}

Result<LoraSpec> decode_lora_spec(std::span<const std::uint8_t> bytes) {
  LoraSpec out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.name);
      case 2: return take(wire::as_double(f), &out.strength);
      case 3: return take(wire::as_string(f), &out.path);
      case 4: return take(wire::as_u32(f), &out.rank);
      case 5: return take(wire::as_double(f), &out.alpha);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_generate_spec(const GenerateSpec& s) {
  wire::Writer w;
  w.put_string(1, s.model_id)
      .put_string(2, s.prompt)
      .put_string(3, s.negative_prompt)
      .put_uint(4, s.steps)
      .put_uint(5, s.width)
      .put_uint(6, s.height)
      .put_int(7, s.seed)
      .put_double(8, s.cfg)
      .put_double(9, s.denoising_strength)
      .put_uint(10, s.frames)
      .put_string(11, s.format)
      .put_bool(12, s.teacache);
  if (s.image_start.has_value()) w.put_message(13, encode_payload_ref(*s.image_start));
  if (s.image_end.has_value()) w.put_message(14, encode_payload_ref(*s.image_end));
  for (const PayloadRef& frame : s.guide_frames) w.put_message(15, encode_payload_ref(frame));
  w.put_string(16, s.guide_mode);
  if (s.mask.has_value()) w.put_message(17, encode_payload_ref(*s.mask));
  if (s.base_image.has_value()) w.put_message(18, encode_payload_ref(*s.base_image));
  w.put_string(19, s.prompt_enhancer).put_bool(20, s.rgba);
  if (s.text_hidden_states.has_value()) w.put_message(21, encode_payload_ref(*s.text_hidden_states));
  if (s.negative_text_hidden_states.has_value()) w.put_message(22, encode_payload_ref(*s.negative_text_hidden_states));
  w.put_string(23, s.camera_motion);
  for (const LoraSpec& lora : s.loras) w.put_message(24, encode_lora_spec(lora));
  if (s.text_token_tags.has_value()) w.put_message(25, encode_payload_ref(*s.text_token_tags));
  if (s.initial_video_noise.has_value()) w.put_message(26, encode_payload_ref(*s.initial_video_noise));
  if (s.initial_audio_noise.has_value()) w.put_message(27, encode_payload_ref(*s.initial_audio_noise));
  w.put_string(28, s.attention_mode).put_float(29, s.attention_sparsity);
  if (s.first_frame_latent.has_value()) w.put_message(30, encode_payload_ref(*s.first_frame_latent));
  if (s.end_frame_latent.has_value()) w.put_message(31, encode_payload_ref(*s.end_frame_latent));
  for (const PayloadRef& ref : s.image_refs) w.put_message(32, encode_payload_ref(ref));
  if (s.text_token_ids.has_value()) w.put_message(33, encode_payload_ref(*s.text_token_ids));
  w.put_bool(34, s.decode_outputs);
  if (s.negative_token_ids.has_value()) w.put_message(35, encode_payload_ref(*s.negative_token_ids));
  if (s.first_picture_rgb.has_value()) w.put_message(36, encode_payload_ref(*s.first_picture_rgb));
  if (s.last_picture_rgb.has_value()) w.put_message(37, encode_payload_ref(*s.last_picture_rgb));
  if (s.first_frame_pixels.has_value()) w.put_message(38, encode_payload_ref(*s.first_frame_pixels));
  if (s.end_frame_pixels.has_value()) w.put_message(39, encode_payload_ref(*s.end_frame_pixels));
  return std::move(w).take();
}

Result<GenerateSpec> decode_generate_spec(std::span<const std::uint8_t> bytes) {
  GenerateSpec out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.model_id);
      case 2: return take(wire::as_string(f), &out.prompt);
      case 3: return take(wire::as_string(f), &out.negative_prompt);
      case 4: return take(wire::as_u32(f), &out.steps);
      case 5: return take(wire::as_u32(f), &out.width);
      case 6: return take(wire::as_u32(f), &out.height);
      case 7: return take(wire::as_i64(f), &out.seed);
      case 8: return take(wire::as_double(f), &out.cfg);
      case 9: return take(wire::as_double(f), &out.denoising_strength);
      case 10: return take(wire::as_u32(f), &out.frames);
      case 11: return take(wire::as_string(f), &out.format);
      case 12: return take(wire::as_bool(f), &out.teacache);
      case 13: return take_message(f, decode_payload_ref, &out.image_start);
      case 14: return take_message(f, decode_payload_ref, &out.image_end);
      case 15: {
        if (out.guide_frames.size() >= kMaxGuideFrames) return corrupt(strf("more than %zu guide frames", kMaxGuideFrames));
        PayloadRef frame;
        Status taken = take_message(f, decode_payload_ref, &frame);
        if (taken) out.guide_frames.push_back(std::move(frame));
        return taken;
      }
      case 16: return take(wire::as_string(f), &out.guide_mode);
      case 17: return take_message(f, decode_payload_ref, &out.mask);
      case 18: return take_message(f, decode_payload_ref, &out.base_image);
      case 19: return take(wire::as_string(f), &out.prompt_enhancer);
      case 20: return take(wire::as_bool(f), &out.rgba);
      case 21: return take_message(f, decode_payload_ref, &out.text_hidden_states);
      case 22: return take_message(f, decode_payload_ref, &out.negative_text_hidden_states);
      case 23: return take(wire::as_string(f), &out.camera_motion);
      case 24: {
        if (out.loras.size() >= kMaxLoras) return corrupt(strf("more than %zu loras", kMaxLoras));
        LoraSpec lora;
        Status taken = take_message(f, decode_lora_spec, &lora);
        if (taken) out.loras.push_back(std::move(lora));
        return taken;
      }
      case 25: return take_message(f, decode_payload_ref, &out.text_token_tags);
      case 26: return take_message(f, decode_payload_ref, &out.initial_video_noise);
      case 27: return take_message(f, decode_payload_ref, &out.initial_audio_noise);
      case 28: return take(wire::as_string(f), &out.attention_mode);
      case 29: return take(wire::as_float(f), &out.attention_sparsity);
      case 30: return take_message(f, decode_payload_ref, &out.first_frame_latent);
      case 31: return take_message(f, decode_payload_ref, &out.end_frame_latent);
      case 32: {
        if (out.image_refs.size() >= 9) return corrupt("more than 9 image references");
        PayloadRef ref;
        Status taken = take_message(f, decode_payload_ref, &ref);
        if (taken) out.image_refs.push_back(std::move(ref));
        return taken;
      }
      case 33: return take_message(f, decode_payload_ref, &out.text_token_ids);
      case 34: return take(wire::as_bool(f), &out.decode_outputs);
      case 35: return take_message(f, decode_payload_ref, &out.negative_token_ids);
      case 36: return take_message(f, decode_payload_ref, &out.first_picture_rgb);
      case 37: return take_message(f, decode_payload_ref, &out.last_picture_rgb);
      case 38: return take_message(f, decode_payload_ref, &out.first_frame_pixels);
      case 39: return take_message(f, decode_payload_ref, &out.end_frame_pixels);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_cancel(const CancelCmd& c) {
  wire::Writer w;
  w.put_string(1, c.job_id).put_string(2, c.reason);
  return std::move(w).take();
}

Result<CancelCmd> decode_cancel(std::span<const std::uint8_t> bytes) {
  CancelCmd out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.job_id);
      case 2: return take(wire::as_string(f), &out.reason);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_settings(const SettingsCmd& c) {
  wire::Writer w;
  w.put_uint(1, c.memory_profile).put_string(2, c.attention).put_uint(3, c.resident_budget_mb);
  return std::move(w).take();
}

Result<SettingsCmd> decode_settings(std::span<const std::uint8_t> bytes) {
  SettingsCmd out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_u32(f), &out.memory_profile);
      case 2: return take(wire::as_string(f), &out.attention);
      case 3: return take(wire::as_u32(f), &out.resident_budget_mb);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_shutdown(const ShutdownCmd& c) {
  wire::Writer w;
  w.put_bool(1, c.graceful);
  return std::move(w).take();
}

Result<ShutdownCmd> decode_shutdown(std::span<const std::uint8_t> bytes) {
  ShutdownCmd out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    if (f.number == 1) return take(wire::as_bool(f), &out.graceful);
    return {};
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_ping(const PingCmd& c) {
  wire::Writer w;
  w.put_uint(1, c.nonce);
  return std::move(w).take();
}

Result<PingCmd> decode_ping(std::span<const std::uint8_t> bytes) {
  PingCmd out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    if (f.number == 1) return take(wire::as_u64(f), &out.nonce);
    return {};
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_upscale(const UpscaleSpec& c) {
  wire::Writer w;
  w.put_string(1, c.mode).put_string(2, c.input_path);
  if (c.input) w.put_message(3, encode_payload_ref(*c.input));
  w.put_double(4, c.fps).put_string(5, c.format).put_double(6, c.scale);
  return std::move(w).take();
}

Result<UpscaleSpec> decode_upscale(std::span<const std::uint8_t> bytes) {
  UpscaleSpec out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.mode);
      case 2: return take(wire::as_string(f), &out.input_path);
      case 3: {
        Result<std::span<const std::uint8_t>> body = wire::as_message(f);
        if (!body) return std::move(body).take_error();
        Result<PayloadRef> ref = decode_payload_ref(*body);
        if (!ref) return std::move(ref).take_error();
        out.input = std::move(ref).value();
        return {};
      }
      case 4: return take(wire::as_double(f), &out.fps);
      case 5: return take(wire::as_string(f), &out.format);
      case 6: return take(wire::as_double(f), &out.scale);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_enhance_prompt(const EnhancePromptSpec& c) {
  wire::Writer w;
  w.put_string(1, c.prompt).put_string(2, c.mode);
  if (c.image) w.put_message(3, encode_payload_ref(*c.image));
  w.put_int(4, c.seed).put_string(5, c.family).put_string(6, c.generation_kind);
  // Only a request that names a thinking allowance carries the field (0 included: it means none), so the bytes of every other
  // request are what they were, and a gateway that never heard of the field reads one that carries it without a thought. It is
  // put_int_if_set, not put_int: put_int leaves a zero out like a default, and "no thinking" would read back as "not named".
  w.put_int_if_set(7, c.thinking_tokens);
  return std::move(w).take();
}

Result<EnhancePromptSpec> decode_enhance_prompt(std::span<const std::uint8_t> bytes) {
  EnhancePromptSpec out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.prompt);
      case 2: return take(wire::as_string(f), &out.mode);
      case 3: {
        Result<std::span<const std::uint8_t>> body = wire::as_message(f);
        if (!body) return std::move(body).take_error();
        Result<PayloadRef> ref = decode_payload_ref(*body);
        if (!ref) return std::move(ref).take_error();
        out.image = std::move(ref).value();
        return {};
      }
      case 4: return take(wire::as_i64(f), &out.seed);
      case 5: return take(wire::as_string(f), &out.family);
      case 6: return take(wire::as_string(f), &out.generation_kind);
      case 7: return take(wire::as_i64(f), &out.thinking_tokens);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

// ---------------------------------------------------------------------------------------------- events

std::vector<std::uint8_t> encode_step_progress(const StepProgress& s) {
  wire::Writer w;
  w.put_uint(1, s.step)
      .put_uint(2, s.total_steps)
      .put_double_if_set(3, s.step_time_s)
      .put_double_if_set(4, s.eta_seconds)
      .put_double_if_set(5, s.tflops_sustained)
      .put_double_if_set(6, s.vram_dedicated_mb)
      .put_double_if_set(7, s.vram_shared_mb)
      .put_string(8, s.status)
      .put_string(9, s.phase)
      .put_uint(10, s.pass_no);
  return std::move(w).take();
}

Result<StepProgress> decode_step_progress(std::span<const std::uint8_t> bytes) {
  StepProgress out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_u32(f), &out.step);
      case 2: return take(wire::as_u32(f), &out.total_steps);
      case 3: return take(wire::as_double(f), &out.step_time_s);
      case 4: return take(wire::as_double(f), &out.eta_seconds);
      case 5: return take(wire::as_double(f), &out.tflops_sustained);
      case 6: return take(wire::as_double(f), &out.vram_dedicated_mb);
      case 7: return take(wire::as_double(f), &out.vram_shared_mb);
      case 8: return take(wire::as_string(f), &out.status);
      case 9: return take(wire::as_string(f), &out.phase);
      case 10: return take(wire::as_u32(f), &out.pass_no);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_vram_sample(const VramSample& s) {
  wire::Writer w;
  w.put_double_if_set(1, s.vram_dedicated_mb)
      .put_double_if_set(2, s.vram_shared_mb)
      .put_double_if_set(3, s.vram_shared_process_mb)
      .put_double_if_set(4, s.vram_shared_system_mb)
      .put_double_if_set(5, s.vram_pinned_registered_mb)
      .put_double_if_set(6, s.vram_pinned_allocator_mb)
      .put_double_if_set(7, s.vram_shared_allowance_mb);
  return std::move(w).take();
}

Result<VramSample> decode_vram_sample(std::span<const std::uint8_t> bytes) {
  VramSample out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_double(f), &out.vram_dedicated_mb);
      case 2: return take(wire::as_double(f), &out.vram_shared_mb);
      case 3: return take(wire::as_double(f), &out.vram_shared_process_mb);
      case 4: return take(wire::as_double(f), &out.vram_shared_system_mb);
      case 5: return take(wire::as_double(f), &out.vram_pinned_registered_mb);
      case 6: return take(wire::as_double(f), &out.vram_pinned_allocator_mb);
      case 7: return take(wire::as_double(f), &out.vram_shared_allowance_mb);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_latent_frame(const LatentFrame& s) {
  wire::Writer w;
  w.put_uint(1, s.step).put_uint(2, s.frame_idx).put_message(3, encode_payload_ref(s.payload));
  return std::move(w).take();
}

Result<LatentFrame> decode_latent_frame(std::span<const std::uint8_t> bytes) {
  LatentFrame out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_u32(f), &out.step);
      case 2: return take(wire::as_u32(f), &out.frame_idx);
      case 3: return take_message(f, decode_payload_ref, &out.payload);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_outcome(const JobOutcome& s) {
  wire::Writer w;
  w.put_string(1, s.status)
      .put_bytes(2, byte_view(s.result_json))
      .put_string(3, s.error)
      .put_double(4, s.cancel_latency_ms)
      .put_double(5, s.flag_set_ms)
      .put_double(6, s.wall_s);
  if (s.output_video_latent.has_value()) w.put_message(7, encode_payload_ref(*s.output_video_latent));
  if (s.output_audio_latent.has_value()) w.put_message(8, encode_payload_ref(*s.output_audio_latent));
  return std::move(w).take();
}

Result<JobOutcome> decode_outcome(std::span<const std::uint8_t> bytes) {
  JobOutcome out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.status);
      case 2: return take(wire::as_byte_string(f), &out.result_json);
      case 3: return take(wire::as_string(f), &out.error);
      case 4: return take(wire::as_double(f), &out.cancel_latency_ms);
      case 5: return take(wire::as_double(f), &out.flag_set_ms);
      case 6: return take(wire::as_double(f), &out.wall_s);
      case 7: return take_message(f, decode_payload_ref, &out.output_video_latent);
      case 8: return take_message(f, decode_payload_ref, &out.output_audio_latent);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_generic(const GenericEvent& s) {
  wire::Writer w;
  w.put_bytes(1, byte_view(s.json));
  return std::move(w).take();
}

Result<GenericEvent> decode_generic(std::span<const std::uint8_t> bytes) {
  GenericEvent out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    if (f.number == 1) return take(wire::as_byte_string(f), &out.json);
    return {};
  });
  if (!st) return std::move(st).take_error();
  return out;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ names

const char* reject_code_name(std::uint32_t code) noexcept {
  switch (code) {
    case 1: return "PROTOCOL_MAJOR_MISMATCH";
    case 2: return "FRAME_TOO_LARGE";
    case 3: return "SEQUENCE_REPLAYED";
    case 4: return "PAYLOAD_CRC_MISMATCH";
    case 5: return "CAPABILITY_MISSING";
    case 6: return "REGION_OUT_OF_RANGE";
    case 7: return "SCHEMA_UNKNOWN";
    default: return "UNKNOWN";
  }
}

const char* command_name(std::uint32_t field) noexcept {
  switch (field) {
    case 1: return "generate";
    case 2: return "cancel";
    case 3: return "settings";
    case 4: return "upscale";
    case 5: return "enhance_prompt";
    case 6: return "benchmark";
    case 7: return "shutdown";
    case 8: return "ping";
    default: return "unknown";
  }
}

// ---------------------------------------------------------------------------------------------- envelope

std::vector<std::uint8_t> encode_envelope(const Envelope& e) {
  wire::Writer w;
  w.put_uint(1, e.protocol_major)
      .put_uint(2, e.protocol_minor)
      .put_uint(3, e.kind)
      .put_uint(4, e.schema_revision)
      .put_string(5, e.request_id)
      .put_string(6, e.job_id)
      .put_uint(7, e.sequence)
      .put_uint(8, e.monotonic_ns)
      .put_uint(9, e.capability_epoch)
      .put_uint(10, e.payload.size())
      .put_uint(11, wire::crc32(e.payload))
      .put_string(12, e.trace_id)
      .put_string(13, e.parent_span_id)
      .put_bytes(14, e.payload);
  return std::move(w).take();
}

Result<Envelope> decode_envelope(std::span<const std::uint8_t> bytes) {
  Envelope out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_u32(f), &out.protocol_major);
      case 2: return take(wire::as_u32(f), &out.protocol_minor);
      case 3: return take(wire::as_u32(f), &out.kind);
      case 4: return take(wire::as_u32(f), &out.schema_revision);
      case 5: return take(wire::as_string(f), &out.request_id);
      case 6: return take(wire::as_string(f), &out.job_id);
      case 7: return take(wire::as_u64(f), &out.sequence);
      case 8: return take(wire::as_u64(f), &out.monotonic_ns);
      case 9: return take(wire::as_u32(f), &out.capability_epoch);
      case 10: return take(wire::as_u32(f), &out.payload_length);
      case 11: return take(wire::as_u32(f), &out.payload_crc32);
      case 12: return take(wire::as_string(f), &out.trace_id);
      case 13: return take(wire::as_string(f), &out.parent_span_id);
      case 14: return take(wire::as_bytes(f), &out.payload);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

// -------------------------------------------------------------------------------------------- handshake

std::optional<std::string_view> find_capability(const Capabilities& capabilities, std::string_view key) noexcept {
  for (const Capability& capability : capabilities) {
    if (capability.key == key) return std::string_view(capability.value);
  }
  return std::nullopt;
}

std::vector<std::uint8_t> encode_hello(const Hello& m) {
  wire::Writer w;
  w.put_string(1, m.implementation).put_uint(2, m.major).put_uint(3, m.minor);
  put_capabilities(w, 4, m.capabilities);
  w.put_string(5, m.auth_token);
  return std::move(w).take();
}

Result<Hello> decode_hello(std::span<const std::uint8_t> bytes) {
  Hello out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.implementation);
      case 2: return take(wire::as_u32(f), &out.major);
      case 3: return take(wire::as_u32(f), &out.minor);
      case 4: return take_capability(f, &out.capabilities);
      case 5: return take(wire::as_string(f), &out.auth_token);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_hello_ok(const HelloOk& m) {
  wire::Writer w;
  w.put_uint(1, m.major).put_uint(2, m.minor).put_uint(3, m.capability_epoch);
  put_capabilities(w, 4, m.capabilities);
  return std::move(w).take();
}

Result<HelloOk> decode_hello_ok(std::span<const std::uint8_t> bytes) {
  HelloOk out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_u32(f), &out.major);
      case 2: return take(wire::as_u32(f), &out.minor);
      case 3: return take(wire::as_u32(f), &out.capability_epoch);
      case 4: return take_capability(f, &out.capabilities);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

std::vector<std::uint8_t> encode_reject(const Reject& m) {
  wire::Writer w;
  w.put_uint(1, m.code).put_string(2, m.detail).put_uint(3, m.offending_sequence);
  return std::move(w).take();
}

Result<Reject> decode_reject(std::span<const std::uint8_t> bytes) {
  Reject out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_u32(f), &out.code);
      case 2: return take(wire::as_string(f), &out.detail);
      case 3: return take(wire::as_u64(f), &out.offending_sequence);
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

// --------------------------------------------------------------------------------------------- commands

std::vector<std::uint8_t> encode_command(const Command& m) {
  wire::Writer w;
  if (const auto* generate = std::get_if<GenerateSpec>(&m.body)) {
    w.put_message(1, encode_generate_spec(*generate));
  } else if (const auto* cancel = std::get_if<CancelCmd>(&m.body)) {
    w.put_message(2, encode_cancel(*cancel));
  } else if (const auto* settings = std::get_if<SettingsCmd>(&m.body)) {
    w.put_message(3, encode_settings(*settings));
  } else if (const auto* upscale = std::get_if<UpscaleSpec>(&m.body)) {
    w.put_message(4, encode_upscale(*upscale));
  } else if (const auto* enhance = std::get_if<EnhancePromptSpec>(&m.body)) {
    w.put_message(5, encode_enhance_prompt(*enhance));
  } else if (const auto* shutdown = std::get_if<ShutdownCmd>(&m.body)) {
    w.put_message(7, encode_shutdown(*shutdown));
  } else if (const auto* ping = std::get_if<PingCmd>(&m.body)) {
    w.put_message(8, encode_ping(*ping));
  } else if (const auto* other = std::get_if<UnimplementedCommand>(&m.body)) {
    w.put_message(other->field, std::span<const std::uint8_t>{});
  }
  return std::move(w).take();
}

Result<Command> decode_command(std::span<const std::uint8_t> bytes) {
  Command out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    if (f.number < 1 || f.number > 8) return {};  // not a command of this version: skipped like any unknown field
    if (!std::holds_alternative<std::monostate>(out.body)) return corrupt("a command carries more than one body");
    Result<std::span<const std::uint8_t>> body = wire::as_message(f);
    if (!body) return std::move(body).take_error();
    switch (f.number) {
      case 1: {
        Result<GenerateSpec> v = decode_generate_spec(*body);
        if (!v) return std::move(v).take_error();
        out.body = std::move(v).value();
        return {};
      }
      case 2: {
        Result<CancelCmd> v = decode_cancel(*body);
        if (!v) return std::move(v).take_error();
        out.body = std::move(v).value();
        return {};
      }
      case 3: {
        Result<SettingsCmd> v = decode_settings(*body);
        if (!v) return std::move(v).take_error();
        out.body = std::move(v).value();
        return {};
      }
      case 4: {
        Result<UpscaleSpec> v = decode_upscale(*body);
        if (!v) return std::move(v).take_error();
        out.body = std::move(v).value();
        return {};
      }
      case 5: {
        Result<EnhancePromptSpec> v = decode_enhance_prompt(*body);
        if (!v) return std::move(v).take_error();
        out.body = std::move(v).value();
        return {};
      }
      case 7: {
        Result<ShutdownCmd> v = decode_shutdown(*body);
        if (!v) return std::move(v).take_error();
        out.body = std::move(v).value();
        return {};
      }
      case 8: {
        Result<PingCmd> v = decode_ping(*body);
        if (!v) return std::move(v).take_error();
        out.body = std::move(v).value();
        return {};
      }
      default:  // benchmark
        out.body = UnimplementedCommand{f.number};
        return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

// ------------------------------------------------------------------------------------------------ events

std::vector<std::uint8_t> encode_event(const Event& m) {
  wire::Writer w;
  w.put_string(1, m.name).put_string(2, m.job_id).put_uint(3, m.ts_unix_ns).put_string(4, m.mode).put_string(5, m.reason);
  if (const auto* step = std::get_if<StepProgress>(&m.body)) {
    w.put_message(10, encode_step_progress(*step));
  } else if (const auto* vram = std::get_if<VramSample>(&m.body)) {
    w.put_message(11, encode_vram_sample(*vram));
  } else if (const auto* latent = std::get_if<LatentFrame>(&m.body)) {
    w.put_message(12, encode_latent_frame(*latent));
  } else if (const auto* outcome = std::get_if<JobOutcome>(&m.body)) {
    w.put_message(13, encode_outcome(*outcome));
  } else if (const auto* generic = std::get_if<GenericEvent>(&m.body)) {
    w.put_message(14, encode_generic(*generic));
  }
  return std::move(w).take();
}

Result<Event> decode_event(std::span<const std::uint8_t> bytes) {
  Event out;
  Status st = for_each_field(bytes, [&](const wire::Field& f) -> Status {
    switch (f.number) {
      case 1: return take(wire::as_string(f), &out.name);
      case 2: return take(wire::as_string(f), &out.job_id);
      case 3: return take(wire::as_u64(f), &out.ts_unix_ns);
      case 4: return take(wire::as_string(f), &out.mode);
      case 5: return take(wire::as_string(f), &out.reason);
      case 10: {  // the oneof: the member that arrives last is the one that is set
        StepProgress v;
        Status taken = take_message(f, decode_step_progress, &v);
        if (taken) out.body = std::move(v);
        return taken;
      }
      case 11: {
        VramSample v;
        Status taken = take_message(f, decode_vram_sample, &v);
        if (taken) out.body = std::move(v);
        return taken;
      }
      case 12: {
        LatentFrame v;
        Status taken = take_message(f, decode_latent_frame, &v);
        if (taken) out.body = std::move(v);
        return taken;
      }
      case 13: {
        JobOutcome v;
        Status taken = take_message(f, decode_outcome, &v);
        if (taken) out.body = std::move(v);
        return taken;
      }
      case 14: {
        GenericEvent v;
        Status taken = take_message(f, decode_generic, &v);
        if (taken) out.body = std::move(v);
        return taken;
      }
      default: return {};
    }
  });
  if (!st) return std::move(st).take_error();
  return out;
}

}  // namespace zethus::ipc
