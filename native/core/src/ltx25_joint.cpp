#include "zethus/core/ltx25_joint.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>

#include "ltx25_block_impl.hpp"
#include "ltx25_device.hpp"
#include "ltx25_stage_ops.hpp"
#include "ltx25_weight_load.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

using detail::kAux;
using detail::LinearDevice;
using BlockImpl = detail::BlockAccess::Impl;

constexpr std::size_t index_of(CrossLinearSlot s) noexcept { return static_cast<std::size_t>(s); }
constexpr std::size_t index_of(CrossVectorSlot s) noexcept { return static_cast<std::size_t>(s); }

struct LayerShape {
  std::uint32_t out;
  std::uint32_t in;
};

// The shape of one of a cross attention's layers, given the width of the stream that holds the queries and the width of the one
// that holds the keys and values.
LayerShape expected_shape(CrossLinearSlot slot, const CrossDims& cross, std::uint32_t query_width, std::uint32_t key_width) {
  switch (slot) {
    case CrossLinearSlot::Query: return {cross.inner(), query_width};
    case CrossLinearSlot::Key:
    case CrossLinearSlot::Value: return {cross.inner(), key_width};
    case CrossLinearSlot::Out: return {query_width, cross.inner()};
    case CrossLinearSlot::Gate: return {cross.heads, query_width};
  }
  return {0, 0};
}

// "LTX 2.5 joint block, <where>: <message>"
Error joint_error(const char* where, Error e) {
  e.message = strf("LTX 2.5 joint block, %s: %s", where, e.message.c_str());
  return e;
}

}  // namespace

// ================================================================================================================ names

const char* cross_direction_name(CrossDirection direction) noexcept { return direction == CrossDirection::AudioToVideo ? "a2v" : "v2a"; }

const char* cross_module_name(CrossDirection direction) noexcept {
  return direction == CrossDirection::AudioToVideo ? "audio_to_video_attn" : "video_to_audio_attn";
}

const char* cross_linear_slot_name(CrossLinearSlot slot) noexcept {
  static constexpr std::array<const char*, kCrossLinearSlotCount> names = {"to_q", "to_k", "to_v", "to_out.0", "to_gate_logits"};
  const std::size_t index = index_of(slot);
  return index < names.size() ? names[index] : "?";
}

const char* cross_vector_slot_name(CrossVectorSlot slot) noexcept {
  static constexpr std::array<const char*, kCrossVectorSlotCount> names = {"q_norm.weight", "k_norm.weight"};
  const std::size_t index = index_of(slot);
  return index < names.size() ? names[index] : "?";
}

const char* cross_table_name(Stream stream) noexcept {
  return stream == Stream::Audio ? "scale_shift_table_a2v_ca_audio" : "scale_shift_table_a2v_ca_video";
}

// ================================================================================================ the checkpoint source

CheckpointCrossSource::CheckpointCrossSource(const SafetensorsFile& file, std::uint32_t block_index)
    : file_(file), prefix_("model.diffusion_model.transformer_blocks." + std::to_string(block_index) + ".") {}

CheckpointCrossSource::CheckpointCrossSource(const SafetensorsFile& file, std::string key_prefix) : file_(file), prefix_(std::move(key_prefix)) {}

Result<LinearWeights> CheckpointCrossSource::linear(CrossDirection direction, CrossLinearSlot slot) {
  return read_linear(file_, prefix_ + cross_module_name(direction) + "." + cross_linear_slot_name(slot));
}

Result<EncodedLinear> CheckpointCrossSource::linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage) {
  return read_linear_encoded(file_, prefix_ + cross_module_name(direction) + "." + cross_linear_slot_name(slot), storage);
}

Result<QuantizedLinear> CheckpointCrossSource::linear_quantized(CrossDirection direction, CrossLinearSlot slot) {
  return read_linear_quantized(file_, prefix_ + cross_module_name(direction) + "." + cross_linear_slot_name(slot));
}

Result<EncodedLinear> CrossWeightSource::linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage) {
  Result<LinearWeights> layer = linear(direction, slot);
  if (!layer) return std::move(layer).take_error();
  return encode_linear_weights(layer.value(), storage);
}

Result<QuantizedLinear> CrossWeightSource::linear_quantized(CrossDirection, CrossLinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<BlockQuantLinear> CrossWeightSource::linear_blockquant(CrossDirection, CrossLinearSlot) {
  return make_error(Errc::Unsupported, "this weight source supplies decoded values only");
}

Result<std::vector<LowRankFactors>> CrossWeightSource::adapters(CrossDirection, CrossLinearSlot) { return std::vector<LowRankFactors>{}; }

GgufCrossSource::GgufCrossSource(const GgufFile& file, std::uint32_t block_index)
    : file_(file), prefix_("transformer_blocks." + std::to_string(block_index) + ".") {}

GgufCrossSource::GgufCrossSource(const GgufFile& file, std::string key_prefix) : file_(file), prefix_(std::move(key_prefix)) {}

Result<LinearWeights> GgufCrossSource::linear(CrossDirection direction, CrossLinearSlot slot) {
  return read_linear_gguf(file_, prefix_ + cross_module_name(direction) + "." + cross_linear_slot_name(slot));
}

Result<EncodedLinear> GgufCrossSource::linear_encoded(CrossDirection direction, CrossLinearSlot slot, DType storage) {
  return read_linear_encoded_gguf(file_, prefix_ + cross_module_name(direction) + "." + cross_linear_slot_name(slot), storage);
}

Result<BlockQuantLinear> GgufCrossSource::linear_blockquant(CrossDirection direction, CrossLinearSlot slot) {
  return read_linear_blockquant_gguf(file_, prefix_ + cross_module_name(direction) + "." + cross_linear_slot_name(slot));
}

Result<std::vector<float>> GgufCrossSource::vector(CrossDirection direction, CrossVectorSlot slot) {
  return read_vector_gguf(file_, prefix_ + cross_module_name(direction) + "." + cross_vector_slot_name(slot));
}

Result<std::vector<float>> GgufCrossSource::table(Stream stream) { return read_vector_gguf(file_, prefix_ + cross_table_name(stream)); }

Result<std::vector<float>> CheckpointCrossSource::vector(CrossDirection direction, CrossVectorSlot slot) {
  return read_vector(file_, prefix_ + cross_module_name(direction) + "." + cross_vector_slot_name(slot));
}

Result<std::vector<float>> CheckpointCrossSource::table(Stream stream) { return read_vector(file_, prefix_ + cross_table_name(stream)); }

// ====================================================================================================== the cross attention

namespace {

#define ZB_TRY(stage, expr)                                                              \
  do {                                                                                   \
    ::zethus::Status zb_status = (expr);                                                 \
    if (!zb_status.ok()) return stage_error((stage), std::move(zb_status).take_error()); \
  } while (false)

// The two attentions between the streams of one block, with their own weights, their own scratch buffers and their own ConvRot
// rotation cache. The streams' states are the blocks' (their buffers are read and updated in place, on the same context).
class CrossAttention final : public detail::StageOps {
 public:
  CrossAttention(host::Context& context, DType activation, BlockOptions block_options, const CrossDims& cross, std::uint32_t video_width,
                 std::uint32_t audio_width)
      : StageOps(context, activation, std::move(block_options), cross.heads, cross.head_dim, cross.norm_eps, "LTX 2.5 cross attention"),
        video_dim(video_width),
        audio_dim(audio_width) {}

  std::uint32_t video_dim;
  std::uint32_t audio_dim;

  struct Direction {
    std::vector<LinearDevice> linears;  // by CrossLinearSlot
    std::vector<host::Buffer> norms;    // by CrossVectorSlot, float32
  };
  Direction a2v;                        // video queries, audio keys and values
  Direction v2a;                        // audio queries, video keys and values
  std::vector<float> video_table;       // [5, video_dim]
  std::vector<float> audio_table;       // [5, audio_dim]
  WeightDecodeCounts decoded;           // where the layers of the reloads so far were decoded

  // The next block's, streamed in while this one computes (see Ltx25Block::Impl::Standby): the norm weights of both directions in a standby set
  // and the two tables read ahead; the layers wait in their own standby buffers.
  struct Standby {
    bool ready{false};
    std::array<std::vector<std::optional<host::Buffer>>, 2> norms;  // by direction (a2v, v2a), by CrossVectorSlot, swapped with Direction::norms
    std::vector<float> video_table, audio_table;
  } standby;

  // A whole standby set apart from the cross attention's own (the twin of Ltx25Block::Impl::StandbyBundle, kept by the resident bank): both
  // directions' layers' standby, the norm weights' and the two tables'.
  struct StandbyBundle {
    std::array<std::vector<LinearDevice::Standby>, 2> linear;  // by direction (a2v, v2a), by CrossLinearSlot
    Standby cross;
  };
  void exchange_standby(StandbyBundle& bundle) {
    Direction* const into[2] = {&a2v, &v2a};
    for (std::size_t d = 0; d < 2; ++d) {
      std::vector<LinearDevice>& layers = into[d]->linears;
      if (bundle.linear[d].size() != layers.size()) bundle.linear[d].resize(layers.size());
      for (std::size_t i = 0; i < layers.size(); ++i) std::swap(layers[i].standby, bundle.linear[d][i]);
    }
    std::swap(standby, bundle.cross);
  }
  // The undo of a kept activation (see activate_layer's keep): the swapped buffers go back to the set.
  void deactivate() {
    Direction* const into[2] = {&a2v, &v2a};
    for (std::size_t d = 0; d < 2; ++d) {
      for (LinearDevice& layer : into[d]->linears) deactivate_layer(layer);
      for (std::size_t n = 0; n < into[d]->norms.size(); ++n) std::swap(into[d]->norms[n], *standby.norms[d][n]);
    }
  }

  // Set by ensure_scratch when it made new buffers (see Ltx25Block::Impl::scratch_fresh).
  bool scratch_fresh{false};

  struct Scratch {
    std::uint32_t video_tokens{0};
    std::uint32_t audio_tokens{0};
    std::uint32_t video_runs{1};                                                 // the video stream's runs of equal timestep (its vectors are made for each)
    std::optional<host::Buffer> video_vec, audio_vec;                            // [5, width] float32 (the video's for each run): table + conditioning
    std::optional<host::Buffer> video_cos, video_sin, audio_cos, audio_sin;      // [heads, tokens, head_dim / 2], float32
    std::optional<host::Buffer> video_mod, audio_mod;                            // a stream's modulated norm, [tokens, width]
    std::optional<host::Buffer> a2v_out, v2a_out;                                // an attention's output, [query tokens, query width]
    AttentionScratch a2v, v2a;
  } scratch;

  Status ensure_scratch(std::uint32_t video_tokens, std::uint32_t audio_tokens, std::uint32_t video_runs) {
    if (scratch.video_vec && scratch.video_tokens == video_tokens && scratch.audio_tokens == audio_tokens && scratch.video_runs == video_runs) {
      return {};
    }
    rotation.valid = false;
    Scratch fresh;
    fresh.video_tokens = video_tokens;
    fresh.audio_tokens = audio_tokens;
    fresh.video_runs = video_runs;

    const std::uint64_t a = act_bytes();
    const std::uint64_t Tv = video_tokens, Ta = audio_tokens;
    const std::uint64_t Dv = video_dim, Da = audio_dim;
    const std::uint64_t H = heads, half = head_dim / 2;
    struct Item {
      std::optional<host::Buffer>* slot;
      std::uint64_t bytes;
    };
    const Item items[] = {
        {&fresh.video_vec, std::uint64_t{video_runs} * kCrossTableRows * Dv * detail::kAuxBytes},
        {&fresh.audio_vec, kCrossTableRows * Da * detail::kAuxBytes},
        {&fresh.video_cos, H * Tv * half * detail::kAuxBytes},
        {&fresh.video_sin, H * Tv * half * detail::kAuxBytes},
        {&fresh.audio_cos, H * Ta * half * detail::kAuxBytes},
        {&fresh.audio_sin, H * Ta * half * detail::kAuxBytes},
        {&fresh.video_mod, Tv * Dv * a},
        {&fresh.audio_mod, Ta * Da * a},
        {&fresh.a2v_out, Tv * Dv * a},
        {&fresh.v2a_out, Ta * Da * a},
    };
    for (const Item& item : items) {
      Result<host::Buffer> buffer = ctx->allocate(std::max<std::uint64_t>(item.bytes, 16));
      if (!buffer) return std::move(buffer).take_error();
      item.slot->emplace(std::move(buffer).value());
    }
    if (Status s = ensure_attention(fresh.a2v, Tv, Ta); !s.ok()) return s;
    if (Status s = ensure_attention(fresh.v2a, Ta, Tv); !s.ok()) return s;
    const std::uint64_t rot_needed = std::max({Tv * Dv, Ta * Da, Tv * inner(), Ta * inner()});
    // a layer that rotates by GEMM needs the rotation buffer; a W8A8 layer the quantized activation, its row scales and the int32 sums of its products
    bool dense_rotation = false, any_int8 = false;
    std::uint64_t product_cols = 0;
    for (const Direction* direction : {&a2v, &v2a}) {
      for (const LinearDevice& l : direction->linears) {
        if (l.int8) {
          any_int8 = true;
          product_cols = std::max<std::uint64_t>(product_cols, l.out);
        } else if (l.group != 0) {
          dense_rotation = true;
        }
      }
    }
    if (dense_rotation || !any_int8) {
      if (Status s = ensure_rot(rot_needed); !s.ok()) return s;
    }
    if (any_int8) {
      const std::uint64_t rows = std::max(Tv, Ta);
      if (Status s = ensure_int8_scratch(rot_needed, rows, rows, product_cols); !s.ok()) return s;
    }
    scratch = std::move(fresh);
    scratch_fresh = true;
    return {};
  }

  // The cross inputs have the sizes the shapes say they do.
  Status check(const JointBlockInputs& in) const {
    const std::uint64_t Tv = in.video.tokens, Ta = in.audio.tokens;
    const std::uint64_t Dv = video_dim, Da = audio_dim;
    const std::uint64_t half_tables_v = static_cast<std::uint64_t>(heads) * Tv * (head_dim / 2);
    const std::uint64_t half_tables_a = static_cast<std::uint64_t>(heads) * Ta * (head_dim / 2);
    const auto size_error = [](const char* stream, const char* name, std::size_t have, std::uint64_t want) {
      return make_error(Errc::InvalidArgument, strf("LTX 2.5 joint block: the %s stream's cross input '%s' has %llu values, expected %llu", stream, name,
                                                    static_cast<unsigned long long>(have), static_cast<unsigned long long>(want)));
    };
    // the video stream's cross AdaLN output is given for each of its runs (one when run_rows is empty)
    const std::uint64_t video_runs = std::max<std::uint64_t>(in.video.run_rows.size(), 1);
    if (in.video_cross.scale_shift.size() != video_runs * 4 * Dv) {
      return size_error("video", "scale_shift", in.video_cross.scale_shift.size(), video_runs * 4 * Dv);
    }
    if (in.video_cross.gate.size() != video_runs * Dv) return size_error("video", "gate", in.video_cross.gate.size(), video_runs * Dv);
    if (!in.video_cross.tables_on_device && in.video_cross.cos.size() != half_tables_v) {
      return size_error("video", "cos", in.video_cross.cos.size(), half_tables_v);
    }
    if (!in.video_cross.tables_on_device && in.video_cross.sin.size() != half_tables_v) {
      return size_error("video", "sin", in.video_cross.sin.size(), half_tables_v);
    }
    if (in.audio_cross.scale_shift.size() != 4 * Da) return size_error("audio", "scale_shift", in.audio_cross.scale_shift.size(), 4 * Da);
    if (in.audio_cross.gate.size() != Da) return size_error("audio", "gate", in.audio_cross.gate.size(), Da);
    if (!in.audio_cross.tables_on_device && in.audio_cross.cos.size() != half_tables_a) {
      return size_error("audio", "cos", in.audio_cross.cos.size(), half_tables_a);
    }
    if (!in.audio_cross.tables_on_device && in.audio_cross.sin.size() != half_tables_a) {
      return size_error("audio", "sin", in.audio_cross.sin.size(), half_tables_a);
    }
    return {};
  }

  // A stream's modulation vectors for both directions: the table plus the cross AdaLN output, one float32 addition each, for each run of the
  // stream's tokens (run r's five rows at r * 5 * width; the table is the same for every run). `scale_shift` is [runs, 4, width] and `gate`
  // [runs, width]. With one run this is the single-timestep vector, element for element.
  static std::vector<float> modulation_vectors(const std::vector<float>& table, std::span<const float> scale_shift, std::span<const float> gate,
                                               std::uint64_t width, std::uint64_t runs) {
    const std::uint64_t scale_shift_width = (kCrossTableRows - 1) * width;  // the table's four scale and shift rows, the gate's row follows
    std::vector<float> vec(static_cast<std::size_t>(runs * kCrossTableRows * width));
    for (std::uint64_t r = 0; r < runs; ++r) {
      float* const row = vec.data() + r * kCrossTableRows * width;
      for (std::uint64_t i = 0; i < scale_shift_width; ++i) row[i] = table[i] + scale_shift[r * scale_shift_width + i];
      for (std::uint64_t i = 0; i < width; ++i) row[scale_shift_width + i] = table[scale_shift_width + i] + gate[r * width + i];
    }
    return vec;
  }

  // Both directions, then both updates. `video` and `audio` hold the two streams as the single-stream phases left them.
  Status run(BlockImpl& video, BlockImpl& audio, const JointBlockInputs& in, bool capture, std::vector<BlockStage>& video_stages,
             std::vector<BlockStage>& audio_stages) {
    Scratch& s = scratch;
    const std::uint64_t Tv = in.video.tokens, Ta = in.audio.tokens;
    const std::uint64_t Dv = video_dim, Da = audio_dim;
    std::vector<BlockStage>* video_sink = capture ? &video_stages : nullptr;
    std::vector<BlockStage>* audio_sink = capture ? &audio_stages : nullptr;

    if (scratch_fresh && (in.video_cross.tables_on_device || in.audio_cross.tables_on_device)) {
      return stage_error("run", make_error(Errc::Internal, "the buffers were made for this run, and the run takes its tables from the device"));
    }
    // the uploads: waited for one by one, or queued on the copy stream behind the work that reads what they replace (BlockInputs::async_uploads)
    const bool async = in.video.async_uploads;
    const std::uint64_t after_mark = in.video.uploads_after_mark;
    const auto put = [&](const host::Buffer& dst, std::span<const float> values) -> Status {
      return async ? upload_into_async(dst, kAux, values, after_mark) : upload_into(dst, kAux, values);
    };
    // the video stream's vectors are made for each of its runs of equal timestep (the single-stream phases' runs, `video.runs`); the audio stream has one
    ZB_TRY("upload video modulation",
           put(*s.video_vec, modulation_vectors(video_table, in.video_cross.scale_shift, in.video_cross.gate, Dv, video.runs.size())));
    ZB_TRY("upload audio modulation", put(*s.audio_vec, modulation_vectors(audio_table, in.audio_cross.scale_shift, in.audio_cross.gate, Da, 1)));
    if (!in.video_cross.tables_on_device) {
      ZB_TRY("upload video cross cos table", put(*s.video_cos, in.video_cross.cos));
      ZB_TRY("upload video cross sin table", put(*s.video_sin, in.video_cross.sin));
    }
    if (!in.audio_cross.tables_on_device) {
      ZB_TRY("upload audio cross cos table", put(*s.audio_cos, in.audio_cross.cos));
      ZB_TRY("upload audio cross sin table", put(*s.audio_sin, in.audio_cross.sin));
    }
    if (async) ZB_TRY("fence uploads", ctx->fence_uploads());
    scratch_fresh = false;
    rotation.valid = false;

    // Both directions read the streams as they are NOW; the updates are added after both attentions have run (the engine holds the
    // audio's update until the video has taken its own), so neither direction sees the other's result.
    const host::Buffer& video_x = *video.scratch.x;
    const host::Buffer& audio_x = *audio.scratch.x;

    // The video stream's modulated norm and its update, run by run: each run's rows take that run's own vectors (run r's five rows start at
    // r * kCrossTableRows of `video_vec`), the way Ltx25Block's modulate_runs and gated_residual_runs do for its own phases. One run is one call
    // over all the tokens, the call this function made before there were runs.
    const auto modulate_video = [&](std::uint32_t scale_slot, std::uint32_t shift_slot) -> Status {
      for (std::size_t r = 0; r < video.runs.size(); ++r) {
        const std::uint64_t first_vector = static_cast<std::uint64_t>(r) * kCrossTableRows;
        if (Status m = modulate(video_x, *s.video_mod, video.runs[r].first, video.runs[r].rows, Dv, true, *s.video_vec, first_vector + scale_slot,
                                first_vector + shift_slot);
            !m.ok()) {
          return m;
        }
      }
      return {};
    };
    const auto update_video = [&]() -> Status {
      for (std::size_t r = 0; r < video.runs.size(); ++r) {
        if (Status g = gated_residual(video_x, *s.a2v_out, video.runs[r].first, video.runs[r].rows, Dv, *s.video_vec,
                                      static_cast<std::uint64_t>(r) * kCrossTableRows + kCrossGate);
            !g.ok()) {
          return g;
        }
      }
      return {};
    };

    // ---- v2a: audio queries, video keys and values
    ZB_TRY("v2a audio norm", modulate(audio_x, *s.audio_mod, 0, Ta, Da, true, *s.audio_vec, kCrossScaleV2a, kCrossShiftV2a));
    if (capture) ZB_TRY("capture v2a audio norm", take(*audio_sink, "ca_in_v2a", *s.audio_mod, Ta * Da, act));
    ZB_TRY("v2a video norm", modulate_video(kCrossScaleV2a, kCrossShiftV2a));
    if (capture) ZB_TRY("capture v2a video norm", take(*video_sink, "ca_in_v2a", *s.video_mod, Tv * Dv, act));
    {
      AttentionPlan plan;
      plan.q = &v2a.linears[index_of(CrossLinearSlot::Query)];
      plan.k = &v2a.linears[index_of(CrossLinearSlot::Key)];
      plan.v = &v2a.linears[index_of(CrossLinearSlot::Value)];
      plan.out = &v2a.linears[index_of(CrossLinearSlot::Out)];
      plan.gate = &v2a.linears[index_of(CrossLinearSlot::Gate)];
      plan.q_norm = &v2a.norms[index_of(CrossVectorSlot::QueryNorm)];
      plan.k_norm = &v2a.norms[index_of(CrossVectorSlot::KeyNorm)];
      plan.q_cos = &*s.audio_cos;
      plan.q_sin = &*s.audio_sin;
      plan.k_cos = &*s.video_cos;
      plan.k_sin = &*s.video_sin;
      plan.tag = "_v2a";
      plan.q_input = &*s.audio_mod;
      plan.q_tokens = Ta;
      plan.kv_input = &*s.video_mod;
      plan.key_tokens = Tv;
      plan.result = &*s.v2a_out;
      ZB_TRY("v2a attention", attention(plan, s.v2a, audio_sink));
    }

    // ---- a2v: video queries, audio keys and values
    ZB_TRY("a2v video norm", modulate_video(kCrossScaleA2v, kCrossShiftA2v));
    if (capture) ZB_TRY("capture a2v video norm", take(*video_sink, "ca_in_a2v", *s.video_mod, Tv * Dv, act));
    ZB_TRY("a2v audio norm", modulate(audio_x, *s.audio_mod, 0, Ta, Da, true, *s.audio_vec, kCrossScaleA2v, kCrossShiftA2v));
    if (capture) ZB_TRY("capture a2v audio norm", take(*audio_sink, "ca_in_a2v", *s.audio_mod, Ta * Da, act));
    {
      AttentionPlan plan;
      plan.q = &a2v.linears[index_of(CrossLinearSlot::Query)];
      plan.k = &a2v.linears[index_of(CrossLinearSlot::Key)];
      plan.v = &a2v.linears[index_of(CrossLinearSlot::Value)];
      plan.out = &a2v.linears[index_of(CrossLinearSlot::Out)];
      plan.gate = &a2v.linears[index_of(CrossLinearSlot::Gate)];
      plan.q_norm = &a2v.norms[index_of(CrossVectorSlot::QueryNorm)];
      plan.k_norm = &a2v.norms[index_of(CrossVectorSlot::KeyNorm)];
      plan.q_cos = &*s.video_cos;
      plan.q_sin = &*s.video_sin;
      plan.k_cos = &*s.audio_cos;
      plan.k_sin = &*s.audio_sin;
      plan.tag = "_a2v";
      plan.q_input = &*s.video_mod;
      plan.q_tokens = Tv;
      plan.kv_input = &*s.audio_mod;
      plan.key_tokens = Ta;
      plan.result = &*s.a2v_out;
      ZB_TRY("a2v attention", attention(plan, s.a2v, video_sink));
    }

    // ---- the updates, each stream's with its own gate
    ZB_TRY("a2v update", update_video());
    ZB_TRY("v2a update", gated_residual(audio_x, *s.v2a_out, 0, Ta, Da, *s.audio_vec, kCrossGate));
    if (capture) {
      ZB_TRY("capture video after the cross attention", take(*video_sink, "x3", video_x, Tv * Dv, act));
      ZB_TRY("capture audio after the cross attention", take(*audio_sink, "x3", audio_x, Ta * Da, act));
    }
    return {};
  }
};

#undef ZB_TRY

}  // namespace

// ============================================================================================================ the block

struct Ltx25JointBlock::Impl {
  BlockDims video_dims;
  BlockDims audio_dims;
  CrossDims cross_dims;
  DType act;
  Ltx25Block video;
  Ltx25Block audio;
  CrossAttention cross;

  Impl(host::Context& context, const BlockDims& video_block, const BlockDims& audio_block, const CrossDims& cross_shape, DType activation,
       Ltx25Block video_stream, Ltx25Block audio_stream, BlockOptions options)
      : video_dims(video_block),
        audio_dims(audio_block),
        cross_dims(cross_shape),
        act(activation),
        video(std::move(video_stream)),
        audio(std::move(audio_stream)),
        cross(context, activation, std::move(options), cross_shape, video_block.dim, audio_block.dim),
        pool(context) {
    pool.configure(BankPool::config_from_env());
  }

  Result<JointBlockResult> run(const JointBlockInputs& in, bool capture, const JointCancelFn* cancel);
  Status reload(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights, const JointCancelFn* cancel);

  // The Q6_K caches of the three stages are told how many blocks to expect (Z-299): see Ltx25JointBlock::project_q6k_cache.
  void project_q6k_cache(std::uint32_t blocks);
  // What the caches hold and what their arenas cost, on stderr when asked for (Z-299): see Ltx25JointBlock::report_q6k_cache.
  void report_q6k_cache();
  // The caches given back (Z-268): see Ltx25JointBlock::release_q6k_cache.
  bool release_q6k_cache();
  // The scratch given back (Z-320): see Ltx25JointBlock::release_scratch.
  void release_scratch();

  // Streaming (ABI 1.10): see Ltx25JointBlock::prefetch.
  bool can_prefetch();
  Status prefetch(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights, std::uint64_t after_mark,
                  const JointCancelFn* cancel);
  Status activate_prefetched();
  bool has_prefetched() const noexcept { return prefetched; }
  // The stream's staged set: the block's own standby holders were filled by `prefetch` and wait for `activate_prefetched`. Only those two (and the
  // restore at the end of `bank_prefetch`, which hands the stream's set back as it found it) write it, so the bank (`bank_release`,
  // `undo_bank_activation`) and `weights_unsettled` (which is about the layers the block runs on, not the ones it has staged) are independent of it
  // by that rule and not by luck.
  bool prefetched{false};
  // The body of the activation, for the set the block's standby holders hold now: `keep` leaves the set complete (see StageOps::activate_layer).
  Status activate_standby(bool keep);

  // ---- the resident bank (Z-188). Complete standby sets, one for each block the bank holds, kept on the device between the forwards of a job so that
  // a block of the bank is formed from them (DEQUANT_INT8 and a few swaps, no copy over the link) instead of streamed. A set is filled by the very
  // prefetch that fills the block's own standby (exchanged in for the purpose), and activated by the very code that activates that (exchanged in, with
  // `keep`), so that what the bank holds is what the stream would have staged, byte for byte. The slots are the blocks [0, bank.size()).
  struct BankSlot {
    BlockImpl::StandbyBundle video, audio;
    CrossAttention::StandbyBundle cross;
    std::uint64_t bytes{0};
  };
  // Where the slots' buffers are cut from (Z-315): a few large arenas, so that giving the bank back is a few frees (see BankPool). Declared before
  // `bank`, whose buffers are views of them: the views go first, and an arena goes with its last view.
  BankPool pool;
  std::vector<BankSlot> bank;
  // The slot whose activation is outstanding (the block's buffers hold what the slot gave: the slot holds what they held), or -1. Anything that
  // writes the block's buffers or swaps into them undoes it first.
  std::int64_t bank_active{-1};
  // True from the moment the block's own weights begin to be replaced (a reload, an activation) until the replacement is whole. A reload that was
  // refused or cancelled, or an activation that failed partway, leaves layers of one block beside layers of another, and the block must be reloaded
  // (or activated, from a set that was prefetched whole) before it runs again; until then it refuses to run, by name, instead of computing a
  // plausible number from the mix. A bank given up after a failed activation leaves the block in exactly this state.
  bool weights_unsettled{false};
  void exchange_standby(BankSlot& slot);
  void undo_bank_activation();
  Status bank_prefetch(std::uint32_t index, BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights,
                       std::uint64_t after_mark, const JointCancelFn* cancel);
  Status bank_activate(std::uint32_t index);
  void bank_release();

  // A run in two parts: everything the block does is queued, then the stream is waited for (and fetched, if asked).
  Status queue(const JointBlockInputs& in, bool capture, const JointCancelFn* cancel, BlockResult& video_result, BlockResult& audio_result);
  Status finish(bool capture, bool download, BlockResult& video_result, BlockResult& audio_result);
};

Status Ltx25JointBlock::Impl::reload(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights,
                                     const JointCancelFn* cancel) {
  // The cancel poll during a load: asked between the three parts, so a request is not held for a whole block.
  const auto stop = [&]() -> Status {
    if (host::ask_cancel(cancel, "a block's reload")) return make_error(Errc::Cancelled, "cancelled");
    return {};
  };
  // the weights are written into the block's own buffers: a bank slot that lent its own is given them back first, or the write would be the slot's
  undo_bank_activation();
  if (Status s = stop(); !s.ok()) return s;
  // from here the block's own layers are being replaced: a refusal or a cancel anywhere below leaves it unsettled until a reload completes
  weights_unsettled = true;
  // Z-488 leg 2: the reads of the block's own layers ask the cancel between slices (ltx25_weight_load.hpp), under a site of their
  // own so that the three asks at the part boundaries and the asks inside the reads can be told apart. Until this scope a reload's
  // layer reads were one call each with no ask inside (ScopedDecodeCancel was built by the two creates and nowhere else), and the
  // first block of a streamed run is the 1,521.2 ms gap in Cursor's full cold-load gauge. A cancel inside a read leaves the block
  // unsettled, exactly as one at a part boundary does.
  const detail::ScopedDecodeCancel decode_scope(cancel, "a block's reload, inside its reads");
  if (Status s = video.reload(video_weights); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = stop(); !s.ok()) return s;
  if (Status s = audio.reload(audio_weights); !s.ok()) return joint_error("audio stream", std::move(s).take_error());
  if (Status s = stop(); !s.ok()) return s;

  // the cross attention's layers into the buffers create made (each stream's block has synchronized the context, and the queue is in order)
  cross.rotation.valid = false;
  struct DirectionSpec {
    CrossDirection direction;
    CrossAttention::Direction* into;
    std::uint32_t query_width;
    std::uint32_t key_width;
  };
  const DirectionSpec directions[] = {
      {CrossDirection::AudioToVideo, &cross.a2v, video_dims.dim, audio_dims.dim},
      {CrossDirection::VideoToAudio, &cross.v2a, audio_dims.dim, video_dims.dim},
  };
  for (const DirectionSpec& spec : directions) {
    for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
      const auto slot = static_cast<CrossLinearSlot>(i);
      const std::string what = strf("layer '%s.%s'", cross_module_name(spec.direction), cross_linear_slot_name(slot));
      const LayerShape want = expected_shape(slot, cross_dims, spec.query_width, spec.key_width);
      if (Status s = cross.reload_layer(
              spec.into->linears[i], what, want.out, want.in, [&] { return cross_weights.linear_blockquant(spec.direction, slot); },
              [&] { return cross_weights.linear_quantized(spec.direction, slot); },
              [&] { return cross_weights.linear_encoded(spec.direction, slot, act); }, cross.decoded);
          !s.ok()) {
        return s;
      }
      Result<std::vector<LowRankFactors>> adapters = cross_weights.adapters(spec.direction, slot);
      if (!adapters) {
        Error e = std::move(adapters).take_error();
        e.message = what + " adapters: " + e.message;
        return e;
      }
      if (Status s = cross.refill_branches(spec.into->linears[i], what, adapters.value()); !s.ok()) return s;
    }
    for (const CrossVectorSlot slot : {CrossVectorSlot::QueryNorm, CrossVectorSlot::KeyNorm}) {
      const std::string what = strf("vector '%s.%s'", cross_module_name(spec.direction), cross_vector_slot_name(slot));
      Result<std::vector<float>> values = cross_weights.vector(spec.direction, slot);
      if (!values) {
        Error e = std::move(values).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (values.value().size() != cross_dims.inner()) {
        return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %u", what.c_str(),
                                                      static_cast<unsigned long long>(values.value().size()), cross_dims.inner()));
      }
      if (Status s = cross.upload_into(spec.into->norms[index_of(slot)], kAux, values.value()); !s.ok()) {
        Error e = std::move(s).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
    }
  }
  const struct {
    Stream stream;
    std::uint64_t width;
    std::vector<float>* into;
  } tables[] = {
      {Stream::Video, static_cast<std::uint64_t>(kCrossTableRows) * video_dims.dim, &cross.video_table},
      {Stream::Audio, static_cast<std::uint64_t>(kCrossTableRows) * audio_dims.dim, &cross.audio_table},
  };
  for (const auto& table : tables) {
    const std::string what = strf("vector '%s'", cross_table_name(table.stream));
    Result<std::vector<float>> values = cross_weights.table(table.stream);
    if (!values) {
      Error e = std::move(values).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    if (values.value().size() != table.width) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %llu", what.c_str(),
                                                    static_cast<unsigned long long>(values.value().size()),
                                                    static_cast<unsigned long long>(table.width)));
    }
    *table.into = std::move(values).value();
  }
  weights_unsettled = false;
  return {};
}

Status Ltx25JointBlock::Impl::queue(const JointBlockInputs& in, bool capture, const JointCancelFn* cancel, BlockResult& vres, BlockResult& ares) {
  // fail closed: layers of two blocks side by side would give a number that looks like a result (see weights_unsettled)
  if (weights_unsettled) {
    return make_error(Errc::Internal,
                      "LTX 2.5 joint block: the block's weights were left half replaced by a reload or an activation that did not complete, and it has "
                      "not been reloaded since (it will not run on a mix of two blocks)");
  }
  // The video stream may hold runs of tokens with their own timestep (image conditioning: v.prepare checks them against the block's limit); the
  // audio stream is one run, as the route never conditions it.
  if (in.audio.run_rows.size() > 1) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 joint block: one run of tokens for the audio stream (it has %zu)", in.audio.run_rows.size()));
  }
  if (in.video.async_uploads != in.audio.async_uploads || in.video.uploads_after_mark != in.audio.uploads_after_mark) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 joint block: the two streams take the same asynchronous-upload setting (BlockInputs::async_uploads, "
                                             "uploads_after_mark)");
  }
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  // The cancel poll: asked between the block's stages, so a request lands within one stage. Each ask is named for the stage it follows (poll_site.hpp).
  const auto stop = [&](const char* site) -> Status {
    if (host::ask_cancel(cancel, site)) return make_error(Errc::Cancelled, "cancelled");
    return {};
  };

  // everything is checked and sized before anything runs
  if (Status s = v.prepare(in.video); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = a.prepare(in.audio); !s.ok()) return joint_error("audio stream", std::move(s).take_error());
  if (Status s = cross.check(in); !s.ok()) return s;
  if (Status s = cross.ensure_scratch(in.video.tokens, in.audio.tokens, static_cast<std::uint32_t>(v.runs.size()));
      !s.ok()) {
    return joint_error("cross attention scratch buffers", std::move(s).take_error());
  }

  if (Status s = stop("a block, before its first stage"); !s.ok()) return s;
  if (Status s = v.begin(in.video); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = a.begin(in.audio); !s.ok()) return joint_error("audio stream", std::move(s).take_error());
  if (Status s = stop("a block, after both streams began"); !s.ok()) return s;
  if (Status s = v.attention_phase(in.video, capture, vres); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = stop("a block, after the video attention"); !s.ok()) return s;
  if (Status s = a.attention_phase(in.audio, capture, ares); !s.ok()) return joint_error("audio stream", std::move(s).take_error());
  if (Status s = stop("a block, after the audio attention"); !s.ok()) return s;
  if (Status s = cross.run(v, a, in, capture, vres.stages, ares.stages); !s.ok()) return s;
  if (Status s = stop("a block, after the cross attention"); !s.ok()) return s;
  if (Status s = v.feed_forward_phase(in.video, capture, vres); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = stop("a block, after the video feed-forward"); !s.ok()) return s;
  if (Status s = a.feed_forward_phase(in.audio, capture, ares); !s.ok()) return joint_error("audio stream", std::move(s).take_error());
  return stop("a block, after the audio feed-forward");
}

Status Ltx25JointBlock::Impl::finish(bool capture, bool download, BlockResult& vres, BlockResult& ares) {
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  if (Status s = v.finish(capture, vres, download); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = a.finish(capture, ares, download); !s.ok()) return joint_error("audio stream", std::move(s).take_error());
  return {};
}

Result<JointBlockResult> Ltx25JointBlock::Impl::run(const JointBlockInputs& in, bool capture, const JointCancelFn* cancel) {
  const auto started = std::chrono::steady_clock::now();
  BlockResult vres, ares;
  if (Status s = queue(in, capture, cancel, vres, ares); !s.ok()) return std::move(s).take_error();
  if (Status s = finish(capture, true, vres, ares); !s.ok()) return std::move(s).take_error();

  JointBlockResult result;
  result.video = std::move(vres.x);
  result.audio = std::move(ares.x);
  result.video_stages = std::move(vres.stages);
  result.audio_stages = std::move(ares.stages);
  result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return result;
}

// ------------------------------------------------------------------------------------------------------ the Q6_K caches

void Ltx25JointBlock::Impl::project_q6k_cache(std::uint32_t blocks) {
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  for (detail::StageOps* ops : {static_cast<detail::StageOps*>(&v), static_cast<detail::StageOps*>(&a), static_cast<detail::StageOps*>(&cross)}) {
    ops->q6k_cache_project(blocks);
  }
}

void Ltx25JointBlock::Impl::report_q6k_cache() {
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  detail::StageOps* const stages[] = {static_cast<detail::StageOps*>(&v), static_cast<detail::StageOps*>(&a), static_cast<detail::StageOps*>(&cross)};
  const char* const names[] = {"video", "audio", "cross attention"};
  for (std::size_t i = 0; i < 3; ++i) stages[i]->q6k_cache_report(names[i]);
}

bool Ltx25JointBlock::Impl::release_q6k_cache() {
  if (has_prefetched()) return false;  // a standby set staged from a cache names an entry of it
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  (void)cross.ctx->synchronize();  // nothing that reads an arena is still on the device when its buffer goes
  for (detail::StageOps* ops : {static_cast<detail::StageOps*>(&v), static_cast<detail::StageOps*>(&a), static_cast<detail::StageOps*>(&cross)}) {
    ops->q6k_cache_release();
  }
  return true;
}

void Ltx25JointBlock::Impl::release_scratch() {
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  (void)cross.ctx->synchronize();  // nothing that reads or writes a scratch buffer is still on the device when it goes
  // the buffers a run sizes by its tokens, in the three stages: a stage's own set (the streams' stand in the block's Scratch, the cross attention's in
  // its own), what the attention scratches inside them hold, and what the stage ops keep for the largest call (rotation, quantization, adapters)
  v.scratch = BlockImpl::Scratch{};
  a.scratch = BlockImpl::Scratch{};
  cross.scratch = CrossAttention::Scratch{};
  for (detail::StageOps* ops : {static_cast<detail::StageOps*>(&v), static_cast<detail::StageOps*>(&a), static_cast<detail::StageOps*>(&cross)}) {
    ops->release_activation_scratch();
  }
}

// ------------------------------------------------------------------------------------------------------ streaming ahead

bool Ltx25JointBlock::Impl::can_prefetch() {
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  for (detail::StageOps* ops : {static_cast<detail::StageOps*>(&v), static_cast<detail::StageOps*>(&a), static_cast<detail::StageOps*>(&cross)}) {
    // Either device decode serves a standby: the int8 rows of a safetensors checkpoint, or the Q6_K blocks of a GGUF one.
    if (!ops->probe_device_decode().ok() || !ops->probe_q6k_decode().ok()) return false;
    if (ops->device_decode != detail::StageOps::DeviceDecode::Yes && ops->q6k_decode != detail::StageOps::DeviceDecode::Yes) return false;
  }
  return true;
}

Status Ltx25JointBlock::Impl::prefetch(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights,
                                       std::uint64_t after_mark, const JointCancelFn* cancel) {
  const auto stop = [&]() -> Status {
    if (host::ask_cancel(cancel, "a block's weights streaming in")) return make_error(Errc::Cancelled, "cancelled");
    return {};
  };
  prefetched = false;
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  if (Status s = stop(); !s.ok()) return s;
  if (Status s = v.prefetch(video_weights, after_mark); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = stop(); !s.ok()) return s;
  if (Status s = a.prefetch(audio_weights, after_mark); !s.ok()) return joint_error("audio stream", std::move(s).take_error());
  if (Status s = stop(); !s.ok()) return s;

  // the cross attention: the layers, the norm weights of both directions, the two tables
  cross.standby.ready = false;
  struct DirectionSpec {
    CrossDirection direction;
    CrossAttention::Direction* into;
    std::size_t index;
    std::uint32_t query_width;
    std::uint32_t key_width;
  };
  const DirectionSpec directions[] = {
      {CrossDirection::AudioToVideo, &cross.a2v, 0, video_dims.dim, audio_dims.dim},
      {CrossDirection::VideoToAudio, &cross.v2a, 1, audio_dims.dim, video_dims.dim},
  };
  for (const DirectionSpec& spec : directions) {
    for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
      const auto slot = static_cast<CrossLinearSlot>(i);
      const std::string what = strf("layer '%s.%s'", cross_module_name(spec.direction), cross_linear_slot_name(slot));
      const LayerShape want = expected_shape(slot, cross_dims, spec.query_width, spec.key_width);
      if (Status s = cross.prefetch_layer(
              spec.into->linears[i], what, want.out, want.in, [&] { return cross_weights.linear_blockquant(spec.direction, slot); },
              [&] { return cross_weights.linear_quantized(spec.direction, slot); },
              [&] { return cross_weights.linear_encoded(spec.direction, slot, act); }, after_mark);
          !s.ok()) {
        return s;
      }
      Result<std::vector<LowRankFactors>> adapters = cross_weights.adapters(spec.direction, slot);
      if (!adapters) {
        Error e = std::move(adapters).take_error();
        e.message = what + " adapters: " + e.message;
        return e;
      }
      if (Status s = cross.prefetch_branches(spec.into->linears[i], what, adapters.value(), after_mark); !s.ok()) return s;
    }
    std::vector<std::optional<host::Buffer>>& standby_norms = cross.standby.norms[spec.index];
    if (standby_norms.size() != spec.into->norms.size()) standby_norms.resize(spec.into->norms.size());
    for (const CrossVectorSlot slot : {CrossVectorSlot::QueryNorm, CrossVectorSlot::KeyNorm}) {
      const std::string what = strf("vector '%s.%s'", cross_module_name(spec.direction), cross_vector_slot_name(slot));
      Result<std::vector<float>> values = cross_weights.vector(spec.direction, slot);
      if (!values) {
        Error e = std::move(values).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (values.value().size() != cross_dims.inner()) {
        return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %u", what.c_str(),
                                                      static_cast<unsigned long long>(values.value().size()), cross_dims.inner()));
      }
      if (Status s = cross.prefetch_vector(standby_norms[index_of(slot)], spec.into->norms[index_of(slot)], kAux, values.value(), after_mark);
          !s.ok()) {
        Error e = std::move(s).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
    }
  }
  const struct {
    Stream stream;
    std::uint64_t width;
    std::vector<float>* into;
  } tables[] = {
      {Stream::Video, static_cast<std::uint64_t>(kCrossTableRows) * video_dims.dim, &cross.standby.video_table},
      {Stream::Audio, static_cast<std::uint64_t>(kCrossTableRows) * audio_dims.dim, &cross.standby.audio_table},
  };
  for (const auto& table : tables) {
    const std::string what = strf("vector '%s'", cross_table_name(table.stream));
    Result<std::vector<float>> values = cross_weights.table(table.stream);
    if (!values) {
      Error e = std::move(values).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    if (values.value().size() != table.width) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %llu", what.c_str(),
                                                    static_cast<unsigned long long>(values.value().size()),
                                                    static_cast<unsigned long long>(table.width)));
    }
    *table.into = std::move(values).value();
  }
  cross.standby.ready = true;
  prefetched = true;
  return {};
}

Status Ltx25JointBlock::Impl::activate_standby(bool keep) {
  BlockImpl& v = detail::BlockAccess::impl(video);
  BlockImpl& a = detail::BlockAccess::impl(audio);
  if (Status s = v.activate(keep); !s.ok()) return joint_error("video stream", std::move(s).take_error());
  if (Status s = a.activate(keep); !s.ok()) return joint_error("audio stream", std::move(s).take_error());

  CrossAttention::Direction* const into[2] = {&cross.a2v, &cross.v2a};
  const CrossDirection directions[2] = {CrossDirection::AudioToVideo, CrossDirection::VideoToAudio};
  for (std::size_t d = 0; d < 2; ++d) {
    for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
      const std::string what =
          strf("layer '%s.%s'", cross_module_name(directions[d]), cross_linear_slot_name(static_cast<CrossLinearSlot>(i)));
      if (Status s = cross.activate_layer(into[d]->linears[i], what, cross.decoded, keep); !s.ok()) return s;
    }
    for (std::size_t n = 0; n < into[d]->norms.size(); ++n) std::swap(into[d]->norms[n], *cross.standby.norms[d][n]);
  }
  if (keep) {
    cross.video_table = cross.standby.video_table;
    cross.audio_table = cross.standby.audio_table;
  } else {
    cross.video_table = std::move(cross.standby.video_table);
    cross.audio_table = std::move(cross.standby.audio_table);
    cross.standby.ready = false;
  }
  cross.rotation.valid = false;
  return {};
}

Status Ltx25JointBlock::Impl::activate_prefetched() {
  // a bank slot that lent its buffers to the block takes them back before the stream's set is swapped into them
  undo_bank_activation();
  if (!prefetched) return make_error(Errc::Internal, "LTX 2.5 joint block: a block was activated and none had been prefetched");
  // what is queued on the compute stream from here on (the forming of the weights, then the block's own work) waits for the copies queued so far
  if (Status s = cross.ctx->fence_uploads(); !s.ok()) return joint_error("activation", std::move(s).take_error());
  weights_unsettled = true;  // the swaps below replace the block's layers one by one: a failure part of the way leaves it on a mix
  if (Status s = activate_standby(false); !s.ok()) {
    // the staged set was swapped in part, so it is not a whole set any more: a second activation from it would swap the first part back out. The
    // block stays unsettled until it is reloaded, or a new prefetch stages a whole set and that is activated.
    prefetched = false;
    return s;
  }
  weights_unsettled = false;
  prefetched = false;
  return {};
}

// ------------------------------------------------------------------------------------------------------ the resident bank

void Ltx25JointBlock::Impl::exchange_standby(BankSlot& slot) {
  detail::BlockAccess::impl(video).exchange_standby(slot.video);
  detail::BlockAccess::impl(audio).exchange_standby(slot.audio);
  cross.exchange_standby(slot.cross);
}

void Ltx25JointBlock::Impl::undo_bank_activation() {
  if (bank_active < 0) return;
  BankSlot& slot = bank[static_cast<std::size_t>(bank_active)];
  bank_active = -1;
  exchange_standby(slot);
  detail::BlockAccess::impl(video).deactivate();
  detail::BlockAccess::impl(audio).deactivate();
  cross.deactivate();
  exchange_standby(slot);
}

namespace {

// What a slot holds on the device, and whether the bank can keep it.
struct SlotFacts {
  std::uint64_t bytes{0};
  bool keepable{true};
};

SlotFacts facts_of(const std::vector<LinearDevice::Standby>& layers, SlotFacts in) {
  for (const LinearDevice::Standby& standby : layers) {
    in.bytes += detail::StageOps::standby_bytes(standby);
    in.keepable = in.keepable && detail::StageOps::standby_keepable(standby);
  }
  return in;
}

SlotFacts facts_of(const std::vector<std::optional<host::Buffer>>& vectors, SlotFacts in) {
  for (const std::optional<host::Buffer>& buffer : vectors) {
    if (buffer) in.bytes += buffer->size_bytes();
  }
  return in;
}

// The bank's pool, installed on the block's three stages for as long as this object lives (Z-315): the standby buffers they stage in that time are
// cut from the pool's arenas. Whatever way the prefetch returns, the stages allocate as they did before.
class PoolScope {
 public:
  PoolScope(BankPool& pool, std::array<detail::StageOps*, 3> stages) : stages_(stages) {
    for (detail::StageOps* stage : stages_) stage->standby_pool = &pool;
  }
  ~PoolScope() {
    for (detail::StageOps* stage : stages_) stage->standby_pool = nullptr;
  }
  PoolScope(const PoolScope&) = delete;
  PoolScope& operator=(const PoolScope&) = delete;

 private:
  std::array<detail::StageOps*, 3> stages_;
};

}  // namespace

Status Ltx25JointBlock::Impl::bank_prefetch(std::uint32_t index, BlockWeightSource& video_weights, BlockWeightSource& audio_weights,
                                            CrossWeightSource& cross_weights, std::uint64_t after_mark, const JointCancelFn* cancel) {
  // The slots fill in order, [0, bank.size()). A bank given up after a failed activation is empty, and what comes after it is slot 0 again: nothing
  // refills one slot of a bank that has lost another (a partial recovery would need the bank to say that it was invalidated, not just that it is empty).
  if (index != bank.size()) {
    return make_error(Errc::Internal, strf("LTX 2.5 joint block: bank slot %u was asked for and the bank holds %zu (the slots fill in order)", index,
                                           bank.size()));
  }
  // the slot is exchanged in for the prefetch: the block's standby holders are the slot's own (empty) buffers while it runs, and the stream's set
  // (which may hold a block that waits for its turn) is back, untouched, when it is done
  const bool staged = prefetched;
  bank.emplace_back();
  BankSlot& slot = bank.back();
  exchange_standby(slot);
  Status status;
  {
    // for this prefetch alone the three stages cut their standby buffers from the bank's arenas (Z-315): the stream's own prefetches, which keep
    // and reuse the block's standby set, allocate as they always did. The slot begins: its private pieces get an arena of the slot's own.
    pool.begin_slot();
    const PoolScope pooled(pool, {&detail::BlockAccess::impl(video), &detail::BlockAccess::impl(audio), &cross});
    status = prefetch(video_weights, audio_weights, cross_weights, after_mark, cancel);
  }
  const bool filled = prefetched;
  exchange_standby(slot);
  prefetched = staged;
  if (status.ok() && !filled) status = make_error(Errc::Internal, "LTX 2.5 joint block: the prefetch of a bank slot staged nothing");
  SlotFacts facts;
  if (status.ok()) {
    facts = facts_of(slot.video.linear, facts);
    facts = facts_of(slot.audio.linear, facts);
    for (const std::vector<LinearDevice::Standby>& direction : slot.cross.linear) facts = facts_of(direction, facts);
    facts = facts_of(slot.video.block.norms, facts);
    facts = facts_of(slot.audio.block.norms, facts);
    for (const std::vector<std::optional<host::Buffer>>& norms : slot.cross.cross.norms) facts = facts_of(norms, facts);
    if (!facts.keepable) {
      status = make_error(Errc::Unsupported, "LTX 2.5 joint block: a layer of this block waits as Q6_K blocks, which the resident bank does not keep");
    }
  }
  if (!status.ok()) {
    // a slot that was not filled whole is not kept (a copy of it may be on its way: nothing reads it, and the device is waited for before it is freed)
    (void)cross.ctx->synchronize();
    bank.pop_back();
    // the dropped slot's views are gone, and an arena only it used goes now with the pool's hold; the bytes it had in an arena shared with the slot
    // before it stay where they are, unused, until the bank is given back (the caller closes a bank that failed to grow, so nothing is placed after them)
    pool.reset();
    return status;
  }
  slot.bytes = facts.bytes;
  return {};
}

Status Ltx25JointBlock::Impl::bank_activate(std::uint32_t index) {
  if (index >= bank.size()) {
    return make_error(Errc::Internal, strf("LTX 2.5 joint block: bank slot %u was activated and the bank holds %zu", index, bank.size()));
  }
  // a slot that lent its buffers to the block takes them back first (the next slot's swaps need them where they were)
  undo_bank_activation();
  // what is queued on the compute stream from here on (the forming of the weights, then the block's own work) waits for the copies queued so far:
  // the slot's own, in the pass that filled it
  if (Status s = cross.ctx->fence_uploads(); !s.ok()) return joint_error("activation", std::move(s).take_error());
  BankSlot& slot = bank[index];
  exchange_standby(slot);
  weights_unsettled = true;  // see activate_prefetched
  Status status = activate_standby(true);
  exchange_standby(slot);
  if (!status.ok()) {
    // part of the slot's swaps were made and part were not: it cannot be undone as a whole, so the bank is given up and the block stays unsettled
    // (it refuses to run until it is reloaded or activated whole, as after any failed activation)
    bank_active = -1;
    (void)cross.ctx->synchronize();
    bank.clear();
    pool.reset();
    return status;
  }
  weights_unsettled = false;
  bank_active = static_cast<std::int64_t>(index);
  return {};
}

void Ltx25JointBlock::Impl::bank_release() {
  undo_bank_activation();
  if (bank.empty()) return;
  (void)cross.ctx->synchronize();  // nothing that reads a slot is still on the device when its buffers go
  bank.clear();
  bank.shrink_to_fit();
  pool.reset();  // the views are gone: the arenas go with the pool's hold (a few frees, and not one for each of the slots' buffers)
}

// ================================================================================================================ public

Ltx25JointBlock::Ltx25JointBlock(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25JointBlock::Ltx25JointBlock(Ltx25JointBlock&&) noexcept = default;
Ltx25JointBlock& Ltx25JointBlock::operator=(Ltx25JointBlock&&) noexcept = default;
Ltx25JointBlock::~Ltx25JointBlock() = default;

const BlockDims& Ltx25JointBlock::video_dims() const noexcept { return impl_->video_dims; }
const BlockDims& Ltx25JointBlock::audio_dims() const noexcept { return impl_->audio_dims; }
const CrossDims& Ltx25JointBlock::cross_dims() const noexcept { return impl_->cross_dims; }
DType Ltx25JointBlock::activation() const noexcept { return impl_->act; }

Result<JointBlockResult> Ltx25JointBlock::run(const JointBlockInputs& inputs, bool capture_stages, const JointCancelFn* cancel) {
  return impl_->run(inputs, capture_stages, cancel);
}

Status Ltx25JointBlock::reload(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights,
                               const JointCancelFn* cancel) {
  return impl_->reload(video_weights, audio_weights, cross_weights, cancel);
}

bool Ltx25JointBlock::can_prefetch() { return impl_->can_prefetch(); }

Status Ltx25JointBlock::prefetch(BlockWeightSource& video_weights, BlockWeightSource& audio_weights, CrossWeightSource& cross_weights,
                                 std::uint64_t after_mark, const JointCancelFn* cancel) {
  return impl_->prefetch(video_weights, audio_weights, cross_weights, after_mark, cancel);
}

bool Ltx25JointBlock::has_prefetched() const noexcept { return impl_->has_prefetched(); }

Status Ltx25JointBlock::activate_prefetched() { return impl_->activate_prefetched(); }

std::uint32_t Ltx25JointBlock::bank_slots() const noexcept { return static_cast<std::uint32_t>(impl_->bank.size()); }

std::uint64_t Ltx25JointBlock::bank_bytes() const noexcept {
  std::uint64_t bytes = 0;
  for (const Impl::BankSlot& slot : impl_->bank) bytes += slot.bytes;
  return bytes;
}

Status Ltx25JointBlock::bank_prefetch(std::uint32_t slot, BlockWeightSource& video_weights, BlockWeightSource& audio_weights,
                                      CrossWeightSource& cross_weights, std::uint64_t after_mark, const JointCancelFn* cancel) {
  return impl_->bank_prefetch(slot, video_weights, audio_weights, cross_weights, after_mark, cancel);
}

Status Ltx25JointBlock::bank_activate(std::uint32_t slot) { return impl_->bank_activate(slot); }

void Ltx25JointBlock::bank_release() { impl_->bank_release(); }

void Ltx25JointBlock::set_bank_reserve(std::uint64_t bytes) { impl_->pool.set_reserve(bytes); }

void Ltx25JointBlock::project_bank(std::uint32_t slots) { impl_->pool.project(slots); }

std::uint64_t Ltx25JointBlock::bank_slack_bytes() const noexcept { return impl_->pool.slack_bytes(); }

void Ltx25JointBlock::project_q6k_cache(std::uint32_t blocks) { impl_->project_q6k_cache(blocks); }

void Ltx25JointBlock::report_q6k_cache() { impl_->report_q6k_cache(); }

bool Ltx25JointBlock::release_q6k_cache() { return impl_->release_q6k_cache(); }

void Ltx25JointBlock::release_scratch() { impl_->release_scratch(); }

Status Ltx25JointBlock::queue(const JointBlockInputs& inputs, const JointCancelFn* cancel) {
  BlockResult video_result, audio_result;
  return impl_->queue(inputs, false, cancel, video_result, audio_result);
}

Result<JointBlockResult> Ltx25JointBlock::finish(bool download) {
  BlockResult video_result, audio_result;
  if (Status s = impl_->finish(false, download, video_result, audio_result); !s.ok()) return std::move(s).take_error();
  JointBlockResult result;
  result.video = std::move(video_result.x);
  result.audio = std::move(audio_result.x);
  return result;
}

WeightDecodeCounts Ltx25JointBlock::weight_decode_counts() const noexcept {
  const WeightDecodeCounts video = impl_->video.weight_decode_counts();
  const WeightDecodeCounts audio = impl_->audio.weight_decode_counts();
  const WeightDecodeCounts& cross = impl_->cross.decoded;
  return {video.device_layers + audio.device_layers + cross.device_layers, video.host_layers + audio.host_layers + cross.host_layers};
}

Result<Ltx25JointBlock> Ltx25JointBlock::create(host::Context& context, const BlockDims& video, const BlockDims& audio, const CrossDims& cross,
                                                DType activation, BlockWeightSource& video_weights, BlockWeightSource& audio_weights,
                                                CrossWeightSource& cross_weights, BlockOptions options, const JointCancelFn* cancel) {
  // The cancel poll during a load: asked between the uploads, so a request is not held for a whole block.
  const auto stop = [&]() -> Result<std::monostate> {
    if (host::ask_cancel(cancel, "a block's creation")) return make_error(Errc::Cancelled, "cancelled");
    return std::monostate{};
  };
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 joint block: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  if (cross.heads == 0 || cross.head_dim == 0) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 joint block: the cross attention needs at least one head of at least one element");
  }
  if (cross.head_dim % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 joint block: the cross attention's head_dim %u must be even (split RoPE rotates halves)", cross.head_dim));
  }
  if (!(cross.norm_eps >= 0.0F) || !std::isfinite(cross.norm_eps)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 joint block: the cross attention's norm_eps must be finite and not negative");
  }

  if (auto s = stop(); !s) return std::move(s).take_error();
  Result<Ltx25Block> video_block = Ltx25Block::create(context, video, activation, video_weights, options);
  if (!video_block) return joint_error("video stream", std::move(video_block).take_error());
  if (auto s = stop(); !s) return std::move(s).take_error();
  Result<Ltx25Block> audio_block = Ltx25Block::create(context, audio, activation, audio_weights, options);
  if (!audio_block) return joint_error("audio stream", std::move(audio_block).take_error());

  auto impl = std::make_unique<Impl>(context, video, audio, cross, activation, std::move(video_block).value(), std::move(audio_block).value(), options);
  CrossAttention& attention = impl->cross;

  // W8A8 or W8A16 for the cross attention's int8 layers, as the two streams' blocks decided for theirs (the same option, the same variable)
  Result<bool> int8_layers = attention.decide_ltx_int8_layers();
  if (!int8_layers) return joint_error("cross attention", std::move(int8_layers).take_error());

  // each direction's layers, one at a time: the int8 rows as they are for a layer that runs W8A8, else decode, convert; upload, drop the host copy
  struct DirectionSpec {
    CrossDirection direction;
    CrossAttention::Direction* into;
    std::uint32_t query_width;
    std::uint32_t key_width;
  };
  const DirectionSpec directions[] = {
      {CrossDirection::AudioToVideo, &attention.a2v, video.dim, audio.dim},
      {CrossDirection::VideoToAudio, &attention.v2a, audio.dim, video.dim},
  };
  for (const DirectionSpec& spec : directions) {
    if (auto s = stop(); !s) return std::move(s).take_error();
    spec.into->linears.reserve(kCrossLinearSlotCount);
    for (std::size_t i = 0; i < kCrossLinearSlotCount; ++i) {
      const auto slot = static_cast<CrossLinearSlot>(i);
      const std::string what = strf("layer '%s.%s'", cross_module_name(spec.direction), cross_linear_slot_name(slot));
      const LayerShape want = expected_shape(slot, cross, spec.query_width, spec.key_width);
      Result<LinearDevice> device = attention.upload_stage_layer(
          what, int8_layers.value(), want.out, want.in, [&] { return cross_weights.linear_quantized(spec.direction, slot); },
          [&] { return cross_weights.linear_encoded(spec.direction, slot, activation); });
      if (!device) return std::move(device).take_error();
      // the adapters that ride beside the layer (none unless the weight source is given some)
      Result<std::vector<LowRankFactors>> adapters = cross_weights.adapters(spec.direction, slot);
      if (!adapters) {
        Error e = std::move(adapters).take_error();
        e.message = what + " adapters: " + e.message;
        return e;
      }
      if (Status s = attention.refill_branches(device.value(), what, adapters.value()); !s.ok()) return std::move(s).take_error();
      spec.into->linears.push_back(std::move(device).value());
    }  // the layer's host copy is gone here, before the next one is read

    spec.into->norms.reserve(kCrossVectorSlotCount);
    for (const CrossVectorSlot slot : {CrossVectorSlot::QueryNorm, CrossVectorSlot::KeyNorm}) {
      const std::string what = strf("vector '%s.%s'", cross_module_name(spec.direction), cross_vector_slot_name(slot));
      Result<std::vector<float>> values = cross_weights.vector(spec.direction, slot);
      if (!values) {
        Error e = std::move(values).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      if (values.value().size() != cross.inner()) {
        return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %u", what.c_str(),
                                                      static_cast<unsigned long long>(values.value().size()), cross.inner()));
      }
      Result<host::Buffer> buffer = attention.upload_new(kAux, values.value());
      if (!buffer) return std::move(buffer).take_error();
      spec.into->norms.push_back(std::move(buffer).value());
    }
  }

  // the two modulation tables stay on the host: the block adds the cross conditioning to them there
  const struct {
    Stream stream;
    std::uint64_t width;
    std::vector<float>* into;
  } tables[] = {
      {Stream::Video, static_cast<std::uint64_t>(kCrossTableRows) * video.dim, &attention.video_table},
      {Stream::Audio, static_cast<std::uint64_t>(kCrossTableRows) * audio.dim, &attention.audio_table},
  };
  for (const auto& table : tables) {
    const std::string what = strf("vector '%s'", cross_table_name(table.stream));
    Result<std::vector<float>> values = cross_weights.table(table.stream);
    if (!values) {
      Error e = std::move(values).take_error();
      e.message = what + ": " + e.message;
      return e;
    }
    if (values.value().size() != table.width) {
      return make_error(Errc::InvalidArgument, strf("%s has %llu values, expected %llu", what.c_str(),
                                                    static_cast<unsigned long long>(values.value().size()),
                                                    static_cast<unsigned long long>(table.width)));
    }
    *table.into = std::move(values).value();
  }

  // one rotation matrix per ConvRot group in use
  for (const CrossAttention::Direction* direction : {&attention.a2v, &attention.v2a}) {
    for (const LinearDevice& layer : direction->linears) {
      if (Status s = attention.ensure_hadamard(layer.group); !s.ok()) return std::move(s).take_error();
    }
  }
  return Ltx25JointBlock(std::move(impl));
}

}  // namespace zethus::ltx25
