#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ltx25_dense.hpp"
#include "zethus/core/ltx25_conditioning.hpp"
#include "zethus/core/ltx25_joint.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::ltx25 {
namespace {

constexpr const char* kKeyPrefix = "model.diffusion_model.";

constexpr std::size_t index_of(CrossHeadLinear s) noexcept { return static_cast<std::size_t>(s); }
constexpr std::size_t stream_index(Stream s) noexcept { return s == Stream::Audio ? 1 : 0; }

Error stage_error(const char* stage, Error e) {
  e.message = strf("LTX 2.5 joint model, %s: %s", stage, e.message.c_str());
  return e;
}

struct LayerShape {
  std::uint64_t out;
  std::uint64_t in;
};

LayerShape expected_shape(CrossHeadLinear slot, const ModelDims& d) {
  const std::uint64_t width = d.block.dim;
  switch (slot) {
    case CrossHeadLinear::ScaleShiftEmbed1:
    case CrossHeadLinear::GateEmbed1: return {width, d.timestep_channels};
    case CrossHeadLinear::ScaleShiftEmbed2:
    case CrossHeadLinear::GateEmbed2: return {width, width};
    case CrossHeadLinear::ScaleShiftModulation: return {4 * width, width};
    case CrossHeadLinear::GateModulation: return {width, width};
  }
  return {0, 0};
}

// The stage of a block's capture by name; the joint block always reports the ones the model asks for.
const std::vector<float>* find_stage(const std::vector<BlockStage>& stages, const char* name) {
  for (const BlockStage& stage : stages) {
    if (stage.name == name) return &stage.values;
  }
  return nullptr;
}

}  // namespace

// ========================================================================================== the checkpoint source

Result<std::vector<LowRankFactors>> JointModelWeightSource::cross_head_adapters(Stream, CrossHeadLinear) {
  return std::vector<LowRankFactors>{};
}

std::string cross_head_linear_name(Stream stream, CrossHeadLinear slot) {
  const std::string scale_shift = stream == Stream::Audio ? "av_ca_audio_scale_shift_adaln_single" : "av_ca_video_scale_shift_adaln_single";
  const std::string gate = stream == Stream::Audio ? "av_ca_v2a_gate_adaln_single" : "av_ca_a2v_gate_adaln_single";
  switch (slot) {
    case CrossHeadLinear::ScaleShiftEmbed1: return scale_shift + ".emb.timestep_embedder.linear_1";
    case CrossHeadLinear::ScaleShiftEmbed2: return scale_shift + ".emb.timestep_embedder.linear_2";
    case CrossHeadLinear::ScaleShiftModulation: return scale_shift + ".linear";
    case CrossHeadLinear::GateEmbed1: return gate + ".emb.timestep_embedder.linear_1";
    case CrossHeadLinear::GateEmbed2: return gate + ".emb.timestep_embedder.linear_2";
    case CrossHeadLinear::GateModulation: return gate + ".linear";
  }
  return "?";
}

Result<LinearWeights> CheckpointJointSource::cross_head_linear(Stream which, CrossHeadLinear slot) {
  return read_linear(file_, std::string(kKeyPrefix) + cross_head_linear_name(which, slot));
}

Result<std::unique_ptr<CrossWeightSource>> CheckpointJointSource::cross_block(std::uint32_t index) {
  return std::unique_ptr<CrossWeightSource>(std::make_unique<CheckpointCrossSource>(file_, index));
}

// ============================================================================================== the GGUF source

Result<LinearWeights> GgufJointSource::cross_head_linear(Stream which, CrossHeadLinear slot) {
  return read_linear_gguf(file_, cross_head_linear_name(which, slot));
}

Result<std::unique_ptr<CrossWeightSource>> GgufJointSource::cross_block(std::uint32_t index) {
  return std::unique_ptr<CrossWeightSource>(std::make_unique<GgufCrossSource>(file_, index));
}

void GgufJointSource::will_need_block(std::uint32_t index) {
  try {
    if (!prefaulter_made_) {
      prefaulter_made_ = true;
      prefaulter_ = make_prefaulter("ZETHUS_LTX_PREFAULT");
    }
    if (!prefaulter_) return;
    prefault_tensors(*prefaulter_, file_, "transformer_blocks." + std::to_string(index) + ".");
  } catch (...) {
    // a hint: the reader faults the pages in itself
  }
}

void CheckpointJointSource::will_need_block(std::uint32_t index) {
  try {
    if (!prefaulter_made_) {
      prefaulter_made_ = true;
      prefaulter_ = make_prefaulter("ZETHUS_LTX_PREFAULT");
    }
    if (!prefaulter_) return;
    // "transformer_blocks.1." must not take block 10 along, hence the dot
    prefault_tensors(*prefaulter_, file_, std::string(kKeyPrefix) + "transformer_blocks." + std::to_string(index) + ".");
  } catch (...) {
    // a hint: the reader faults the pages in itself
  }
}

// ======================================================================================================== Impl

struct Ltx25JointModel::Impl {
  host::Context* ctx{nullptr};
  JointDims dims;
  DType act{DType::F32};
  BlockOptions options;
  JointModelWeightSource* source{nullptr};

  std::optional<Ltx25Model> video;  // the video stream: input projection, conditioning, tables and output head
  std::optional<Ltx25Model> audio;
  std::array<std::vector<detail::Dense>, 2> cross_heads;  // by stream, by CrossHeadLinear

  // The block every forward streams through (BlockOptions::Residency::Resident): made with the first block of the first forward, then given the
  // weights of each later block. Empty until then, and again when the model runs the reference path.
  std::optional<Ltx25JointBlock> resident;

  // How many blocks the source has been told about (JointModelWeightSource::will_need_block): the blocks [0, hinted). The pages of a mapping
  // are made ready once, ahead of the first forward's reads (the later forwards find them mapped), so each block is hinted once.
  std::uint32_t hinted{0};
  // BlockOptions::prefault_blocks, unless the diagnostic variable turns the hints off: how many blocks ahead of the one loaded the source is
  // told about (0 = never).
  std::uint32_t prefault_window() const {
    const char* text = std::getenv("ZETHUS_LTX_PREFAULT");
    return text != nullptr && std::string_view(text) == "0" ? 0U : options.prefault_blocks;
  }
  // Tells the source which blocks are wanted: [hinted, upto), at most the model's blocks.
  void hint_blocks(std::uint32_t upto) {
    for (; hinted < upto && hinted < dims.video.layers; ++hinted) source->will_need_block(hinted);
  }

  // Whether blocks stay resident: the option, else the diagnostic environment variable, else yes (read at every forward, so a test can change it
  // between two).
  bool resident_blocks() const {
    using Choice = BlockOptions::Residency;
    Choice choice = options.residency;
    if (choice == Choice::Auto) {
      if (const char* text = std::getenv("ZETHUS_LTX_STREAM"); text != nullptr) {
        const std::string_view named(text);
        if (named == "recreate") choice = Choice::Recreate;
        if (named == "resident") choice = Choice::Resident;
      }
    }
    return choice != Choice::Recreate;
  }

  // Set when a pass found no room for the standby weights: an Auto model does not try to stream again (see run).
  bool stream_ahead_refused{false};

  // Whether a forward streams its blocks ahead (BlockOptions::StreamAhead): the option, else the diagnostic environment variable, else Auto (read
  // at every forward, like the residency).
  BlockOptions::StreamAhead stream_ahead_choice() const {
    using Choice = BlockOptions::StreamAhead;
    Choice choice = options.stream_ahead;
    if (choice == Choice::Auto) {
      if (const char* text = std::getenv("ZETHUS_LTX_PIPELINE"); text != nullptr) {
        const std::string_view named(text);
        if (named == "off" || named == "0") choice = Choice::Off;
        if (named == "on") choice = Choice::On;
      }
    }
    return choice;
  }

  // What a stream hands the cross attention of every block for the pass.
  struct CrossConditioning {
    std::vector<float> scale_shift;  // [4 * width]
    std::vector<float> gate;         // [width]
    std::vector<float> cos, sin;     // [cross heads, tokens, cross head_dim / 2]
  };

  const ModelDims& stream_dims(Stream which) const noexcept { return which == Stream::Audio ? dims.audio : dims.video; }
  Ltx25Model& model(Stream which) { return which == Stream::Audio ? *audio : *video; }

  Result<std::vector<float>> dense(Stream which, CrossHeadLinear slot, std::span<const float> input) {
    return detail::run_dense(*ctx, options.gemm_implementation, act, cross_heads[stream_index(which)][index_of(slot)], input, 1);
  }

  // The stream's cross AdaLN heads, each fed the stream's own noise level (a sinusoid, two layers with a SiLU between, a
  // modulation layer after another SiLU: the main AdaLN's shape), and the cross position tables from the time axis of the stream's
  // positions.
  Result<CrossConditioning> condition(Stream which, const ModelInputs& in, std::vector<ModelStage>* stages, const char* prefix) {
    const ModelDims& sd = stream_dims(which);
    const auto keep = [&](const char* name, const std::vector<float>& values) {
      if (stages != nullptr) stages->push_back({std::string(prefix) + name, values});
    };
    CrossConditioning out;

    struct Head {
      CrossHeadLinear first, second, third;
      float timestep_scale;
      const char *proj_name, *h1_name, *emb_name, *mod_name, *what;
    };
    const Head heads[] = {
        {CrossHeadLinear::ScaleShiftEmbed1, CrossHeadLinear::ScaleShiftEmbed2, CrossHeadLinear::ScaleShiftModulation, sd.timestep_scale, "cs_proj",
         "cs_h1", "cs_emb", "cs_mod", "cross scale/shift conditioning"},
        {CrossHeadLinear::GateEmbed1, CrossHeadLinear::GateEmbed2, CrossHeadLinear::GateModulation, dims.cross_gate_timestep_scale, "cg_proj",
         "cg_h1", "cg_emb", "cg_mod", "cross gate conditioning"},
    };
    for (const Head& head : heads) {
      Result<std::vector<float>> projection = timestep_sinusoid(in.sigma * head.timestep_scale, sd.timestep_channels);
      if (!projection) return stage_error(head.what, std::move(projection).take_error());
      keep(head.proj_name, projection.value());
      Result<std::vector<float>> h1 = dense(which, head.first, projection.value());
      if (!h1) return stage_error(head.what, std::move(h1).take_error());
      keep(head.h1_name, h1.value());
      detail::silu(h1.value());
      Result<std::vector<float>> emb = dense(which, head.second, h1.value());
      if (!emb) return stage_error(head.what, std::move(emb).take_error());
      keep(head.emb_name, emb.value());
      std::vector<float> activated = emb.value();
      detail::silu(activated);
      Result<std::vector<float>> modulation = dense(which, head.third, activated);
      if (!modulation) return stage_error(head.what, std::move(modulation).take_error());
      keep(head.mod_name, modulation.value());
      (head.first == CrossHeadLinear::ScaleShiftEmbed1 ? out.scale_shift : out.gate) = std::move(modulation).value();
    }

    RopeSpec rope;
    rope.dim = dims.cross.inner();
    rope.heads = dims.cross.heads;
    rope.theta = sd.rope_theta;
    rope.max_pos = {dims.cross_max_pos, 0, 0};
    rope.middle_grid = true;
    rope.axes = 1;
    // positions are [axes, tokens, 2]: the time axis is the first
    const std::span<const float> time_positions = in.positions.subspan(0, static_cast<std::size_t>(in.tokens) * 2);
    Result<RopeTables> tables = split_rope_tables(rope, time_positions, in.tokens);
    if (!tables) return stage_error("cross position tables", std::move(tables).take_error());
    keep("cross_cos", tables.value().cos);
    keep("cross_sin", tables.value().sin);
    out.cos = std::move(tables.value().cos);
    out.sin = std::move(tables.value().sin);
    return out;
  }

  Result<JointResult> run(const JointInputs& in, bool capture, const JointCancelFn* cancel);

  // The three weight sources of block `index`.
  struct BlockSources {
    std::unique_ptr<BlockWeightSource> video;
    std::unique_ptr<BlockWeightSource> audio;
    std::unique_ptr<CrossWeightSource> cross;
  };
  Result<BlockSources> sources_of(std::uint32_t index) {
    const std::string what = strf("block %u", index);
    Result<std::unique_ptr<BlockWeightSource>> video_source = source->stream(Stream::Video).block(index);
    if (!video_source) return stage_error(what.c_str(), std::move(video_source).take_error());
    Result<std::unique_ptr<BlockWeightSource>> audio_source = source->stream(Stream::Audio).block(index);
    if (!audio_source) return stage_error(what.c_str(), std::move(audio_source).take_error());
    Result<std::unique_ptr<CrossWeightSource>> cross_source = source->cross_block(index);
    if (!cross_source) return stage_error(what.c_str(), std::move(cross_source).take_error());
    BlockSources out;
    out.video = std::move(video_source).value();
    out.audio = std::move(audio_source).value();
    out.cross = std::move(cross_source).value();
    return out;
  }

  // The blocks of a pass streamed ahead (BlockOptions::StreamAhead, Ltx25JointBlock's streaming): the resident block's weights for block i + 1 are
  // queued to the device while block i runs, and the two streams stay on the device from one block to the next. `block0_in_place`: the resident
  // block was made for block 0 just now, and holds its weights. Whatever is queued on the device is waited for before an error is returned.
  Status stream_blocks(JointBlockInputs& inputs, bool block0_in_place, std::vector<float>& video_x, std::vector<float>& audio_x, JointResult& result,
                       const JointCancelFn* cancel);
};

Status Ltx25JointModel::Impl::stream_blocks(JointBlockInputs& inputs, bool block0_in_place, std::vector<float>& video_x,
                                            std::vector<float>& audio_x, JointResult& result, const JointCancelFn* cancel) {
  const auto now = [] { return std::chrono::steady_clock::now(); };
  const auto since = [](std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
  };
  const std::uint32_t blocks = dims.video.layers;
  const std::uint32_t window = prefault_window();
  Ltx25JointBlock& block = *resident;
  const auto fail = [this, &inputs](Error e) -> Status {
    (void)ctx->synchronize();  // the copies and the work queued behind them are done before the caller hears of the error
    // the inputs go back as the caller made them (the streams in host memory, every upload waited for), for the pass that starts over on the
    // reload path
    for (BlockInputs* side : {&inputs.video, &inputs.audio}) {
      side->x_on_device = side->context_on_device = side->tables_on_device = false;
      side->async_uploads = false;
      side->uploads_after_mark = 0;
    }
    inputs.video_cross.tables_on_device = inputs.audio_cross.tables_on_device = false;
    return e;
  };

  std::uint64_t activated = 0;  // the mark taken after the last activation: what the next block's weight copies wait for
  std::uint64_t flushed = 0;    // the mark taken after the last block was queued: what the next block's small uploads wait for (0: nothing is queued)
  for (std::uint32_t i = 0; i < blocks; ++i) {
    if (cancel != nullptr && (*cancel)()) return fail(make_error(Errc::Cancelled, "cancelled"));
    const std::string what = strf("block %u", i);
    // The sources are read a block ahead of the block that runs, and the pages of the blocks that come are made ready a window ahead of that.
    if (window != 0) hint_blocks(i + 2 + window);

    // ---- block i's weights become the block's: the first block of a pass is queued now (the device is idle, there is nothing for its copy to wait
    // for), the others were queued while the block before ran
    auto started = now();
    if (i > 0 || !block0_in_place) {
      if (i == 0) {
        Result<BlockSources> first = sources_of(0);
        if (!first) return fail(std::move(first).take_error());
        if (Status s = block.prefetch(*first.value().video, *first.value().audio, *first.value().cross, 0, cancel); !s.ok()) {
          return fail(stage_error(what.c_str(), std::move(s).take_error()));
        }
      }
      if (Status s = block.activate_prefetched(); !s.ok()) return fail(stage_error(what.c_str(), std::move(s).take_error()));
    }
    Result<std::uint64_t> mark = ctx->mark();  // everything the activation read is behind it
    if (!mark) return fail(stage_error(what.c_str(), std::move(mark).take_error()));
    activated = mark.value();
    result.block_load_seconds += since(started);

    // ---- block i's work is queued, and handed to the device
    started = now();
    const bool later = i > 0;
    inputs.video.x = later ? std::span<const float>() : std::span<const float>(video_x);
    inputs.audio.x = later ? std::span<const float>() : std::span<const float>(audio_x);
    inputs.video.x_on_device = inputs.audio.x_on_device = later;
    inputs.video.context_on_device = inputs.audio.context_on_device = later;
    inputs.video.tables_on_device = inputs.audio.tables_on_device = later;
    inputs.video_cross.tables_on_device = inputs.audio_cross.tables_on_device = later;
    // the small uploads of the block (its modulation vectors, and for the first block the stream, the context and the tables) go up on the copy
    // stream behind the block before, which reads the buffers they replace, and nothing in the block waits for them on the host
    inputs.video.async_uploads = inputs.audio.async_uploads = true;
    inputs.video.uploads_after_mark = inputs.audio.uploads_after_mark = flushed;
    if (Status s = block.queue(inputs, cancel); !s.ok()) return fail(stage_error(what.c_str(), std::move(s).take_error()));
    Result<std::uint64_t> handed = ctx->mark();  // the driver holds the launches until something submits them
    if (!handed) return fail(stage_error(what.c_str(), std::move(handed).take_error()));
    flushed = handed.value();
    result.block_run_seconds += since(started);

    // ---- block i + 1's weights go to the device while the device is on block i
    if (i + 1 < blocks) {
      started = now();
      Result<BlockSources> next = sources_of(i + 1);
      if (!next) return fail(std::move(next).take_error());
      if (Status s = block.prefetch(*next.value().video, *next.value().audio, *next.value().cross, activated, cancel); !s.ok()) {
        return fail(stage_error(strf("block %u", i + 1).c_str(), std::move(s).take_error()));
      }
      result.block_load_seconds += since(started);
    }
    if (i > 0 || !block0_in_place) ++result.blocks_streamed_ahead;

    // ---- the wait; only the last block brings the streams back
    started = now();
    Result<JointBlockResult> done = block.finish(i + 1 == blocks);
    if (!done) return fail(stage_error(what.c_str(), std::move(done).take_error()));
    result.block_run_seconds += since(started);
    if (i + 1 == blocks) {
      video_x = std::move(done.value().video);
      audio_x = std::move(done.value().audio);
    }
  }
  return {};
}

Result<JointResult> Ltx25JointModel::Impl::run(const JointInputs& in, bool capture, const JointCancelFn* cancel) {
  // The cancel poll: asked before each block is loaded and run, and between the phases of each block.
  const auto stop = [&]() -> Result<std::monostate> {
    if (cancel != nullptr && (*cancel)()) return make_error(Errc::Cancelled, "cancelled");
    return std::monostate{};
  };
  const auto started = std::chrono::steady_clock::now();
  const auto since = [](std::chrono::steady_clock::time_point from) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
  };
  if (!in.video.token_scale.empty() || !in.audio.token_scale.empty()) {
    return make_error(Errc::Unsupported, "LTX 2.5 joint model: one run of tokens per stream (ModelInputs::token_scale must be empty); a stream's tokens "
                                         "that follow different shares of its noise level are not run jointly yet");
  }

  JointResult result;
  const auto keep = [&](const std::string& name, const std::vector<float>& values) {
    if (capture) result.stages.push_back({name, values});
  };
  const auto keep_all = [&](const char* prefix, const std::vector<ModelStage>& stages) {
    for (const ModelStage& stage : stages) keep(std::string(prefix) + stage.name, stage.values);
  };

  // ---- each stream's input projection, conditioning and position tables, then its cross conditioning (the golden's order)
  Result<StreamStart> video_start = video->start(in.video, capture);
  if (!video_start) return stage_error("video stream", std::move(video_start).take_error());
  keep_all("v_", video_start.value().stages);
  std::vector<ModelStage> cross_stages;
  Result<CrossConditioning> video_cross = condition(Stream::Video, in.video, capture ? &cross_stages : nullptr, "v_");
  if (!video_cross) return std::move(video_cross).take_error();
  for (ModelStage& stage : cross_stages) keep(stage.name, stage.values);
  cross_stages.clear();

  Result<StreamStart> audio_start = audio->start(in.audio, capture);
  if (!audio_start) return stage_error("audio stream", std::move(audio_start).take_error());
  keep_all("a_", audio_start.value().stages);
  Result<CrossConditioning> audio_cross = condition(Stream::Audio, in.audio, capture ? &cross_stages : nullptr, "a_");
  if (!audio_cross) return std::move(audio_cross).take_error();
  for (ModelStage& stage : cross_stages) keep(stage.name, stage.values);

  StreamStart& vs = video_start.value();
  StreamStart& as = audio_start.value();
  std::vector<float> video_x = std::move(vs.x);
  std::vector<float> audio_x = std::move(as.x);

  // ---- the blocks, one at a time: both streams' weights and the cross attention's. Resident (the default): one block, made for the first
  // use and every later block's weights written into its buffers. Recreate: a block made for each use and freed after its run.
  const bool keep_resident = resident_blocks();
  if (!keep_resident) resident.reset();  // a model switched to the reference path gives its block back
  const std::uint32_t window = prefault_window();

  // what a block is given besides the stream (which changes from block to block, and stays on the device when the blocks stream ahead)
  JointBlockInputs inputs;
  inputs.video.tokens = in.video.tokens;
  inputs.video.context_tokens = in.video.context_tokens;
  inputs.video.context = in.video.context;
  inputs.video.mod = vs.modulation;
  inputs.video.prompt_mod = vs.prompt_modulation;
  inputs.video.cos = vs.cos;
  inputs.video.sin = vs.sin;
  inputs.video.run_rows = vs.run_rows;
  inputs.audio.tokens = in.audio.tokens;
  inputs.audio.context_tokens = in.audio.context_tokens;
  inputs.audio.context = in.audio.context;
  inputs.audio.mod = as.modulation;
  inputs.audio.prompt_mod = as.prompt_modulation;
  inputs.audio.cos = as.cos;
  inputs.audio.sin = as.sin;
  inputs.audio.run_rows = as.run_rows;
  inputs.video_cross = {video_cross.value().scale_shift, video_cross.value().gate, video_cross.value().cos, video_cross.value().sin};
  inputs.audio_cross = {audio_cross.value().scale_shift, audio_cross.value().gate, audio_cross.value().cos, audio_cross.value().sin};

  // ---- streaming ahead: where the block is resident, the backend decodes the checkpoint's int8 rows itself, and nothing asks for the blocks' stages
  const BlockOptions::StreamAhead ahead_choice = stream_ahead_choice();
  const bool ahead_insisted = ahead_choice == BlockOptions::StreamAhead::On;
  bool ahead = keep_resident && !capture && ahead_choice != BlockOptions::StreamAhead::Off && (!stream_ahead_refused || ahead_insisted);
  bool block0_in_place = false;
  if (ahead && !resident) {
    // The model's first forward: its block is made with block 0's weights, the way every forward made it before; the rest of the pass streams.
    if (window != 0) hint_blocks(1 + window);
    const auto load_started = std::chrono::steady_clock::now();
    Result<BlockSources> first = sources_of(0);
    if (!first) return std::move(first).take_error();
    Result<Ltx25JointBlock> created = Ltx25JointBlock::create(*ctx, dims.video.block, dims.audio.block, dims.cross, act, *first.value().video,
                                                              *first.value().audio, *first.value().cross, options, cancel);
    if (!created) return stage_error("block 0", std::move(created).take_error());
    resident.emplace(std::move(created).value());
    block0_in_place = true;
    result.block_load_seconds += since(load_started);
  }
  if (ahead && !resident->can_prefetch()) {
    if (ahead_insisted) {
      return make_error(Errc::Unsupported, "LTX 2.5 joint model: the blocks are to stream ahead (BlockOptions::stream_ahead, ZETHUS_LTX_PIPELINE=on) "
                                           "and the backend has no device decode for the activation type (neither DEQUANT_INT8 nor DEQUANT_Q6_K)");
    }
    ahead = false;
    block0_in_place = false;  // the block holds block 0, and the reload below writes it again
  }
  if (ahead) {
    Status streamed = stream_blocks(inputs, block0_in_place, video_x, audio_x, result, cancel);
    if (!streamed.ok()) {
      // A device (or a host) with no room for the standby weights, 0.4 GB of the card's memory and the staging ring's pinned host memory, runs the
      // pass the other way and does not try again; nothing of the pass has been kept (the streams come back from the device only after the last
      // block, and the block that held the standby set is given back with the rest of it). A pass that insisted is told.
      if (streamed.error().code != Errc::OutOfMemory || ahead_insisted) return std::move(streamed).take_error();
      stream_ahead_refused = true;
      resident.reset();
      ahead = false;
      result.blocks_streamed_ahead = 0;
    }
  }

  for (std::uint32_t i = 0; !ahead && i < dims.video.layers; ++i) {
    if (auto s = stop(); !s) return std::move(s).take_error();
    const std::string what = strf("block %u", i);
    // The pages of the blocks that come are made ready by the source's helper threads, a window of blocks ahead of the one loaded.
    if (window != 0) hint_blocks(i + 1 + window);
    const auto load_started = std::chrono::steady_clock::now();
    Result<std::unique_ptr<BlockWeightSource>> video_source = source->stream(Stream::Video).block(i);
    if (!video_source) return stage_error(what.c_str(), std::move(video_source).take_error());
    Result<std::unique_ptr<BlockWeightSource>> audio_source = source->stream(Stream::Audio).block(i);
    if (!audio_source) return stage_error(what.c_str(), std::move(audio_source).take_error());
    Result<std::unique_ptr<CrossWeightSource>> cross_source = source->cross_block(i);
    if (!cross_source) return stage_error(what.c_str(), std::move(cross_source).take_error());
    std::optional<Ltx25JointBlock> made;  // the Recreate path's block: freed when the iteration ends
    Ltx25JointBlock* block = nullptr;
    if (keep_resident && resident) {
      // every use writes the whole block (a failure part way leaves weights that no run reads: the next use writes them again)
      if (Status s = resident->reload(*video_source.value(), *audio_source.value(), *cross_source.value(), cancel); !s.ok()) {
        return stage_error(what.c_str(), std::move(s).take_error());
      }
      block = &*resident;
    } else {
      Result<Ltx25JointBlock> created = Ltx25JointBlock::create(*ctx, dims.video.block, dims.audio.block, dims.cross, act, *video_source.value(),
                                                                *audio_source.value(), *cross_source.value(), options, cancel);
      if (!created) return stage_error(what.c_str(), std::move(created).take_error());
      std::optional<Ltx25JointBlock>& home = keep_resident ? resident : made;
      home.emplace(std::move(created).value());
      block = &*home;
    }
    result.block_load_seconds += since(load_started);

    const auto run_started = std::chrono::steady_clock::now();
    inputs.video.x = video_x;
    inputs.audio.x = audio_x;
    Result<JointBlockResult> ran = block->run(inputs, capture, cancel);
    if (!ran) return stage_error(what.c_str(), std::move(ran).take_error());
    JointBlockResult& done = ran.value();
    result.block_run_seconds += since(run_started);

    if (capture) {
      const struct {
        const char* name;  // the golden's name for the stage, then the block's index in two digits
        const std::vector<BlockStage>* stages;
        const char* stage;
      } wanted[] = {
          {"v_pre_cross", &done.video_stages, "x2"},   {"a_pre_cross", &done.audio_stages, "x2"},
          {"a2v_out", &done.video_stages, "a_a2v"},    {"v2a_out", &done.audio_stages, "a_v2a"},
          {"v_post_cross", &done.video_stages, "x3"},  {"a_post_cross", &done.audio_stages, "x3"},
          {"v_block", &done.video_stages, "out"},      {"a_block", &done.audio_stages, "out"},
      };
      for (const auto& item : wanted) {
        const std::vector<float>* values = find_stage(*item.stages, item.stage);
        if (values == nullptr) {
          return stage_error(what.c_str(), make_error(Errc::Internal, strf("the joint block did not report its stage '%s'", item.stage)));
        }
        keep(strf("%s%02u", item.name, i), *values);
      }
    }
    video_x = std::move(done.video);
    audio_x = std::move(done.audio);
  }

  if (auto s = stop(); !s) return std::move(s).take_error();

  // ---- each stream's output head
  Result<HeadResult> video_head = video->output_head(video_x, vs.embedded_timestep, in.video.tokens, vs.run_rows);
  if (!video_head) return stage_error("video output head", std::move(video_head).take_error());
  keep("v_out_shift", video_head.value().shift);
  keep("v_out_scale", video_head.value().scale);
  keep("v_out_norm", video_head.value().normed);
  keep("v_velocity", video_head.value().velocity);
  Result<HeadResult> audio_head = audio->output_head(audio_x, as.embedded_timestep, in.audio.tokens, as.run_rows);
  if (!audio_head) return stage_error("audio output head", std::move(audio_head).take_error());
  keep("a_out_shift", audio_head.value().shift);
  keep("a_out_scale", audio_head.value().scale);
  keep("a_out_norm", audio_head.value().normed);
  keep("a_velocity", audio_head.value().velocity);

  result.video_velocity = std::move(video_head.value().velocity);
  result.audio_velocity = std::move(audio_head.value().velocity);
  result.seconds = since(started);
  return result;
}

// ================================================================================================================ public

Ltx25JointModel::Ltx25JointModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Ltx25JointModel::Ltx25JointModel(Ltx25JointModel&&) noexcept = default;
Ltx25JointModel& Ltx25JointModel::operator=(Ltx25JointModel&&) noexcept = default;
Ltx25JointModel::~Ltx25JointModel() = default;

const JointDims& Ltx25JointModel::dims() const noexcept { return impl_->dims; }
DType Ltx25JointModel::activation() const noexcept { return impl_->act; }

WeightDecodeCounts Ltx25JointModel::weight_decode_counts() const noexcept {
  return impl_->resident ? impl_->resident->weight_decode_counts() : WeightDecodeCounts{};
}

Result<JointResult> Ltx25JointModel::run(const JointInputs& inputs, bool capture_stages, const JointCancelFn* cancel) {
  return impl_->run(inputs, capture_stages, cancel);
}

Result<Ltx25JointModel> Ltx25JointModel::create(host::Context& context, const JointDims& dims, DType activation, JointModelWeightSource& weights,
                                                BlockOptions options) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("LTX 2.5 joint model: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  if (dims.video.layers != dims.audio.layers) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 joint model: the streams run block for block, so they need the same number of blocks "
                                                  "(video %u, audio %u)", dims.video.layers, dims.audio.layers));
  }
  if (dims.cross.heads == 0 || dims.cross.head_dim == 0 || dims.cross.head_dim % 2 != 0) {
    return make_error(Errc::InvalidArgument, strf("LTX 2.5 joint model: the cross attention needs heads and an even head_dim (got %u x %u)",
                                                  dims.cross.heads, dims.cross.head_dim));
  }
  if (!std::isfinite(dims.cross_gate_timestep_scale)) {
    return make_error(Errc::InvalidArgument, "LTX 2.5 joint model: cross_gate_timestep_scale must be finite");
  }
  if (dims.cross_max_pos == 0) return make_error(Errc::InvalidArgument, "LTX 2.5 joint model: cross_max_pos must not be zero");
  if (dims.video.rope_theta != dims.audio.rope_theta) {
    return make_error(Errc::Unsupported, "LTX 2.5 joint model: the cross RoPE tables take the streams' theta, which must be one value");
  }

  auto impl = std::make_unique<Impl>();
  impl->ctx = &context;
  impl->dims = dims;
  impl->act = activation;
  impl->options = options;
  impl->source = &weights;
  // The first blocks' pages are made ready while the heads' layers are read, and the job's setup goes on after.
  if (const std::uint32_t window = impl->prefault_window(); window != 0) impl->hint_blocks(window);

  Result<Ltx25Model> video = Ltx25Model::create(context, dims.video, activation, weights.stream(Stream::Video), options);
  if (!video) return stage_error("video stream", std::move(video).take_error());
  impl->video.emplace(std::move(video).value());
  Result<Ltx25Model> audio = Ltx25Model::create(context, dims.audio, activation, weights.stream(Stream::Audio), options);
  if (!audio) return stage_error("audio stream", std::move(audio).take_error());
  impl->audio.emplace(std::move(audio).value());

  // the cross AdaLN heads' layers, one at a time: decode, convert, upload, drop the host copy
  for (const Stream which : {Stream::Video, Stream::Audio}) {
    std::vector<detail::Dense>& layers = impl->cross_heads[stream_index(which)];
    layers.resize(kCrossHeadLinearCount);
    for (std::size_t i = 0; i < kCrossHeadLinearCount; ++i) {
      const auto slot = static_cast<CrossHeadLinear>(i);
      const std::string what = strf("layer '%s'", cross_head_linear_name(which, slot).c_str());
      Result<LinearWeights> layer = weights.cross_head_linear(which, slot);
      if (!layer) {
        Error e = std::move(layer).take_error();
        e.message = what + ": " + e.message;
        return e;
      }
      const LayerShape want = expected_shape(slot, impl->stream_dims(which));
      Result<detail::Dense> dense = detail::upload_dense(context, activation, what, layer.value(), want.out, want.in);
      if (!dense) return std::move(dense).take_error();
      // the adapters that ride beside the layer (none unless the weight source is given some)
      Result<std::vector<LowRankFactors>> adapters = weights.cross_head_adapters(which, slot);
      if (!adapters) {
        Error e = std::move(adapters).take_error();
        e.message = what + " adapters: " + e.message;
        return e;
      }
      if (Status s = detail::attach_dense_branches(context, activation, what, dense.value(), adapters.value()); !s.ok()) return std::move(s).take_error();
      layers[i] = std::move(dense).value();
    }
  }
  return Ltx25JointModel(std::move(impl));
}

}  // namespace zethus::ltx25
