#include "zethus/core/h3_transformer.hpp"

#include <algorithm>
#include <cstdio>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>
#include <utility>

#include "ltx25_device.hpp"
#include "ltx25_stage_ops.hpp"
#include "zethus/core/h3_pdd.hpp"
#include "zethus/core/poll_site.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

// The float32 arithmetic done on the host here (the curve embedding, the AdaLN of the curves, the final layer's modulation) is written in
// the order the engine's tensor operations do it, one rounding per operation; a fused multiply-add of the compiler's choosing would round
// differently. The two places that do fuse (torch.lerp's) call std::fma themselves.
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace zethus::h3 {
namespace {

using host::BufferRef;
using ltx25::detail::code;
using ltx25::detail::decode;
using ltx25::detail::decode_into;
using ltx25::detail::encode;
using ltx25::detail::encode_into;
using ltx25::detail::kAux;
using ltx25::detail::kAuxBytes;
using ltx25::detail::LinearDevice;
using ltx25::detail::StageOps;

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }

// `tensor.to(torch.bfloat16)` and back: one rounding to the nearest even bfloat16.
float narrow_to_bf16(float v) noexcept { return bf16_to_f32(f32_to_bf16(v)); }

// The checkpoint's names for what lives outside the blocks.
constexpr const char* kVideoPatch = "video_patch_proj";
constexpr const char* kAudioPatch = "audio_patch_proj";
constexpr const char* kConditionProj = "condition_proj";
constexpr const char* kTimeIn = "time_embedder.proj_in";
constexpr const char* kTimeOut = "time_embedder.proj_out";
constexpr const char* kFinalAdaln = "final_layer.adaln_proj.linear";
constexpr const char* kVideoHead = "final_layer.video_out";
constexpr const char* kAudioHead = "final_layer.audio_out";
constexpr const char* kFinalNorm = "final_layer.norm.weight";
constexpr const char* kRefinerNorm = "token_refiner.final_norm.weight";
constexpr const char* kInvFreq = "rope.inv_freq";
// FastH3's: the AdaLN curve table, each block's AdaLN layer (by block index) and the stacked PDD heads.
constexpr const char* kCurveTable = "adaln_t_table";
constexpr const char* kPddVideo = "pdd_heads.video_out";
constexpr const char* kPddAudio = "pdd_heads.audio_out";

constexpr std::uint32_t kNone = 0xFFFFFFFFu;  // no block's weights are in the streaming block

Status check_dims(const TransformerDims& d) {
  if (d.blocks == 0) return make_error(Errc::InvalidArgument, "H3 transformer: a model needs at least one block");
  if (d.text_dim == 0) return make_error(Errc::InvalidArgument, "H3 transformer: every dimension must be non-zero");
  if (d.adaln_curve_grid == 0) {
    // the time embedder's own dimensions: the curves have none
    if (d.time_hidden == 0) return make_error(Errc::InvalidArgument, "H3 transformer: every dimension must be non-zero");
    if (d.time_freq == 0 || d.time_freq % 2 != 0) {
      return make_error(Errc::InvalidArgument, strf("H3 transformer: the time sinusoid has %u values, an even count is needed", d.time_freq));
    }
  } else if (d.adaln_curve_grid < 2 || d.block.time_dim == 0) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: an AdaLN curve table needs at least two rows of at least one value, got %u rows of %u",
                                                  d.adaln_curve_grid, d.block.time_dim));
  }
  if (d.pdd_steps == 1) {
    return make_error(Errc::InvalidArgument, "H3 transformer: a PDD head stack needs at least two heads (0 is a plain head)");
  }
  if (!(d.final_norm_eps >= 0.0F) || !std::isfinite(d.final_norm_eps)) {
    return make_error(Errc::InvalidArgument, "H3 transformer: final_norm_eps must be finite and not negative");
  }
  return {};
}

// out[r, o] = float32(sum_k weight[o, k] * input[r, k] + bias[o]): the float32 Linear of an AdaLN curve layer with a float64 accumulator,
// rounded once. (The engine's float32 GEMM rounds as it goes, so the two agree to a few float32 ulp.)
std::vector<float> host_linear(const LinearWeights& layer, std::span<const float> input, std::size_t rows) {
  const std::size_t in = layer.in_features, out = layer.out_features;
  std::vector<double> x(input.begin(), input.end());
  std::vector<float> result(rows * out);
  for (std::size_t r = 0; r < rows; ++r) {
    const double* xr = x.data() + r * in;
    for (std::size_t o = 0; o < out; ++o) {
      const float* w = layer.weight.data() + o * in;
      double acc = layer.bias.empty() ? 0.0 : static_cast<double>(layer.bias[o]);
      for (std::size_t k = 0; k < in; ++k) acc += static_cast<double>(w[k]) * xr[k];
      result[r * out + o] = static_cast<float>(acc);
    }
  }
  return result;
}

// A curve layer as the host reads it: float32, the shape the model needs, nothing to rotate.
Status check_curve_layer(const LinearWeights& layer, const std::string& name, std::uint64_t out, std::uint32_t in) {
  if (layer.out_features != out || layer.in_features != in) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: AdaLN layer '%s' is %u x %u, the model needs %llu x %u", name.c_str(), layer.out_features,
                                                  layer.in_features, static_cast<unsigned long long>(out), in));
  }
  if (layer.rotation_group != 0) {
    return make_error(Errc::Unsupported, strf("H3 transformer: AdaLN layer '%s' is a ConvRot layer; the curves' layers are plain float32", name.c_str()));
  }
  if (layer.weight.size() != out * in) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: AdaLN layer '%s' holds %zu weights for %llu x %u", name.c_str(), layer.weight.size(),
                                                  static_cast<unsigned long long>(out), in));
  }
  if (!layer.bias.empty() && layer.bias.size() != out) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: AdaLN layer '%s' has %zu biases for %llu outputs", name.c_str(), layer.bias.size(),
                                                  static_cast<unsigned long long>(out)));
  }
  return {};
}

// silu(x) = x / (1 + e^-x) in float32 values computed in double, rounded once.
float silu32(float x) noexcept {
  const double v = static_cast<double>(x);
  return static_cast<float>(v / (1.0 + std::exp(-v)));
}

// Asks the cancel callback at every layer a block's weights are read in: the decode of a layer is the longest stretch of host work between
// two polls of the block loop, so this is what makes a cancel visible within about one layer.
class PollingSource final : public BlockWeightSource {
 public:
  PollingSource(BlockWeightSource& inner, const std::function<bool()>& cancel, std::string where)
      : inner_(inner), cancel_(cancel), where_(std::move(where)) {}

  Result<LinearWeights> linear(LinearSlot slot) override {
    if (Status s = poll_layer(slot); !s.ok()) return std::move(s).take_error();
    return inner_.linear(slot);
  }
  Result<EncodedLinear> linear_encoded(LinearSlot slot, DType storage) override {
    if (Status s = poll_layer(slot); !s.ok()) return std::move(s).take_error();
    return inner_.linear_encoded(slot, storage);
  }
  // The block asks for the rows first and, where the source or the backend cannot take them, for the decoded layer after: one layer is
  // one poll either way (the cancel callback is the host's and it is asked once per layer, not once per attempt).
  Result<ltx25::QuantizedLinear> linear_quantized(LinearSlot slot) override {
    if (Status s = poll_layer(slot); !s.ok()) return std::move(s).take_error();
    polled_ = slot;
    return inner_.linear_quantized(slot);
  }
  // The block asks for the NVFP4 codes before the int8 rows: that poll stands for the layer's whole round of asks.
  Result<ltx25::Nvfp4Linear> linear_nvfp4(LinearSlot slot) override {
    if (Status s = poll_layer(slot); !s.ok()) return std::move(s).take_error();
    polled_ = slot;
    return inner_.linear_nvfp4(slot);
  }
  // and the W4A8 indices before either: the same one poll stands for the layer
  Result<ltx25::W4a8Linear> linear_w4a8(LinearSlot slot) override {
    if (Status s = poll_layer(slot); !s.ok()) return std::move(s).take_error();
    polled_ = slot;
    return inner_.linear_w4a8(slot);
  }
  Result<std::vector<float>> vector(VectorSlot slot) override {
    polled_.reset();
    if (Status s = poll(); !s.ok()) return std::move(s).take_error();
    return inner_.vector(slot);
  }

 private:
  Status poll() {
    if (ask_cancel(cancel_, "weights")) return make_error(Errc::Cancelled, "H3 transformer: cancelled " + where_);
    return {};
  }
  // The poll of a layer whose rows were just asked for (and refused) was made then.
  Status poll_layer(LinearSlot slot) {
    const bool already = polled_ && *polled_ == slot;
    polled_.reset();
    return already ? Status{} : poll();
  }

  BlockWeightSource& inner_;
  const std::function<bool()>& cancel_;
  std::string where_;
  std::optional<LinearSlot> polled_;
};

}  // namespace

// ------------------------------------------------------------------------------------------ the checkpoint source

Result<LinearWeights> CheckpointTransformerWeights::layer(std::string_view stem) { return ltx25::read_linear(file_, std::string(stem)); }

Result<std::vector<float>> CheckpointTransformerWeights::vector(std::string_view key) { return ltx25::read_vector(file_, std::string(key)); }

std::unique_ptr<BlockWeightSource> CheckpointTransformerWeights::refiner_source(std::uint32_t index) {
  return std::make_unique<CheckpointBlockSource>(file_, "token_refiner.blocks." + std::to_string(index) + ".");
}

std::unique_ptr<BlockWeightSource> CheckpointTransformerWeights::block_source(std::uint32_t index) {
  return std::make_unique<CheckpointBlockSource>(file_, index);
}

void CheckpointTransformerWeights::will_need_block(std::uint32_t index) {
  try {
    if (!ranges_built_) {
      ranges_built_ = true;
      // "blocks.<i>.": the index lists the tensors in the order they lie in the file, which is the checkpoint's key order and not the model's (a
      // block is in one piece, and block 10 comes before block 2), so the ranges are found by name and joined where they touch.
      constexpr std::string_view kPrefix = "blocks.";
      constexpr std::size_t kMostBlocks = 4096;  // the names are the file's: a number past any model's is no block of this one
      for (const TensorInfo& tensor : file_.index().tensors) {
        const std::string_view name(tensor.name);
        if (!name.starts_with(kPrefix) || tensor.nbytes == 0) continue;
        std::size_t at = kPrefix.size();
        std::size_t block = 0;
        while (at < name.size() && name[at] >= '0' && name[at] <= '9' && block < kMostBlocks) block = block * 10 + static_cast<std::size_t>(name[at++] - '0');
        if (at == kPrefix.size() || at >= name.size() || name[at] != '.' || block >= kMostBlocks) continue;
        if (block_ranges_.size() <= block) block_ranges_.resize(block + 1);
        std::vector<std::pair<std::uint64_t, std::uint64_t>>& runs = block_ranges_[block];
        if (!runs.empty() && runs.back().first + runs.back().second == tensor.file_offset) {
          runs.back().second += tensor.nbytes;
        } else {
          runs.emplace_back(tensor.file_offset, tensor.nbytes);
        }
      }
    }
    if (index >= block_ranges_.size() || block_ranges_[index].empty()) return;
    if (!prefaulter_) {
      unsigned threads = 0;  // the machine's suggestion
      if (const char* text = std::getenv("ZETHUS_H3_PREFAULT"); text != nullptr && *text != '\0') {
        const unsigned long named = std::strtoul(text, nullptr, 10);
        if (named > 0 && named <= 64) threads = static_cast<unsigned>(named);
      }
      prefaulter_ = std::make_unique<Prefaulter>(threads);
    }
    const std::shared_ptr<const MappedFile> mapping = file_.mapping();
    for (const auto& [offset, length] : block_ranges_[index]) prefaulter_->queue(mapping, offset, length);
  } catch (...) {
    // a hint: the stream reads what the helpers did not get to, a fault at a time
  }
}

// ---------------------------------------------------------------------------------------------------- the model

struct H3Transformer::Impl {
  Impl(host::Context& context, const TransformerDims& d, DType activation, TransformerWeights& w, TransformerOptions o)
      : ctx(&context),
        dims(d),
        act(activation),
        weights(&w),
        options(std::move(o)),
        ops(context, activation, options.block, 1, 1, d.final_norm_eps, "H3 transformer"),
        ops32(context, DType::F32, options.block, 1, 1, d.final_norm_eps, "H3 transformer") {}

  host::Context* ctx;
  TransformerDims dims;
  DType act;
  TransformerWeights* weights;
  TransformerOptions options;
  StageOps ops;    // the activation type: the final layer's AdaLN and norm
  StageOps ops32;  // float32: the patch projections, the time embedder and the two heads

  // resident
  std::vector<float> inv_freq;
  std::optional<LinearDevice> video_patch, audio_patch, video_head, audio_head;  // float32; with PDD heads the base head (head 0)
  std::optional<LinearDevice> time_in, time_out;                                 // float32 (the base model's time embedder)
  std::optional<LinearDevice> final_adaln;                                       // the activation type (the base model's)
  std::optional<host::Buffer> final_norm;                                        // float32 [hidden]
  // FastH3: the curve table [adaln_curve_grid, time_dim] and the final layer's AdaLN layer, both on the host in float32 (the curves are
  // made on the host: the blocks' own AdaLN layers are read per block and step); the PDD heads' deltas against the base head.
  std::vector<float> curve_table;
  std::optional<LinearWeights> final_curve;
  std::optional<PddHead> video_pdd, audio_pdd;
  std::optional<H3Block> block;
  bool resident_mode{false};  // H3Block::make_resident holds every block's weight set; the walk swaps them in
  std::uint32_t loaded{kNone};  // the index of the model block whose weights the streaming block holds
  H3Block::WeightDecodeCounts counted;  // the block's decode counts already put into a step's timings
  // Weight streaming that overlaps the compute (TransformerOptions::prefetch_blocks): set when a block turned out not to stream ahead, after which
  // every block of every step is reloaded the original way.
  bool prefetch_refused{false};
  bool prefetch_wanted() const {
    if (resident_mode || !options.prefetch_blocks || prefetch_refused) return false;
    const char* text = std::getenv("ZETHUS_H3_PREFETCH");  // a diagnostic, read at every step
    return text == nullptr || std::string_view(text) != "0";
  }
  // TransformerOptions::prefault_blocks, unless the diagnostic variable turns the hints off: how many blocks ahead of the one streamed the
  // weights are told about (0 = never).
  std::uint32_t prefault_window() const {
    const char* text = std::getenv("ZETHUS_H3_PREFAULT");
    return text != nullptr && std::string_view(text) == "0" ? 0U : options.prefault_blocks;
  }
  // Tells the weights which blocks come: [hinted, upto), at most the model's blocks, each once (`hinted` is how many this pass has told).
  void hint_blocks(std::uint32_t& hinted, std::uint32_t upto) const {
    for (; hinted < upto && hinted < dims.blocks; ++hinted) weights->will_need_block(hinted);
  }

  struct Slot {
    std::optional<host::Buffer> buffer;
    std::uint64_t bytes{0};
  };
  // Device scratch that outlives a step: grown when a job needs more, never shrunk.
  struct Slots {
    Slot in32, out32;                  // float32 operands of the small linears
    Slot head_in, head_ada, head_mod;  // the final layer's AdaLN
    Slot norm_a, norm_v;               // the normalized rows of the audio and the video heads, in the activation type
    Slot norm32_a, norm32_v;           // the same as float32 (a narrow activation type only)
  } slots;

  struct Job {
    LayoutSpec spec;
    PackedLayout layout;
    VedaLayout veda;
    std::optional<RopeTables> rope;
    std::vector<std::byte> staging;  // [tokens, hidden] in the activation type: text and keyframe rows final, the rest filled by each step
    std::optional<host::Buffer> hidden;
    // plan_steps (TransformerOptions::adaln_ahead): the steps the job will run, in order, and how many forwards have been matched against them.
    // The first step makes `tables` while each block's AdaLN layer is on the device: tables[step][block], the modulation of that block at that
    // step, [rows * 3, 6, hidden] float32 (the first step's own are never made, it runs the layer; a step's are released once it has run).
    // `tables_made` says every block of every later step has its table.
    std::vector<PlannedStep> plan;
    std::uint32_t planned_next{0};
    std::vector<std::vector<std::vector<float>>> tables;
    bool tables_made{false};
  };
  std::optional<Job> job;

  // ABI 1.14's CONVERT_ROWS in use (TransformerOptions::convert_rows), decided once when the transformer is made. The embeddings then stay on the
  // device and the heads' inputs are formed there; a step with an observer takes the host passes whatever this says, since the observer is
  // handed the host's copies of those tensors.
  bool device_convert{false};
  bool convert_on_device() const { return device_convert && !options.observe; }
  // A run of rows of the sequence.
  struct RowSpan {
    std::uint64_t first;
    std::uint64_t rows;
  };
  // The rows that are neither the audio's nor the target video's (the text and the keyframes, wherever the layout puts them): the staging holds
  // them final, and the device path sends just these up at a step's start.
  static std::vector<RowSpan> static_spans(const PackedLayout& layout);

  Error wrap(const char* what, Error e) const { return ops.stage_error(what, std::move(e)); }
  bool cancelled(const char* site) const { return ask_cancel(options.cancel, site); }
  // A poll inside the host's long stretches, the embeddings and the heads (each is a download of hundreds of megabytes and a loop over it,
  // a third of a second of a step in all, with nothing queued behind it that a cancel would have to wait for): true ends the call with
  // Errc::Cancelled.
  Status cancel_point(const char* where) {
    if (!cancelled(where)) return {};
    (void)ctx->synchronize();
    return make_error(Errc::Cancelled, strf("H3 transformer: cancelled %s", where));
  }
  std::uint64_t hidden_width() const noexcept { return dims.block.hidden; }
  std::uint64_t row_bytes() const noexcept { return hidden_width() * dtype_size(act); }

  Status note(std::string_view name, std::span<const float> values) {
    if (!options.observe) return {};
    return options.observe(name, values);
  }

  Result<const host::Buffer*> ensure(Slot& slot, std::uint64_t bytes);
  Result<std::vector<float>> download(const host::Buffer& buffer, DType type, std::uint64_t elements);
  Result<std::vector<float>> linear32(const LinearDevice& layer, std::span<const float> input, std::uint64_t rows);
  // The product of linear32 left on the device (float32 [rows, layer.out], in the scratch of the small linears), not downloaded.
  Result<const host::Buffer*> linear32_device(const LinearDevice& layer, std::span<const float> input, std::uint64_t rows);
  Result<std::vector<float>> head32(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows);
  Status put_rows(Job& j, std::uint64_t first_row, std::span<const float> values);
  // The long host passes over a matrix of the sequence's size, a slice of rows at a time with a poll between the slices (cancel_point).
  Status stage_rows(Job& j, std::uint64_t first_row, const host::Buffer& src, std::uint64_t rows, const char* where, std::vector<float>* keep);
  Status widen_rows(const host::Buffer& narrow, const host::Buffer& wide, std::uint64_t rows, const float* factor, const float* shift,
                    const char* where);
  // Rows per slice, for rows of `row_bytes_f32` float32 bytes: a slice is some 24 MiB of float32 unless the options say otherwise, a few
  // milliseconds of a pass over it
  static constexpr std::uint64_t kSliceBytes = std::uint64_t{24} << 20;
  std::uint64_t slice_rows(std::uint64_t row_bytes_f32) const {
    const std::uint64_t bytes = options.host_slice_bytes != 0 ? options.host_slice_bytes : kSliceBytes;
    return std::max<std::uint64_t>(1, bytes / std::max<std::uint64_t>(1, row_bytes_f32));
  }
  std::vector<float> slice_floats;  // the slices' scratch, kept between slices and steps
  std::vector<std::byte> slice_bytes;
  Result<std::vector<float>> embed_time(std::span<const float> timesteps);
  std::vector<float> curve_embedding(std::span<const float> timesteps) const;
  Result<std::vector<float>> block_modulation(std::uint32_t index, std::span<const float> temb, std::size_t timesteps);
  Result<LinearDevice> upload_small(StageOps& stage, const char* stem, std::uint32_t out, std::uint32_t in);
  Result<PddHead> load_pdd_head(const char* stem, std::uint32_t out, const char* fallback = nullptr);
  Status load_resident();
  Status refine_text(Job& j, std::span<const float> states);
  Status begin_job(const JobInputs& in);
  // The timestep of every distinct row of the sequence for a step's noise levels, as the engine's call makes them: `1 - sigma`, each through the
  // engine's casts (engine_call_casts) when the activation type is narrow. forward and the plan's later steps take their rows from here.
  Result<RowTimesteps> row_timesteps(float sigma_video, float sigma_audio) const;
  Status plan_steps(std::span<const PlannedStep> steps);
  Status stream_block(std::uint32_t index, StepTimings& timings);
  // The streaming that overlaps the compute: queues block `index`'s weights behind the work already queued (the copies begin after `after_mark`)
  // and returns at once; Unsupported when the block's layers are not all W8A8 layers (prefetch_refused is then set). activate_block switches the
  // device to the block the last prefetch staged.
  Status prefetch_block(std::uint32_t index, std::uint64_t after_mark, StepTimings& timings);
  Status activate_block(std::uint32_t index, StepTimings& timings);
  Status check_plans(const StepInputs& step) const;
  Status final_layer(Job& j, std::span<const float> temb, std::uint32_t rows, std::uint32_t audio_row, std::uint32_t video_row, const StepInputs& step,
                     StepOutputs& out);
  Result<StepOutputs> forward(const StepInputs& step);
};

// ------------------------------------------------------------------------------------------------------ helpers

Result<const host::Buffer*> H3Transformer::Impl::ensure(Slot& slot, std::uint64_t bytes) {
  bytes = std::max<std::uint64_t>(bytes, 16);
  if (slot.buffer && slot.bytes >= bytes) return &*slot.buffer;
  // The old buffer may still be named by work on the stream (a resident block run, a head); it is released only once that has finished.
  if (slot.buffer) {
    if (Status s = ctx->synchronize(); !s.ok()) return std::move(s).take_error();
  }
  Result<host::Buffer> fresh = ctx->allocate(bytes);
  if (!fresh) return std::move(fresh).take_error();
  slot.buffer.emplace(std::move(fresh).value());
  slot.bytes = bytes;
  return &*slot.buffer;
}

Result<std::vector<float>> H3Transformer::Impl::download(const host::Buffer& buffer, DType type, std::uint64_t elements) {
  std::vector<std::byte> bytes(static_cast<std::size_t>(elements * dtype_size(type)));
  if (Status s = ctx->download(buffer, 0, bytes); !s.ok()) return std::move(s).take_error();
  return decode(type, bytes);
}

// out[rows, layer.out] = input[rows, layer.in] . weight^T + bias, all float32, through the float32 scratch.
Result<const host::Buffer*> H3Transformer::Impl::linear32_device(const LinearDevice& layer, std::span<const float> input, std::uint64_t rows) {
  Result<const host::Buffer*> in = ensure(slots.in32, rows * layer.in * sizeof(float));
  if (!in) return std::move(in).take_error();
  Result<const host::Buffer*> out = ensure(slots.out32, rows * layer.out * sizeof(float));
  if (!out) return std::move(out).take_error();
  if (Status s = ops32.upload_into(*in.value(), DType::F32, input); !s.ok()) return std::move(s).take_error();
  if (Status s = ops32.linear(layer, *in.value(), rows, *out.value(), DType::F32); !s.ok()) return std::move(s).take_error();
  return out;
}

Result<std::vector<float>> H3Transformer::Impl::linear32(const LinearDevice& layer, std::span<const float> input, std::uint64_t rows) {
  Result<const host::Buffer*> out = linear32_device(layer, input, rows);
  if (!out) return std::move(out).take_error();
  return download(*out.value(), DType::F32, rows * layer.out);
}

// The same for an operand that is already on the device (float32).
Result<std::vector<float>> H3Transformer::Impl::head32(const LinearDevice& layer, const host::Buffer& src, std::uint64_t rows) {
  Result<const host::Buffer*> out = ensure(slots.out32, rows * layer.out * sizeof(float));
  if (!out) return std::move(out).take_error();
  if (Status s = ops32.linear(layer, src, rows, *out.value(), DType::F32); !s.ok()) return std::move(s).take_error();
  return download(*out.value(), DType::F32, rows * layer.out);
}

// float32 rows into the job's staging, rounded to the activation type.
Status H3Transformer::Impl::put_rows(Job& j, std::uint64_t first_row, std::span<const float> values) {
  const std::vector<std::byte> bytes = encode(act, values);
  const std::uint64_t at = first_row * row_bytes();
  if (at + bytes.size() > j.staging.size()) {
    return make_error(Errc::Internal, strf("H3 transformer: %zu bytes of rows at row %llu overrun the staging of %zu bytes", bytes.size(),
                                           static_cast<unsigned long long>(first_row), j.staging.size()));
  }
  std::memcpy(j.staging.data() + at, bytes.data(), bytes.size());
  return {};
}

// What put_rows(first_row, download of `src`) does, for a float32 matrix [rows, hidden] that is on the device, without ever holding the matrix on the
// host: each slice is downloaded, rounded into its place in the staging, and followed by a poll. The values are the same ones (one rounding each,
// the same function), only the stretches are shorter. `keep`, when given, receives the float32 values too (the observer's copy).
Status H3Transformer::Impl::stage_rows(Job& j, std::uint64_t first_row, const host::Buffer& src, std::uint64_t rows, const char* where,
                                       std::vector<float>* keep) {
  const std::uint64_t D = hidden_width();
  if (src.size_bytes() < rows * D * sizeof(float)) {
    return make_error(Errc::Internal, strf("H3 transformer: %llu embedding rows of %llu values do not fit the %llu bytes the projection left",
                                           static_cast<unsigned long long>(rows), static_cast<unsigned long long>(D),
                                           static_cast<unsigned long long>(src.size_bytes())));
  }
  const std::uint64_t at = first_row * row_bytes();
  if (at + rows * row_bytes() > j.staging.size()) {
    return make_error(Errc::Internal, strf("H3 transformer: %llu rows at row %llu overrun the staging of %zu bytes",
                                           static_cast<unsigned long long>(rows), static_cast<unsigned long long>(first_row), j.staging.size()));
  }
  if (keep != nullptr) keep->resize(static_cast<std::size_t>(rows * D));
  const std::uint64_t slice = slice_rows(D * sizeof(float));
  double down_s = 0.0, encode_s = 0.0;
  for (std::uint64_t r = 0; r < rows; r += slice) {
    const std::uint64_t n = std::min(slice, rows - r);
    slice_floats.resize(static_cast<std::size_t>(n * D));
    const auto downloading = Clock::now();
    if (Status s = ctx->download(src, r * D * sizeof(float), std::as_writable_bytes(std::span<float>(slice_floats))); !s.ok()) return s;
    down_s += seconds_since(downloading);
    const std::span<std::byte> place = std::span<std::byte>(j.staging).subspan(static_cast<std::size_t>(at + r * row_bytes()),
                                                                               static_cast<std::size_t>(n * row_bytes()));
    const auto encoding = Clock::now();
    encode_into(act, slice_floats, place);
    encode_s += seconds_since(encoding);
    if (keep != nullptr) std::memcpy(keep->data() + r * D, slice_floats.data(), slice_floats.size() * sizeof(float));
    if (r + n < rows) {
      if (Status s = cancel_point(where); !s.ok()) return s;
    }
  }
  host::trace_mark("stage_down_encode_us", static_cast<std::uint32_t>(down_s * 1e6), static_cast<std::uint32_t>(encode_s * 1e6));
  return {};
}

// wide[rows, hidden] (float32) = narrow[rows, hidden] (the activation type), widened and, when `factor` is given, then row * factor + shift as two
// float32 operations (the engine's mul_ and add_, rounded each): the head's input, formed a slice of rows at a time with a poll after each.
Status H3Transformer::Impl::widen_rows(const host::Buffer& narrow, const host::Buffer& wide, std::uint64_t rows, const float* factor,
                                       const float* shift, const char* where) {
  const std::uint64_t D = hidden_width();
  const std::uint64_t slice = slice_rows(D * sizeof(float));
  double down_s = 0.0, decode_s = 0.0, affine_s = 0.0, up_s = 0.0;
  for (std::uint64_t r = 0; r < rows; r += slice) {
    const std::uint64_t n = std::min(slice, rows - r);
    slice_bytes.resize(static_cast<std::size_t>(n * row_bytes()));
    const auto downloading = Clock::now();
    if (Status s = ctx->download(narrow, r * row_bytes(), slice_bytes); !s.ok()) return s;
    down_s += seconds_since(downloading);
    slice_floats.resize(static_cast<std::size_t>(n * D));
    const auto decoding = Clock::now();
    decode_into(act, slice_bytes, slice_floats);
    decode_s += seconds_since(decoding);
    if (factor != nullptr) {
      const auto affining = Clock::now();
      for (std::uint64_t k = 0; k < n; ++k) {
        float* row = slice_floats.data() + k * D;
        for (std::uint64_t c = 0; c < D; ++c) row[c] = row[c] * factor[c] + shift[c];
      }
      affine_s += seconds_since(affining);
    }
    const auto uploading = Clock::now();
    if (Status s = ctx->upload(wide, r * D * sizeof(float), std::as_bytes(std::span<const float>(slice_floats))); !s.ok()) return s;
    up_s += seconds_since(uploading);
    if (r + n < rows) {
      if (Status s = cancel_point(where); !s.ok()) return s;
    }
  }
  host::trace_mark("widen_down_decode_us", static_cast<std::uint32_t>(down_s * 1e6), static_cast<std::uint32_t>(decode_s * 1e6));
  host::trace_mark("widen_affine_up_us", static_cast<std::uint32_t>(affine_s * 1e6), static_cast<std::uint32_t>(up_s * 1e6));
  return {};
}

std::vector<H3Transformer::Impl::RowSpan> H3Transformer::Impl::static_spans(const PackedLayout& layout) {
  std::array<RowSpan, 2> moving{{{layout.audio_start, layout.audio_rows}, {layout.video_start, layout.video_rows}}};
  if (moving[1].first < moving[0].first) std::swap(moving[0], moving[1]);
  std::vector<RowSpan> spans;
  std::uint64_t at = 0;
  for (const RowSpan& span : moving) {
    if (span.first > at) spans.push_back({at, span.first - at});
    at = std::max<std::uint64_t>(at, span.first + span.rows);
  }
  if (layout.tokens > at) spans.push_back({at, layout.tokens - at});
  return spans;
}

// The engine's MiniMaxH3Model._time_embedding with an AdaLN curve table, on every distinct timestep, in float32:
//   position = clamp(t, 0, 1) * (grid - 1);  lower = min(floor(position), grid - 2);  torch.lerp(table[lower], table[lower + 1], position - lower)
// where lerp is start + w * (end - start) for |w| < 0.5 and end - (end - start) * (1 - w) otherwise, each as one fused multiply-add (what the
// engine's vectorized and device kernels do).
std::vector<float> H3Transformer::Impl::curve_embedding(std::span<const float> timesteps) const {
  const std::uint32_t grid = dims.adaln_curve_grid, rank = dims.block.time_dim;
  std::vector<float> out(timesteps.size() * rank);
  for (std::size_t r = 0; r < timesteps.size(); ++r) {
    const float t = std::min(std::max(timesteps[r], 0.0F), 1.0F);
    const float position = t * static_cast<float>(grid - 1);
    const std::uint32_t lower = std::min(static_cast<std::uint32_t>(std::floor(position)), grid - 2);
    const float weight = position - static_cast<float>(lower);
    const float* start = curve_table.data() + static_cast<std::size_t>(lower) * rank;
    const float* end = start + rank;
    float* row = out.data() + r * rank;
    for (std::uint32_t j = 0; j < rank; ++j) {
      const float span = end[j] - start[j];
      row[j] = std::fabs(weight) < 0.5F ? std::fma(weight, span, start[j]) : std::fma(weight - 1.0F, span, end[j]);
    }
  }
  return out;
}

// The six vectors of every (timestep, modality) row of block `index`: its float32 AdaLN layer applied to the time embedding, no SiLU in
// front (the curves' AdaLN has none), as BlockInputs::modulation takes them: row t * 3 + m of [timesteps * 3, 6, hidden].
Result<std::vector<float>> H3Transformer::Impl::block_modulation(std::uint32_t index, std::span<const float> temb, std::size_t timesteps) {
  const std::string stem = strf("blocks.%u.adaln_proj.linear", index);
  Result<LinearWeights> layer = weights->layer(stem);
  if (!layer) {
    Error e = std::move(layer).take_error();
    e.message = strf("layer '%s': %s", stem.c_str(), e.message.c_str());
    return e;
  }
  const std::uint64_t out = static_cast<std::uint64_t>(kModalities) * kAdaChunks * hidden_width();
  if (Status s = check_curve_layer(layer.value(), stem, out, dims.block.time_dim); !s.ok()) return std::move(s).take_error();
  return host_linear(layer.value(), temb, timesteps);
}

// The engine's TimeEmbedder on every distinct timestep, in float32: cos|sin of (t * exp(-ln(10000) * j / half)), Linear, SiLU, Linear.
Result<std::vector<float>> H3Transformer::Impl::embed_time(std::span<const float> timesteps) {
  if (dims.adaln_curve_grid > 0) return curve_embedding(timesteps);
  const std::uint32_t half = dims.time_freq / 2;
  std::vector<float> frequencies(half);
  const float scale = static_cast<float>(-std::log(10000.0));
  for (std::uint32_t i = 0; i < half; ++i) {
    frequencies[i] = std::exp(scale * static_cast<float>(i) / static_cast<float>(half));
  }
  const std::size_t rows = timesteps.size();
  std::vector<float> sinusoid(rows * dims.time_freq);
  for (std::size_t r = 0; r < rows; ++r) {
    float* row = sinusoid.data() + r * dims.time_freq;
    for (std::uint32_t i = 0; i < half; ++i) {
      const float angle = timesteps[r] * frequencies[i];
      row[i] = std::cos(angle);
      row[half + i] = std::sin(angle);
    }
  }
  Result<std::vector<float>> hidden = linear32(*time_in, sinusoid, rows);
  if (!hidden) return std::move(hidden).take_error();
  for (float& v : hidden.value()) v = silu32(v);
  return linear32(*time_out, hidden.value(), rows);
}

// ----------------------------------------------------------------------------------------------- resident weights

// The stacked heads of "<stem>.weight" [steps, out, hidden] and "<stem>.bias" [steps, out], as a base head and deltas against it.
Result<PddHead> H3Transformer::Impl::load_pdd_head(const char* stem, std::uint32_t out, const char* fallback) {
  // Zethus checkpoints name the stack "pdd_heads.video_out"; ComfyUI exports (MiniMax-H3-Image) name the same
  // stacked head "final_layer.video_out". make_pdd_head splits either identically (head 0 base, the rest deltas).
  const char* used = stem;
  Result<std::vector<float>> weight = weights->vector(strf("%s.weight", stem));
  if (!weight && fallback != nullptr) {
    used = fallback;
    weight = weights->vector(strf("%s.weight", fallback));
  }
  if (!weight) {
    Error e = std::move(weight).take_error();
    e.message = strf("vector '%s.weight': %s", used, e.message.c_str());
    return e;
  }
  Result<std::vector<float>> bias = weights->vector(strf("%s.bias", used));
  if (!bias) {
    Error e = std::move(bias).take_error();
    e.message = strf("vector '%s.bias': %s", used, e.message.c_str());
    return e;
  }
  const bool relative = (fallback != nullptr && used == fallback);
  Result<PddHead> head = make_pdd_head(weight.value(), bias.value(), dims.pdd_steps, out, dims.block.hidden, relative);
  if (!head) {
    Error e = std::move(head).take_error();
    e.message = strf("heads '%s': %s", stem, e.message.c_str());
    return e;
  }
  return head;
}

Result<LinearDevice> H3Transformer::Impl::upload_small(StageOps& stage, const char* stem, std::uint32_t out, std::uint32_t in) {
  Result<LinearWeights> layer = weights->layer(stem);
  if (!layer) {
    Error e = std::move(layer).take_error();
    e.message = strf("layer '%s': %s", stem, e.message.c_str());
    return e;
  }
  Result<LinearDevice> device = stage.upload_layer(strf("layer '%s'", stem), layer.value(), out, in);
  if (!device) return std::move(device).take_error();
  return device;
}

Status H3Transformer::Impl::load_resident() {
  const BlockDims& b = dims.block;
  const std::uint32_t D = b.hidden;
  {
    Result<std::vector<float>> freq = weights->vector(kInvFreq);
    if (!freq) {
      Error e = std::move(freq).take_error();
      e.message = strf("vector '%s': %s", kInvFreq, e.message.c_str());
      return e;
    }
    if (freq.value().empty() || freq.value().size() * kRopeAxes != b.rope_pairs) {
      return make_error(Errc::InvalidArgument, strf("H3 transformer: rope.inv_freq holds %zu frequencies, the block rotates %u pairs over %u axes",
                                                    freq.value().size(), b.rope_pairs, kRopeAxes));
    }
    inv_freq = std::move(freq).value();
  }

  struct Item {
    std::optional<LinearDevice>* slot;
    StageOps* stage;
    const char* stem;
    std::uint32_t out, in;
  };
  std::vector<Item> items = {
      {&video_patch, &ops32, kVideoPatch, D, kVideoTokenWidth},
  };
  if (dims.has_audio) items.push_back({&audio_patch, &ops32, kAudioPatch, D, kAudioLatentChannels});
  if (dims.pdd_steps == 0) {
    items.push_back({&video_head, &ops32, kVideoHead, kVideoTokenWidth, D});
    if (dims.has_audio) items.push_back({&audio_head, &ops32, kAudioHead, kAudioLatentChannels, D});
  }
  if (dims.adaln_curve_grid == 0) {
    items.push_back({&time_in, &ops32, kTimeIn, dims.time_hidden, dims.time_freq});
    items.push_back({&time_out, &ops32, kTimeOut, b.time_dim, dims.time_hidden});
    items.push_back({&final_adaln, &ops, kFinalAdaln, 2 * D, b.time_dim});
  }
  for (const Item& item : items) {
    Result<LinearDevice> device = upload_small(*item.stage, item.stem, item.out, item.in);
    if (!device) return std::move(device).take_error();
    item.slot->emplace(std::move(device).value());
  }

  if (dims.adaln_curve_grid > 0) {
    Result<std::vector<float>> table = weights->vector(kCurveTable);
    if (!table) {
      Error e = std::move(table).take_error();
      e.message = strf("vector '%s': %s", kCurveTable, e.message.c_str());
      return e;
    }
    const std::uint64_t wanted = static_cast<std::uint64_t>(dims.adaln_curve_grid) * b.time_dim;
    if (table.value().size() != wanted) {
      return make_error(Errc::InvalidArgument, strf("H3 transformer: vector '%s' has %zu values, the curve grid of %u rows of %u needs %llu", kCurveTable,
                                                    table.value().size(), dims.adaln_curve_grid, b.time_dim, static_cast<unsigned long long>(wanted)));
    }
    curve_table = std::move(table).value();

    Result<LinearWeights> layer = weights->layer(kFinalAdaln);
    if (!layer) {
      Error e = std::move(layer).take_error();
      e.message = strf("layer '%s': %s", kFinalAdaln, e.message.c_str());
      return e;
    }
    if (Status s = check_curve_layer(layer.value(), kFinalAdaln, 2ULL * D, b.time_dim); !s.ok()) return s;
    final_curve.emplace(std::move(layer).value());
  }
  if (dims.pdd_steps > 0) {
    Result<PddHead> video = load_pdd_head(kPddVideo, kVideoTokenWidth, kVideoHead);
    if (!video) return std::move(video).take_error();
    std::optional<PddHead> audio;
    if (dims.has_audio) {
      Result<PddHead> audio_head_result = load_pdd_head(kPddAudio, kAudioLatentChannels, kAudioHead);
      if (!audio_head_result) return std::move(audio_head_result).take_error();
      audio.emplace(std::move(audio_head_result).value());
    }
    // head 0 is the base Linear, resident like the plain head it replaces; the deltas stay on the host until a step's plan fuses them
    struct Stack {
      PddHead* head;
      std::optional<LinearDevice>* slot;
      const char* stem;
    };
    std::vector<Stack> stacks = {{&video.value(), &video_head, kPddVideo}};
    if (audio) stacks.push_back({&audio.value(), &audio_head, kPddAudio});
    for (const auto& stack : stacks) {
      LinearWeights base;
      base.out_features = stack.head->out_features;
      base.in_features = stack.head->in_features;
      base.weight = stack.head->base_weight;
      base.bias = stack.head->base_bias;
      Result<LinearDevice> device = ops32.upload_layer(strf("layer '%s' (head 0)", stack.stem), base, base.out_features, base.in_features);
      if (!device) return std::move(device).take_error();
      stack.slot->emplace(std::move(device).value());
    }
    video_pdd.emplace(std::move(video).value());
    if (audio) audio_pdd.emplace(std::move(audio).value());
  }

  Result<std::vector<float>> norm = weights->vector(kFinalNorm);
  if (!norm) {
    Error e = std::move(norm).take_error();
    e.message = strf("vector '%s': %s", kFinalNorm, e.message.c_str());
    return e;
  }
  if (norm.value().size() != D) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: vector '%s' has %zu values, expected %u", kFinalNorm, norm.value().size(), D));
  }
  Result<host::Buffer> uploaded = ops.upload_new(kAux, norm.value());
  if (!uploaded) return std::move(uploaded).take_error();
  final_norm.emplace(std::move(uploaded).value());
  return {};
}

// ------------------------------------------------------------------------------------------------------- the job

// The text states through condition_proj and the token refiner: one block of its own at a time, built from the refiner's weights (plain
// layers, no AdaLN, no rotation) and dropped with the function, so the device holds it only while the job is made. Runs on the device and
// writes the refined rows into the job's staging.
Status H3Transformer::Impl::refine_text(Job& j, std::span<const float> states) {
  const std::uint64_t Nt = j.layout.text_rows;
  const std::uint64_t D = hidden_width();

  Result<host::Buffer> text = ctx->allocate(std::max<std::uint64_t>(Nt * row_bytes(), 16));
  if (!text) return wrap("text buffer", std::move(text).take_error());
  {
    Result<LinearWeights> layer = weights->layer(kConditionProj);
    if (!layer) {
      Error e = std::move(layer).take_error();
      e.message = strf("layer '%s': %s", kConditionProj, e.message.c_str());
      return e;
    }
    Result<LinearDevice> proj = ops.upload_layer(strf("layer '%s'", kConditionProj), layer.value(), static_cast<std::uint32_t>(D), dims.text_dim);
    if (!proj) return std::move(proj).take_error();
    Result<host::Buffer> input = ops.upload_new(act, states);
    if (!input) return wrap("text states", std::move(input).take_error());
    if (Status s = ops.linear(proj.value(), input.value(), Nt, text.value(), act); !s.ok()) return wrap("condition projection", std::move(s).take_error());
    if (Status s = ctx->synchronize(); !s.ok()) return wrap("condition projection", std::move(s).take_error());
  }  // the projection's weights and the raw states are released here

  if (dims.refiner_blocks > 0) {
    // The refiner does not rotate: identity RoPE tables; and nothing modulates: shift 0, scale 0, gate 1 on its one AdaLN row.
    const std::vector<float> ones(static_cast<std::size_t>(Nt) * dims.block.rope_pairs, 1.0F);
    const std::vector<float> zeros(ones.size(), 0.0F);
    Result<RopeTables> rope = RopeTables::create(*ctx, dims.block, act, static_cast<std::uint32_t>(Nt), ones, zeros);
    if (!rope) return wrap("refiner RoPE", std::move(rope).take_error());
    std::vector<float> modulation(static_cast<std::size_t>(kAdaChunks) * D, 0.0F);
    for (std::uint32_t chunk : {2u, 5u}) std::fill_n(modulation.begin() + static_cast<std::ptrdiff_t>(chunk * D), D, 1.0F);
    const Segment whole{0, static_cast<std::uint32_t>(Nt), 0};

    BlockInputs run;
    run.tokens = static_cast<std::uint32_t>(Nt);
    run.hidden = &text.value();
    run.modulation = modulation;
    run.segments = std::span<const Segment>(&whole, 1);
    run.rope = &rope.value();
    // never the provider's: the sparse module is the packed sequence's attention, not the text's
    run.attention = act == DType::BF16 && options.attention != Attention::Dense ? Attention::Flash : Attention::Dense;

    std::optional<H3Block> refiner;
    for (std::uint32_t i = 0; i < dims.refiner_blocks; ++i) {
      if (cancelled("before a refiner block")) {
        (void)ctx->synchronize();
        return make_error(Errc::Cancelled, strf("H3 transformer: cancelled before refiner block %u", i));
      }
      const std::unique_ptr<BlockWeightSource> source = weights->refiner_source(i);
      PollingSource polled(*source, options.cancel, strf("while reading refiner block %u", i));
      if (!refiner) {
        Result<H3Block> made = H3Block::create(*ctx, dims.block, act, polled, options.block, false);
        if (!made) return wrap(strf("refiner block %u", i).c_str(), std::move(made).take_error());
        refiner.emplace(std::move(made).value());
      } else if (Status s = refiner->reload(polled); !s.ok()) {
        return wrap(strf("refiner block %u", i).c_str(), std::move(s).take_error());
      }
      run.layer = i;
      Result<BlockResult> done = refiner->run(run, false);
      if (!done) return wrap(strf("refiner block %u", i).c_str(), std::move(done).take_error());
    }
    if (Status s = ctx->synchronize(); !s.ok()) return wrap("refiner", std::move(s).take_error());
  }

  {
    Result<std::vector<float>> norm = weights->vector(kRefinerNorm);
    if (!norm) {
      Error e = std::move(norm).take_error();
      e.message = strf("vector '%s': %s", kRefinerNorm, e.message.c_str());
      return e;
    }
    if (norm.value().size() != D) {
      return make_error(Errc::InvalidArgument, strf("H3 transformer: vector '%s' has %zu values, expected %llu", kRefinerNorm, norm.value().size(),
                                                    static_cast<unsigned long long>(D)));
    }
    Result<host::Buffer> weight = ops.upload_new(kAux, norm.value());
    if (!weight) return wrap("refiner norm", std::move(weight).take_error());
    if (Status s = ops.rms_weighted(text.value(), Nt, D, weight.value()); !s.ok()) return wrap("refiner norm", std::move(s).take_error());
  }

  // the refined rows are already in the activation type: straight into the staging
  const std::uint64_t bytes = Nt * row_bytes();
  if (Status s = ctx->download(text.value(), 0, std::span<std::byte>(j.staging.data(), static_cast<std::size_t>(bytes))); !s.ok()) {
    return wrap("refined text", std::move(s).take_error());
  }
  if (options.observe) {
    return note("text_embeds", decode(act, std::span<const std::byte>(j.staging.data(), static_cast<std::size_t>(bytes))));
  }
  return {};
}

Status H3Transformer::Impl::begin_job(const JobInputs& in) {
  job.reset();
  const std::uint64_t D = hidden_width();

  Job j;
  j.spec = in.layout;
  Result<PackedLayout> layout = build_packed_layout(j.spec);
  if (!layout) return std::move(layout).take_error();
  j.layout = std::move(layout).value();
  j.veda = build_veda_layout(j.spec, j.layout);
  const std::uint64_t T = j.layout.tokens;
  const std::uint64_t Nt = j.layout.text_rows;
  const std::uint64_t Nc = j.layout.condition_video_rows;

  // what the caller handed in must be what the layout counts
  const bool refine = dims.text_dim != D && in.text_states.size() == Nt * dims.text_dim;
  if (!refine && in.text_states.size() != Nt * D) {
    return make_error(Errc::InvalidArgument,
                      strf("H3 transformer: %llu text tokens need %llu text values (width %u, refined by the token refiner) or %llu (width %llu, already refined), got %zu",
                           static_cast<unsigned long long>(Nt), static_cast<unsigned long long>(Nt * dims.text_dim), dims.text_dim,
                           static_cast<unsigned long long>(Nt * D), static_cast<unsigned long long>(D), in.text_states.size()));
  }
  if (in.condition_rows.size() != Nc * kVideoTokenWidth) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: %llu keyframe rows need %llu values (%u per row), got %zu",
                                                  static_cast<unsigned long long>(Nc), static_cast<unsigned long long>(Nc * kVideoTokenWidth),
                                                  kVideoTokenWidth, in.condition_rows.size()));
  }

  Result<RopeAngles> angles = build_rope_angles(j.layout, inv_freq);
  if (!angles) return std::move(angles).take_error();
  if (angles.value().pairs != dims.block.rope_pairs) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: the RoPE angles have %u pairs, the block rotates %u", angles.value().pairs,
                                                  dims.block.rope_pairs));
  }
  Result<RopeTables> rope = RopeTables::create(*ctx, dims.block, act, static_cast<std::uint32_t>(T), angles.value().cos, angles.value().sin);
  if (!rope) return wrap("RoPE tables", std::move(rope).take_error());
  j.rope.emplace(std::move(rope).value());

  j.staging.assign(static_cast<std::size_t>(T * row_bytes()), std::byte{0});
  Result<host::Buffer> hidden = ctx->allocate(std::max<std::uint64_t>(T * row_bytes(), 16));
  if (!hidden) return wrap("hidden buffer", std::move(hidden).take_error());
  j.hidden.emplace(std::move(hidden).value());

  // keyframe rows: the video patch projection of what the pipeline mixed
  if (Nc > 0) {
    Result<std::vector<float>> embeds = linear32(*video_patch, in.condition_rows, Nc);
    if (!embeds) return wrap("keyframe embedding", std::move(embeds).take_error());
    if (Status s = put_rows(j, j.layout.condition_video_start, embeds.value()); !s.ok()) return s;
    if (Status s = note("cond_embeds", embeds.value()); !s.ok()) return s;
  }

  // text rows
  if (refine) {
    if (Status s = refine_text(j, in.text_states); !s.ok()) return s;
  } else {
    if (Status s = put_rows(j, 0, in.text_states); !s.ok()) return s;
    if (Status s = note("text_embeds", in.text_states); !s.ok()) return s;
  }

  job.emplace(std::move(j));
  return {};
}

Result<RowTimesteps> H3Transformer::Impl::row_timesteps(float sigma_video, float sigma_audio) const {
  if (!job) return make_error(Errc::InvalidArgument, "H3 transformer: the timesteps of a step need a job (begin_job)");
  const bool casts = options.engine_call_casts && act == DType::BF16;
  if (casts) {
    sigma_video = narrow_to_bf16(sigma_video);
    sigma_audio = narrow_to_bf16(sigma_audio);
  }
  const float video_timestep = casts ? narrow_to_bf16(1.0F - sigma_video) : 1.0F - sigma_video;
  const float audio_timestep = casts ? narrow_to_bf16(1.0F - sigma_audio) : 1.0F - sigma_audio;
  return build_row_timesteps(job->spec, job->layout, video_timestep, audio_timestep, condition_video_timestep(video_timestep));
}

Status H3Transformer::Impl::plan_steps(std::span<const PlannedStep> steps) {
  if (!job) return make_error(Errc::InvalidArgument, "H3 transformer: plan_steps needs a job (begin_job)");
  Job& j = *job;
  j.plan.clear();
  j.planned_next = 0;
  j.tables.clear();
  j.tables_made = false;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    if (!std::isfinite(steps[i].sigma_video) || !std::isfinite(steps[i].sigma_audio)) {
      return make_error(Errc::InvalidArgument, strf("H3 transformer: planned step %zu has a noise level that is not finite", i + 1));
    }
  }
  // nothing to make ahead for one step, for blocks that have no AdaLN layer (the curves), or with the switch off
  if (steps.size() < 2 || dims.adaln_curve_grid > 0 || !options.adaln_ahead) return {};
  if (const char* text = std::getenv("ZETHUS_H3_ADALN_AHEAD"); text != nullptr && std::string_view(text) == "0") return {};  // a diagnostic
  // The tables of the later steps wait in host memory (a timestep row is 387 KB a block at 5376 wide, 50 blocks, one to three rows a step, 40 MB of a
  // step at two): a plan that would hold more than the budget is cut where it runs out, and a step past the cut is no planned step (the plan ends
  // there, as it does when the job runs longer than it announced).
  const std::uint64_t per_row = static_cast<std::uint64_t>(kModalities) * kAdaChunks * hidden_width() * sizeof(float) * dims.blocks;
  std::uint64_t held = 0;
  std::size_t keep = 1;  // the first step makes the tables and holds none
  for (; keep < steps.size(); ++keep) {
    Result<RowTimesteps> rows = row_timesteps(steps[keep].sigma_video, steps[keep].sigma_audio);
    if (!rows) return wrap(strf("planned step %zu", keep + 1).c_str(), std::move(rows).take_error());
    held += static_cast<std::uint64_t>(rows.value().values.size()) * per_row;
    if (held > options.adaln_tables_bytes) break;
  }
  if (keep < 2) return {};
  j.plan.assign(steps.begin(), steps.begin() + static_cast<std::ptrdiff_t>(keep));
  return {};
}

// ---------------------------------------------------------------------------------------------------- one step

Status H3Transformer::Impl::stream_block(std::uint32_t index, StepTimings& timings) {
  if (resident_mode) {
    // always asked: the create leaves the working set empty (the sets live in the table), and use_resident no-ops
    // when the set asked for is already in
    if (Status s = block->use_resident(index); !s.ok()) return wrap(strf("block %u", index).c_str(), std::move(s).take_error());
    loaded = index;  // the set is in; nothing streamed
    return {};
  }
  if (loaded != index) {
    // what the device still has to do with the weights it holds is waited for here, so that the time it costs is its own
    const auto waited = Clock::now();
    if (Status s = ctx->synchronize(); !s.ok()) return wrap(strf("block %u", index).c_str(), std::move(s).take_error());
    timings.compute_s += seconds_since(waited);

    const auto decoding = Clock::now();
    const std::unique_ptr<BlockWeightSource> source = weights->block_source(index);
    PollingSource polled(*source, options.cancel, strf("while reading block %u", index));
    loaded = kNone;  // part of the new weights may be in place if this fails
    if (Status s = block->reload(polled); !s.ok()) return std::move(s).take_error();
    loaded = index;
    timings.decode_s += seconds_since(decoding);
    const H3Block::WeightDecodeCounts counts = block->weight_decode_counts();
    timings.device_decoded_layers += counts.device_layers - counted.device_layers;
    timings.host_decoded_layers += counts.host_layers - counted.host_layers;
    counted = counts;
  }
  return {};
}

Status H3Transformer::Impl::prefetch_block(std::uint32_t index, std::uint64_t after_mark, StepTimings& timings) {
  const auto decoding = Clock::now();
  const std::unique_ptr<BlockWeightSource> source = weights->block_source(index);
  PollingSource polled(*source, options.cancel, strf("while reading block %u", index));
  Status s = block->prefetch(polled, after_mark);
  timings.decode_s += seconds_since(decoding);
  if (!s.ok() && s.error().code == Errc::Unsupported) prefetch_refused = true;
  return s;
}

Status H3Transformer::Impl::activate_block(std::uint32_t index, StepTimings& timings) {
  if (Status s = block->activate_prefetched(); !s.ok()) return wrap(strf("block %u", index).c_str(), std::move(s).take_error());
  loaded = index;
  ++timings.prefetched_blocks;
  const H3Block::WeightDecodeCounts counts = block->weight_decode_counts();
  timings.device_decoded_layers += counts.device_layers - counted.device_layers;
  timings.host_decoded_layers += counts.host_layers - counted.host_layers;
  counted = counts;
  return {};
}

Result<StepOutputs> H3Transformer::Impl::forward(const StepInputs& step) {
  if (!job) return make_error(Errc::InvalidArgument, "H3 transformer: forward needs a job (begin_job)");
  const auto started = Clock::now();
  host::trace_mark("step_begin");
  Job& j = *job;
  const LayoutSpec& spec = j.spec;
  const PackedLayout& layout = j.layout;
  const std::uint32_t F = spec.latent_frames, H = spec.latent_height, W = spec.latent_width, A = spec.audio_latents;
  const std::uint64_t D = hidden_width();
  const std::uint64_t T = layout.tokens;

  const std::uint64_t video_values = static_cast<std::uint64_t>(kVideoLatentChannels) * F * H * W;
  const std::uint64_t audio_values = static_cast<std::uint64_t>(kAudioLatentChannels) * kAudioChannels * A;
  if (step.video.size() != video_values) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: the video latent is %u x %u x %u x %u = %llu values, got %zu", kVideoLatentChannels, F, H, W,
                                                  static_cast<unsigned long long>(video_values), step.video.size()));
  }
  if (step.audio.size() != audio_values) {
    return make_error(Errc::InvalidArgument, strf("H3 transformer: the audio latent is %u x %u x %u = %llu values, got %zu", kAudioLatentChannels,
                                                  kAudioChannels, A, static_cast<unsigned long long>(audio_values), step.audio.size()));
  }
  if (!std::isfinite(step.sigma_video) || !std::isfinite(step.sigma_audio)) {
    return make_error(Errc::InvalidArgument, "H3 transformer: the noise levels must be finite");
  }
  if (Status s = check_plans(step); !s.ok()) return std::move(s).take_error();

  StepOutputs result;
  StepTimings& timings = result.timings;

  // What the memory manager's hook does to the arguments of the engine's call (TransformerOptions::engine_call_casts): the two latents and the
  // two noise levels become bfloat16 before the model runs, and the model's `1 - sigma` is then a bfloat16 subtraction.
  const bool casts = options.engine_call_casts && act == DType::BF16;
  std::span<const float> video_latent = step.video;
  std::span<const float> audio_latent = step.audio;
  std::vector<float> video_cast, audio_cast;
  if (casts) {
    video_cast.resize(step.video.size());
    std::transform(step.video.begin(), step.video.end(), video_cast.begin(), narrow_to_bf16);
    audio_cast.resize(step.audio.size());
    std::transform(step.audio.begin(), step.audio.end(), audio_cast.begin(), narrow_to_bf16);
    video_latent = video_cast;
    audio_latent = audio_cast;
  }

  // The timestep of every row, as the engine's `1 - sigma` (the keyframe rows keep at least kKeyframeTimestep).
  Result<RowTimesteps> rows = row_timesteps(step.sigma_video, step.sigma_audio);
  if (!rows) return std::move(rows).take_error();
  const std::vector<Segment> segments = build_segments(layout, rows.value());
  if (segments.size() > kMaxSegments) {
    return make_error(Errc::LimitExceeded, strf("H3 transformer: the sequence has %zu segments, a block takes %u", segments.size(), kMaxSegments));
  }

  Result<std::vector<float>> temb = embed_time(rows.value().values);
  if (!temb) return wrap("time embedding", std::move(temb).take_error());
  if (Status s = note("time_embedding", temb.value()); !s.ok()) return std::move(s).take_error();
  host::trace_mark("emb_time");

  // The sequence is formed in the hidden buffer on the device. Two ways, with the same bits:
  //   on the device (ABI 1.14's CONVERT_ROWS): the text and keyframe rows go up from the staging, where they are final, and each patch embedding
  //   is rounded to the activation type straight into its place in the hidden buffer, behind the product that made it, with nothing leaving the
  //   device (the embeddings are 440 MB of float32);
  //   on the host: the embeddings come back a slice of rows at a time and are rounded into the staging beside the text and keyframe rows (see
  //   stage_rows), and the whole sequence goes up. An observer, or a backend without the operation, has this.
  const bool convert = convert_on_device();
  if (convert) {
    for (const RowSpan& span : static_spans(layout)) {
      const std::uint64_t at = span.first * row_bytes();
      const std::span<const std::byte> rows_bytes = std::span<const std::byte>(j.staging).subspan(static_cast<std::size_t>(at),
                                                                                                   static_cast<std::size_t>(span.rows * row_bytes()));
      if (Status s = ctx->upload(*j.hidden, at, rows_bytes); !s.ok()) return wrap("hidden", std::move(s).take_error());
    }
    host::trace_mark("emb_static");
  }
  {
    Result<std::vector<float>> tokens = patchify_video(video_latent, F, H, W);
    if (!tokens) return std::move(tokens).take_error();
    host::trace_mark("emb_patch");
    if (Status s = cancel_point("after the video patches"); !s.ok()) return std::move(s).take_error();
    constexpr std::uint64_t kEmbedChunkRows = 4096;
    std::vector<float> kept_video;
    if (!convert && options.observe) kept_video.resize(static_cast<std::size_t>(layout.video_rows * D));
    for (std::uint64_t row = 0; row < layout.video_rows; row += kEmbedChunkRows) {
      const std::uint64_t chunk = std::min<std::uint64_t>(kEmbedChunkRows, layout.video_rows - row);
      const std::span<const float> slice(tokens.value().data() + row * kVideoTokenWidth, static_cast<std::size_t>(chunk * kVideoTokenWidth));
      Result<const host::Buffer*> embeds = linear32_device(*video_patch, slice, chunk);
      if (!embeds) return wrap("video embedding", std::move(embeds).take_error());
      if (row == 0) host::trace_mark("emb_gemm");
      if (convert) {
        if (Status s = ops.convert_rows({embeds.value(), 0}, DType::F32, {&*j.hidden, (layout.video_start + row) * row_bytes()}, act, chunk, D);
            !s.ok()) {
          return wrap("video embedding", std::move(s).take_error());
        }
      } else {
        std::vector<float> chunk_kept;
        if (Status s = stage_rows(j, layout.video_start + row, *embeds.value(), chunk, "with video embeddings on the host",
                                  options.observe ? &chunk_kept : nullptr);
            !s.ok()) {
          return std::move(s).take_error();
        }
        if (options.observe) std::memcpy(kept_video.data() + row * D, chunk_kept.data(), chunk_kept.size() * sizeof(float));
      }
    }
    if (convert) {
      host::trace_mark("emb_converted");
    } else {
      host::trace_mark("emb_staged");
      if (Status s = note("video_embeds", kept_video); !s.ok()) return std::move(s).take_error();
    }
  }
  // A still-image family has no audio stream: its packed layout has zero audio rows, so there is no audio patch to project. The
  // final audio head likewise has zero rows and contributes an empty velocity vector.
  if (layout.audio_rows != 0) {
    Result<std::vector<float>> tokens = pack_audio(audio_latent, A);
    if (!tokens) return std::move(tokens).take_error();
    // On the device the audio's tokens go up behind the video's product and its rounding (one stream: the upload waits for them).
    Result<const host::Buffer*> embeds = linear32_device(*audio_patch, tokens.value(), layout.audio_rows);
    if (!embeds) return wrap("audio embedding", std::move(embeds).take_error());
    if (convert) {
      if (Status s = ops.convert_rows({embeds.value(), 0}, DType::F32, {&*j.hidden, layout.audio_start * row_bytes()}, act, layout.audio_rows, D);
          !s.ok()) {
        return wrap("audio embedding", std::move(s).take_error());
      }
    } else {
      std::vector<float> kept;
      if (Status s = stage_rows(j, layout.audio_start, *embeds.value(), layout.audio_rows, "with audio embeddings on the host",
                                options.observe ? &kept : nullptr);
          !s.ok()) {
        return std::move(s).take_error();
      }
      if (Status s = note("audio_embeds", kept); !s.ok()) return std::move(s).take_error();
    }
  }
  if (!convert) {
    if (Status s = cancel_point("before the sequence goes to the device"); !s.ok()) return std::move(s).take_error();
    if (Status s = ctx->upload(*j.hidden, 0, j.staging); !s.ok()) return wrap("hidden", std::move(s).take_error());
    if (options.observe) {
      if (Status s = note("hidden", decode(act, j.staging)); !s.ok()) return std::move(s).take_error();
    }
  }
  timings.embed_s = seconds_since(started);
  host::trace_mark("embed_end");

  // the blocks, one set of device buffers, each reloaded from the checkpoint; the residual stream never leaves the device
  const bool curves = dims.adaln_curve_grid > 0;
  BlockInputs run;
  run.tokens = static_cast<std::uint32_t>(T);
  run.hidden = &*j.hidden;
  run.segments = segments;
  run.rope = &*j.rope;
  run.attention = options.attention;
  run.provider = options.provider;
  run.cancel = &options.cancel;  // the block asks it where its queue is shortest (BlockInputs::cancel)
  std::vector<float> modulation;
  std::vector<float> modulation_ahead;  // the next block's, made while the device is still on this one
  std::uint32_t modulation_ahead_for = kNone;
  const std::size_t timestep_rows = rows.value().values.size();

  // Where this call stands in the job's plan (plan_steps): the next planned step, when its noise levels are this call's; any other call ends the
  // plan, and the model goes on the way it does without one. The first planned step makes the AdaLN tables of every later step, a block at a
  // time, while that block's AdaLN layer is on the device (it reloads the layer as it always did); a later step, once the tables are made,
  // brings them to the blocks and does not read the layer at all (H3Block::set_adaln_skipped).
  std::uint32_t planned = kNone;
  if (!j.plan.empty()) {
    if (j.planned_next < j.plan.size() && j.plan[j.planned_next].sigma_video == step.sigma_video &&
        j.plan[j.planned_next].sigma_audio == step.sigma_audio) {
      planned = j.planned_next++;
    } else {
      j.plan.clear();
      j.tables.clear();
      j.tables_made = false;
    }
  }
  const bool make_tables = planned == 0 && !j.tables_made;
  const bool use_tables = planned != kNone && planned > 0 && j.tables_made;
  std::vector<std::vector<float>> later_temb;  // the time embedding of planned steps 1 .., what the tables are made from
  if (make_tables) {
    later_temb.reserve(j.plan.size() - 1);
    for (std::size_t s = 1; s < j.plan.size(); ++s) {
      Result<RowTimesteps> later_rows = row_timesteps(j.plan[s].sigma_video, j.plan[s].sigma_audio);
      if (!later_rows) return wrap("planned time embedding", std::move(later_rows).take_error());
      Result<std::vector<float>> later = embed_time(later_rows.value().values);
      if (!later) return wrap("planned time embedding", std::move(later).take_error());
      later_temb.push_back(std::move(later).value());
    }
    j.tables.assign(j.plan.size(), std::vector<std::vector<float>>(dims.blocks));
    host::trace_mark("plan_temb");
  }
  if (!curves) {
    if (block->adaln_skipped() != use_tables) {
      block->set_adaln_skipped(use_tables);
      loaded = kNone;  // what the block holds was loaded under the other setting
    }
    if (!use_tables) run.time_embedding = temb.value();  // with curves, and with the tables, the modulation of each block is brought instead
  }

  // Streaming that overlaps the compute: block i + 1's weights are queued as soon as block i's work is, into the set block i - 1 read, so its
  // copies wait for what the mark taken after block i - 1's run stands for. Block 0 is always loaded the original way (the device is idle at
  // the start of a step), and a block that cannot stream ahead turns the rest of the step back to the original sequence.
  bool ahead = prefetch_wanted() && block->can_prefetch();
  std::uint64_t mark_before = 0;
  // The pages of the blocks that come are made ready by the weights' helper threads, a window of blocks ahead of the one streamed
  // (TransformerOptions::prefault_blocks): the first touch of each page of a fresh mapping is a fault the stream would wait out.
  const std::uint32_t window = prefault_window();
  std::uint32_t hinted = 0;
  if (window != 0) hint_blocks(hinted, window);
  for (std::uint32_t i = 0; i < dims.blocks; ++i) {
    if (cancelled("before a block")) {
      (void)ctx->synchronize();  // leave nothing queued behind the caller
      return make_error(Errc::Cancelled, strf("H3 transformer: cancelled before block %u", i));
    }
    if (window != 0) hint_blocks(hinted, i + 1 + window);
    host::trace_mark("blk_top", i);
    if (curves) {
      if (modulation_ahead_for == i) {
        modulation = std::move(modulation_ahead);  // made at the end of the block before, while the device was still on it
        modulation_ahead_for = kNone;
      } else {
        // the host's share, made while the device is still on the block before (the wait for it is the first thing stream_block does)
        Result<std::vector<float>> made = block_modulation(i, temb.value(), timestep_rows);
        if (!made) return wrap(strf("block %u AdaLN", i).c_str(), std::move(made).take_error());
        modulation = std::move(made).value();
      }
      run.modulation = modulation;
    }
    if (use_tables) run.modulation = j.tables[planned][i];  // the layer is not read: the modulation this step needs of the block, made in the first
    host::trace_mark("blk_mod", i);
    if (ahead && i > 0 && block->has_prefetched()) {
      if (Status s = activate_block(i, timings); !s.ok()) return std::move(s).take_error();
    } else if (Status s = stream_block(i, timings); !s.ok()) {
      if (s.error().code == Errc::Cancelled) (void)ctx->synchronize();
      return std::move(s).take_error();
    }
    host::trace_mark("blk_ready", i);
    if (make_tables) {
      // the AdaLN of every later step, now that this block's AdaLN layer is on the device: a few products of one to three rows each
      std::vector<std::span<const float>> embeddings;
      embeddings.reserve(later_temb.size());
      for (const std::vector<float>& e : later_temb) embeddings.emplace_back(e);
      Result<std::vector<std::vector<float>>> made = block->adaln_tables(embeddings);
      if (!made) {
        if (made.error().code == Errc::Cancelled) (void)ctx->synchronize();
        return wrap(strf("block %u AdaLN tables", i).c_str(), std::move(made).take_error());
      }
      for (std::size_t s = 1; s < j.plan.size(); ++s) j.tables[s][i] = std::move(made.value()[s - 1]);
      host::trace_mark("blk_tables", i);
      // the products are done and fetched, the queue is empty: a cancel is not made to wait for the block's run as well
      if (cancelled("after the AdaLN tables")) {
        (void)ctx->synchronize();
        return make_error(Errc::Cancelled, strf("H3 transformer: cancelled after block %u's AdaLN tables", i));
      }
    }
    if (options.adapters != nullptr) {
      const std::string prefix = "blocks." + std::to_string(i) + ".";
      constexpr LinearSlot kSlots[] = {
          LinearSlot::Qkv, LinearSlot::Out, LinearSlot::Gate,
          LinearSlot::Fc1, LinearSlot::Fc2, LinearSlot::Adaln,
      };
      for (const LinearSlot slot : kSlots) {
        const char* suffix = linear_slot_name(slot);
        const std::vector<LowRankFactors> fs = options.adapters->layers(prefix + suffix);
        if (!fs.empty()) {
          if (Status s = block->set_adapters(slot, fs); !s.ok()) {
            return wrap(strf("block %u adapter %s", i, suffix).c_str(), std::move(s).take_error());
          }
        }
      }
    }
    run.layer = i;
    Result<BlockResult> done = block->run(run, false);
    host::trace_mark("blk_run_end", i);
    if (!done) {
      // a cancel the block answered itself stopped part way through its stages: what they queued is still on the device
      if (done.error().code == Errc::Cancelled) (void)ctx->synchronize();
      return wrap(strf("block %u", i).c_str(), std::move(done).take_error());
    }
    if (options.observe && (!options.observe_block || options.observe_block(i))) {
      Result<std::vector<float>> values = download(*j.hidden, act, T * D);
      if (!values) return wrap(strf("block %u", i).c_str(), std::move(values).take_error());
      if (Status s = note(strf("block.%u", i), values.value()); !s.ok()) return std::move(s).take_error();
    }
    if (ahead && i + 1 < dims.blocks) {
      // A cancel is not made to wait for the next block's weights to be read: asked before the host begins on them (the check at the top of
      // the next turn comes after, and the queue it then waits for is the same one)
      if (cancelled("after a block")) {
        (void)ctx->synchronize();
        return make_error(Errc::Cancelled, strf("H3 transformer: cancelled after block %u", i));
      }
      Result<std::uint64_t> mark = ctx->mark();
      if (!mark) return wrap(strf("block %u", i).c_str(), std::move(mark).take_error());
      if (Status queued = prefetch_block(i + 1, mark_before, timings); !queued.ok()) {
        if (queued.error().code != Errc::Unsupported) {
          if (queued.error().code == Errc::Cancelled) (void)ctx->synchronize();
          return std::move(queued).take_error();
        }
        ahead = false;  // this block's layers are not all W8A8 layers: the original sequence from here on
      }
      mark_before = mark.value();
      host::trace_mark("blk_prefetched", i);
      if (curves) {
        // The next block's AdaLN: the host's share of it is made now, while the device finishes this block, and not after the drain below, where
        // the device would wait for it (a millisecond a block; the values are the same ones, taken from the same weights and time embedding).
        Result<std::vector<float>> made = block_modulation(i + 1, temb.value(), timestep_rows);
        if (!made) return wrap(strf("block %u AdaLN", i + 1).c_str(), std::move(made).take_error());
        modulation_ahead = std::move(made).value();
        modulation_ahead_for = i + 1;
      }
      // A job that can be cancelled has the device finish this block before the next one's work is queued behind it (the weights just queued
      // for the next block copy while it runs, and the host's share of reading them was made while it ran): a cancel is then answered with a
      // segment of a block queued at the most, where without this the next block's first half would stand behind the end of this one.
      if (options.cancel) {
        if (Status s = ctx->synchronize(); !s.ok()) return wrap(strf("block %u", i).c_str(), std::move(s).take_error());
        host::trace_mark("blk_drained", i);
        if (cancelled("with a block drained")) return make_error(Errc::Cancelled, strf("H3 transformer: cancelled after block %u", i));
      }
    }
  }
  {
    const auto waited = Clock::now();
    if (Status s = ctx->synchronize(); !s.ok()) return wrap("blocks", std::move(s).take_error());
    timings.compute_s += seconds_since(waited);
  }
  host::trace_mark("blocks_end");
  if (make_tables) j.tables_made = true;
  if (use_tables) std::vector<std::vector<float>>().swap(j.tables[planned]);  // this step's tables are spent (the blocks copied theirs to the device)

  // the final layer
  const auto heading = Clock::now();
  const std::uint32_t audio_row = rows.value().index[layout.audio_start];
  const std::uint32_t video_row = rows.value().index[layout.video_start];
  if (Status s = final_layer(j, temb.value(), static_cast<std::uint32_t>(timestep_rows), audio_row, video_row, step, result); !s.ok()) {
    return std::move(s).take_error();
  }
  if (casts) {  // `_to_dtype([video], video_dtype)`: the model hands its velocities back in the dtype its inputs arrived in
    for (float& v : result.video) v = narrow_to_bf16(v);
    for (float& v : result.audio) v = narrow_to_bf16(v);
  }
  timings.head_s = seconds_since(heading);
  timings.total_s = seconds_since(started);
  {  // the arena-stats flag doubles as this step's split (embed/decode/compute/head), for a run whose speed needs a name
    static const bool split = [] {
      const char* gate = std::getenv("ZETHUS_Q6K_ARENA_STATS");
      return gate != nullptr && *gate != 0 && std::strcmp(gate, "0") != 0;
    }();
    if (split) {
      std::fprintf(stderr, "[h3step] embed %.2f s, decode %.2f s (%llu device, %llu host, %llu prefetched), compute %.2f s, head %.2f s, total %.2f s",
                   timings.embed_s, timings.decode_s, static_cast<unsigned long long>(timings.device_decoded_layers),
                   static_cast<unsigned long long>(timings.host_decoded_layers), static_cast<unsigned long long>(timings.prefetched_blocks),
                   timings.compute_s, timings.head_s, timings.total_s);
      std::fputc(10, stderr);
    }
  }
  host::trace_mark("step_end");
  return result;
}

Status H3Transformer::Impl::check_plans(const StepInputs& step) const {
  const struct {
    const char* what;
    std::span<const double> plan;
  } plans[] = {{"video", step.plan_video}, {"audio", step.plan_audio}};
  for (const auto& p : plans) {
    if (p.plan.empty()) continue;
    if (dims.pdd_steps == 0) {
      return make_error(Errc::InvalidArgument, strf("H3 transformer: a PDD plan was given for the %s head, but this model's heads are plain Linears", p.what));
    }
    if (p.plan.size() != dims.pdd_steps) {
      return make_error(Errc::InvalidArgument, strf("H3 transformer: the %s head's plan has %zu weights, the model's PDD heads number %u", p.what, p.plan.size(),
                                                    dims.pdd_steps));
    }
    for (const double share : p.plan) {
      if (!std::isfinite(share)) return make_error(Errc::InvalidArgument, strf("H3 transformer: the %s head's plan holds a value that is not finite", p.what));
    }
  }
  return {};
}

Status H3Transformer::Impl::final_layer(Job& j, std::span<const float> temb, std::uint32_t rows, std::uint32_t audio_row, std::uint32_t video_row,
                                        const StepInputs& step, StepOutputs& out) {
  const std::uint64_t D = hidden_width();
  const std::uint64_t Na = j.layout.audio_rows, Nv = j.layout.video_rows;
  const bool curves = dims.adaln_curve_grid > 0;

  // [shift audio | scale audio | shift video | scale video]
  std::vector<float> modulation(4 * D);
  const host::Buffer* mod = nullptr;
  if (curves) {
    // the head's AdaLN of the curves: one float32 Linear of the embedding of the two rows the heads read, no SiLU, shift then scale
    const std::uint32_t rank = dims.block.time_dim;
    for (std::uint64_t h = 0; h < 2; ++h) {
      const std::uint32_t row = h == 0 ? audio_row : video_row;
      if (row >= rows) return make_error(Errc::Internal, strf("H3 transformer: the head reads timestep row %u of %u", row, rows));
      const std::vector<float> ada = host_linear(*final_curve, temb.subspan(static_cast<std::size_t>(row) * rank, rank), 1);
      std::copy(ada.begin(), ada.end(), modulation.begin() + static_cast<std::ptrdiff_t>(h * 2 * D));
    }
  } else {
    // the head's AdaLN: silu(time embedding) in the activation type, one Linear, shift then scale of every row
    std::vector<float> activated(temb.size());
    for (std::size_t i = 0; i < activated.size(); ++i) activated[i] = silu32(temb[i]);
    Result<const host::Buffer*> head_in = ensure(slots.head_in, static_cast<std::uint64_t>(rows) * dims.block.time_dim * dtype_size(act));
    if (!head_in) return wrap("head AdaLN", std::move(head_in).take_error());
    Result<const host::Buffer*> head_ada = ensure(slots.head_ada, static_cast<std::uint64_t>(rows) * 2 * D * dtype_size(act));
    if (!head_ada) return wrap("head AdaLN", std::move(head_ada).take_error());
    if (Status s = ops.upload_into(*head_in.value(), act, activated); !s.ok()) return wrap("head AdaLN", std::move(s).take_error());
    if (Status s = ops.linear(*final_adaln, *head_in.value(), rows, *head_ada.value(), act); !s.ok()) return wrap("head AdaLN", std::move(s).take_error());
    Result<std::vector<float>> ada = download(*head_ada.value(), act, static_cast<std::uint64_t>(rows) * 2 * D);
    if (!ada) return wrap("head AdaLN", std::move(ada).take_error());

    const auto copy_row = [&](std::uint32_t row, std::uint64_t shift_at) {
      std::memcpy(modulation.data() + shift_at * D, ada.value().data() + static_cast<std::uint64_t>(row) * 2 * D, 2 * D * sizeof(float));
    };
    copy_row(audio_row, 0);
    copy_row(video_row, 2);
    Result<const host::Buffer*> uploaded = ensure(slots.head_mod, 4 * D * kAuxBytes);
    if (!uploaded) return wrap("head modulation", std::move(uploaded).take_error());
    if (Status s = ops.upload_into(*uploaded.value(), kAux, modulation); !s.ok()) return wrap("head modulation", std::move(s).take_error());
    mod = uploaded.value();
  }

  // With the widening on the device (ABI 1.14's CONVERT_ROWS) the curves' heads take their x * (1 + scale) + shift as a table of two float32
  // vectors a head, [factor audio | shift audio | factor video | shift video], made from the same float32 modulation by the same float32 sum
  // that the host pass forms its factor with.
  const bool convert = convert_on_device();
  const host::Buffer* affine = nullptr;
  if (convert && curves) {
    std::vector<float> table(4 * D);
    for (std::uint64_t h = 0; h < 2; ++h) {
      const float* shift = modulation.data() + (2 * h) * D;
      const float* scale = modulation.data() + (2 * h + 1) * D;
      float* factor_out = table.data() + (2 * h) * D;
      float* shift_out = table.data() + (2 * h + 1) * D;
      for (std::uint64_t c = 0; c < D; ++c) {
        factor_out[c] = 1.0F + scale[c];
        shift_out[c] = shift[c];
      }
    }
    Result<const host::Buffer*> uploaded = ensure(slots.head_mod, 4 * D * kAuxBytes);
    if (!uploaded) return wrap("head modulation", std::move(uploaded).take_error());
    if (Status s = ops.upload_into(*uploaded.value(), kAux, table); !s.ok()) return wrap("head modulation", std::move(s).take_error());
    affine = uploaded.value();
  }

  // the normalized rows of each head (the hidden rows are read where they lie), as the engine rounds them to the activation type
  struct Head {
    Slot* norm;
    Slot* norm32;
    std::uint64_t first, rows, scale_row;
    const char* what;
  };
  constexpr std::uint64_t kHeadChunkRows = 4096;
  const Head heads[] = {{&slots.norm_a, &slots.norm32_a, j.layout.audio_start, Na, 1, "audio head"},
                        {&slots.norm_v, &slots.norm32_v, j.layout.video_start, Nv, 3, "video head"}};
  const std::span<const double> plans[2] = {step.plan_audio, step.plan_video};
  std::vector<float> outputs[2];
  for (int h = 0; h < 2; ++h) {
    const Head& head = heads[h];
    if (head.rows == 0) continue;  // an image-only model has no audio rows and no audio head
    if (Status s = cancel_point(h == 0 ? "before the audio head" : "before the video head"); !s.ok()) return s;
    const LinearDevice& base_head = h == 0 ? *audio_head : *video_head;
    std::optional<LinearDevice> pdd_device;
    std::vector<float> host_factor;
    const float* host_shift = nullptr;
    if (curves && !convert) {
      host_shift = modulation.data() + (head.scale_row - 1) * D;
      const float* scale = modulation.data() + head.scale_row * D;
      host_factor.resize(D);
      for (std::uint64_t c = 0; c < D; ++c) host_factor[c] = 1.0F + scale[c];
    }
    outputs[h].reserve(static_cast<std::size_t>(head.rows * base_head.out));
    for (std::uint64_t r = 0; r < head.rows; r += kHeadChunkRows) {
      const std::uint64_t chunk = std::min<std::uint64_t>(kHeadChunkRows, head.rows - r);
      Result<const host::Buffer*> norm = ensure(*head.norm, chunk * row_bytes());
      if (!norm) return wrap(head.what, std::move(norm).take_error());
      zethus_op_desc d = ops.op_desc(ZETHUS_OP_ROW_NORM, act, chunk, D);
      d.aux_dtype = code(kAux);
      d.eps = static_cast<double>(dims.final_norm_eps);
      const host::Buffer* source = norm.value();
      if (curves) {
        // The engine's norm_modulate with a float32 modulation: the norm rounded to the activation type, taken to float32, then
        // x * (1 + scale) + shift as three float32 operations (mul_ then add_). The device op rounds once and fuses; the host does it as the
        // engine does, on the downloaded rows, and the float32 result is the head's input as it is.
        d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT;
        if (Status s = ops.run_op(d, {{&*j.hidden, (head.first + r) * row_bytes()}, {norm.value(), 0}, {&*final_norm, 0}}); !s.ok()) {
          return wrap(head.what, std::move(s).take_error());
        }
        if (r == 0) host::trace_mark("head_norm", static_cast<std::uint32_t>(h));
        Result<const host::Buffer*> staged = ensure(*head.norm32, chunk * D * sizeof(float));
        if (!staged) return wrap(head.what, std::move(staged).take_error());
        if (convert) {
          const BufferRef factor{affine, static_cast<std::uint64_t>(2 * h) * D * kAuxBytes};
          const BufferRef shift{affine, static_cast<std::uint64_t>(2 * h + 1) * D * kAuxBytes};
          if (Status s = ops.convert_rows({norm.value(), 0}, act, {staged.value(), 0}, DType::F32, chunk, D, &factor, &shift); !s.ok()) {
            return wrap(head.what, std::move(s).take_error());
          }
        } else {
          if (Status s = widen_rows(*norm.value(), *staged.value(), chunk, host_factor.data(), host_shift, "with a head's rows on the host"); !s.ok()) {
            return s;
          }
        }
        if (r == 0) host::trace_mark("head_widen", static_cast<std::uint32_t>(h));
        source = staged.value();
      } else {
        d.flags = ZETHUS_ROWNORM_RMS | ZETHUS_ROWNORM_WEIGHT | ZETHUS_ROWNORM_SCALE | ZETHUS_ROWNORM_SCALE_PLUS_ONE | ZETHUS_ROWNORM_SHIFT;
        if (Status s = ops.run_op(d, {{&*j.hidden, (head.first + r) * row_bytes()},
                                      {norm.value(), 0},
                                      {&*final_norm, 0},
                                      {mod, head.scale_row * D * kAuxBytes},
                                      {mod, (head.scale_row - 1) * D * kAuxBytes}});
            !s.ok()) {
          return wrap(head.what, std::move(s).take_error());
        }
        if (act != DType::F32) {
          // the engine takes the narrow normalized rows to float32 before the float32 head
          Result<const host::Buffer*> staged = ensure(*head.norm32, chunk * D * sizeof(float));
          if (!staged) return wrap(head.what, std::move(staged).take_error());
          if (convert) {
            if (Status s = ops.convert_rows({norm.value(), 0}, act, {staged.value(), 0}, DType::F32, chunk, D); !s.ok()) {
              return wrap(head.what, std::move(s).take_error());
            }
          } else if (Status s = widen_rows(*norm.value(), *staged.value(), chunk, nullptr, nullptr, "with a head's rows on the host"); !s.ok()) {
            return s;
          }
          source = staged.value();
        }
      }
      Result<std::vector<float>> values = head32(base_head, *source, chunk);
      if (!values) return wrap(head.what, std::move(values).take_error());
      if (!plans[h].empty()) {
        if (!pdd_device) {
          if (Status s = cancel_point("between a head's two products"); !s.ok()) return wrap(head.what, std::move(s).take_error());
          const PddHead& stack = h == 0 ? *audio_pdd : *video_pdd;
          Result<PddFused> fused = fuse_pdd_head(stack, plans[h]);
          if (!fused) return wrap(head.what, std::move(fused).take_error());
          LinearWeights delta;
          delta.out_features = stack.out_features;
          delta.in_features = stack.in_features;
          delta.weight = std::move(fused.value().weight);
          delta.bias = std::move(fused.value().bias);
          Result<LinearDevice> device =
              ops32.upload_layer(h == 0 ? "audio PDD heads, fused" : "video PDD heads, fused", delta, delta.out_features, delta.in_features);
          if (!device) return wrap(head.what, std::move(device).take_error());
          pdd_device.emplace(std::move(device).value());
        }
        Result<std::vector<float>> extra = head32(*pdd_device, *source, chunk);
        if (!extra) return wrap(head.what, std::move(extra).take_error());
        if (extra.value().size() != values.value().size()) {
          return wrap(head.what, make_error(Errc::Internal, "H3 transformer: the fused PDD head's rows do not match the base head's"));
        }
        for (std::size_t i = 0; i < values.value().size(); ++i) values.value()[i] += extra.value()[i];
      }
      outputs[h].insert(outputs[h].end(), values.value().begin(), values.value().end());
    }
    host::trace_mark("head_gemm", static_cast<std::uint32_t>(h));
  }
  if (Status s = note("audio_rows", outputs[0]); !s.ok()) return s;
  if (Status s = note("video_rows", outputs[1]); !s.ok()) return s;

  Result<std::vector<float>> video = unpatchify_video(outputs[1], j.spec.latent_frames, j.spec.latent_height, j.spec.latent_width);
  if (!video) return std::move(video).take_error();
  Result<std::vector<float>> audio = unpack_audio(outputs[0], j.spec.audio_latents);
  if (!audio) return std::move(audio).take_error();
  out.video = std::move(video).value();
  out.audio = std::move(audio).value();
  host::trace_mark("head_unpatch");
  return {};
}

// ====================================================================================================== public

TransformerDims fasth3_transformer_dims() {
  TransformerDims dims;  // the base model's block and counts
  dims.block.time_dim = 8;
  dims.adaln_curve_grid = 1025;
  dims.pdd_steps = 32;
  dims.pdd_sampler_steps = 8;
  dims.attention_gate = true;
  return dims;
}

TransformerDims eros_transformer_dims() {
  TransformerDims dims;
  dims.block.time_dim = 16;
  dims.adaln_curve_grid = 4097;
  dims.pdd_steps = 0;
  dims.pdd_sampler_steps = 0;
  dims.attention_gate = false;
  return dims;
}

Result<TransformerDims> curve_transformer_dims(const SafetensorsFile& file) {
  const TensorInfo* table = file.index().find("adaln_t_table");
  if (table == nullptr) return make_error(Errc::NotFound, "the checkpoint has no tensor \"adaln_t_table\": it is not a curve-table transformer");
  if (table->dtype != DType::F32 || table->rank != 2 || table->dims[0] < 2 || table->dims[1] == 0 || table->dims[0] > 65536 || table->dims[1] > 4096) {
    return make_error(Errc::InvalidArgument, strf("\"adaln_t_table\" must be a float32 matrix of 2 to 65536 rows and 1 to 4096 columns (it is %s, rank %u)",
                                                  dtype_name(table->dtype), table->rank));
  }
  TransformerDims dims;  // the base model's block and counts
  dims.adaln_curve_grid = static_cast<std::uint32_t>(table->dims[0]);
  dims.block.time_dim = static_cast<std::uint32_t>(table->dims[1]);
  return dims;
}

H3Transformer::H3Transformer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
H3Transformer::H3Transformer(H3Transformer&&) noexcept = default;
H3Transformer& H3Transformer::operator=(H3Transformer&&) noexcept = default;
H3Transformer::~H3Transformer() = default;

const TransformerDims& H3Transformer::dims() const noexcept { return impl_->dims; }
DType H3Transformer::activation() const noexcept { return impl_->act; }

Status H3Transformer::begin_job(const JobInputs& job) { return impl_->begin_job(job); }
Status H3Transformer::plan_steps(std::span<const PlannedStep> steps) { return impl_->plan_steps(steps); }
bool H3Transformer::has_job() const noexcept { return impl_->job.has_value(); }
const PackedLayout& H3Transformer::layout() const { return impl_->job->layout; }
const VedaLayout& H3Transformer::veda_layout() const { return impl_->job->veda; }
void H3Transformer::end_job() { impl_->job.reset(); }

Result<StepOutputs> H3Transformer::forward(const StepInputs& step) { return impl_->forward(step); }

Result<H3Transformer> H3Transformer::create(host::Context& context, const TransformerDims& dims, DType activation, TransformerWeights& weights,
                                            TransformerOptions options) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::Unsupported, strf("H3 transformer: activations of type %s are not supported (F32 or BF16)", dtype_name(activation)));
  }
  if (Status s = check_dims(dims); !s.ok()) return std::move(s).take_error();

  auto impl = std::make_unique<Impl>(context, dims, activation, weights, std::move(options));
  // The first blocks' pages are made ready while the resident layers and block 0 are read, and the job's setup goes on after.
  if (const std::uint32_t window = impl->prefault_window(); window != 0) {
    std::uint32_t hinted = 0;
    impl->hint_blocks(hinted, window);
  }
  if (Status s = impl->load_resident(); !s.ok()) return std::move(s).take_error();

  // ABI 1.14's CONVERT_ROWS (TransformerOptions::convert_rows): the option, else the diagnostic environment variable, else wherever the backend
  // has the operation between float32 and this activation type. A step that has an observer still takes the host passes (convert_on_device).
  {
    using Mode = TransformerOptions::ConvertRows;
    Mode mode = impl->options.convert_rows;
    if (mode == Mode::Auto) {
      if (const char* text = std::getenv("ZETHUS_H3_CONVERT_ROWS"); text != nullptr) {
        const std::string_view named(text);
        if (named == "off") mode = Mode::Off;
        if (named == "on") mode = Mode::On;
      }
    }
    if (mode != Mode::Off) {
      if (Status s = impl->ops.probe_convert_rows(); !s.ok()) return impl->wrap("CONVERT_ROWS", std::move(s).take_error());
      impl->device_convert = impl->ops.convert_support == StageOps::ConvertSupport::Yes;
      if (!impl->device_convert && mode == Mode::On) {
        return make_error(Errc::Unsupported,
                          strf("H3 transformer: CONVERT_ROWS was asked for, and the backend has none between float32 and %s", dtype_name(activation)));
      }
    }
  }

  // with AdaLN curves the blocks carry no AdaLN layer on the device: each step brings the modulation of the block it runs. The VSA gate
  // layer is the provider's (nothing else computes the product), so a run without a provider that wants it leaves the layer on the disk.
  const bool with_gate = dims.attention_gate && impl->options.attention == Attention::Provided && impl->options.provider != nullptr &&
                         impl->options.provider->wants_gate();
  // the streaming block starts as block 0
  {
    const std::unique_ptr<BlockWeightSource> source = weights.block_source(0);
    Result<H3Block> made =
        H3Block::create(context, dims.block, activation, *source, impl->options.block, dims.adaln_curve_grid == 0, with_gate);
    if (!made) return impl->wrap("block 0", std::move(made).take_error());
    impl->block.emplace(std::move(made).value());
    impl->loaded = 0;
  }
  // Resident weight sets (TransformerOptions::resident_blocks): every block's layers loaded once into their own
  // buffers, and the walk swaps them in. What the device cannot hold falls back to streaming: an allocation refused
  // for want of memory leaves the block on its own born set, and the job streams as every job ran before. Any other
  // refusal is the job's error, not a fallback's cue.
  if (impl->options.resident_blocks) {
    auto source_for = [&weights](std::uint32_t i) { return weights.block_source(i); };
    if (Status s = impl->block->make_resident(dims.blocks, source_for, impl->options.cancel); !s.ok()) {
      if (s.error().code == Errc::OutOfMemory || s.error().code == Errc::Cancelled) {
        std::fputs("[h3] the resident weight sets did not fit; the job streams instead\n", stderr);
      } else {
        return impl->wrap("the resident weight sets", std::move(s).take_error());
      }
    } else {
      impl->resident_mode = true;
    }
  }
  return H3Transformer(std::move(impl));
}

}  // namespace zethus::h3
