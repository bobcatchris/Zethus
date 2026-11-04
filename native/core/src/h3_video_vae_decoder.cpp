#include "zethus/core/h3_video_vae_decoder.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>

#include "ltx25_parallel.hpp"
#include "ltx25_stage_ops.hpp"
#include "zethus/core/h3_video_vae_host.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zethus/runtime/strutil.hpp"

namespace zethus::h3::vae {

namespace {

using ltx25::detail::LinearDevice;
using ltx25::detail::StageOps;
using ltx25::detail::parallel_ranges;
using ltx25::detail::worker_count;
using Clock = std::chrono::steady_clock;

// Windows whose post-processing may wait for the helper: each holds the head tokens of its tiles (260 MB at 480 x 832).
constexpr std::size_t kPostDepth = 2;

double elapsed_ms(Clock::time_point since) { return std::chrono::duration<double, std::milli>(Clock::now() - since).count(); }

}  // namespace

namespace cpu {

// ------------------------------------------------------------------------------------------------ float32 <-> the activation type, on the host

void encode_rows_into(DType type, std::span<const float> values, std::vector<std::byte>& out) {
  const std::size_t width = static_cast<std::size_t>(dtype_size(type));
  out.resize(values.size() * width);
  if (type == DType::F32) {
    if (!values.empty()) std::memcpy(out.data(), values.data(), out.size());
    return;
  }
  // every element on its own, so the bytes do not depend on how many threads share them
  parallel_ranges(values.size(), worker_count(values.size()), [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      const std::uint16_t h = f32_to_bf16(values[i]);
      std::memcpy(out.data() + i * width, &h, width);
    }
  });
}

std::vector<std::byte> encode_rows(DType type, std::span<const float> values) {
  std::vector<std::byte> out;
  encode_rows_into(type, values, out);
  return out;
}

void decode_rows_into(DType type, std::span<const std::byte> bytes, std::vector<float>& out) {
  const std::size_t width = static_cast<std::size_t>(dtype_size(type));
  out.resize(bytes.size() / width);
  if (type == DType::F32) {
    if (!out.empty()) std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    return;
  }
  parallel_ranges(out.size(), worker_count(out.size()), [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      std::uint16_t h = 0;
      std::memcpy(&h, bytes.data() + i * width, width);
      out[i] = bf16_to_f32(h);
    }
  });
}

std::vector<float> decode_rows(DType type, std::span<const std::byte> bytes) {
  std::vector<float> out;
  decode_rows_into(type, bytes, out);
  return out;
}

// ------------------------------------------------------------------------------------------------------------------------- the host's parts

// LayerNorm over the rows of x, [rows, width]: (x - mean) / sqrt(var + eps) * weight + bias, the sums in double.
void layer_norm_rows(std::span<const float> x, std::size_t rows, std::size_t width, std::span<const float> weight, std::span<const float> bias,
                     double eps, std::vector<float>& out) {
  out.resize(rows * width);
  // rows are independent and each is computed by the same code in the same order, so the bytes do not depend on the thread count
  parallel_ranges(rows, worker_count(rows * width), [&](std::size_t first, std::size_t last) {
    for (std::size_t r = first; r < last; ++r) {
      const float* in = x.data() + r * width;
      double mean = 0.0;
      for (std::size_t i = 0; i < width; ++i) mean += static_cast<double>(in[i]);
      mean /= static_cast<double>(width);
      double var = 0.0;
      for (std::size_t i = 0; i < width; ++i) {
        const double d = static_cast<double>(in[i]) - mean;
        var += d * d;
      }
      var /= static_cast<double>(width);
      const double inv = 1.0 / std::sqrt(var + eps);
      float* dst = out.data() + r * width;
      for (std::size_t i = 0; i < width; ++i) {
        dst[i] = static_cast<float>((static_cast<double>(in[i]) - mean) * inv * static_cast<double>(weight[i]) + static_cast<double>(bias[i]));
      }
    }
  });
}

// The head's tokens, [frames * rows * cols, 3 * 4 * 16 * 16], to the pixels of the window: token (f, h, w) value ((c * 4 + pt) * 16 + ph) * 16 + pw
// is channel c of pixel frame 4 f + pt, row 16 h + ph, column 16 w + pw (the engine's `unpatchify`).
Pixels unpatchify(std::span<const float> tokens, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols) {
  constexpr std::uint32_t pt = kTemporalRatio, ps = kSpatialRatio, channels = kPixelChannels;
  Pixels out;
  out.frames = frames * pt;
  out.height = rows * ps;
  out.width = cols * ps;
  out.data.assign(static_cast<std::size_t>(out.frames) * out.frame_floats(), 0.0F);
  const std::size_t per_token = static_cast<std::size_t>(channels) * pt * ps * ps;
  // One unit is a row of cells of one latent frame: it writes its own pixel rows and no other unit does, so the units split across threads.
  parallel_ranges(static_cast<std::size_t>(frames) * rows, worker_count(tokens.size()), [&](std::size_t first, std::size_t last) {
    for (std::size_t unit = first; unit < last; ++unit) {
      const std::uint32_t f = static_cast<std::uint32_t>(unit / rows);
      const std::uint32_t h = static_cast<std::uint32_t>(unit % rows);
      for (std::uint32_t w = 0; w < cols; ++w) {
        const float* src = tokens.data() + ((static_cast<std::size_t>(f) * rows + h) * cols + w) * per_token;
        for (std::uint32_t c = 0; c < channels; ++c) {
          for (std::uint32_t t = 0; t < pt; ++t) {
            for (std::uint32_t y = 0; y < ps; ++y) {
              const float* line = src + ((static_cast<std::size_t>(c) * pt + t) * ps + y) * ps;
              float* dst = out.data.data() + out.index(f * pt + t, h * ps + y, w * ps) + c;
              for (std::uint32_t x = 0; x < ps; ++x) dst[static_cast<std::size_t>(x) * channels] = line[x];
            }
          }
        }
      }
    }
  });
  return out;
}

}  // namespace cpu

namespace {

Status cancelled_check(const std::function<bool()>* cancel, const char* where) {
  if (cancel != nullptr && *cancel && (*cancel)()) return make_error(Errc::Cancelled, strf("H3 video VAE: cancelled %s", where));
  return {};
}

// A helper thread for the host's post-processing of a window (unpatchify, stitching, the cross-fade and the caller's sink), so that the card does not
// wait for it. Tasks run one at a time in the order they were queued. The first error stops the later ones and is what finish() and the next push()
// return; `depth` bounds how many wait (each holds a window's head tokens, 260 MB at 480 x 832), and a push beyond it blocks. A queue that is not
// threaded runs every task inline on the calling thread.
class PostQueue {
 public:
  PostQueue(bool threaded, std::size_t depth) : threaded_(threaded), depth_(std::max<std::size_t>(depth, 1)) {
    if (threaded_) worker_ = std::thread([this] { loop(); });
  }
  PostQueue(const PostQueue&) = delete;
  PostQueue& operator=(const PostQueue&) = delete;
  ~PostQueue() { abandon(); }

  Status push(std::function<Status()> task) {
    if (!threaded_) {
      if (failed_) return *error_;
      run(task);
      return failed_ ? Status(*error_) : Status{};
    }
    std::unique_lock<std::mutex> lock(mutex_);
    not_full_.wait(lock, [&] { return queue_.size() < depth_ || failed_; });
    if (failed_) return *error_;
    queue_.push_back(std::move(task));
    not_empty_.notify_one();
    return {};
  }

  // Waits for every queued task, ends the thread and returns the first error.
  Status finish() {
    if (threaded_ && worker_.joinable()) {
      {
        const std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
      }
      not_empty_.notify_all();
      worker_.join();
    }
    const std::lock_guard<std::mutex> lock(mutex_);
    return failed_ ? Status(*error_) : Status{};
  }

  // Ends the thread without running what still waits (an error or a cancel elsewhere: the caller's state is going away).
  void abandon() {
    if (!threaded_ || !worker_.joinable()) return;
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      queue_.clear();
      stopping_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
    worker_.join();
  }

  double busy_ms() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return busy_ms_;
  }

 private:
  // Runs one task (outside the lock) and records its time and its error.
  void run(const std::function<Status()>& task) {
    const Clock::time_point started = Clock::now();
    Status status;
    try {
      status = task();
    } catch (const std::exception& e) {
      status = make_error(Errc::Internal, strf("H3 video VAE: post-processing failed: %s", e.what()));
    } catch (...) {
      status = make_error(Errc::Internal, "H3 video VAE: post-processing failed");
    }
    const double took = elapsed_ms(started);
    const std::lock_guard<std::mutex> lock(mutex_);
    busy_ms_ += took;
    if (!status.ok() && !failed_) {
      failed_ = true;
      error_ = status.error();
      queue_.clear();
    }
    not_full_.notify_all();
  }

  void loop() {
    for (;;) {
      std::function<Status()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return !queue_.empty() || stopping_; });
        if (queue_.empty()) return;  // stopping, and nothing left
        task = std::move(queue_.front());
        queue_.pop_front();
        not_full_.notify_one();
      }
      run(task);
    }
  }

  const bool threaded_;
  const std::size_t depth_;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_, not_full_;
  std::deque<std::function<Status()>> queue_;
  bool stopping_{false};
  bool failed_{false};
  std::optional<Error> error_;
  double busy_ms_{0.0};
  std::thread worker_;
};

// Float buffers of the size of one pass's head tokens, passed between the thread that drives the card and the helper that unpatchifies them, so that a
// pass does not allocate (and zero) 22 MB.
class BufferPool {
 public:
  std::vector<float> take() {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (free_.empty()) return {};
    std::vector<float> v = std::move(free_.back());
    free_.pop_back();
    return v;
  }
  void give(std::vector<float>&& v) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (free_.size() < kKeep) free_.push_back(std::move(v));
  }

 private:
  static constexpr std::size_t kKeep = 8;
  std::mutex mutex_;
  std::vector<std::vector<float>> free_;
};

// A device scratch buffer that grows (replaced, never resized in place) and is reused across passes.
struct Scratch {
  std::optional<host::Buffer> buffer;
  std::uint64_t bytes{0};
};

Result<const host::Buffer*> ensure(host::Context& ctx, Scratch& slot, std::uint64_t bytes) {
  if (slot.buffer && slot.bytes >= bytes) return &*slot.buffer;
  if (slot.buffer) {
    if (Status s = ctx.synchronize(); !s.ok()) return std::move(s).take_error();
  }
  Result<host::Buffer> fresh = ctx.allocate(bytes);
  if (!fresh) return std::move(fresh).take_error();
  slot.buffer.emplace(std::move(fresh).value());
  slot.bytes = bytes;
  return &*slot.buffer;
}

}  // namespace

// ------------------------------------------------------------------------------------------------------------------------------- the decoder

struct VideoVaeDecoder::Impl {
  Impl(host::Context& context, const VaeDims& d, DType activation, const SafetensorsFile& f, DecoderOptions o)
      : ctx(&context),
        dims(d),
        act(activation),
        file(&f),
        options(std::move(o)),
        ops32(context, DType::F32, options.block, 1, 1, d.norm_eps, "H3 video VAE") {}

  host::Context* ctx;
  VaeDims dims;
  DType act;
  const SafetensorsFile* file;
  DecoderOptions options;
  StageOps ops32;  // float32: the embedder and the head

  VaeEdgeWeights edges;
  std::vector<float> extras;  // [kExtraTokens, hidden]: the register tokens, then the all-zero token
  std::optional<LinearDevice> embed;
  std::optional<LinearDevice> head;
  std::optional<H3Block> block;
  Scratch in32, out32;
  std::map<std::tuple<std::uint32_t, std::uint32_t, std::uint32_t>, RopeTables> rope_cache;
  DecodeTimings timings;
  // Host storage kept from pass to pass (a resize to the size it has costs nothing): the latents of a pass gathered, a transfer's bytes, the stream as
  // floats, the normalized rows. Used by the thread that drives the card only.
  std::vector<float> host_cells, host_stream, host_normed;
  std::vector<std::byte> host_bytes;
  BufferPool token_buffers;  // the head tokens of a pass: taken by that thread, given back by the helper that has unpatchified them

  // One tile of one window: its tokens ride in `hidden` from the embedder to the head.
  struct Pass {
    std::size_t window{0};
    std::uint32_t row0{0};  // the tile's first latent row and column in the window's latents
    std::uint32_t col0{0};
    std::uint32_t frames{0};
    std::uint32_t rows{0};
    std::uint32_t cols{0};
    std::optional<host::Buffer> hidden;  // [tokens + kExtraTokens, hidden] in the activation type

    std::uint32_t tokens() const noexcept { return frames * rows * cols; }
  };

  struct WindowInput {
    std::span<const float> latents;  // [frames][rows][cols][24]
    std::uint32_t frames{0};
  };

  // `window` is the window's index among the clip's (the `base` of run_windows plus its place in the sweep). Called from the helper thread of the
  // PostQueue it was given, one window at a time, in order.
  using Done = std::function<Status(std::size_t window, Pixels&& pixels)>;

  Attention attention() const noexcept {
    switch (options.attention) {
      case DecoderOptions::AttentionMode::Dense: return Attention::Dense;
      case DecoderOptions::AttentionMode::Flash: return Attention::Flash;
      case DecoderOptions::AttentionMode::Auto: break;
    }
    return flash_available ? Attention::Flash : Attention::Dense;
  }

  // Whether the backend runs the fused attention on this decoder's heads and activation type (decided once, at create: Auto takes it when it can).
  bool flash_available{false};

  std::uint64_t row_bytes() const noexcept { return static_cast<std::uint64_t>(dims.hidden) * dtype_size(act); }

  Status embed_pass(Pass& pass, const WindowInput& window, std::uint32_t grid_rows, std::uint32_t grid_cols);
  Status head_pass(Pass& pass, std::vector<float>& out_tokens);
  Result<const RopeTables*> rope_for(std::uint32_t frames, std::uint32_t rows, std::uint32_t cols);
  Status run_windows(std::span<const WindowInput> windows, std::size_t base, std::uint32_t rows, std::uint32_t cols, PostQueue& post, const Done& done,
                     const std::function<bool()>* cancel);
};

// The pass's latent cells through the embedder (float32 on the device), rounded to the activation type with the register tokens and the zero token
// behind them, on the device as the pass's residual stream.
Status VideoVaeDecoder::Impl::embed_pass(Pass& pass, const WindowInput& window, std::uint32_t grid_rows, std::uint32_t grid_cols) {
  const std::size_t tokens = pass.tokens();
  const std::size_t width = dims.hidden;
  host_cells.resize(tokens * kLatentChannels);
  {
    std::size_t at = 0;
    for (std::uint32_t f = 0; f < pass.frames; ++f) {
      for (std::uint32_t r = 0; r < pass.rows; ++r) {
        for (std::uint32_t c = 0; c < pass.cols; ++c) {
          const std::size_t cell = (static_cast<std::size_t>(f) * grid_rows + (pass.row0 + r)) * grid_cols + (pass.col0 + c);
          std::memcpy(host_cells.data() + at, window.latents.data() + cell * kLatentChannels, kLatentChannels * sizeof(float));
          at += kLatentChannels;
        }
      }
    }
  }
  Result<const host::Buffer*> in = ensure(*ctx, in32, host_cells.size() * sizeof(float));
  if (!in) return std::move(in).take_error();
  Result<const host::Buffer*> out = ensure(*ctx, out32, tokens * width * sizeof(float));
  if (!out) return std::move(out).take_error();
  if (Status s = ops32.upload_into(*in.value(), DType::F32, host_cells); !s.ok()) return s;
  if (Status s = ops32.linear(*embed, *in.value(), tokens, *out.value(), DType::F32); !s.ok()) return s;

  host_stream.resize((tokens + kExtraTokens) * width);
  if (Status s = ctx->download(*out.value(), 0, std::as_writable_bytes(std::span<float>(host_stream.data(), tokens * width))); !s.ok()) return s;
  std::memcpy(host_stream.data() + tokens * width, extras.data(), extras.size() * sizeof(float));
  cpu::encode_rows_into(act, host_stream, host_bytes);
  Result<host::Buffer> hidden = ctx->allocate(host_bytes.size());
  if (!hidden) return std::move(hidden).take_error();
  if (Status s = ctx->upload(hidden.value(), 0, host_bytes); !s.ok()) return s;
  pass.hidden.emplace(std::move(hidden).value());
  return {};
}

// The pass's tokens after the last block: the residual stream down, the final LayerNorm on the host, the head in float32 on the device, the
// head's tokens back. `out_tokens` is [tokens, patch values].
Status VideoVaeDecoder::Impl::head_pass(Pass& pass, std::vector<float>& out_tokens) {
  const std::size_t tokens = pass.tokens();
  const std::size_t width = dims.hidden;
  const std::size_t patch = dims.patch_values();
  host_bytes.resize(tokens * row_bytes());
  if (Status s = ctx->download(*pass.hidden, 0, host_bytes); !s.ok()) return s;
  cpu::decode_rows_into(act, host_bytes, host_stream);
  cpu::layer_norm_rows(host_stream, tokens, width, edges.norm_weight, edges.norm_bias, static_cast<double>(dims.norm_eps), host_normed);

  Result<const host::Buffer*> in = ensure(*ctx, in32, host_normed.size() * sizeof(float));
  if (!in) return std::move(in).take_error();
  Result<const host::Buffer*> out = ensure(*ctx, out32, tokens * patch * sizeof(float));
  if (!out) return std::move(out).take_error();
  if (Status s = ops32.upload_into(*in.value(), DType::F32, host_normed); !s.ok()) return s;
  if (Status s = ops32.linear(*head, *in.value(), tokens, *out.value(), DType::F32); !s.ok()) return s;
  out_tokens.resize(tokens * patch);
  return ctx->download(*out.value(), 0, std::as_writable_bytes(std::span<float>(out_tokens)));
}

Result<const RopeTables*> VideoVaeDecoder::Impl::rope_for(std::uint32_t frames, std::uint32_t rows, std::uint32_t cols) {
  const auto key = std::make_tuple(frames, rows, cols);
  if (const auto found = rope_cache.find(key); found != rope_cache.end()) return &found->second;
  Result<RopeAngles> angles = rope_angles(frames, rows, cols);
  if (!angles) return std::move(angles).take_error();
  Result<RopeTables> tables = RopeTables::create(*ctx, dims.block_dims(), act, angles.value().tokens, angles.value().cos, angles.value().sin);
  if (!tables) return std::move(tables).take_error();
  return &rope_cache.emplace(key, std::move(tables).value()).first->second;
}

Status VideoVaeDecoder::Impl::run_windows(std::span<const WindowInput> windows, std::size_t base, std::uint32_t rows, std::uint32_t cols, PostQueue& post,
                                          const Done& done, const std::function<bool()>* cancel) {
  Result<TileSplit> row_split = split_tiles(rows * kSpatialRatio, kTileEdge, kTileMinOverlap);
  if (!row_split) return std::move(row_split).take_error();
  Result<TileSplit> col_split = split_tiles(cols * kSpatialRatio, kTileEdge, kTileMinOverlap);
  if (!col_split) return std::move(col_split).take_error();

  std::vector<Pass> passes;
  for (std::size_t w = 0; w < windows.size(); ++w) {
    for (std::size_t r = 0; r < row_split.value().starts.size(); ++r) {
      for (std::size_t c = 0; c < col_split.value().starts.size(); ++c) {
        Pass p;
        p.window = w;
        p.row0 = row_split.value().starts[r] / kSpatialRatio;
        p.col0 = col_split.value().starts[c] / kSpatialRatio;
        p.frames = windows[w].frames;
        p.rows = row_split.value().sizes[r] / kSpatialRatio;
        p.cols = col_split.value().sizes[c] / kSpatialRatio;
        passes.push_back(std::move(p));
      }
    }
  }

  ++timings.sweeps;

  // The embedder: every pass's stream goes up before the first block runs.
  const Clock::time_point embed_start = Clock::now();
  for (Pass& pass : passes) {
    if (Status s = cancelled_check(cancel, "before the embedder"); !s.ok()) return s;
    if (Status s = embed_pass(pass, windows[pass.window], rows, cols); !s.ok()) return s;
  }
  timings.embed_ms += elapsed_ms(embed_start);

  // The blocks, layer-major: one set of weights on the device at a time, run over every pass before the next layer is read.
  const Clock::time_point blocks_start = Clock::now();
  const Status swept = [&]() -> Status {
    for (std::uint32_t layer = 0; layer < dims.layers; ++layer) {
      if (Status s = cancelled_check(cancel, strf("before block %u", layer).c_str()); !s.ok()) return s;
      VaeBlockSource source(*file, layer, dims);
      if (!block) {
        Result<H3Block> made = H3Block::create(*ctx, dims.block_dims(), act, source, options.block, /*with_adaln=*/false);
        if (!made) return std::move(made).take_error();
        block.emplace(std::move(made).value());
      } else if (Status s = block->reload(source); !s.ok()) {
        return s;
      }
      Result<std::vector<float>> modulation = source.modulation();
      if (!modulation) return std::move(modulation).take_error();
      for (Pass& pass : passes) {
        if (Status s = cancelled_check(cancel, strf("in block %u", layer).c_str()); !s.ok()) return s;
        Result<const RopeTables*> rope = rope_for(pass.frames, pass.rows, pass.cols);
        if (!rope) return std::move(rope).take_error();
        const std::uint32_t total = pass.tokens() + kExtraTokens;
        const std::array<Segment, 1> segments{Segment{0, total, 0}};
        BlockInputs inputs;
        inputs.tokens = total;
        inputs.hidden = &*pass.hidden;
        inputs.modulation = modulation.value();
        inputs.segments = segments;
        inputs.rope = rope.value();
        inputs.attention = attention();
        inputs.layer = layer;
        Result<BlockResult> ran = block->run(inputs);
        if (!ran) return std::move(ran).take_error();
      }
    }
    return ctx->synchronize();
  }();
  timings.blocks_ms += elapsed_ms(blocks_start);
  if (!swept.ok()) {
    (void)ctx->synchronize();  // what was queued is done before the caller's buffers go
    return swept;
  }

  // The head, window by window. The card's part of it (the stream down, the float32 head, the tokens back) runs here; the rest of a window (the unpatchify of
  // its tiles, their stitching, the cross-fade and the sink) is a task for the helper, which runs while this thread goes on to the next window's head or the
  // next sweep's blocks.
  std::vector<std::vector<float>> window_tokens;
  std::vector<std::array<std::uint32_t, 3>> window_shapes;
  for (std::size_t i = 0; i < passes.size(); ++i) {
    Pass& pass = passes[i];
    if (Status s = cancelled_check(cancel, "before the head"); !s.ok()) return s;
    const Clock::time_point head_start = Clock::now();
    std::vector<float> tokens = token_buffers.take();
    if (Status s = head_pass(pass, tokens); !s.ok()) return s;
    pass.hidden.reset();
    window_tokens.push_back(std::move(tokens));
    window_shapes.push_back({pass.frames, pass.rows, pass.cols});
    timings.head_ms += elapsed_ms(head_start);
    ++timings.passes;
    if (i + 1 == passes.size() || passes[i + 1].window != pass.window) {
      ++timings.windows;
      auto task = [this, tiles_tokens = std::move(window_tokens), shapes = std::move(window_shapes), row_layout = row_split.value(),
                   col_layout = col_split.value(), done, index = base + pass.window]() mutable -> Status {
        std::vector<Pixels> tiles;
        tiles.reserve(tiles_tokens.size());
        for (std::size_t t = 0; t < tiles_tokens.size(); ++t) {
          tiles.push_back(cpu::unpatchify(tiles_tokens[t], shapes[t][0], shapes[t][1], shapes[t][2]));
          token_buffers.give(std::move(tiles_tokens[t]));
        }
        Result<Pixels> stitched = stitch_tiles(tiles, row_layout, col_layout);
        if (!stitched) return std::move(stitched).take_error();
        return done(index, std::move(stitched).value());
      };
      window_tokens.clear();
      window_shapes.clear();
      const Clock::time_point wait_start = Clock::now();
      const Status pushed = post.push(std::move(task));
      timings.post_wait_ms += elapsed_ms(wait_start);
      if (!pushed.ok()) return pushed;
    }
  }
  return {};
}

// ------------------------------------------------------------------------------------------------------------------------------------ public

VideoVaeDecoder::VideoVaeDecoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
VideoVaeDecoder::VideoVaeDecoder(VideoVaeDecoder&&) noexcept = default;
VideoVaeDecoder& VideoVaeDecoder::operator=(VideoVaeDecoder&&) noexcept = default;
VideoVaeDecoder::~VideoVaeDecoder() = default;

Result<VideoVaeDecoder> VideoVaeDecoder::create(host::Context& context, const VaeDims& dims, DType activation, const SafetensorsFile& file,
                                                DecoderOptions options) {
  if (activation != DType::F32 && activation != DType::BF16) {
    return make_error(Errc::InvalidArgument, "H3 video VAE: the activation type is float32 or bfloat16");
  }
  // The block's linear: W8A16 unless asked (see DecoderOptions::Linear). The VAE's layers all have a bias, which a W8A8 layer carries only where the block is
  // told so, and BlockOptions' own Auto would otherwise take W8A8 wherever the backend can.
  {
    DecoderOptions::Linear linear = options.linear;
    if (const char* text = std::getenv("ZETHUS_VAE_LINEAR"); text != nullptr) {
      const std::string_view named(text);
      if (named == "w8a8") linear = DecoderOptions::Linear::W8A8;
      if (named == "w8a16") linear = DecoderOptions::Linear::W8A16;
    }
    if (options.block.int8_linear == BlockOptions::Int8Linear::Auto) {
      options.block.int8_linear = linear == DecoderOptions::Linear::W8A8 ? BlockOptions::Int8Linear::W8A8 : BlockOptions::Int8Linear::W8A16;
    }
    if (options.block.int8_linear == BlockOptions::Int8Linear::W8A8) options.block.int8_bias = true;
  }
  // The attention, unless a diagnostic run names one (ZETHUS_VAE_ATTENTION: dense, flash or auto): for timing the two next to each other on the card.
  if (const char* text = std::getenv("ZETHUS_VAE_ATTENTION"); text != nullptr) {
    const std::string_view named(text);
    if (named == "dense") options.attention = DecoderOptions::AttentionMode::Dense;
    if (named == "flash") options.attention = DecoderOptions::AttentionMode::Flash;
    if (named == "auto") options.attention = DecoderOptions::AttentionMode::Auto;
  }
  std::unique_ptr<Impl> impl = std::make_unique<Impl>(context, dims, activation, file, std::move(options));
  impl->flash_available = activation == DType::BF16 && H3Block::flash_supported(context, dims.head_dim);
  Result<VaeEdgeWeights> edges = read_edge_weights(file, dims);
  if (!edges) return std::move(edges).take_error();
  impl->edges = std::move(edges).value();
  const std::size_t width = dims.hidden;
  impl->extras.assign(static_cast<std::size_t>(kExtraTokens) * width, 0.0F);  // the zero token is the last row and stays zero
  std::copy(impl->edges.registers.begin(), impl->edges.registers.end(), impl->extras.begin());

  ltx25::LinearWeights embed;
  embed.out_features = dims.hidden;
  embed.in_features = kLatentChannels;
  embed.weight = impl->edges.embed_weight;
  embed.bias = impl->edges.embed_bias;
  Result<LinearDevice> embed_device = impl->ops32.upload_layer("H3 video VAE embedder", embed, embed.out_features, embed.in_features);
  if (!embed_device) return std::move(embed_device).take_error();
  impl->embed.emplace(std::move(embed_device).value());

  ltx25::LinearWeights head;
  head.out_features = dims.patch_values();
  head.in_features = dims.hidden;
  head.weight = impl->edges.proj_weight;
  head.bias = impl->edges.proj_bias;
  Result<LinearDevice> head_device = impl->ops32.upload_layer("H3 video VAE head", head, head.out_features, head.in_features);
  if (!head_device) return std::move(head_device).take_error();
  impl->head.emplace(std::move(head_device).value());
  return VideoVaeDecoder(std::move(impl));
}

const DecodeTimings& VideoVaeDecoder::timings() const noexcept { return impl_->timings; }
void VideoVaeDecoder::reset_timings() noexcept { impl_->timings = DecodeTimings{}; }

VideoVaeDecoder::Effective VideoVaeDecoder::effective() const noexcept {
  Effective e;
  e.activation = impl_->act;
  e.linear = impl_->options.block.int8_linear == BlockOptions::Int8Linear::W8A8 ? DecoderOptions::Linear::W8A8 : DecoderOptions::Linear::W8A16;
  e.attention = impl_->attention() == Attention::Flash ? DecoderOptions::AttentionMode::Flash : DecoderOptions::AttentionMode::Dense;
  return e;
}

Result<Pixels> VideoVaeDecoder::decode_window(std::span<const float> latents, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols,
                                              const std::function<bool()>* cancel) {
  if (frames == 0 || rows == 0 || cols == 0) {
    return make_error(Errc::InvalidArgument, strf("H3 video VAE: a window of %u x %u x %u latent cells has nothing to decode", frames, rows, cols));
  }
  const std::size_t want = static_cast<std::size_t>(frames) * rows * cols * kLatentChannels;
  if (latents.size() != want) {
    return make_error(Errc::InvalidArgument, strf("H3 video VAE: a window of %u x %u x %u latent cells is %zu values, not %zu", frames, rows, cols, want, latents.size()));
  }
  std::optional<Pixels> result;
  const std::array<Impl::WindowInput, 1> window{Impl::WindowInput{latents, frames}};
  const Impl::Done done = [&](std::size_t, Pixels&& pixels) -> Status {
    result.emplace(std::move(pixels));
    return {};
  };
  PostQueue post(/*threaded=*/false, 1);
  if (Status s = impl_->run_windows(window, 0, rows, cols, post, done, cancel); !s.ok()) return std::move(s).take_error();
  if (Status s = post.finish(); !s.ok()) return std::move(s).take_error();
  if (!result) return make_error(Errc::Internal, "H3 video VAE: the window finished without pixels");
  return std::move(*result);
}

Status VideoVaeDecoder::decode(std::span<const float> latents, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols,
                               const TemporalAssembler::Sink& sink, const std::function<bool()>* cancel, const ClipConfig& config) {
  if (frames == 0 || rows == 0 || cols == 0) {
    return make_error(Errc::InvalidArgument, strf("H3 video VAE: a clip of %u x %u x %u latent cells has nothing to decode", frames, rows, cols));
  }
  const std::size_t cell_floats = static_cast<std::size_t>(rows) * cols * kLatentChannels;
  if (latents.size() != static_cast<std::size_t>(frames) * cell_floats) {
    return make_error(Errc::InvalidArgument,
                      strf("H3 video VAE: a clip of %u x %u x %u latent cells is %zu values, not %zu", frames, rows, cols, static_cast<std::size_t>(frames) * cell_floats, latents.size()));
  }
  Result<TemporalPlan> plan = make_temporal_plan(frames, config);
  if (!plan) return std::move(plan).take_error();
  TemporalAssembler assembler(plan.value(), kTemporalRatio, sink);

  // Windows per sweep: what the residual streams of their passes take on the device must fit the budget, and a sweep is no longer than
  // `max_passes_per_sweep` passes, so that the host's post-processing of one sweep runs beside the card's blocks of the next (one window at least).
  Result<TileSplit> row_split = split_tiles(rows * kSpatialRatio, kTileEdge, kTileMinOverlap);
  if (!row_split) return std::move(row_split).take_error();
  Result<TileSplit> col_split = split_tiles(cols * kSpatialRatio, kTileEdge, kTileMinOverlap);
  if (!col_split) return std::move(col_split).take_error();
  const std::uint64_t passes_per_window = static_cast<std::uint64_t>(row_split.value().sizes.size()) * col_split.value().sizes.size();
  auto window_bytes = [&](const TemporalPlan::Window& w) {
    std::uint64_t total = 0;
    for (const std::uint32_t r : row_split.value().sizes) {
      for (const std::uint32_t c : col_split.value().sizes) {
        const std::uint64_t tokens = static_cast<std::uint64_t>(w.count) * (r / kSpatialRatio) * (c / kSpatialRatio) + kExtraTokens;
        total += tokens * impl_->row_bytes();
      }
    }
    return total;
  };

  // The helper that takes a finished window from here: declared after the assembler its tasks push into, so it is gone (joined) first.
  PostQueue post(/*threaded=*/true, kPostDepth);
  const Impl::Done done = [&](std::size_t window, Pixels&& pixels) -> Status { return assembler.push(static_cast<std::uint32_t>(window), pixels); };

  const std::vector<TemporalPlan::Window>& windows = plan.value().windows;
  std::size_t first = 0;
  while (first < windows.size()) {
    std::size_t count = 0;
    std::uint64_t bytes = 0;
    while (first + count < windows.size()) {
      const std::uint64_t more = window_bytes(windows[first + count]);
      if (count > 0 && (bytes + more > impl_->options.resident_budget_bytes || (count + 1) * passes_per_window > impl_->options.max_passes_per_sweep)) break;
      bytes += more;
      ++count;
    }
    // The batch's latents, the padded sequence resolved: a window past the last latent frame repeats it.
    std::vector<std::vector<float>> storage(count);
    std::vector<Impl::WindowInput> inputs(count);
    for (std::size_t k = 0; k < count; ++k) {
      const TemporalPlan::Window& w = windows[first + k];
      storage[k].resize(static_cast<std::size_t>(w.count) * cell_floats);
      for (std::uint32_t f = 0; f < w.count; ++f) {
        const std::uint32_t source = std::min(w.first + f, frames - 1);
        std::memcpy(storage[k].data() + static_cast<std::size_t>(f) * cell_floats, latents.data() + static_cast<std::size_t>(source) * cell_floats,
                    cell_floats * sizeof(float));
      }
      inputs[k] = Impl::WindowInput{storage[k], w.count};
    }
    if (Status s = impl_->run_windows(inputs, first, rows, cols, post, done, cancel); !s.ok()) return s;
    first += count;
  }
  const Clock::time_point wait_start = Clock::now();
  const Status posted = post.finish();
  impl_->timings.post_wait_ms += elapsed_ms(wait_start);
  impl_->timings.stitch_ms += post.busy_ms();
  if (!posted.ok()) return posted;
  return assembler.finish();
}

// ------------------------------------------------------------------------------------------------------------------------------------ pixels

namespace {
constexpr std::array<float, 3> kImagenetMean{0.485F, 0.456F, 0.406F};
constexpr std::array<float, 3> kImagenetStd{0.229F, 0.224F, 0.225F};

// float16 arithmetic by float32 (a sum or product of two halves is exact in it, or at least far from a tie of the half rounding), the rounding to
// half by the runtime's own conversion.
float half_round(float v) { return f16_to_f32(f32_to_f16(v)); }
}  // namespace

Status to_rgb8(std::span<const float> pixels, std::span<std::uint8_t> out, Rounding rounding) {
  if (pixels.size() % kPixelChannels != 0 || out.size() != pixels.size()) {
    return make_error(Errc::InvalidArgument, strf("H3 video VAE: %zu pixel values into %zu bytes (interleaved RGB, as many bytes as values)", pixels.size(), out.size()));
  }
  // Every value on its own: the work splits across threads in whole pixels and the bytes do not depend on how many share it.
  const std::size_t count = pixels.size() / kPixelChannels;
  parallel_ranges(count, worker_count(pixels.size()), [&](std::size_t first, std::size_t last) {
    for (std::size_t i = first * kPixelChannels; i < last * kPixelChannels; ++i) {
      const std::size_t c = i % kPixelChannels;
      // decoded.mul_(std).add_(mean).clamp_(0, 1).mul_(2).sub_(1), in float32
      float v = pixels[i] * kImagenetStd[c];
      v += kImagenetMean[c];
      v = std::min(std::max(v, 0.0F), 1.0F);
      v *= 2.0F;
      v -= 1.0F;
      float scaled = 0.0F;
      if (rounding == Rounding::Round) {
        scaled = std::nearbyint((v + 1.0F) * 127.5F);  // torch.round: halves go to even (the default rounding mode)
      } else {
        const float half = half_round(v);
        scaled = half_round(half_round(half + 1.0F) * 127.5F);  // sub_(-1).mul_(127.5) in float16
      }
      scaled = std::min(std::max(scaled, 0.0F), 255.0F);
      out[i] = static_cast<std::uint8_t>(scaled);  // .to(uint8): the fraction is cut
    }
  });
  return {};
}

}  // namespace zethus::h3::vae
