// The geometry of the MiniMax H3 video VAE's decode: see h3_video_vae_plan.hpp. The arithmetic is the engine's, operation for operation
// (video_autoencoder.py: _split_tiles, _blend, _decode_clip's tails, _decode's chunking), so what the golden checks is the engine's own run.
#include "zethus/core/h3_video_vae_plan.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <string>
#include <utility>

namespace zethus::h3::vae {

namespace {

std::uint32_t ceil_div(std::uint32_t a, std::uint32_t b) noexcept { return (a + b - 1U) / b; }

// Python's (-x) % m for unsigned x and positive m: the amount that rounds x up to a multiple of m.
std::uint32_t negative_mod(std::uint64_t x, std::uint32_t m) noexcept {
  const std::uint32_t rest = static_cast<std::uint32_t>(x % m);
  return rest == 0U ? 0U : m - rest;
}

// Weights of the cross-fade at position i of `extent`: the incoming side's i / extent and the outgoing side's 1 - i / extent, each a float32
// rounded once (positions / blend_extent, then 1 - that), as the engine's _blend makes them.
float weight_in(std::uint32_t i, std::uint32_t extent) noexcept { return static_cast<float>(i) / static_cast<float>(extent); }
float weight_out(std::uint32_t i, std::uint32_t extent) noexcept { return 1.0F - weight_in(i, extent); }

// Cross-fades `tail` into the first `extent` rows (columns, frames) of `b`, in place: the engine's _blend, whose outgoing side is the last `extent`
// rows of the tail and whose incoming side is the first `extent` rows of b, out = tail * (1 - i/extent) + b * (i/extent) for i in [0, extent). The two
// products and the sum are separate float32 operations (the build is ISO C++ and does not contract them into an fma, as the engine's tensor ops are not).
void blend_rows(const Pixels& tail, Pixels& b, std::uint32_t extent) {
  const std::size_t row_floats = static_cast<std::size_t>(b.width) * kPixelChannels;
  const std::uint32_t tail_first = tail.height - extent;
  for (std::uint32_t f = 0; f < b.frames; ++f) {
    for (std::uint32_t y = 0; y < extent; ++y) {
      const float wa = weight_out(y, extent);
      const float wb = weight_in(y, extent);
      const float* a = tail.data.data() + tail.index(f, tail_first + y, 0);
      float* out = b.data.data() + b.index(f, y, 0);
      for (std::size_t k = 0; k < row_floats; ++k) {
        const float left = a[k] * wa;
        const float right = out[k] * wb;
        out[k] = left + right;
      }
    }
  }
}

void blend_columns(const Pixels& tail, Pixels& b, std::uint32_t extent) {
  const std::uint32_t tail_first = tail.width - extent;
  for (std::uint32_t f = 0; f < b.frames; ++f) {
    for (std::uint32_t y = 0; y < b.height; ++y) {
      for (std::uint32_t x = 0; x < extent; ++x) {
        const float wa = weight_out(x, extent);
        const float wb = weight_in(x, extent);
        const float* a = tail.data.data() + tail.index(f, y, tail_first + x);
        float* out = b.data.data() + b.index(f, y, x);
        for (std::uint32_t c = 0; c < kPixelChannels; ++c) {
          const float left = a[c] * wa;
          const float right = out[c] * wb;
          out[c] = left + right;
        }
      }
    }
  }
}

void blend_frames(const Pixels& tail, Pixels& b, std::uint32_t extent) {
  const std::size_t frame = b.frame_floats();
  for (std::uint32_t i = 0; i < extent; ++i) {
    const float wa = weight_out(i, extent);
    const float wb = weight_in(i, extent);
    const float* a = tail.data.data() + (static_cast<std::size_t>(tail.frames) - extent + i) * frame;
    float* out = b.data.data() + static_cast<std::size_t>(i) * frame;
    for (std::size_t k = 0; k < frame; ++k) {
      const float left = a[k] * wa;
      const float right = out[k] * wb;
      out[k] = left + right;
    }
  }
}

// Rows [first, first + count) of every frame of `p`, as a block of its own.
Pixels crop_rows(const Pixels& p, std::uint32_t first, std::uint32_t count) {
  Pixels out;
  out.frames = p.frames;
  out.height = count;
  out.width = p.width;
  out.data.resize(static_cast<std::size_t>(p.frames) * count * p.width * kPixelChannels);
  const std::size_t row = static_cast<std::size_t>(p.width) * kPixelChannels;
  for (std::uint32_t f = 0; f < p.frames; ++f) {
    for (std::uint32_t y = 0; y < count; ++y) {
      const float* src = p.data.data() + p.index(f, first + y, 0);
      std::copy(src, src + row, out.data.data() + out.index(f, y, 0));
    }
  }
  return out;
}

Pixels crop_columns(const Pixels& p, std::uint32_t first, std::uint32_t count) {
  Pixels out;
  out.frames = p.frames;
  out.height = p.height;
  out.width = count;
  out.data.resize(static_cast<std::size_t>(p.frames) * p.height * count * kPixelChannels);
  const std::size_t row = static_cast<std::size_t>(count) * kPixelChannels;
  for (std::uint32_t f = 0; f < p.frames; ++f) {
    for (std::uint32_t y = 0; y < p.height; ++y) {
      const float* src = p.data.data() + p.index(f, y, first);
      std::copy(src, src + row, out.data.data() + out.index(f, y, 0));
    }
  }
  return out;
}

Pixels crop_frames(const Pixels& p, std::uint32_t first, std::uint32_t count) {
  Pixels out;
  out.frames = count;
  out.height = p.height;
  out.width = p.width;
  const std::size_t frame = p.frame_floats();
  out.data.assign(p.data.begin() + static_cast<std::ptrdiff_t>(first * frame), p.data.begin() + static_cast<std::ptrdiff_t>((first + count) * frame));
  return out;
}

bool well_formed(const Pixels& p) noexcept {
  return p.data.size() == static_cast<std::size_t>(p.frames) * p.height * p.width * kPixelChannels;
}

}  // namespace

// --------------------------------------------------------------------------------------------------------------------------- tiles

Result<TileSplit> split_tiles(std::uint32_t length, std::uint32_t tile, std::uint32_t min_overlap, std::uint32_t ratio) {
  if (length == 0U || tile == 0U || ratio == 0U) {
    return make_error(Errc::InvalidArgument, "H3 VAE tiles: the length, the tile and the grid step must be positive");
  }
  TileSplit split;
  if (tile >= length) {
    split.starts = {0U};
    split.sizes = {length};
    return split;
  }
  // A tile no longer than its minimum overlap never covers anything new, and the engine's own search would not end.
  if (min_overlap >= tile) {
    return make_error(Errc::InvalidArgument, "H3 VAE tiles: the least overlap " + std::to_string(min_overlap) + " must be below the tile " + std::to_string(tile));
  }
  std::uint64_t count = ceil_div(length, tile);
  while (static_cast<std::uint64_t>(tile) * count < static_cast<std::uint64_t>(min_overlap) * (count - 1U) + length) ++count;
  const std::uint64_t slack = static_cast<std::uint64_t>(tile) * count - static_cast<std::uint64_t>(min_overlap) * (count - 1U) - length;
  split.overlaps.assign(static_cast<std::size_t>(count - 1U), min_overlap);
  const std::uint64_t steps = slack / ratio;
  for (std::uint64_t i = 0; i < steps; ++i) split.overlaps[static_cast<std::size_t>(i % (count - 1U))] += ratio;
  split.starts.reserve(static_cast<std::size_t>(count));
  split.starts.push_back(0U);
  for (std::size_t i = 0; i + 1U < static_cast<std::size_t>(count); ++i) split.starts.push_back(split.starts.back() + tile - split.overlaps[i]);
  split.sizes.assign(static_cast<std::size_t>(count), tile);
  return split;
}

Result<Pixels> stitch_tiles(std::span<const Pixels> tiles, const TileSplit& rows, const TileSplit& cols) {
  const std::size_t n_rows = rows.starts.size();
  const std::size_t n_cols = cols.starts.size();
  if (n_rows == 0U || n_cols == 0U || rows.sizes.size() != n_rows || cols.sizes.size() != n_cols || rows.overlaps.size() + 1U != n_rows ||
      cols.overlaps.size() + 1U != n_cols) {
    return make_error(Errc::InvalidArgument, "H3 VAE stitch: the tile splits are malformed");
  }
  if (tiles.size() != n_rows * n_cols) {
    return make_error(Errc::InvalidArgument, "H3 VAE stitch: " + std::to_string(tiles.size()) + " tiles for a " + std::to_string(n_rows) + " x " +
                                                 std::to_string(n_cols) + " layout");
  }
  const std::uint32_t frames = tiles[0].frames;
  for (std::size_t i = 0; i + 1U < n_rows; ++i) {
    if (rows.overlaps[i] >= rows.sizes[i] || rows.overlaps[i] >= rows.sizes[i + 1U]) return make_error(Errc::InvalidArgument, "H3 VAE stitch: a row overlap does not fit its tiles");
  }
  for (std::size_t j = 0; j + 1U < n_cols; ++j) {
    if (cols.overlaps[j] >= cols.sizes[j] || cols.overlaps[j] >= cols.sizes[j + 1U]) return make_error(Errc::InvalidArgument, "H3 VAE stitch: a column overlap does not fit its tiles");
  }
  for (std::size_t i = 0; i < n_rows; ++i) {
    for (std::size_t j = 0; j < n_cols; ++j) {
      const Pixels& t = tiles[i * n_cols + j];
      if (!well_formed(t) || t.frames != frames || t.height != rows.sizes[i] || t.width != cols.sizes[j]) {
        return make_error(Errc::InvalidArgument, "H3 VAE stitch: tile " + std::to_string(i) + "," + std::to_string(j) + " is not the " +
                                                     std::to_string(frames) + " x " + std::to_string(rows.sizes[i]) + " x " + std::to_string(cols.sizes[j]) +
                                                     " block its place in the layout needs");
      }
    }
  }
  // The canvas is as long as the last tile ends.
  const std::uint32_t canvas_h = rows.starts.back() + rows.sizes.back();
  const std::uint32_t canvas_w = cols.starts.back() + cols.sizes.back();
  Pixels canvas;
  canvas.frames = frames;
  canvas.height = canvas_h;
  canvas.width = canvas_w;
  canvas.data.assign(static_cast<std::size_t>(frames) * canvas_h * canvas_w * kPixelChannels, 0.0F);

  std::vector<Pixels> row_tails;  // the lower overlap of each tile of the row above, after both of its blends
  std::uint32_t out_y = 0;
  for (std::size_t i = 0; i < n_rows; ++i) {
    std::vector<Pixels> new_tails;
    Pixels left_tail;
    bool have_left = false;
    std::uint32_t out_x = 0;
    std::uint32_t placed_h = 0;
    for (std::size_t j = 0; j < n_cols; ++j) {
      Pixels tile = tiles[i * n_cols + j];
      if (i > 0U) {
        const std::uint32_t extent = std::min({row_tails[j].height, tile.height, rows.overlaps[i - 1U]});
        if (extent > 0U) blend_rows(row_tails[j], tile, extent);
      }
      if (j > 0U && have_left) {
        const std::uint32_t extent = std::min({left_tail.width, tile.width, cols.overlaps[j - 1U]});
        if (extent > 0U) blend_columns(left_tail, tile, extent);
      }
      // Both tails are taken after both blends, so a corner keeps the contributions of both neighbours.
      if (i + 1U < n_rows) new_tails.push_back(crop_rows(tile, tile.height - rows.overlaps[i], rows.overlaps[i]));
      have_left = j + 1U < n_cols;
      if (have_left) left_tail = crop_columns(tile, tile.width - cols.overlaps[j], cols.overlaps[j]);
      std::uint32_t keep_h = tile.height;
      std::uint32_t keep_w = tile.width;
      if (i + 1U < n_rows) keep_h -= rows.overlaps[i];
      if (j + 1U < n_cols) keep_w -= cols.overlaps[j];
      for (std::uint32_t f = 0; f < frames; ++f) {
        for (std::uint32_t y = 0; y < keep_h; ++y) {
          const float* src = tile.data.data() + tile.index(f, y, 0);
          std::copy(src, src + static_cast<std::size_t>(keep_w) * kPixelChannels, canvas.data.data() + canvas.index(f, out_y + y, out_x));
        }
      }
      out_x += keep_w;
      placed_h = keep_h;
    }
    row_tails = std::move(new_tails);
    out_y += placed_h;
  }
  if (out_y != canvas_h) return make_error(Errc::Internal, "H3 VAE stitch: the tiles filled " + std::to_string(out_y) + " rows of " + std::to_string(canvas_h));
  return canvas;
}

// --------------------------------------------------------------------------------------------------------------------------- windows

Result<TemporalPlan> make_temporal_plan(std::uint32_t latents, const ClipConfig& config) {
  if (latents == 0U) return make_error(Errc::InvalidArgument, "H3 VAE plan: a video needs at least one latent frame");
  if (config.temporal_ratio == 0U || config.clip_length == 0U) {
    return make_error(Errc::InvalidArgument, "H3 VAE plan: the clip length and the temporal ratio must be positive");
  }
  const std::uint32_t ratio = config.temporal_ratio;
  TemporalPlan plan;
  plan.latents = latents;
  plan.frame_pre_padding = negative_mod(config.clip_length, ratio);
  plan.tokens_chunk_size = ceil_div(config.clip_length, ratio);
  plan.token_overlap = negative_mod(config.token_drop, plan.tokens_chunk_size);
  const std::uint32_t overlap_frames = plan.token_overlap * ratio;
  plan.frame_overlap = overlap_frames > plan.frame_pre_padding ? overlap_frames - plan.frame_pre_padding : 0U;
  plan.chunk_frames = plan.tokens_chunk_size * ratio;
  // The windows of the engine run short at the end when the encoder dropped a whole chunk or more; a release never does.
  if (config.token_drop >= plan.tokens_chunk_size) {
    return make_error(Errc::Unsupported, "H3 VAE plan: token_drop " + std::to_string(config.token_drop) + " is not below the chunk of " +
                                             std::to_string(plan.tokens_chunk_size) + " latent frames, which this plan does not model");
  }
  if (config.token_drop > 0U && overlap_frames < plan.frame_pre_padding) {
    return make_error(Errc::Unsupported, "H3 VAE plan: the overlap of " + std::to_string(overlap_frames) + " frames is shorter than the encoder's padding of " +
                                             std::to_string(plan.frame_pre_padding) + ", which this plan does not model");
  }

  if (latents == 1U) {
    // Five identical latents (one chunk), decoded once, of which the frame after the padding is kept.
    plan.pad_tokens = plan.tokens_chunk_size - 1U;
    plan.chunks = 0U;
    plan.output_frames = 1U;
    plan.windows = {{0U, plan.tokens_chunk_size}};
    return plan;
  }

  const std::uint64_t num_tokens = static_cast<std::uint64_t>(latents) + config.token_drop;
  plan.pad_tokens = negative_mod(num_tokens, plan.tokens_chunk_size);
  const std::uint64_t chunk_count = (num_tokens + plan.pad_tokens) / plan.tokens_chunk_size;
  const std::uint64_t dropped = config.token_drop > 0U ? 1U : 0U;
  plan.chunks = static_cast<std::uint32_t>(chunk_count - dropped);

  // The padded tail is cut off again: a padded latent frame stands for `ratio` pixel frames, except the one whose chunk ends the encoder's
  // clip, which stands for the clip's odd frame count.
  const std::uint32_t intra_tail = config.clip_length % ratio;
  std::uint64_t pad_frames = 0;
  for (std::uint32_t k = 0; k < plan.pad_tokens; ++k) {
    pad_frames += (intra_tail != 0U && (static_cast<std::uint64_t>(latents) + k) % plan.tokens_chunk_size == 0U) ? intra_tail : ratio;
  }
  const std::uint64_t kept_per_chunk = plan.chunk_frames - plan.frame_pre_padding;
  const std::uint64_t produced = static_cast<std::uint64_t>(plan.chunks) * kept_per_chunk + plan.frame_overlap;
  if (produced <= pad_frames) return make_error(Errc::Unsupported, "H3 VAE plan: no frames are left after the padding is cut off");
  plan.output_frames = static_cast<std::uint32_t>(produced - pad_frames);

  if (plan.chunks == 0U) {
    plan.windows = {{0U, plan.padded_latents()}};
  } else {
    for (std::uint32_t i = 0; i < plan.chunks; ++i) plan.windows.push_back({i * plan.tokens_chunk_size, plan.tokens_chunk_size + plan.token_overlap});
    if (plan.windows.back().first + plan.windows.back().count != plan.padded_latents()) {
      return make_error(Errc::Internal, "H3 VAE plan: the last window does not end with the padded latents");
    }
  }
  return plan;
}

TemporalAssembler::TemporalAssembler(const TemporalPlan& plan, std::uint32_t temporal_ratio, Sink write)
    : plan_(plan), ratio_(temporal_ratio), write_(std::move(write)) {}

Status TemporalAssembler::emit(const Pixels& block) {
  const std::uint32_t room = plan_.output_frames - written_;
  const std::uint32_t copy = std::min(block.frames, room);
  if (copy == 0U) return Status{};
  written_ += copy;
  return copy == block.frames ? write_(block) : write_(crop_frames(block, 0U, copy));
}

Status TemporalAssembler::push(std::uint32_t window, const Pixels& decoded) {
  if (window != next_window_ || window >= plan_.windows.size()) {
    return make_error(Errc::InvalidArgument, "H3 VAE assemble: window " + std::to_string(window) + " pushed when window " + std::to_string(next_window_) +
                                                 " of " + std::to_string(plan_.windows.size()) + " was due");
  }
  const std::uint32_t expected = plan_.windows[window].count * ratio_;
  if (!well_formed(decoded) || decoded.frames != expected) {
    return make_error(Errc::InvalidArgument, "H3 VAE assemble: window " + std::to_string(window) + " has " + std::to_string(decoded.frames) +
                                                 " frames where " + std::to_string(expected) + " were due");
  }
  ++next_window_;
  const std::uint32_t pre = plan_.frame_pre_padding;
  if (plan_.chunks == 0U) {
    // One window, no cross-fade: the frames after the padding, as many as the clip has.
    if (decoded.frames < pre + plan_.output_frames) {
      return make_error(Errc::InvalidArgument, "H3 VAE assemble: the window decoded " + std::to_string(decoded.frames) + " frames, short of " +
                                                   std::to_string(pre + plan_.output_frames));
    }
    return emit(crop_frames(decoded, pre, plan_.output_frames));
  }
  Pixels head = crop_frames(decoded, pre, plan_.chunk_frames - pre);
  if (have_tail_) {
    const std::uint32_t extent = std::min({tail_.frames, head.frames, plan_.frame_overlap});
    if (extent > 0U) blend_frames(tail_, head, extent);
  }
  if (Status s = emit(head); !s.ok()) return s;
  have_tail_ = false;
  if (plan_.token_overlap > 0U) {
    const std::uint32_t first = plan_.chunk_frames + pre;
    if (decoded.frames > first) {
      tail_ = crop_frames(decoded, first, std::min(decoded.frames, 2U * plan_.chunk_frames) - first);
      have_tail_ = true;
    }
  }
  return Status{};
}

Status TemporalAssembler::finish() {
  if (next_window_ != plan_.windows.size()) {
    return make_error(Errc::InvalidArgument, "H3 VAE assemble: " + std::to_string(next_window_) + " of " + std::to_string(plan_.windows.size()) + " windows pushed");
  }
  if (have_tail_) {
    if (Status s = emit(tail_); !s.ok()) return s;
    have_tail_ = false;
  }
  if (written_ != plan_.output_frames) {
    return make_error(Errc::Internal, "H3 VAE assemble: " + std::to_string(written_) + " frames written, " + std::to_string(plan_.output_frames) + " expected");
  }
  return Status{};
}

// --------------------------------------------------------------------------------------------------------------------------- ViT inputs

Result<RopeAngles> rope_angles(std::uint32_t frames, std::uint32_t rows, std::uint32_t cols, float theta) {
  if (frames == 0U || rows == 0U || cols == 0U || !(theta > 1.0F)) {
    return make_error(Errc::InvalidArgument, "H3 VAE rope: the grid must be non-empty and theta above 1");
  }
  constexpr std::uint32_t kBands = 8;  // rotary channels / 2 / axes = 48 / 2 / 3
  constexpr std::uint32_t kAxes = 3;
  // torch.arange(0, 1, 6 / 48) is k / 8 in float32 (exact); inv_freq = 1 / theta ** that.
  float inv_freq[kBands];
  for (std::uint32_t k = 0; k < kBands; ++k) inv_freq[k] = 1.0F / std::pow(theta, static_cast<float>(k) * 0.125F);
  // 2.0 * math.pi is a double that a float32 tensor product takes as a float32.
  const float two_pi = static_cast<float>(2.0 * std::numbers::pi);
  // 2 * ((i + 0.5) / size) - 1, every operation in float32.
  const auto position = [](std::uint32_t i, std::uint32_t size) { return 2.0F * ((static_cast<float>(i) + 0.5F) / static_cast<float>(size)) - 1.0F; };

  RopeAngles out;
  out.pairs = kAxes * kBands;
  out.tokens = frames * rows * cols + kExtraTokens;
  out.cos.assign(static_cast<std::size_t>(out.tokens) * out.pairs, 1.0F);
  out.sin.assign(static_cast<std::size_t>(out.tokens) * out.pairs, 0.0F);
  std::size_t token = 0;
  for (std::uint32_t t = 0; t < frames; ++t) {
    for (std::uint32_t h = 0; h < rows; ++h) {
      for (std::uint32_t w = 0; w < cols; ++w, ++token) {
        const float axis[kAxes] = {position(t, frames), position(h, rows), position(w, cols)};
        for (std::uint32_t a = 0; a < kAxes; ++a) {
          for (std::uint32_t k = 0; k < kBands; ++k) {
            const double angle = static_cast<double>((two_pi * axis[a]) * inv_freq[k]);
            out.cos[token * out.pairs + a * kBands + k] = static_cast<float>(std::cos(angle));
            out.sin[token * out.pairs + a * kBands + k] = static_cast<float>(std::sin(angle));
          }
        }
      }
    }
  }
  // The four registers and the zero token sit at position 0 on every axis: cos 1, sin 0, as initialised.
  return out;
}

std::vector<std::uint32_t> qkv_row_source(std::uint32_t heads, std::uint32_t head_dim) {
  std::vector<std::uint32_t> source(static_cast<std::size_t>(3U) * heads * head_dim);
  for (std::uint32_t part = 0; part < 3U; ++part) {
    for (std::uint32_t h = 0; h < heads; ++h) {
      for (std::uint32_t d = 0; d < head_dim; ++d) {
        source[(static_cast<std::size_t>(part) * heads + h) * head_dim + d] = (h * 3U + part) * head_dim + d;
      }
    }
  }
  return source;
}

}  // namespace zethus::h3::vae
