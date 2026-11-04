// The geometry of the MiniMax H3 video VAE's decode, on the host: which latent windows the ViT decoder is run over, how the tiles of one window
// are laid out and stitched, and how consecutive windows are cross-faded into the clip. It is backend/engine/models/minimax_h3/components/
// video_autoencoder.py (`_split_tiles`, `_blend`, `_stitch`-by-tails in `_decode_clip`, and the chunking of `_decode`) with no device in it, so
// the part of the decode that decides which frames of the output come from where is held against the engine's own run (the golden
// native/tools/h3_video_vae_plan_golden.py records) before any of it runs on a card.
//
// The decode in one paragraph. The latent video (T latent frames of H x W cells, 24 channels each) is padded at its end by copies of its last
// frame so that its length plus `token_drop` is a whole number of chunks of `tokens_chunk_size` latent frames; clip i is the window of
// tokens_chunk_size + token_overlap latent frames starting at i * tokens_chunk_size, so consecutive windows share `token_overlap` latent frames.
// Every window is decoded by the ViT (spatially in tiles of at most 256 pixels, a tile being 16 x 16 latent cells, the tiles overlapping by at
// least 64 pixels and the overlaps cross-faded) into 4 pixel frames per latent frame. Of the decoded frames the first `frame_pre_padding` are
// the encoder's implicit padding and are dropped; the next `chunk_frames - frame_pre_padding` are the window's own, and the `frame_overlap`
// frames after those are the window's tail, which is cross-faded with the head of the next window over n = `frame_overlap` frames (the head's
// weight is i/n and the tail's 1 - i/n, for frame i of the n). The last window's tail is written as it is. A video of one latent frame is five
// copies of it, decoded once, of which the single frame at `frame_pre_padding` is kept.
//
// Pixels are float32 in the order [frame][row][column][channel] (channel = 3), the order the final RGB24 frames and the unpatchify want.
//
// Pure host code, no state, no device.
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::h3::vae {

// Pixels a latent cell stands for (the decoder's patch edge) and pixel frames a latent frame stands for (its temporal patch).
inline constexpr std::uint32_t kSpatialRatio = 16;
inline constexpr std::uint32_t kTemporalRatio = 4;
// The decoder's channels (RGB), the latent's channels, and the tokens the decoder appends to every window (4 learned registers and one zero token).
inline constexpr std::uint32_t kPixelChannels = 3;
inline constexpr std::uint32_t kLatentChannels = 24;
inline constexpr std::uint32_t kRegisterTokens = 4;
inline constexpr std::uint32_t kExtraTokens = kRegisterTokens + 1;
// The tile edge and the least overlap the engine decodes with.
inline constexpr std::uint32_t kTileEdge = 256;
inline constexpr std::uint32_t kTileMinOverlap = 64;

// --------------------------------------------------------------------------------------------------------------------------- tiles

// One axis of the tile layout in pixels: where each tile starts, how long it is, and by how much it overlaps the next (one entry fewer).
// A length no longer than the tile is one tile with no overlap. The count is the smallest whose union covers `length` with every overlap at
// least `min_overlap`, and the slack is dealt out round-robin in whole `ratio` steps so that every tile boundary stays on the latent grid.
// The engine's search does not end when the least overlap is not below the tile; here that is refused. A length that is not a whole number of
// `ratio` steps gets tiles that run past it, as the engine's do; the decode only ever asks for whole latent cells.
struct TileSplit {
  std::vector<std::uint32_t> starts;
  std::vector<std::uint32_t> sizes;
  std::vector<std::uint32_t> overlaps;
};
Result<TileSplit> split_tiles(std::uint32_t length, std::uint32_t tile, std::uint32_t min_overlap, std::uint32_t ratio = kSpatialRatio);

// A block of decoded pixels, [frames][height][width][kPixelChannels] float32.
struct Pixels {
  std::uint32_t frames{0};
  std::uint32_t height{0};
  std::uint32_t width{0};
  std::vector<float> data;

  std::size_t frame_floats() const noexcept { return static_cast<std::size_t>(height) * width * kPixelChannels; }
  std::size_t index(std::uint32_t frame, std::uint32_t row, std::uint32_t col) const noexcept {
    return ((static_cast<std::size_t>(frame) * height + row) * width + col) * kPixelChannels;
  }
};

// The tiles of one window, decoded, in raster order (rows of tiles, left to right), stitched into the window's canvas of height x width pixels:
// every tile is cross-faded with the tail of the tile above it and the tail of the tile to its left (the tails are taken after the horizontal
// blend, so a corner keeps both contributions), then cropped by the overlap it shares with its right and lower neighbours and copied in.
// `rows` and `cols` are the two axes' splits. Every tile must have the same frame count and the size its split names.
Result<Pixels> stitch_tiles(std::span<const Pixels> tiles, const TileSplit& rows, const TileSplit& cols);

// --------------------------------------------------------------------------------------------------------------------------- windows

struct ClipConfig {
  std::uint32_t clip_length{17};   // pixel frames the encoder took at a time
  std::uint32_t token_drop{3};     // latent frames the encoder dropped from the tail of every chunk
  std::uint32_t temporal_ratio{kTemporalRatio};
};

struct TemporalPlan {
  std::uint32_t latents{0};            // the latent frames given
  std::uint32_t tokens_chunk_size{0};  // ceil(clip_length / ratio): latent frames of one chunk
  std::uint32_t token_overlap{0};      // latent frames two windows share
  std::uint32_t frame_pre_padding{0};  // decoded frames at the head of a window that are the encoder's padding
  std::uint32_t frame_overlap{0};      // pixel frames of the cross-fade
  std::uint32_t chunk_frames{0};       // tokens_chunk_size * ratio
  std::uint32_t pad_tokens{0};         // copies of the last latent frame appended (a one-frame video: the frame is repeated tokens_chunk_size times)
  std::uint32_t chunks{0};             // windows that are cross-faded; 0 = one window over all the (padded) latents and no cross-fade
  std::uint32_t output_frames{0};      // frames the clip has
  struct Window {
    std::uint32_t first{0};            // index into the padded latent sequence
    std::uint32_t count{0};
  };
  std::vector<Window> windows;         // `chunks` of them (one when chunks == 0)

  // Length of the padded latent sequence: the windows read [0, padded_latents()).
  std::uint32_t padded_latents() const noexcept { return latents + pad_tokens; }
};

Result<TemporalPlan> make_temporal_plan(std::uint32_t latents, const ClipConfig& config = {});

// Cross-fades decoded windows into the clip, one window at a time (nothing but the 5-frame tail is kept between two). `write` is called with
// consecutive blocks of the finished clip, in order, and the frames of all the blocks add up to plan.output_frames (the padding the plan added
// at the end is cut off). The window's frames are those of one decoded window: plan.windows[i].count * ratio of them.
class TemporalAssembler {
 public:
  using Sink = std::function<Status(const Pixels&)>;
  TemporalAssembler(const TemporalPlan& plan, std::uint32_t temporal_ratio, Sink write);

  // The decoded frames of window `i` (windows must come in order, 0 to windows.size() - 1).
  Status push(std::uint32_t window, const Pixels& decoded);
  // After the last window: writes the final tail. Fails when the frames written are not plan.output_frames.
  Status finish();

 private:
  const TemporalPlan& plan_;
  std::uint32_t ratio_;
  Sink write_;
  std::uint32_t next_window_{0};
  std::uint32_t written_{0};
  bool have_tail_{false};
  Pixels tail_;

  Status emit(const Pixels& block);
};

// --------------------------------------------------------------------------------------------------------------------------- ViT inputs

// The RoPE angles of one decoder pass over a window of t x h x w latent cells: [t * h * w + kExtraTokens, 24] cos and sin in float32, token
// order frame-major then row then column, the five extra tokens last at position 0. A cell's position on each axis is
// 2 * ((index + 0.5) / size) - 1 and angle (axis a, band k) = 2 pi * position_a * theta^-(k / 8), theta 100, the three axes' eight bands side by
// side: 24 angles, each rotating channel i of a head against channel i + 24 (the engine's `MiniMaxH3VideoRotaryPosEmbed`).
struct RopeAngles {
  std::uint32_t tokens{0};
  std::uint32_t pairs{0};
  std::vector<float> cos;
  std::vector<float> sin;
};
Result<RopeAngles> rope_angles(std::uint32_t frames, std::uint32_t rows, std::uint32_t cols, float theta = 100.0F);

// Row r of the [q | k | v] layout the block wants is row source[r] of the checkpoint's fused to_qkv layer, which the released checkpoints store
// interleaved head by head (head, q/k/v, channel) where the block reads (q/k/v, head, channel).
std::vector<std::uint32_t> qkv_row_source(std::uint32_t heads, std::uint32_t head_dim);

}  // namespace zethus::h3::vae
