// The packed sequence of one MiniMax H3 job, built on the host: the geometry the transformer attends over and the modulation each row of
// it gets. This is backend/engine/models/minimax_h3/components/packing.py (build_packed_sequence, build_row_timesteps) and the few lines of
// MiniMaxH3Model.forward that turn its output into AdaLN rows, ported for a first/last-frame (FL2VA) job: no references, no audio
// conditioning, no spatial context, no history anchors (each of those is refused by name, not approximated).
//
// The packed order is   text | keyframe video | audio (the target's, kAudioChannels rows per latent) | target video,
// every row of one modality (video 0, text 1, audio 2) and every row at one timestep. The position of a row has three axes (time and two
// spatial ones), float64, and they are what the transformer's RoPE angles come from; they are computed with the same float64 operations
// in the same order as numpy and torch do (np.linspace, torch.cumsum, numpy's pairwise sum), because a position that differs in its last
// bit differs in the float32 angle it makes, and the golden (native/tools/h3_layout_golden.py) compares them bit for bit.
//
// Everything here is pure host code with no state.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "zethus/core/h3_block.hpp"
#include "zethus/runtime/result.hpp"

namespace zethus::h3 {

// Rows an audio latent takes in the sequence (the two stereo channels of the audio VAE's latent).
inline constexpr std::uint32_t kAudioChannels = 2;
// The noise level of the rows that hold a keyframe: MINIMAX_H3_KEYFRAME_NOISE_AUG, the engine's VISUAL_COND_TIMESTEP.
inline constexpr double kKeyframeTimestep = 0.999;
// The noise level of conditioning audio rows (the engine's AUDIO_COND_TIMESTEP); this family's jobs have none, the value is for completeness.
inline constexpr double kAudioConditionTimestep = 1.0;
// The video latent's channels, the patch's 1 x 2 x 2 voxels and so the width of a video token, and the audio token's width.
inline constexpr std::uint32_t kVideoLatentChannels = 24;
inline constexpr std::uint32_t kAudioLatentChannels = 32;
inline constexpr std::uint32_t kPatchDepth = 1;
inline constexpr std::uint32_t kPatchHeight = 2;
inline constexpr std::uint32_t kPatchWidth = 2;
inline constexpr std::uint32_t kVideoTokenWidth = kVideoLatentChannels * kPatchDepth * kPatchHeight * kPatchWidth;  // 96
inline constexpr std::uint32_t kRopeAxes = 3;

// Where the latent frames of a keyframe sit in time.
enum class Anchor : std::uint8_t {
  First,  // the target's own first frames
  Last,   // the last of the target's time grid
  Frame,  // `frame_index` of it
};

// A run of conditioning frames; its rows come right after the text, in the order of the list.
struct Keyframe {
  Anchor anchor{Anchor::First};
  std::uint32_t latent_frames{1};
  std::int32_t frame_index{0};  // Anchor::Frame only
  // A softened keyframe keeps its own noise level in place of kKeyframeTimestep (the engine's keyframe "timestep" key).
  std::optional<double> timestep;
};

// Z-831: FastH3 Omni multi-reference image conditioning (up to 9 reference images).
struct ImageRef {
  std::uint32_t latent_height{0};
  std::uint32_t latent_width{0};
};

struct LayoutSpec {
  std::vector<std::uint8_t> text_tags;  // one per text token: kModalityVideo, kModalityText or kModalityAudio
  // The target video's latent grid, before the patches: frames, height, width. Height and width are multiples of the patch's.
  std::uint32_t latent_frames{0};
  std::uint32_t latent_height{0};
  std::uint32_t latent_width{0};
  std::uint32_t audio_latents{0};
  std::vector<Keyframe> keyframes;
  std::vector<ImageRef> image_refs;
  // 24 / fps: how far a latent frame's time axis advances per frame relative to 24 fps.
  double video_time_scale{1.0};
  double audio_time_offset{0.0};
};

struct PackedLayout {
  std::uint32_t tokens{0};
  std::uint32_t text_rows{0};
  std::uint32_t condition_video_rows{0};
  std::uint32_t audio_rows{0};
  std::uint32_t video_rows{0};      // the target's
  std::uint32_t rows_per_frame{0};  // (height / patch) * (width / patch)
  // Where each part starts: text at 0, then the keyframes, the audio, the target video.
  std::uint32_t condition_video_start{0};
  std::uint32_t audio_start{0};
  std::uint32_t video_start{0};
  std::vector<double> position_ids;      // [tokens, 3] float64
  std::vector<std::uint8_t> token_tags;  // [tokens]
};

Result<PackedLayout> build_packed_layout(const LayoutSpec& spec);

// A run of video rows the Veda sparse attention tiles as one 3D grid: rows [first, first + frames * height * width) are a
// frames x height x width grid of tokens (after the patches), time outermost and width innermost.
struct VideoSpan {
  std::uint32_t first{0};
  std::uint32_t frames{0};
  std::uint32_t height{0};
  std::uint32_t width{0};

  std::uint32_t rows() const noexcept { return frames * height * width; }
};

// What the Veda module needs of the packed sequence, as MiniMaxH3's VedaPolicy.begin_forward derives it: the keyframes are the
// reference spans, in packed order and on the target's spatial grid, and the target is the last frames * height * width rows. Every
// other row (text, audio) belongs to no span; the module treats those as global rows.
struct VedaLayout {
  std::uint32_t sequence_length{0};
  std::vector<VideoSpan> references;
  VideoSpan target;
};

// `layout` is build_packed_layout(spec)'s result.
VedaLayout build_veda_layout(const LayoutSpec& spec, const PackedLayout& layout);

// The distinct timesteps of a job in ascending order and every row's index into them.
struct RowTimesteps {
  std::vector<float> values;
  std::vector<std::uint32_t> index;  // [tokens]
};

// The noise level of every row: `video` for the target video and the text, `audio` for the audio, `condition_video` for the keyframe
// rows (a softened keyframe of the spec keeps its own). The two noise levels of the model call are float32 values, 1 - sigma; the
// condition level is a float64 that the engine stores in float32.
Result<RowTimesteps> build_row_timesteps(const LayoutSpec& spec, const PackedLayout& layout, float video, float audio, double condition_video);

// The timestep of the keyframe rows for a step whose video rows are at `video_timestep` (1 - sigma_video, a float32): the engine's
// max(video_timestep, kKeyframeTimestep), a float64 that build_row_timesteps stores in float32.
double condition_video_timestep(float video_timestep) noexcept;

// The runs of rows that share an AdaLN row, `timestep index * kModalities + tag`, in order and covering every token.
std::vector<Segment> build_segments(const PackedLayout& layout, const RowTimesteps& timesteps);

// The RoPE angles of every row: float32 position (the float64 one rounded) times the frequency of each axis's pairs, the three axes side
// by side, then cos and sin in float32. `inv_freq` is the checkpoint's rope.inv_freq ([pairs per axis] float32).
struct RopeAngles {
  std::uint32_t pairs{0};    // kRopeAxes * inv_freq.size()
  std::vector<float> cos;    // [tokens, pairs]
  std::vector<float> sin;    // [tokens, pairs]
};
Result<RopeAngles> build_rope_angles(const PackedLayout& layout, std::span<const float> inv_freq);

// ---------------------------------------------------------------------------------------------------------- patches

// Latent [channels, frames, height, width] to video tokens [frames/pt * height/ph * width/pw, channels * pt * ph * pw] (channel, then
// the voxel of the patch in memory order), the engine's patchify_video_latents.
Result<std::vector<float>> patchify_video(std::span<const float> latent, std::uint32_t frames, std::uint32_t height, std::uint32_t width);
// The inverse: tokens back to the latent, the engine's unpatchify_video_tokens.
Result<std::vector<float>> unpatchify_video(std::span<const float> rows, std::uint32_t frames, std::uint32_t height, std::uint32_t width);

// Audio latent [kAudioLatentChannels, kAudioChannels, latents] to tokens [kAudioChannels * latents, kAudioLatentChannels] (the
// engine's pack_audio) and back (unpack_audio).
Result<std::vector<float>> pack_audio(std::span<const float> latent, std::uint32_t latents);
Result<std::vector<float>> unpack_audio(std::span<const float> rows, std::uint32_t latents);

// ----------------------------------------------------------------------------------------- the numpy/torch float64 pieces
// Exposed because the layout test checks them on their own against values numpy produced.

// np.linspace(start, stop, count, endpoint=False) for float64 scalars.
std::vector<double> linspace_open(double start, double stop, std::uint32_t count);
// numpy's float64 `sum` of a contiguous 1-D array: its blocked pairwise summation.
double numpy_sum(std::span<const double> values) noexcept;

}  // namespace zethus::h3
