// The host's parts of the MiniMax H3 video VAE's decode (h3_video_vae_decoder.hpp calls them between its device passes): the conversion of
// float32 values to and from the activation type, the final LayerNorm, and the unpatchify of the head's tokens into pixels. They are memory-bound
// and independent per row, so each splits its rows across the machine's cores (ZETHUS_DECODE_THREADS pins the count); every split is over whole
// rows or whole pixels, each computed by exactly the code the single thread runs, so the bytes do not depend on the number of threads. They are
// public so that a test can hold them to a plain single-threaded definition on arrays big enough to be split.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "zethus/core/h3_video_vae_plan.hpp"
#include "zethus/formats/dtype.hpp"

namespace zethus::h3::vae::cpu {

// float32 values to the bytes of the activation type (F32: a copy; BF16: round to nearest even) and back. Other types are not activations here.
std::vector<std::byte> encode_rows(DType type, std::span<const float> values);
std::vector<float> decode_rows(DType type, std::span<const std::byte> bytes);
// The same into storage the caller keeps between calls (`out` is resized, which costs nothing when the size is the one it already has).
void encode_rows_into(DType type, std::span<const float> values, std::vector<std::byte>& out);
void decode_rows_into(DType type, std::span<const std::byte> bytes, std::vector<float>& out);

// LayerNorm over the rows of x, [rows, width]: (x - mean) / sqrt(var + eps) * weight + bias, the sums in double, the result rounded to float32 once.
void layer_norm_rows(std::span<const float> x, std::size_t rows, std::size_t width, std::span<const float> weight, std::span<const float> bias,
                     double eps, std::vector<float>& out);

// The head's tokens, [frames * rows * cols, 3 * 4 * 16 * 16], to the pixels of the window: token (f, h, w) value ((c * 4 + pt) * 16 + ph) * 16 + pw is
// channel c of pixel frame 4 f + pt, row 16 h + ph, column 16 w + pw (the engine's `unpatchify`).
Pixels unpatchify(std::span<const float> tokens, std::uint32_t frames, std::uint32_t rows, std::uint32_t cols);

}  // namespace zethus::h3::vae::cpu
