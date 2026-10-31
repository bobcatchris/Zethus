// Host-side LoRA adapter arithmetic (Z-174): the low-rank update a PEFT adapter carries, applied to a base tensor that may
// arrive quantized, and written back in either a wider float or int8.
//
// The update is PEFT's:  W_eff = W_0 + strength * (lora_alpha / r) * B A,  with A [r, in] and B [out, r]. PEFT forms the
// factor once as `lora_alpha / r` and multiplies the delta by it (an adapter attached at `scale` multiplies that factor
// by the strength), so it is computed here in double and rounded to float once, then the rank sum is accumulated in
// float32 in ascending order - the order `B @ A` sums in. Everything is host code: no device, no ABI, no allocation the
// caller does not ask for.
//
// The base may be bf16 (exact), int8 with a scale per row (the ConvRot checkpoints' layout) or fp8 E4M3 with one scale
// for the tensor; each decodes to float32 through the same function so a caller can patch any of them from the same
// adapter. The result is float32, or bf16, or int8 with a fresh scale per row (symmetric, round to nearest even, the
// range int8 can hold), which is what a patched int8 block has to be written back as.
#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "zethus/runtime/result.hpp"

namespace zethus::lora {

// How a base tensor is stored. `F32` is accepted for convenience (a host tensor that was never quantized).
enum class Storage : std::uint8_t { F32, Bf16, Int8, Fp8E4M3 };

// A 2-D tensor in float32, row-major: the working form of the base, of the adapter's factors and of the result.
struct Matrix {
  std::int64_t rows{0};
  std::int64_t cols{0};
  std::vector<float> values;
};

// One adapter, already unpacked: A is [rank, in], B is [out, rank], both float32 (a bf16 adapter is decoded first).
//
// `alpha` is the adapter file's lora_alpha, and this file's factor is `strength * alpha / rank`. **A file that carries no
// alpha is not "alpha = 1": the reference loader's module scale is 1.0 in that case, so an unpacked adapter built from such
// a file must have `alpha = rank`** to give a factor of `strength`. Z-179's `LowRankFactors::factor` states that rule
// directly (strength x the module scale), and a harness comparing the two must translate between them rather than assume
// they are the same number - a 1/rank factor applied to a real 384-rank LoRA is the mistake that check exists to prevent.
struct Adapter {
  std::int64_t rank{0};
  double alpha{1.0};    // the adapter's lora_alpha
  double strength{1.0}; // the strength it is attached with (the engine's LORA_STRENGTH_RANGE is -1 .. 2)
  Matrix a;
  Matrix b;
};

// alpha / rank * strength, in double and rounded once. Refused (0) for a rank of 0 or less: an adapter without a rank
// is not an adapter and silently ignoring it would apply a different tensor than the caller asked for.
Result<double> peft_factor(const Adapter& adapter);

// The base as float32. `row_scales` is one scale per row (int8 and fp8 bases) or empty, in which case `tensor_scale`
// applies to the whole tensor; a float32 or bf16 base ignores both. Every storage decodes exactly: bf16 is a widening,
// int8 is one product, fp8 E4M3 is its own table (no approximation, NaN and the subnormals included).
Result<Matrix> decode(const std::uint8_t* data, std::int64_t rows, std::int64_t cols, Storage storage,
                      std::span<const float> row_scales = {}, float tensor_scale = 1.0f);

// W_eff = W_0 + factor * B A, in float32. Refuses a rank, an `in` or an `out` the adapter and the base disagree about.
Result<Matrix> apply(const Matrix& base, const Adapter& adapter);

// The unmerged form of the same adapter: y = W_0 x + factor * B (A x), for `tokens` activations of `in` channels,
// returned as [tokens, out] row-major. It is the branch a checkpoint that streams int8 weights applies beside its
// product, because merging into an int8 weight rounds a delta smaller than half a step back onto the base value and the
// adapter disappears (Z-179, measured on the real files). This is the host reference for that path: with a one-hot
// activation it reproduces `apply`'s column exactly, which is how the two are held together. `x` is [tokens, in]; the
// arithmetic is float32 with the branch summed over the rank in ascending order, and the same factor `apply` uses.
Result<std::vector<float>> branch(const Matrix& base, const Adapter& adapter, const float* x, std::int64_t tokens);

// bf16 out: one rounding per element (round to nearest even), which is how a patched weight reaches a bf16 model.
Result<std::vector<std::uint16_t>> encode_bf16(const Matrix& matrix);

// int8 out with a symmetric scale per row: scale = max|row| / 127, q = round-half-even(x / scale) clamped to [-127, 127].
// `row_scales` receives one scale per row on return. A row of zeros encodes to all zeros with a scale of 1 (the same
// convention the ConvRot checkpoints use for an empty row).
Result<std::vector<std::int8_t>> encode_int8(const Matrix& matrix, std::vector<float>& row_scales);

// The bf16 and E4M3 element conversions the rest of the file builds on, exposed because the tests assert them directly.
float bf16_to_f32(std::uint16_t value) noexcept;
std::uint16_t f32_to_bf16(float value) noexcept;
float e4m3_to_f32(std::uint8_t value) noexcept;
std::uint8_t f32_to_e4m3(float value) noexcept;

}  // namespace zethus::lora
