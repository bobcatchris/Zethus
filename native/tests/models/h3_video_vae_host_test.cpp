// The host's parts of the MiniMax H3 video VAE's decode (core/h3_video_vae_host.hpp) against plain single-threaded definitions written here.
//
// The real decode runs these over 1,797-token passes (3.7 M values of LayerNorm, 5.5 M of unpatchify) and a window of 28 frames of 480 x 832 pixels
// (33 M values of 8-bit conversion), where they split across the machine's cores. The sizes below are big enough to split (a thread per ~1 M values),
// and awkward (primes, one row more than a multiple of any thread count), so a wrong range boundary or a race shows as a wrong value. No checkpoint,
// no backend. The results must also be the same bytes whatever the thread count: the definitions here are the one-thread truth.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "zethus/core/h3_video_vae_decoder.hpp"
#include "zethus/core/h3_video_vae_host.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"

namespace {

using namespace zethus;
using namespace zethus::h3::vae;

// A deterministic stream of values in (-1, 1).
class Stream {
 public:
  explicit Stream(std::uint64_t seed) : state_(seed) {}
  float next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    const std::uint32_t bits = static_cast<std::uint32_t>(state_ >> 40);  // 24 bits
    return static_cast<float>(bits) / 8388608.0F - 1.0F;
  }

 private:
  std::uint64_t state_;
};

std::vector<float> values(std::size_t n, std::uint64_t seed, float scale = 1.0F, float shift = 0.0F) {
  Stream s(seed);
  std::vector<float> v(n);
  for (float& x : v) x = scale * s.next() + shift;
  return v;
}

}  // namespace

ZT_TEST(h3_video_vae_host, encode_and_decode_rows_are_the_elementwise_conversions_whatever_the_size) {
  for (const std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{4097}, std::size_t{3'000'017}, std::size_t{5'242'881}}) {
    const std::vector<float> in = values(n, 0xA11CE + n, 8.0F, 0.25F);
    const std::vector<std::byte> f32 = cpu::encode_rows(DType::F32, in);
    ZT_REQUIRE_EQ(f32.size(), n * sizeof(float));
    ZT_CHECK(n == 0 || std::memcmp(f32.data(), in.data(), f32.size()) == 0);
    const std::vector<float> back32 = cpu::decode_rows(DType::F32, f32);
    ZT_CHECK(back32 == in);

    const std::vector<std::byte> b16 = cpu::encode_rows(DType::BF16, in);
    ZT_REQUIRE_EQ(b16.size(), n * 2);
    bool all_match = true;
    for (std::size_t i = 0; i < n && all_match; ++i) {
      std::uint16_t h = 0;
      std::memcpy(&h, b16.data() + i * 2, 2);
      all_match = h == f32_to_bf16(in[i]);
    }
    ZT_CHECK(all_match);
    const std::vector<float> back16 = cpu::decode_rows(DType::BF16, b16);
    ZT_REQUIRE_EQ(back16.size(), n);
    all_match = true;
    for (std::size_t i = 0; i < n && all_match; ++i) all_match = back16[i] == bf16_to_f32(f32_to_bf16(in[i]));
    ZT_CHECK(all_match);
  }
}

ZT_TEST(h3_video_vae_host, the_into_variants_are_the_allocating_ones_in_storage_that_is_reused) {
  std::vector<std::byte> bytes;
  std::vector<float> floats;
  // sizes up, down and up again through the same two buffers, so a stale tail or a wrong size shows
  for (const std::size_t n : {std::size_t{2'000'003}, std::size_t{17}, std::size_t{0}, std::size_t{4'100'009}, std::size_t{4097}}) {
    const std::vector<float> in = values(n, 0xFEED + n, 6.0F, -0.5F);
    for (const DType type : {DType::F32, DType::BF16}) {
      cpu::encode_rows_into(type, in, bytes);
      ZT_CHECK(bytes == cpu::encode_rows(type, in));
      cpu::decode_rows_into(type, bytes, floats);
      ZT_CHECK_EQ(floats.size(), n);
      ZT_CHECK(floats == cpu::decode_rows(type, cpu::encode_rows(type, in)));
    }
  }
}

ZT_TEST(h3_video_vae_host, layer_norm_rows_is_the_double_precision_definition_row_by_row) {
  constexpr std::size_t kWidth = 2048;
  for (const std::size_t rows : {std::size_t{1}, std::size_t{7}, std::size_t{1031}, std::size_t{2053}, std::size_t{4099}}) {
    const std::vector<float> x = values(rows * kWidth, 0xBEEF + rows, 3.0F, 0.5F);
    const std::vector<float> weight = values(kWidth, 11, 0.5F, 1.0F);
    const std::vector<float> bias = values(kWidth, 12, 0.1F, 0.0F);
    const double eps = 1e-5;
    std::vector<float> got;
    cpu::layer_norm_rows(x, rows, kWidth, weight, bias, eps, got);
    ZT_REQUIRE_EQ(got.size(), rows * kWidth);
    std::size_t wrong = 0;
    std::size_t first_wrong = 0;
    for (std::size_t r = 0; r < rows; ++r) {
      long double mean = 0.0L;
      for (std::size_t i = 0; i < kWidth; ++i) mean += static_cast<long double>(x[r * kWidth + i]);
      mean /= static_cast<long double>(kWidth);
      long double var = 0.0L;
      for (std::size_t i = 0; i < kWidth; ++i) {
        const long double d = static_cast<long double>(x[r * kWidth + i]) - mean;
        var += d * d;
      }
      var /= static_cast<long double>(kWidth);
      const long double inv = 1.0L / std::sqrt(var + static_cast<long double>(eps));
      for (std::size_t i = 0; i < kWidth; ++i) {
        const double want = static_cast<double>((static_cast<long double>(x[r * kWidth + i]) - mean) * inv * static_cast<long double>(weight[i]) +
                                                 static_cast<long double>(bias[i]));
        // the result is rounded to float32 once; the definition's extra precision may flip the last bit, never more
        if (std::fabs(static_cast<double>(got[r * kWidth + i]) - want) > 4e-7 * std::max(1.0, std::fabs(want))) {
          if (wrong++ == 0) first_wrong = r * kWidth + i;
        }
      }
    }
    ZT_CHECK_EQ(wrong, std::size_t{0});
    if (wrong != 0) std::printf("  %zu rows: first wrong value at %zu\n", rows, first_wrong);
    // the same call twice is the same bytes (no race decides a value)
    std::vector<float> again;
    cpu::layer_norm_rows(x, rows, kWidth, weight, bias, eps, again);
    ZT_CHECK(again == got);
  }
}

ZT_TEST(h3_video_vae_host, unpatchify_puts_every_value_where_the_engines_view_permute_puts_it) {
  struct Case {
    std::uint32_t frames, rows, cols;
  };
  // 3,072 values per token: 400 tokens is already 1.2 M values
  for (const Case c : {Case{1, 1, 1}, Case{2, 3, 5}, Case{3, 11, 13}, Case{7, 16, 16}, Case{2, 17, 19}}) {
    const std::size_t tokens = static_cast<std::size_t>(c.frames) * c.rows * c.cols;
    const std::vector<float> in = values(tokens * 3072, 0xFACE + tokens);
    const Pixels got = cpu::unpatchify(in, c.frames, c.rows, c.cols);
    ZT_REQUIRE_EQ(got.frames, c.frames * 4);
    ZT_REQUIRE_EQ(got.height, c.rows * 16);
    ZT_REQUIRE_EQ(got.width, c.cols * 16);
    ZT_REQUIRE_EQ(got.data.size(), static_cast<std::size_t>(got.frames) * got.height * got.width * 3);
    // view(B, F, H, W, C, pt, ph, pw).permute(0, 4, 1, 5, 2, 6, 3, 7): the definition by index arithmetic, value by value
    std::size_t wrong = 0;
    for (std::uint32_t f = 0; f < got.frames; ++f) {
      for (std::uint32_t y = 0; y < got.height; ++y) {
        for (std::uint32_t x = 0; x < got.width; ++x) {
          for (std::uint32_t ch = 0; ch < 3; ++ch) {
            const std::uint32_t cell_f = f / 4, pt = f % 4, cell_h = y / 16, ph = y % 16, cell_w = x / 16, pw = x % 16;
            const std::size_t token = (static_cast<std::size_t>(cell_f) * c.rows + cell_h) * c.cols + cell_w;
            const std::size_t within = ((static_cast<std::size_t>(ch) * 4 + pt) * 16 + ph) * 16 + pw;
            if (got.data[got.index(f, y, x) + ch] != in[token * 3072 + within]) ++wrong;
          }
        }
      }
    }
    ZT_CHECK_EQ(wrong, std::size_t{0});
  }
}

ZT_TEST(h3_video_vae_host, to_rgb8_of_a_big_block_is_the_per_pixel_conversion_of_its_pieces) {
  // 33 M values, as one window of 28 frames of 480 x 832 pixels: one call splits across threads, and each of 1,009-pixel pieces (single-threaded) is the
  // definition of what its pixels must be
  const std::size_t pixels = 3'500'011;
  const std::vector<float> in = values(pixels * 3, 0xC0FFEE, 2.5F, 0.1F);
  for (const Rounding rounding : {Rounding::Round, Rounding::Truncate}) {
    std::vector<std::uint8_t> whole(in.size());
    ZT_REQUIRE_OK(to_rgb8(in, whole, rounding));
    std::vector<std::uint8_t> pieces(in.size());
    constexpr std::size_t kPiece = 1009 * 3;
    for (std::size_t begin = 0; begin < in.size(); begin += kPiece) {
      const std::size_t len = std::min(kPiece, in.size() - begin);
      ZT_REQUIRE_OK(to_rgb8(std::span<const float>(in).subspan(begin, len), std::span<std::uint8_t>(pieces).subspan(begin, len), rounding));
    }
    ZT_CHECK(whole == pieces);
  }
}
