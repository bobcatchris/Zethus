// The weight loaders' blocks (Z-267, B3; ltx25_weight_load.hpp): a tensor read, permuted and copied to the device in blocks of its rows is the tensor read,
// permuted and copied whole, whatever the block, and the loader asks its cancel between the blocks and ends on a yes with nothing kept. On the mock plugin,
// with synthetic tensors and blocks of a few elements, so that every boundary is crossed many times. What the four creates do with them (the asks before each
// tensor, the sites, the pipeline's cancel) is judged by the component tests.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include "../../core/src/ltx25_vae_kit.hpp"
#include "../../core/src/ltx25_weight_load.hpp"
#include "ltx25_vae_test_util.hpp"
#include "zethus/runtime/float_convert.hpp"
#include "zt_test.hpp"
using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;
namespace {

constexpr const char* kSite = "while the test's weights load";

std::uint64_t blocks_of(std::uint64_t rows, std::uint64_t row_elements, std::uint64_t block_elements) {
  const std::uint64_t step = detail::rows_per_block(row_elements, block_elements);
  return (rows + step - 1) / step;
}

// dst[r][j][i] = src[r][i][j], written out the long way.
std::vector<float> naive_swap(const std::vector<float>& src, std::uint64_t rows, std::uint64_t a, std::uint64_t b) {
  std::vector<float> dst(src.size());
  for (std::uint64_t r = 0; r < rows; ++r) {
    for (std::uint64_t i = 0; i < a; ++i) {
      for (std::uint64_t j = 0; j < b; ++j) dst[r * a * b + j * a + i] = src[r * a * b + i * b + j];
    }
  }
  return dst;
}

}  // namespace

ZT_TEST(ltx25_weight_load, the_block_in_force_is_the_constant_unless_the_diagnostic_says_a_whole_positive_number) {
  ZT_CHECK_EQ(detail::weight_block_elements(), detail::kWeightBlockElements);  // nothing set (the test runner's environment has no such variable)
  {
    const ScopedEnv env("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", "50");
    ZT_CHECK_EQ(detail::weight_block_elements(), std::uint64_t{50});
  }
  ZT_CHECK_EQ(detail::weight_block_elements(), detail::kWeightBlockElements);  // and given back
  for (const char* text : {"1", "4194305", "18446744073709551615"}) {
    const ScopedEnv env("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", text);
    ZT_CHECK_EQ(detail::weight_block_elements(), static_cast<std::uint64_t>(std::stoull(text)));
  }
  // anything that is not a whole positive number is ignored, whole: a zero, a sign, a space, text after the number, a word, a number too big
  for (const char* text : {"0", "-5", "+5", " 7", "7 ", "12x", "x12", "1.5", "abc", "18446744073709551616", "99999999999999999999999"}) {
    const ScopedEnv env("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", text);
    ZT_CHECK_EQ(detail::weight_block_elements(), detail::kWeightBlockElements);
  }
}

ZT_TEST(ltx25_weight_load, the_helpers_take_the_block_in_force_when_not_given_one) {
  // a permute and a copy with no block given are cut as the diagnostic says: 8 rows of 6 elements in blocks of 12 are 4 blocks, so 3 asks
  const std::uint64_t rows = 8, a = 2, b = 3;
  Lcg rng(77);
  const std::vector<float> src = random_floats(rng, rows * a * b, 2.0);
  const std::vector<float> want = naive_swap(src, rows, a, b);
  const ScopedEnv env("ZETHUS_LTX_WEIGHT_BLOCK_ELEMENTS", "12");
  std::vector<float> got(src.size(), -1.0F);
  Asker asker;
  const std::function<bool()> cancel = asker.predicate();
  ZT_CHECK_OK(detail::swap_last_two_axes(src, rows, a, b, got, &cancel, kSite));
  ZT_CHECK(identical(got, want));
  ZT_CHECK_EQ(asker.asked, 3U);
  host::Context ctx = mock_context();
  Asker copier;
  const std::function<bool()> copy_cancel = copier.predicate();
  Result<host::Buffer> buffer = detail::upload_in_blocks(ctx, DType::F32, src, 16, &copy_cancel, kSite);
  ZT_REQUIRE_OK(buffer);
  ZT_CHECK_EQ(copier.asked, 3U);
}

ZT_TEST(ltx25_weight_load, a_block_is_the_block_size_over_the_row_and_never_less_than_one_row) {
  // the 22B decoder's biggest convolution: 27 taps of 1024 channels a row, 4 Mi elements a block
  ZT_CHECK_EQ(detail::rows_per_block(27U * 1024U), std::uint64_t{151});  // 4194304 / 27648 = 151.7
  ZT_CHECK_EQ(detail::rows_per_block(1), detail::kWeightBlockElements);
  ZT_CHECK_EQ(detail::rows_per_block(0), detail::kWeightBlockElements);  // a row of nothing is a row of one
  ZT_CHECK_EQ(detail::rows_per_block(5000000), std::uint64_t{1});         // a row is never cut
  ZT_CHECK_EQ(detail::rows_per_block(10, 25), std::uint64_t{2});
  ZT_CHECK_EQ(detail::rows_per_block(10, 20), std::uint64_t{2});
  ZT_CHECK_EQ(detail::rows_per_block(10, 19), std::uint64_t{1});
  ZT_CHECK_EQ(detail::rows_per_block(10, 0), std::uint64_t{1});
  ZT_CHECK_EQ(detail::kWeightBlockElements, std::uint64_t{4} * 1024 * 1024);
}

ZT_TEST(ltx25_weight_load, an_ask_names_its_place_and_a_yes_is_a_cancel_that_says_where) {
  ZT_CHECK_OK(detail::ask_weights(nullptr, "nowhere"));  // nothing to ask
  ZT_CHECK_EQ(std::string(host::current_poll_site), std::string("nowhere"));  // and still named, for the gauge
  const std::function<bool()> empty;
  ZT_CHECK_OK(detail::ask_weights(&empty, "an empty function"));
  Asker no;
  const std::function<bool()> says_no = no.predicate();
  ZT_CHECK_OK(detail::ask_weights(&says_no, kSite));
  ZT_CHECK_EQ(no.asked, 1U);
  ZT_CHECK_EQ(no.sites.front(), std::string(kSite));
  Asker yes;
  yes.yes_at = 1;
  const std::function<bool()> says_yes = yes.predicate();
  ZT_CHECK_ERR_MSG(detail::ask_weights(&says_yes, kSite), Errc::Cancelled, std::string("the job was cancelled ") + kSite);
}

ZT_TEST(ltx25_weight_load, a_context_before_the_message_goes_on_every_error_but_a_cancel) {
  const Error failed = detail::with_context(make_error(Errc::InvalidArgument, "the shape is wrong"), "convolution 'x': ");
  ZT_CHECK(failed.code == Errc::InvalidArgument);
  ZT_CHECK_EQ(failed.message, std::string("convolution 'x': the shape is wrong"));
  const Error cancelled = detail::with_context(make_error(Errc::Cancelled, "the job was cancelled somewhere"), "convolution 'x': ");
  ZT_CHECK(cancelled.code == Errc::Cancelled);
  ZT_CHECK_EQ(cancelled.message, std::string("the job was cancelled somewhere"));
}

ZT_TEST(ltx25_weight_load, the_last_two_axes_of_every_row_swap_for_every_shape_and_every_block) {
  struct Shape {
    std::uint64_t rows, a, b;
  };
  const std::array<Shape, 8> shapes{{{1, 1, 1}, {1, 3, 5}, {4, 1, 7}, {4, 7, 1}, {3, 5, 9}, {6, 4, 3}, {2, 16, 27}, {9, 2, 2}}};
  Lcg rng(31);
  for (const Shape& s : shapes) {
    const std::vector<float> src = random_floats(rng, s.rows * s.a * s.b, 4.0);
    const std::vector<float> want = naive_swap(src, s.rows, s.a, s.b);
    for (const std::uint64_t block : {std::uint64_t{1}, std::uint64_t{7}, std::uint64_t{40}, std::uint64_t{1000}, detail::kWeightBlockElements}) {
      // the destination is a window on a longer buffer: nothing past the window is written
      std::vector<float> storage(src.size() + 32, -1.0F);
      const std::span<float> got(storage.data(), src.size());
      Asker asker;
      const std::function<bool()> cancel = asker.predicate();
      ZT_CHECK_OK(detail::swap_last_two_axes(src, s.rows, s.a, s.b, got, &cancel, kSite, block));
      ZT_CHECK(std::memcmp(storage.data(), want.data(), want.size() * sizeof(float)) == 0);
      for (std::size_t i = src.size(); i < storage.size(); ++i) ZT_CHECK_EQ(storage[i], -1.0F);
      // asked before every block but the first, from the place named
      const std::uint64_t blocks = blocks_of(s.rows, s.a * s.b, block);
      ZT_CHECK_EQ(static_cast<std::uint64_t>(asker.asked), blocks - 1);
      for (const std::string& site : asker.sites) ZT_CHECK_EQ(site, std::string(kSite));
      // no cancel to ask: the same values, nothing asked
      std::vector<float> quiet_storage(src.size() + 32, -1.0F);
      const std::span<float> quiet(quiet_storage.data(), src.size());
      ZT_CHECK_OK(detail::swap_last_two_axes(src, s.rows, s.a, s.b, quiet, nullptr, kSite, block));
      ZT_CHECK(std::memcmp(quiet_storage.data(), want.data(), want.size() * sizeof(float)) == 0);
      for (std::size_t i = src.size(); i < quiet_storage.size(); ++i) ZT_CHECK_EQ(quiet_storage[i], -1.0F);
    }
  }
}

ZT_TEST(ltx25_weight_load, a_permute_ends_at_the_ask_that_says_yes_and_leaves_the_rows_after_it_alone) {
  const std::uint64_t rows = 8, a = 4, b = 3;
  Lcg rng(37);
  const std::vector<float> src = random_floats(rng, rows * a * b, 2.0);
  const std::vector<float> want = naive_swap(src, rows, a, b);
  constexpr float kUntouched = 12345.0F;
  for (std::uint32_t yes_at = 1; yes_at <= 7; ++yes_at) {
    std::vector<float> got(src.size(), kUntouched);
    Asker asker;
    asker.yes_at = yes_at;
    const std::function<bool()> cancel = asker.predicate();
    // one row to a block: the ask before row n (n = 1..7) is ask n, so a yes at ask k leaves rows 0..k-1 made
    ZT_CHECK_ERR_MSG(detail::swap_last_two_axes(src, rows, a, b, got, &cancel, kSite, a * b), Errc::Cancelled, kSite);
    ZT_CHECK_EQ(asker.asked, yes_at);  // and nothing asked after it
    for (std::uint64_t r = 0; r < rows; ++r) {
      for (std::uint64_t k = 0; k < a * b; ++k) {
        const float value = got[r * a * b + k];
        if (r < yes_at) {
          ZT_CHECK_EQ(value, want[r * a * b + k]);
        } else {
          ZT_CHECK_EQ(value, kUntouched);
        }
      }
    }
  }
}

ZT_TEST(ltx25_weight_load, a_permute_is_refused_buffers_that_do_not_match_its_shape_and_asks_nothing) {
  std::vector<float> src(24, 1.0F), dst(24, 0.0F), small(23, 0.0F);
  Asker asker;
  const std::function<bool()> cancel = asker.predicate();
  ZT_CHECK_ERR(detail::swap_last_two_axes(src, 2, 3, 5, dst, &cancel, kSite), Errc::InvalidArgument);  // 30 elements wanted, 24 given
  ZT_CHECK_ERR(detail::swap_last_two_axes(src, 2, 3, 4, small, &cancel, kSite), Errc::InvalidArgument);  // the destination is short
  ZT_CHECK_OK(detail::swap_last_two_axes(src, 2, 3, 4, dst, &cancel, kSite));
  ZT_CHECK_EQ(asker.asked, 0U);  // one block: nothing between blocks
}

ZT_TEST(ltx25_weight_load, values_are_copied_to_the_device_encoded_whatever_the_block_and_the_type) {
  host::Context ctx = mock_context();
  Lcg rng(41);
  const std::vector<float> values = random_floats(rng, 25, 3.0);
  for (const DType act : {DType::F32, DType::BF16, DType::F16}) {
    const std::vector<std::byte> want = detail::encode(act, values);
    for (const std::uint64_t block : {std::uint64_t{1}, std::uint64_t{4}, std::uint64_t{7}, std::uint64_t{25}, std::uint64_t{26}, std::uint64_t{1000}}) {
      Asker asker;
      const std::function<bool()> cancel = asker.predicate();
      Result<host::Buffer> buffer = detail::upload_in_blocks(ctx, act, values, 16, &cancel, kSite, block);
      ZT_REQUIRE_OK(buffer);
      ZT_CHECK_EQ(buffer.value().size_bytes(), std::max<std::uint64_t>(want.size(), 16));
      std::vector<std::byte> got(want.size());
      ZT_REQUIRE_OK(ctx.download(buffer.value(), 0, got));
      ZT_CHECK(got == want);
      ZT_CHECK_EQ(static_cast<std::uint64_t>(asker.asked), (values.size() + block - 1) / block - 1);  // before every block but the first
    }
  }
}

ZT_TEST(ltx25_weight_load, a_yes_between_two_blocks_ends_the_copy_and_the_buffer_is_given_back) {
  host::Context ctx = mock_context();
  Lcg rng(43);
  const std::vector<float> values = random_floats(rng, 25, 3.0);
  const host::AllocationStats before = ctx.allocation_stats();
  for (std::uint32_t yes_at = 1; yes_at <= 6; ++yes_at) {  // blocks of 4: seven blocks, six asks between them
    Asker asker;
    asker.yes_at = yes_at;
    const std::function<bool()> cancel = asker.predicate();
    Result<host::Buffer> buffer = detail::upload_in_blocks(ctx, DType::BF16, values, 16, &cancel, kSite, 4);
    ZT_CHECK_ERR_MSG(buffer, Errc::Cancelled, kSite);
    ZT_CHECK_EQ(asker.asked, yes_at);
    const host::AllocationStats after = ctx.allocation_stats();
    ZT_CHECK_EQ(after.live_buffers, before.live_buffers);  // nothing kept
    ZT_CHECK_EQ(after.live_bytes, before.live_bytes);
  }
}

ZT_TEST(ltx25_weight_load, nothing_to_copy_is_a_buffer_of_the_least_size_and_no_ask) {
  host::Context ctx = mock_context();
  Asker asker;
  const std::function<bool()> cancel = asker.predicate();
  Result<host::Buffer> buffer = detail::upload_in_blocks(ctx, DType::BF16, {}, 16, &cancel, kSite);
  ZT_REQUIRE_OK(buffer);
  ZT_CHECK_EQ(buffer.value().size_bytes(), std::uint64_t{16});
  Result<host::Buffer> one = detail::upload_in_blocks(ctx, DType::F32, {}, 1, &cancel, kSite);
  ZT_REQUIRE_OK(one);
  ZT_CHECK_EQ(one.value().size_bytes(), std::uint64_t{1});
  ZT_CHECK_EQ(asker.asked, 0U);
}

ZT_TEST(ltx25_weight_load, the_kit_counts_the_weight_bytes_of_what_it_kept_and_only_that) {
  host::Context ctx = mock_context();
  detail::VaeKit kit(ctx, DType::BF16, "LTX 2.5 test decoder");
  Lcg rng(47);
  const std::vector<float> values = random_floats(rng, 25, 3.0);
  Result<host::Buffer> kept = kit.upload_weights(values, nullptr, "", 4);
  ZT_REQUIRE_OK(kept);
  ZT_CHECK_EQ(kit.weight_bytes(), std::uint64_t{50});  // 25 elements of two bytes
  Asker asker;
  asker.yes_at = 2;
  const std::function<bool()> cancel = asker.predicate();
  Result<host::Buffer> dropped = kit.upload_weights(values, &cancel, kSite, 4);
  ZT_CHECK_ERR_MSG(dropped, Errc::Cancelled, kSite);
  ZT_CHECK_EQ(kit.weight_bytes(), std::uint64_t{50});  // the cancelled copy was not counted
}

ZT_TEST(ltx25_weight_load, the_kit_uploads_a_weight_of_nothing_as_a_buffer_the_operations_can_be_given_and_counts_nothing) {
  host::Context ctx = mock_context();
  detail::VaeKit kit(ctx, DType::BF16, "LTX 2.5 test decoder");
  Result<host::Buffer> nothing = kit.upload_weights({}, nullptr, "", 4);
  ZT_REQUIRE_OK(nothing);
  ZT_CHECK_EQ(nothing.value().size_bytes(), std::uint64_t{16});  // the least a weight buffer is: an operation cannot be given one of no size
  ZT_CHECK_EQ(kit.weight_bytes(), std::uint64_t{0});
}

// ---------------------------------------------------------------------------------------------------------------------------------- a convolution read

namespace {

// A checkpoint of one convolution `name` of `kernel_axes` axes ([out, in, k...]) in `dtype`, with its bias, and what a read of it gives, worked out the long way
// from the float values the file holds: the weight as [out, k..., in], the bias as it is.
struct OneConv {
  std::filesystem::path file;
  std::uint32_t out, in;
  std::array<std::uint32_t, 3> kernel{1, 1, 1};
  std::vector<float> weight_as_stored;  // [out, in, taps], the values the file holds (rounded to the type)
  std::vector<float> want_weight;       // [out, taps, in]
  std::vector<float> want_bias;
};

OneConv make_conv(const std::string& file_name, const std::string& dtype, std::uint32_t kernel_axes, std::uint32_t out, std::uint32_t in,
                  std::array<std::uint32_t, 3> kernel, std::uint64_t seed) {
  OneConv c;
  c.out = out;
  c.in = in;
  c.kernel = kernel;
  std::uint64_t taps = 1;
  std::vector<std::uint64_t> shape{out, in};
  for (std::uint32_t a = 0; a < kernel_axes; ++a) {
    taps *= kernel[a];
    shape.push_back(kernel[a]);
  }
  Lcg rng(seed);
  const std::vector<float> weight = random_floats(rng, static_cast<std::size_t>(out) * in * taps, 2.0);
  const std::vector<float> bias = random_floats(rng, out, 1.0);
  const auto stored = [&](const std::vector<float>& v) {
    std::vector<float> rounded(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      rounded[i] = dtype == "F32" ? v[i] : dtype == "BF16" ? bf16_to_f32(f32_to_bf16(v[i])) : f16_to_f32(f32_to_f16(v[i]));
    }
    return rounded;
  };
  const auto bytes = [&](const std::vector<float>& v) { return dtype == "F32" ? f32_bytes(v) : dtype == "BF16" ? bf16_bytes(v) : f16_bytes(v); };
  c.weight_as_stored = stored(weight);
  c.want_bias = stored(bias);
  c.want_weight = naive_swap(c.weight_as_stored, out, in, taps);
  c.file = write_safetensors(file_name, {{"w.weight", dtype, shape, bytes(weight)}, {"w.bias", dtype, {out}, bytes(bias)}});
  return c;
}

}  // namespace

ZT_TEST(ltx25_weight_load, a_convolution_read_in_blocks_is_the_convolution_read_whole_for_every_type_and_kernel_rank) {
  int n = 0;
  for (const std::string dtype : {"F32", "BF16", "F16"}) {
    for (const std::uint32_t axes : {2U, 3U}) {
      const int index = n++;
      const OneConv c = make_conv("weight_load_conv_" + std::to_string(index) + ".safetensors", dtype, axes, 7, 5, {3, 2, 2},
                                  static_cast<std::uint64_t>(53 + n));
      Result<SafetensorsFile> file = SafetensorsFile::open(c.file);
      ZT_REQUIRE_OK(file);
      const std::uint64_t taps = axes == 2 ? 6 : 12;
      const std::uint64_t row = 5 * taps;
      for (const std::uint64_t block : {std::uint64_t{1}, row - 1, row, row + 1, 3 * row, 100 * row, detail::kWeightBlockElements}) {
        Asker asker;
        const std::function<bool()> cancel = asker.predicate();
        Result<ConvWeights> read = detail::read_conv_tensors(file.value(), "w.weight", "w.bias", axes, "test decoder", &cancel, kSite, block);
        ZT_REQUIRE_OK(read);
        ZT_CHECK_EQ(read.value().out_channels, 7U);
        ZT_CHECK_EQ(read.value().in_channels, 5U);
        ZT_CHECK_EQ(read.value().kernel[0], c.kernel[0]);
        ZT_CHECK_EQ(read.value().kernel[1], c.kernel[1]);
        ZT_CHECK_EQ(read.value().kernel[2], axes == 2 ? 1U : c.kernel[2]);
        ZT_CHECK(identical(read.value().weight, c.want_weight));
        ZT_CHECK(identical(read.value().bias, c.want_bias));
        ZT_CHECK_EQ(static_cast<std::uint64_t>(asker.asked), blocks_of(7, row, block) - 1);
        for (const std::string& site : asker.sites) ZT_CHECK_EQ(site, std::string(kSite));
        // no cancel to ask: the same convolution
        Result<ConvWeights> quiet = detail::read_conv_tensors(file.value(), "w.weight", "w.bias", axes, "test decoder", nullptr, "", block);
        ZT_REQUIRE_OK(quiet);
        ZT_CHECK(identical(quiet.value().weight, c.want_weight));
      }
    }
  }
}

ZT_TEST(ltx25_weight_load, a_convolution_read_ends_at_the_ask_that_says_yes) {
  const OneConv c = make_conv("weight_load_conv_cancel.safetensors", "BF16", 3, 7, 5, {3, 2, 2}, 59);
  Result<SafetensorsFile> file = SafetensorsFile::open(c.file);
  ZT_REQUIRE_OK(file);
  const std::uint64_t row = 5 * 12;
  for (std::uint32_t yes_at = 1; yes_at <= 6; ++yes_at) {  // a row to a block: seven blocks, six asks between them
    Asker asker;
    asker.yes_at = yes_at;
    const std::function<bool()> cancel = asker.predicate();
    Result<ConvWeights> read = detail::read_conv_tensors(file.value(), "w.weight", "w.bias", 3, "test decoder", &cancel, kSite, row);
    ZT_CHECK_ERR_MSG(read, Errc::Cancelled, std::string("the job was cancelled ") + kSite);
    ZT_CHECK_EQ(asker.asked, yes_at);
  }
  // the default block holds this whole convolution: one block, nothing between blocks to ask
  Asker none;
  const std::function<bool()> cancel = none.predicate();
  Result<ConvWeights> read = detail::read_conv_tensors(file.value(), "w.weight", "w.bias", 3, "test decoder", &cancel, kSite);
  ZT_REQUIRE_OK(read);
  ZT_CHECK_EQ(none.asked, 0U);
}

ZT_TEST(ltx25_weight_load, a_source_that_does_not_read_in_pieces_is_asked_nothing_by_its_default_conv_polled) {
  // The default of VaeWeightSource::conv_polled is conv(): the cancel is not given to a source that does not poll, and the convolution is the same.
  struct Plain final : VaeWeightSource {
    Result<ConvWeights> conv(const std::string& stem) override {
      ++reads;
      last = stem;
      ConvWeights w;
      w.out_channels = 1;
      w.in_channels = 1;
      w.weight = {2.0F};
      w.bias = {3.0F};
      return w;
    }
    Result<std::vector<float>> statistic(VaeStatistic) override { return std::vector<float>{1.0F}; }
    int reads{0};
    std::string last;
  } plain;
  Asker asker;
  const std::function<bool()> cancel = asker.predicate();
  Result<ConvWeights> w = plain.conv_polled("a.b", &cancel, kSite);
  ZT_REQUIRE_OK(w);
  ZT_CHECK_EQ(plain.reads, 1);
  ZT_CHECK_EQ(plain.last, std::string("a.b"));
  ZT_CHECK_EQ(w.value().weight.front(), 2.0F);
  ZT_CHECK_EQ(asker.asked, 0U);
}
