// The cut of a convolution into pieces (Z-267, B3; ltx25_vae_kit.hpp, cut_conv), judged on the arithmetic alone and against a convolution written out the long
// way on the host: the pieces tile the output, each reads exactly the rows its taps reach and the padding it still needs, and a piece computed by itself from
// its slice of the input gives the whole's rows bit for bit. The decoders' own tests (video, audio) hold the same through the mock plugin's operations, for
// the calls their plans make; this holds it for any call, including the ones no decoder makes (a convolution without padding, an input that is not contiguous
// along the axis, a pad longer than the kernel reaches).
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../core/src/ltx25_vae_kit.hpp"
#include "ltx25_vae_test_util.hpp"
#include "zt_test.hpp"

using namespace zethus;
using namespace zethus::ltx25;
using namespace zethus::ltx25::vae_test;

namespace {

namespace kit = zethus::ltx25::detail;
using kit::ConvCall;
using kit::ConvSlab;

std::int64_t out_rows(const ConvCall& c, std::size_t axis) {
  return std::int64_t{c.extent[axis]} + c.pad_before[axis] + c.pad_after[axis] - c.kernel[axis] + 1;
}

std::uint64_t positions(const std::array<std::int64_t, 3>& e) {
  return static_cast<std::uint64_t>(e[0]) * static_cast<std::uint64_t>(e[1]) * static_cast<std::uint64_t>(e[2]);
}

// out[p0][p1][p2][co] over x[e0][e1][e2][ci] and w[co][k0][k1][k2][ci] (the layout the operations take) and bias[co], zero outside the input, every output
// element one sum in one fixed order: taps, then input channels.
std::vector<float> naive_conv(const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& bias, const ConvCall& c) {
  const std::array<std::int64_t, 3> out{out_rows(c, 0), out_rows(c, 1), out_rows(c, 2)};
  std::vector<float> y(positions(out) * c.out_channels, 0.0F);
  for (std::int64_t p0 = 0; p0 < out[0]; ++p0) {
    for (std::int64_t p1 = 0; p1 < out[1]; ++p1) {
      for (std::int64_t p2 = 0; p2 < out[2]; ++p2) {
        for (std::uint32_t co = 0; co < c.out_channels; ++co) {
          float acc = bias[co];
          for (std::uint32_t k0 = 0; k0 < c.kernel[0]; ++k0) {
            for (std::uint32_t k1 = 0; k1 < c.kernel[1]; ++k1) {
              for (std::uint32_t k2 = 0; k2 < c.kernel[2]; ++k2) {
                const std::int64_t i0 = p0 + k0 - std::int64_t{c.pad_before[0]};
                const std::int64_t i1 = p1 + k1 - std::int64_t{c.pad_before[1]};
                const std::int64_t i2 = p2 + k2 - std::int64_t{c.pad_before[2]};
                if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= c.extent[0] || i1 >= c.extent[1] || i2 >= c.extent[2]) continue;
                const std::size_t xin = ((static_cast<std::size_t>(i0) * c.extent[1] + static_cast<std::size_t>(i1)) * c.extent[2] + static_cast<std::size_t>(i2)) * c.in_channels;
                const std::size_t win = ((((std::size_t{co} * c.kernel[0] + k0) * c.kernel[1] + k1) * c.kernel[2]) + k2) * c.in_channels;
                for (std::uint32_t ci = 0; ci < c.in_channels; ++ci) acc += x[xin + ci] * w[win + ci];
              }
            }
          }
          y[((static_cast<std::size_t>(p0) * static_cast<std::size_t>(out[1]) + static_cast<std::size_t>(p1)) * static_cast<std::size_t>(out[2]) + static_cast<std::size_t>(p2)) * c.out_channels + co] = acc;
        }
      }
    }
  }
  return y;
}

struct Case {
  const char* name;
  ConvCall call;
};

// A check that says which call and which cut it failed for.
struct Where {
  const char* name;
  std::uint32_t wanted;
};
void expect(bool ok, const Where& where, const char* what, int line) {
  if (!ok) zt::record_failure(__FILE__, line, strf("%s, cut in %u: %s", where.name, where.wanted, what));
}
#define EXPECT(cond) expect((cond), where, #cond, __LINE__)

ConvCall make_call(std::array<std::uint32_t, 3> extent, std::uint32_t in, std::uint32_t out, std::array<std::uint32_t, 3> kernel,
                   std::array<std::uint32_t, 3> pad_before, std::array<std::uint32_t, 3> pad_after) {
  ConvCall c;
  c.extent = extent;
  c.in_channels = in;
  c.out_channels = out;
  c.kernel = kernel;
  c.pad_before = pad_before;
  c.pad_after = pad_after;
  return c;
}

// What the cut must make of `call` at `wanted`, written out from the definition and checked piece by piece against a convolution done in one go.
void check_cut(const Case& tc, std::uint32_t wanted, const std::vector<float>& x, const std::vector<float>& w, const std::vector<float>& bias,
               const std::vector<float>& whole) {
  const ConvCall& c = tc.call;
  const Where where{tc.name, wanted};
  const std::vector<ConvSlab> slabs = kit::cut_conv(c, wanted);
  ZT_REQUIRE(!slabs.empty());
  // the axis: the first whose output is longer than one
  std::size_t axis = 3;
  for (std::size_t a = 0; a < 3; ++a) {
    if (out_rows(c, a) > 1) {
      axis = a;
      break;
    }
  }
  ZT_REQUIRE(axis < 3);
  const std::int64_t rows = out_rows(c, axis);
  EXPECT(static_cast<std::int64_t>(slabs.size()) == std::min<std::int64_t>(wanted, rows));
  std::uint64_t in_row = c.in_channels, out_row = c.out_channels;
  for (std::size_t b = axis + 1; b < 3; ++b) {
    in_row *= c.extent[b];
    out_row *= static_cast<std::uint64_t>(out_rows(c, b));
  }
  std::uint32_t expect_begin = 0;
  for (const ConvSlab& s : slabs) {
    EXPECT(static_cast<std::size_t>(s.axis) == axis);
    EXPECT(s.output_begin == expect_begin);  // the pieces tile the output, in order
    EXPECT(s.output_end > s.output_begin);   // none is empty
    expect_begin = s.output_end;
    // what the taps of the piece reach: the input rows [begin - pad_before, end - pad_before + kernel - 1), the part of them inside the input, and the
    // padding for the rest
    const std::int64_t first = std::int64_t{s.output_begin} - c.pad_before[axis];
    const std::int64_t past = std::int64_t{s.output_end} - c.pad_before[axis] + c.kernel[axis] - 1;
    const std::int64_t low = std::max<std::int64_t>(first, 0);
    const std::int64_t high = std::min<std::int64_t>(past, c.extent[axis]);
    EXPECT(std::int64_t{s.input_begin} == low);
    EXPECT(std::int64_t{s.input_end} == high);
    EXPECT(std::int64_t{s.pad_before} == low - first);
    EXPECT(std::int64_t{s.pad_after} == past - high);
    EXPECT(s.input_elements_before == static_cast<std::uint64_t>(low) * in_row);
    EXPECT(s.output_elements_before == std::uint64_t{s.output_begin} * out_row);
    // the piece on its own: its slice of the input, its own extent and padding, the same weights, gives the whole's rows
    ConvCall piece = c;
    piece.extent[axis] = s.input_end - s.input_begin;
    piece.pad_before[axis] = s.pad_before;
    piece.pad_after[axis] = s.pad_after;
    EXPECT(out_rows(piece, axis) == std::int64_t{s.output_end} - s.output_begin);
    const std::uint64_t in_count = std::uint64_t{piece.extent[axis]} * in_row;
    const std::vector<float> slice(x.begin() + static_cast<std::ptrdiff_t>(s.input_elements_before),
                                   x.begin() + static_cast<std::ptrdiff_t>(s.input_elements_before + in_count));
    const std::vector<float> got = naive_conv(slice, w, bias, piece);
    const std::uint64_t out_count = std::uint64_t{s.output_end - s.output_begin} * out_row;
    ZT_REQUIRE_EQ(got.size(), out_count);
    EXPECT(std::memcmp(got.data(), whole.data() + s.output_elements_before, got.size() * sizeof(float)) == 0);  // bit for bit
  }
  EXPECT(static_cast<std::int64_t>(expect_begin) == rows);  // and the last ends the output
}

#undef EXPECT

}  // namespace

ZT_TEST(ltx25_vae_kit, the_pieces_of_a_convolution_tile_its_output_and_each_is_the_whole_s_rows_bit_for_bit) {
  const std::array<Case, 9> cases{{
      {"a causal video convolution", make_call({5, 4, 3}, 3, 2, {3, 3, 3}, {2, 1, 1}, {0, 1, 1})},
      {"a video convolution padded both ways", make_call({4, 6, 5}, 2, 3, {3, 3, 3}, {1, 1, 1}, {1, 1, 1})},
      {"one frame", make_call({1, 7, 5}, 3, 2, {1, 3, 3}, {0, 1, 1}, {0, 1, 1})},
      {"one frame and one row", make_call({1, 1, 9}, 2, 2, {1, 1, 3}, {0, 0, 1}, {0, 0, 1})},
      {"no padding", make_call({6, 5, 4}, 2, 3, {2, 3, 2}, {0, 0, 0}, {0, 0, 0})},
      {"a pointwise convolution", make_call({3, 3, 3}, 4, 3, {1, 1, 1}, {0, 0, 0}, {0, 0, 0})},
      {"a long causal kernel over frames", make_call({9, 1, 1}, 2, 2, {5, 1, 1}, {4, 0, 0}, {0, 0, 0})},
      {"a convolution over the time axis of audio", make_call({1, 8, 6}, 3, 4, {1, 3, 3}, {0, 2, 1}, {0, 0, 1})},
      {"padding on the far side only", make_call({7, 3, 2}, 2, 2, {3, 1, 1}, {0, 0, 0}, {2, 0, 0})},
  }};
  Lcg rng(701);
  for (const Case& tc : cases) {
    const ConvCall& c = tc.call;
    const std::uint64_t taps = std::uint64_t{c.kernel[0]} * c.kernel[1] * c.kernel[2];
    const std::vector<float> x = random_floats(rng, std::uint64_t{c.extent[0]} * c.extent[1] * c.extent[2] * c.in_channels, 1.0);
    const std::vector<float> w = random_floats(rng, std::uint64_t{c.out_channels} * taps * c.in_channels, 0.5);
    const std::vector<float> bias = random_floats(rng, c.out_channels, 0.3);
    const std::vector<float> whole = naive_conv(x, w, bias, c);
    for (const std::uint32_t wanted : {2U, 3U, 5U, 64U}) {
      check_cut(tc, wanted, x, w, bias, whole);
    }
  }
}

ZT_TEST(ltx25_vae_kit, a_call_with_nothing_to_cut_is_left_whole) {
  const ConvCall plain = make_call({4, 4, 4}, 2, 2, {3, 3, 3}, {1, 1, 1}, {1, 1, 1});
  ZT_CHECK(!kit::cut_conv(plain, 2).empty());
  ZT_CHECK(kit::cut_conv(plain, 0).empty());  // nobody wants a cut
  ZT_CHECK(kit::cut_conv(plain, 1).empty());  // one piece is the whole
  // a kernel of nothing
  ConvCall no_kernel = plain;
  no_kernel.kernel = {3, 0, 3};
  ZT_CHECK(kit::cut_conv(no_kernel, 4).empty());
  // a kernel the padded input does not hold: the operation refuses it, and says so itself
  ConvCall too_big = make_call({2, 2, 2}, 1, 1, {5, 5, 5}, {0, 0, 0}, {0, 0, 0});
  ZT_CHECK(kit::cut_conv(too_big, 4).empty());
  too_big.extent = {4, 4, 4};  // exactly one output row along every axis: nothing to cut
  too_big.kernel = {4, 4, 4};
  ZT_CHECK(kit::cut_conv(too_big, 4).empty());
  // a kernel longer than the frames the input has (no output frame at all) while the rows would be cut: the call is refused by the operation, not cut along
  // the rows
  const ConvCall no_frame = make_call({1, 4, 4}, 1, 1, {2, 3, 3}, {0, 0, 0}, {0, 0, 0});
  ZT_CHECK_EQ(out_rows(no_frame, 0), 0);
  ZT_CHECK(kit::cut_conv(no_frame, 2).empty());
  // one output row along the first axis, rows along the second but the input has two frames: not contiguous along it, left whole
  const ConvCall apart = make_call({2, 4, 5}, 2, 2, {2, 1, 1}, {0, 0, 0}, {0, 0, 0});
  ZT_CHECK_EQ(out_rows(apart, 0), 1);
  ZT_CHECK(kit::cut_conv(apart, 3).empty());
  // the same with one frame: cut along the rows
  const ConvCall one_frame = make_call({1, 4, 5}, 2, 2, {1, 1, 1}, {0, 0, 0}, {0, 0, 0});
  const std::vector<ConvSlab> rows = kit::cut_conv(one_frame, 3);
  ZT_REQUIRE_EQ(rows.size(), std::size_t{3});
  ZT_CHECK_EQ(rows[0].axis, 1U);
  // a pad longer than the kernel reaches: a piece would read no real row, so the call is not cut
  const ConvCall far = make_call({4, 1, 1}, 1, 1, {3, 1, 1}, {5, 0, 0}, {0, 0, 0});
  ZT_CHECK_EQ(out_rows(far, 0), 7);
  ZT_CHECK(kit::cut_conv(far, 2).empty());
  ZT_CHECK(kit::cut_conv(far, 7).empty());
}

// The video encoder's pixel unshuffle and skip connection are depthwise convolutions with a stride (ConvCall::stride, ::groups). The piece boundaries above are
// the arithmetic of stride 1, so a call with either is never cut, whatever is asked of it and whatever its geometry would allow; the same call at the defaults is.
ZT_TEST(ltx25_vae_kit, a_strided_or_grouped_call_is_left_whole) {
  ConvCall strided = make_call({9, 8, 8}, 4, 8, {2, 2, 2}, {1, 0, 0}, {0, 0, 0});
  strided.stride = {2, 2, 2};
  ZT_CHECK(kit::cut_conv(strided, 4).empty());
  ConvCall one_axis = make_call({9, 8, 8}, 4, 4, {3, 3, 3}, {2, 1, 1}, {0, 1, 1});
  one_axis.stride = {1, 1, 2};
  ZT_CHECK(kit::cut_conv(one_axis, 4).empty());
  one_axis.stride = {1, 1, 1};
  ZT_CHECK(!kit::cut_conv(one_axis, 4).empty());  // the same call, no stride

  ConvCall grouped = make_call({6, 6, 6}, 4, 8, {3, 3, 3}, {1, 1, 1}, {1, 1, 1});
  grouped.groups = 4;
  ZT_CHECK(kit::cut_conv(grouped, 4).empty());
  grouped.groups = 1;
  ZT_CHECK(!kit::cut_conv(grouped, 4).empty());  // the same call, one group
  ZT_CHECK_EQ(ConvCall{}.groups, 1U);            // the defaults are the decoders' call
  ZT_CHECK((ConvCall{}.stride == std::array<std::uint32_t, 3>{1, 1, 1}));
}
